"""An in-memory Swift Pro, so the driver and HardwareRobot are testable without the arm.

It speaks the wire protocol of `swift_serial.py`: sequence-numbered replies,
`ok E22 unreachable` for a bad G0, `M2200` reporting V1 for a few polls after
each move, and unsolicited `@` reports pushed with `push()`.
"""

import queue
import time

import numpy as np

from ccit_uarm.hw.frame import firmware_geometry, firmware_reach_slack
from ccit_uarm.kinematics import Unreachable, fk, ik


class FakeSwift:
    def __init__(self, fw: str = "3.2.0", moving_polls: int = 1, powered: bool = True, boot_lines: bool = True):
        self.fw = fw
        self.geo = firmware_geometry()  # the firmware IKs with its own offsets and limits
        self.pos = np.array([200.0, 0.0, 150.0])
        self.wrist = 90.0
        self.pump = self.gripper = False
        self.gripper_close_s, self.gripper_holds = 0.3, True  # the claw's feedback (P2232), for tests
        self.mode = 0
        self.attached = True
        self.powered = powered
        self.tip = False
        self.trip_z: float | None = None  # limit switch reads pressed at or below this z
        self.sent: list[str] = []  # every line received, for assertions
        self.mute = False  # swallow commands, to test timeouts
        self.moving_polls = moving_polls
        # Mechanical stops: free(q_deg) -> bool for joints (yaw, a, b). A G2202 that runs into one leaves
        # the joint at the stop while the firmware's plan (P2220) says the target, like a stalled stepper.
        self.free = None
        self._actual: np.ndarray | None = None  # joint deg where the arm really is, when it differs from the plan
        # Set when a G2202 arrives while the plan is outside the firmware's IK limits: the real firmware then
        # computes the other joints' targets from an IK that failed (garbage). Tests assert it never happens.
        self.corrupted = False
        self._moving_left = 0
        self._out: queue.Queue[bytes] = queue.Queue()
        self.is_open = True
        if boot_lines:
            self.push("start")
            self.push("echo:Marlin 1.1.0-RC7")

    # ----------------------------------------------------------- transport
    @property
    def in_waiting(self) -> int:
        return self._out.qsize()

    def read(self, n: int = 1) -> bytes:
        try:
            return self._out.get(timeout=0.05)
        except queue.Empty:
            return b""

    def write(self, data: bytes) -> int:
        for line in data.decode().split("\n"):
            if line.strip():
                self._handle(line.strip())
        return len(data)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.is_open = False

    def push(self, line: str) -> None:
        self._out.put((line + "\r\n").encode())

    def _joints(self) -> np.ndarray:
        """Where the joints (yaw, a, b) really are, deg: the plan unless a stop got in the way."""
        if self._actual is not None:
            return self._actual.copy()
        return np.rad2deg(ik(self.geo, self.pos, check_limits=False))[:3]

    # fw 3.2 get_current_angle clamps readings to base 0-180 (yaw +-90), shoulder 0-135.6, elbow 0-119.9 deg
    ENCODER_RANGE = ((-90.0, 90.0), (0.0, 135.6), (0.0, 119.9))

    def _encoders(self) -> np.ndarray:
        q = self._joints()
        return np.array([np.clip(v, lo, hi) for v, (lo, hi) in zip(q, self.ENCODER_RANGE)])

    def _fw_ik_ok(self, q) -> bool:
        """Whether the firmware's inverse_kinematics accepts joints q (deg): its uArmParams.h limits."""
        yaw, a, b = q
        if not (-90 <= yaw <= 90 and 0 <= a <= 135.6 and 0 <= b <= 119.9 and 29 <= a + b <= 170):
            return False
        return firmware_reach_slack(fk(self.geo, np.deg2rad(q)), self.geo) >= 0.0

    # ------------------------------------------------------------ firmware
    def _handle(self, line: str) -> None:
        self.sent.append(line)
        if self.mute:
            return
        n = None
        if line.startswith("#"):
            head, _, line = line[1:].partition(" ")
            n = int(head)
        reply = self._execute(line)
        self.push(f"${n} {reply}" if n is not None else reply)

    def _execute(self, line: str) -> str:
        toks = line.split()
        code, args = toks[0], {t[0]: t[1:] for t in toks[1:]}
        if code == "G0":
            target = np.array([float(args["X"]), float(args["Y"]), float(args["Z"])])
            try:
                ik(self.geo, target)
            except Unreachable:
                return "ok E22 unreachable"
            self.pos = target
            self._actual = None
            self._moving_left = self.moving_polls
            if self.trip_z is not None:
                self.tip = self.pos[2] <= self.trip_z
            return "ok"
        if code == "M2200":
            moving = self._moving_left > 0
            self._moving_left = max(0, self._moving_left - 1)
            return f"ok V{int(moving)}"
        if code == "P2220":
            return "ok X{:.2f} Y{:.2f} Z{:.2f}".format(*self.pos)
        if code == "P2200":
            q = self._encoders()
            return f"ok B{q[0] + 90:.2f} L{q[1]:.2f} R{q[2]:.2f}"
        if code == "P2206":
            q = self._encoders()
            i = int(args.get("N", "9"))
            return f"ok V{[q[0] + 90, q[1], q[2], self.wrist][i]:.2f}" if i < 4 else "E22"
        if code == "G2202":  # like fw 3.2.0: no limit check, queued, answered at once
            i, v = int(args["N"]), float(args["V"])
            if i == 3:
                self.wrist = v
            else:
                target = v - 90.0 if i == 0 else v
                if not self._fw_ik_ok(np.rad2deg(ik(self.geo, self.pos, check_limits=False))[:3]):
                    self.corrupted = True
                q = self._joints()
                if self.free is None or abs(target - q[i]) < 1e-6:
                    q[i] = target
                else:  # walk toward the target until something is in the way
                    p = q.copy()
                    for x in np.arange(q[i], target, 0.1 * np.sign(target - q[i]))[1:]:
                        p[i] = x
                        if not self.free(p):
                            break
                        q = p.copy()
                    else:
                        p[i] = target
                        if self.free(p):
                            q = p.copy()
                plan = np.rad2deg(ik(self.geo, self.pos, check_limits=False))[:3]
                plan[i] = target
                self.pos = fk(self.geo, np.deg2rad(plan))
                self._actual = None if np.allclose(q, plan, atol=1e-6) else q
                self._moving_left = self.moving_polls
            return "ok"
        if code == "M410":  # quickstop: the fake's moves are already over
            return "ok"
        if code == "M17" and self._actual is not None:  # re-reads the (clamped) encoders into the plan
            self.pos = fk(self.geo, np.deg2rad(self._encoders()))
            self._actual = None
            self.attached = True
            return "ok"
        if code == "M2400":
            self.mode = int(args["S"])
            return "ok"
        if code == "P2400":
            return f"ok V{self.mode}"
        if code == "M2231":
            self.pump = args["V"] == "1"
            return "ok"
        if code == "M2232":
            self.gripper = args["V"] == "1"
            self.gripper_t = time.monotonic()
            return "ok"
        if code == "P2240":
            return "ok V1"  # any digital pin reads high (pull-ups, switches open)
        if code == "P2241":
            return f"ok V{300 if self.pump else 0}"  # pump motor current on A9, 8-bit-ish ADC counts
        if code == "P2231":
            return f"ok V{int(self.pump)}"
        if code == "P2232":
            if not self.gripper:
                return "ok V0"
            # closing for gripper_close_s, then holding (V2), unless told it closes on nothing (V1 on)
            closing = time.monotonic() - getattr(self, "gripper_t", 0.0) < self.gripper_close_s
            return "ok V1" if closing or not self.gripper_holds else "ok V2"
        if code == "P2233":
            return f"ok V{int(self.tip)}"
        if code == "P2234":
            return f"ok V{int(self.powered)}"
        if code in ("M17", "M2019", "M2201", "M2202"):
            self.attached = code in ("M17", "M2201")
            return "ok"
        if code == "M2203":
            return f"ok V{int(self.attached)}"
        if code in ("M2120", "M2122", "M2213"):
            return "ok"
        if code == "M204":  # the real one also prints "Setting Travel Acceleration: ..." before the reply
            self.push(f"Setting Travel Acceleration: {args.get('T', '')}")
            self.travel_accel = float(args["T"])
            return "ok"
        if code == "M201":  # per-joint acceleration caps, RAM only
            self.max_accel = float(args["X"])
            return "ok"
        if code == "M205":
            self.jerk = float(args["X"])
            return "ok"
        info = {"P2201": "VSwiftPro", "P2202": "V3.3.2", "P2203": f"V{self.fw}",
                "P2204": f"V{self.fw}", "P2205": "V0123456789AB"}
        if code in info:
            return "ok " + info[code]
        return "E20"


def demo_stops(q) -> bool:
    """Made-up mechanical stops for dry runs of the limit survey (FakeSwift.free), shaped like what was seen on
    2026-12-08: the shoulder can't go below 78 deg once the elbow is past 50 deg."""
    yaw, a, b = q
    if not -95 <= yaw <= 95 or not 2 <= a <= 128 or not -8 <= b <= 100:
        return False
    if not 12 <= 180 - a - b <= 150:
        return False
    return not (b > 50 and a < 78)
