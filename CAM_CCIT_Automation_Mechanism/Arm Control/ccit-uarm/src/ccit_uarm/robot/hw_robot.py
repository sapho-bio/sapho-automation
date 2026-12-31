"""The real uArm Swift Pro behind RobotInterface.

What the firmware does not do, this class does: the IK and joint-limit check
before any G0 (the firmware accepts an unreachable target and silently skips
it), a Z floor, waiting for the motion to finish, and the mapping between our
base frame and the firmware's (config `hardware.frame`, see hw/frame.py).

Ported from sapho-uarm (robot/hw_robot.py), minus the wrist camera, plus
smooth joint moves (`move_joints`, firmware `G2202` with softened ramps).
"""

import itertools
import logging
import time

import numpy as np

from ccit_uarm import config
from ccit_uarm.hw.frame import FirmwareFrame, firmware_geometry, firmware_reach_slack
from ccit_uarm.hw.limits import JointEnvelope
from ccit_uarm.hw.swift_serial import SwiftError, SwiftSerial
from ccit_uarm.kinematics import Unreachable, check_joint_limits, fk, ik
from ccit_uarm.robot.interface import RobotInterface

log = logging.getLogger(__name__)

HOME = np.array([180.0, 0.0, 150.0])
# Differences smaller than these are not moves: the UI shows and saves angles to 0.1 deg, so a target
# typed from the display can differ from where the arm already is by a few hundredths.
NO_MOVE_DEG = 0.06
NO_MOVE_MM = 0.5
INFO_QUERIES = {"name": "P2201", "hw": "P2202", "fw": "P2203", "api": "P2204", "uid": "P2205"}


class CreepStopped(Exception):
    """creep_joint was told to stop (it aborted the move and resynced first)."""


class HardwareRobot(RobotInterface):
    def __init__(self, port: str | None = None, tool: str = "suction", transport=None):
        hw = config.robot()["hardware"]
        self.tool = tool
        self.geo = firmware_geometry()  # what the firmware will accept, in its frame
        self.reach_margin = hw["firmware_reach_margin"]
        self.envelope = JointEnvelope.load()  # measured joint limits (scripts/measure_limits.py), or None
        if self.envelope is None:
            log.warning("no config/joint_limits.yaml: only the firmware's limit constants are enforced. "
                        "Run scripts/measure_limits.py")
        self.frame = FirmwareFrame.from_config(hw["frame"])
        self.z_floor = hw["z_floor"]
        self.tool_dz = 0.0  # tool tip z - the cup tip's z (the frame is fitted to the cup); set_tool sets it
        # The claw's grip centre off the wrist's axis: (radial, tangential) mm with the wrist at 0, and which way
        # the wrist's angle turns it seen from above (+1 counter-clockwise). Zero: on the axis. set_grip_offset.
        self.grip_offset = np.zeros(2)
        self.wrist_sign = 1.0
        self.set_tool(tool)
        self.max_speed = hw["max_speed"]
        self.min_line_speed = hw["min_line_speed"]
        self.default_speed = min(hw["default_speed"], self.max_speed)
        self.settle_time = hw["settle_time"]
        self.move_timeout = hw["move_timeout"]
        self.accel = hw["accel"]
        self.max_joint_speed = hw["max_joint_speed"]
        self.min_joint_speed = hw["min_joint_speed"]
        self.joint_speed = min(hw["joint_speed"], self.max_joint_speed)
        self.joint_accel = hw["joint_accel"]
        self.joint_jerk = hw["joint_jerk"]
        self._wrist_center = hw["wrist_center"]
        self.park_pos = np.asarray(hw["park"], float)
        self._wrist = 0.0

        self.serial = SwiftSerial(port, hw["baud"], transport=transport)
        self.powered = self.serial.wait_ready()
        self.info = {k: self.serial.command(c)[0].lstrip("V") for k, c in INFO_QUERIES.items()}
        log.info("uArm %(name)s hw %(hw)s fw %(fw)s api %(api)s uid %(uid)s", self.info)
        if not self.powered:
            log.warning("12 V power is not connected: the motors will not move")
        # Normal mode fixes the firmware's tool offsets, which our kinematics assume.
        self.serial.command("M2400 S0")
        mode = self.serial.command("P2400")[0]
        if mode != "V0":
            raise SwiftError(f"could not select normal mode (P2400 -> {mode})")
        self.configure_motion()

    # ------------------------------------------------------------- tool
    def set_tool(self, tool: str, dz: float | None = None) -> None:
        """Which end effector is fitted: "suction" or "gripper" (the claw). Every position above this class is
        the tool's tip, so the claw's fingertips are dz below the cup tip the frame was fitted to (config's
        down offsets unless measured). The firmware stays in normal mode: it has no gripper mode."""
        tools = config.robot()["tools"]
        if tool not in tools:
            raise ValueError(f"unknown tool {tool}")
        self.tool = tool
        self.tool_dz = float(dz) if dz is not None else float(tools["suction"]["down_offset"] - tools[tool]["down_offset"])
        self.z_floor = float(tools[tool].get("z_floor", config.robot()["hardware"]["z_floor"]))

    def _same_pose(self, cup_pos) -> np.ndarray:
        """A position given for the cup, as the fitted tool's point with the arm in the same pose: lower by
        the claw's tip, and out by its grip centre's offset from the wrist axis (at the wrist's angle). Without
        the offset, Home put the grip centre at HOME and folded the arm past its limit (2026-12-14)."""
        p = np.asarray(cup_pos, float) + [0.0, 0.0, self.tool_dz]
        if self.grip_offset.any():
            p[:2] += self._grip_xy(p[:2], self._wrist)
        return p

    @property
    def home(self) -> np.ndarray:
        """HOME for the cup, as the fitted tool's point: the same arm pose whatever tool is on."""
        return self._same_pose(HOME)

    @property
    def park_target(self) -> np.ndarray:
        return self._same_pose(self.park_pos)

    def set_grip_offset(self, offset=(0.0, 0.0), sign: float = 1.0) -> None:
        """Where the claw's grip centre is off the wrist's axis (radial, tangential mm at wrist 0; measured in the
        UI). From then on positions are the grip centre's, at the wrist's current angle: turning the wrist moves
        it, and a move_to the same point brings it back with the arm (user, 2026-12-14)."""
        self.grip_offset = np.asarray(offset, float)
        self.wrist_sign = 1.0 if sign >= 0 else -1.0

    def _grip_xy(self, axis_xy, wrist: float) -> np.ndarray:
        """The grip centre's offset from the wrist axis at table points axis_xy (..., 2), wrist angle `wrist`."""
        axis_xy = np.asarray(axis_xy, float)
        ang = np.arctan2(axis_xy[..., 1], axis_xy[..., 0]) + self.wrist_sign * np.deg2rad(wrist)
        r, t = self.grip_offset
        return np.stack([r * np.cos(ang) - t * np.sin(ang), r * np.sin(ang) + t * np.cos(ang)], axis=-1)

    # ------------------------------------------------------------- frames
    def to_firmware(self, pos, wrist: float | None = None) -> np.ndarray:
        """Firmware xyz for our-frame tool position `pos`; with a grip offset, for the wrist at `wrist` (default:
        where it is)."""
        p = np.array(pos, float)
        p[..., 2] -= self.tool_dz
        if self.grip_offset.any():
            w = self._wrist if wrist is None else wrist
            axis = p[..., :2] - self._grip_xy(p[..., :2], w)
            for _ in range(6):  # the offset turns with the yaw, which depends on where the axis is: settles fast
                axis = p[..., :2] - self._grip_xy(axis, w)
            p[..., :2] = axis
        return self.frame.to_firmware(p)

    def from_firmware(self, pos, wrist: float | None = None) -> np.ndarray:
        p = np.array(self.frame.from_firmware(pos), float)
        p[..., 2] += self.tool_dz
        if self.grip_offset.any():
            p[..., :2] += self._grip_xy(p[..., :2], self._wrist if wrist is None else wrist)
        return p

    def axis_position(self) -> np.ndarray:
        """The wrist axis's point (the tool's xyz without the grip offset): for measuring the offset."""
        v = self.serial.values("P2220")
        p = np.array(self.frame.from_firmware([v["X"], v["Y"], v["Z"]]), float)
        p[2] += self.tool_dz
        return p

    def to_current_wrist(self, pos, wrist: float = 0.0) -> np.ndarray:
        """A tool position given for the wrist at `wrist`, as the same arm pose at the wrist's current angle."""
        if not self.grip_offset.any():
            return np.asarray(pos, float)
        return self.from_firmware(self.to_firmware(pos, wrist=wrist))

    # ------------------------------------------------------------- Cartesian motion
    def move_to(self, pos, speed: float | None = None, envelope: bool = True) -> None:
        target = np.asarray(pos, float)
        fw = self._check_target(target, envelope)
        self._g0(fw, speed, np.linalg.norm(target - self.get_position()))
        err = np.linalg.norm(self.get_position() - target)
        if err > 1.0:
            log.warning("move_to %s ended %.2f mm away", np.round(target, 1), err)

    def _check_target(self, target: np.ndarray, envelope: bool = True) -> np.ndarray:
        """Firmware xyz for an our-frame target, or Unreachable before anything is sent."""
        if target[2] < self.z_floor:
            raise Unreachable(f"z {target[2]:.1f} mm is below the configured floor ({self.z_floor} mm)")
        fw = np.round(self.to_firmware(target), 2)  # as sent (G0 has 2 decimals): a pose on a limit can round out
        q = ik(self.geo, fw)  # the firmware's geometry and limits, so its frame
        self._check_reach(fw)
        if self.envelope is not None:
            try:
                self.envelope.check(np.rad2deg(q[:3]))  # the straight path to it is not checked
            except Unreachable as e:
                if envelope:
                    raise
                log.warning("%s is outside the measured joint envelope (%s); going anyway", np.round(target, 1), e)
        return fw

    def _g0(self, fw, speed: float | None, dist: float) -> None:
        """One firmware G0, then wait until the arm is stationary.

        Firmware 3.2.0 blocks on G0 and answers `ok` when the move has finished, so the reply
        timeout covers the whole move. M2200 still reads V1 for a moment after the ok, so it is
        polled briefly. Expected time: a trapezoid (cruise plus one ramp, speed/accel), 50% slack.
        """
        x, y, z = fw
        speed = min(speed or self.default_speed, self.max_speed)
        expected = dist / speed + speed / self.accel
        # Generous: since configure_motion softened the planner's ramps (M204 T30, in joint deg/s^2) a G0
        # runs well below F, and its reply only comes once its last segments are queued. A refused G0
        # answers at once (E22), so a long wait only ever costs time. (8 s was too short for a 64 mm park.)
        self.serial.command(f"G0 X{x:.2f} Y{y:.2f} Z{z:.2f} F{speed * 60:.0f}", timeout=4 * expected + 10.0)
        self._wait_stationary(self.move_timeout)
        self.wait(self.settle_time)

    def _wait_stationary(self, timeout: float, min_wait: float = 0.0) -> None:
        """Poll M2200 until the arm stops. Before `min_wait` s, a V0 counts only once V1 has been seen:
        a queued move (G2202) may not have started when the first poll arrives."""
        t0 = time.monotonic()
        seen_moving = False
        while time.monotonic() < t0 + timeout:
            if self.serial.command("M2200")[0] == "V1":
                seen_moving = True
            elif seen_moving or time.monotonic() - t0 >= min_wait:
                return
            time.sleep(0.05)
        raise SwiftError(f"the arm was still moving after {timeout:.1f} s")

    def get_position(self) -> np.ndarray:
        """Our-frame tool position from P2220, which is the firmware's *planned* position."""
        v = self.serial.values("P2220")
        return self.from_firmware([v["X"], v["Y"], v["Z"]])

    # ------------------------------------------------------------- joint motion
    def joint_angles_deg(self) -> np.ndarray:
        """Raw firmware encoder readings (B, L, R) from P2200."""
        v = self.serial.values("P2200")
        return np.array([v["B"], v["L"], v["R"]])

    def get_joints(self) -> np.ndarray:
        """Measured joints (yaw, a, b) in deg from the AS5600 encoders: the physical truth."""
        b, lower, upper = self.joint_angles_deg()
        return np.array([b - 90.0, lower, upper])

    def commanded_joints(self) -> np.ndarray:
        """Joints (yaw, a, b) in deg of the firmware's planned position: its IK of P2220, noise-free."""
        v = self.serial.values("P2220")
        return np.rad2deg(ik(self.geo, (v["X"], v["Y"], v["Z"]), check_limits=False)[:3])

    def move_joints(self, q_deg, joint_speed: float | None = None, duration: float | None = None) -> None:
        """Move to joints (yaw, a, b) in deg, each joint as one smooth firmware joint move.

        `G2202 N0..2` puts a single block in the firmware's planner: one trapezoid in joint space
        (ramp up at `joint_accel`, cruise at `joint_speed`, ramp down), so that joint moves cleanly
        and nothing else moves. Several joints go one after another, queued back to back (no host
        round trip between them), in an order whose intermediate poses are all reachable.

        Why not Cartesian G0s, even streamed (2026-12-08): the firmware chops every G0 into segments
        at 100/s, and its planner's SLOWDOWN stretches each segment toward 20 ms whenever the 16-block
        buffer is under half full. The speed then follows the buffer level, which wobbles as commands
        arrive, so a base sweep jitters. G2202 used to shake the arm only because normal mode's
        ramps (200 /s^2, jerk 5 /s) are applied in degrees; `configure_motion` softens them.
        G2202 does no limit check and is answered as soon as it is queued, so everything is checked
        here first and completion is polled with M2200.

        `duration` (s) instead of `joint_speed`: the cruise speed is chosen so the whole move takes
        that long (see `duration_limits` for the allowed range; ValueError outside it).
        """
        q0 = self.commanded_joints()
        q1 = np.asarray(q_deg, float)
        try:
            self._check_joints(q0)
        except Unreachable as e:
            raise Unreachable(f"the arm's current pose is out of range ({e}): move it with move_to or home first") from None
        self._check_joints(q1)
        changed = [i for i in range(3) if abs(q1[i] - q0[i]) > NO_MOVE_DEG]
        if not changed:
            return
        changed = self._joint_order(q0, q1, changed)

        dists = [abs(q1[i] - q0[i]) for i in changed]
        if duration is not None:
            v = self.speed_for_duration(dists, duration)
        else:
            v = min(joint_speed or self.joint_speed, self.max_joint_speed)
        for i in changed:
            target = q1[i] + 90.0 if i == 0 else q1[i]  # firmware base angle: 90 = straight ahead
            self.serial.command(f"G2202 N{i} V{target:.2f} F{v * 60:.1f}")
        self._wait_stationary(1.5 * self.move_duration(dists, v) + self.move_timeout, min_wait=0.3)
        self.wait(self.settle_time)

    # ------------------------------------------------------------- all joints at once
    def check_line(self, q0_deg, q1_deg, step_mm: float = 2.0) -> float:
        """Raise Unreachable unless the straight tool line from joints q0 to q1 (deg) stays inside every
        limit (firmware IK and reach, measured envelope, floor) at `step_mm` steps. Returns its length, mm."""
        fw0, fw1 = fk(self.geo, np.deg2rad(q0_deg)), np.round(fk(self.geo, np.deg2rad(q1_deg)), 2)  # as sent
        length = float(np.linalg.norm(fw1 - fw0))
        for t in np.linspace(0.0, 1.0, max(2, int(np.ceil(length / step_mm)) + 1)):
            p = fw0 + t * (fw1 - fw0)
            try:
                q = ik(self.geo, p)
            except Unreachable as e:
                raise Unreachable(f"the straight line leaves the firmware's reach {t:.0%} of the way: {e}") from None
            try:
                self._check_joints(np.rad2deg(q[:3]))
            except Unreachable as e:
                raise Unreachable(f"the straight line leaves the limits {t:.0%} of the way: {e}") from None
        return length

    def line_duration_limits(self, q0_deg, q1_deg) -> tuple[float, float]:
        """(fastest, slowest) s for `move_joints_together` from q0 to q1; (0, 0) if the tool doesn't move.
        Raises Unreachable if the straight line isn't allowed."""
        length = self.check_line(q0_deg, q1_deg)
        if length < NO_MOVE_MM:
            return 0.0, 0.0
        return self._line_time(length, self.max_speed), self._line_time(length, self.min_line_speed)

    def _line_time(self, length: float, v: float) -> float:
        a = self.accel
        return length / v + v / a if length >= v * v / a else 2.0 * np.sqrt(length / a)

    def move_joints_together(self, q_deg, duration: float | None = None, speed: float | None = None) -> float:
        """Move every joint at once to joints q (deg): one firmware G0 to their FK, so all joints start and
        stop together and the tool travels a straight line. Returns the seconds it actually took.

        The only firmware-native way to move several joints together (G2202 moves one). Trade-offs: the
        G0 goes through the firmware's segment planner (SLOWDOWN; see move_joints), so it is less even than
        a one-joint move, and it does not hold its speed exactly, so `duration` is approximate. The whole
        line is checked against every limit first (`check_line`).
        """
        q0 = self.commanded_joints()
        q1 = np.asarray(q_deg, float)
        try:
            self._check_joints(q0)
        except Unreachable as e:
            raise Unreachable(f"the arm's current pose is out of range ({e}): move it with move_to or home first") from None
        length = self.check_line(q0, q1)
        if length < NO_MOVE_MM:
            return 0.0
        if duration is not None:
            fastest, slowest = self.line_duration_limits(q0, q1)
            if not np.isfinite(duration) or not fastest - 1e-6 <= duration <= slowest + 1e-6:
                raise ValueError(f"{duration:g} s is outside what this move allows ({fastest:.2f} to {slowest:.1f} s)")
            lo, hi = self.min_line_speed, self.max_speed
            for _ in range(60):  # _line_time falls as v rises
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if self._line_time(length, mid) > duration else (lo, mid)
            speed = hi
        t0 = time.monotonic()
        self._g0(np.round(fk(self.geo, np.deg2rad(q1)), 2), speed, length)
        return time.monotonic() - t0

    # ------------------------------------------------------------- move timing
    def move_duration(self, dists, v: float) -> float:
        """Seconds for one-joint-after-another moves of `dists` deg, each a trapezoid at cruise `v`
        deg/s and the planner's `joint_accel` (a triangle when a joint never reaches `v`).
        The firmware's 1 deg/s jerk start and the junctions make the real move ~0.1 s quicker or slower."""
        a = self.joint_accel
        return sum(d / v + v / a if d >= v * v / a else 2.0 * np.sqrt(d / a) for d in dists if d > 0)

    def duration_limits(self, q0_deg, q1_deg) -> tuple[float, float]:
        """(fastest, slowest) achievable seconds for `move_joints(q1, duration=...)` starting from q0.

        Fastest: at `max_joint_speed`. Slowest: at `min_joint_speed`, below which the move would be
        mostly the firmware's jerk start and the time would no longer be honoured. (0, 0) if nothing moves.
        """
        dists = [abs(b - a) for a, b in zip(q0_deg, q1_deg) if abs(b - a) > NO_MOVE_DEG]
        if not dists:
            return 0.0, 0.0
        return self.move_duration(dists, self.max_joint_speed), self.move_duration(dists, self.min_joint_speed)

    def speed_for_duration(self, dists, duration: float) -> float:
        """The cruise speed (deg/s) that makes `move_duration(dists, v) == duration`.

        move_duration falls monotonically as v rises (each joint's time d/v + v/a falls until the
        joint stops reaching v), so bisection between the speed limits finds it.
        """
        lo_v, hi_v = self.min_joint_speed, self.max_joint_speed
        fastest, slowest = self.move_duration(dists, hi_v), self.move_duration(dists, lo_v)
        if not np.isfinite(duration) or not fastest - 1e-6 <= duration <= slowest + 1e-6:
            raise ValueError(f"{duration:g} s is outside what this move allows ({fastest:.2f} to {slowest:.1f} s)")
        for _ in range(60):
            mid = 0.5 * (lo_v + hi_v)
            if self.move_duration(dists, mid) > duration:
                lo_v = mid
            else:
                hi_v = mid
        return hi_v

    def check_leg(self, q0_deg, q1_deg) -> list[int]:
        """Raise Unreachable unless `move_joints` could go from joints q0 to q1 (deg): both ends and every
        pose along the way, in some one-joint-at-a-time order. Returns that order. Sends nothing, so a
        whole path can be checked before the arm moves."""
        q0, q1 = np.asarray(q0_deg, float), np.asarray(q1_deg, float)
        self._check_joints(q0)
        self._check_joints(q1)
        changed = [i for i in range(3) if abs(q1[i] - q0[i]) > NO_MOVE_DEG]
        return self._joint_order(q0, q1, changed) if changed else []

    TRAVEL_ACCEL_CEILING = 200.0  # M204 T, deg/s^2: the firmware's normal-mode value (uArmParams.h)

    def configure_motion(self) -> None:
        """Set the firmware planner's ramps for joint moves (`joint_accel` deg/s^2, `joint_jerk` deg/s).

        Its planner axes are the joints, so these are deg/s^2 and deg/s. `M204 T` (travel acceleration, i.e.
        everything this arm does) is written to the arm's EEPROM by the firmware (gcode_M204), so it is set
        once, at connect, to a fixed ceiling, and the actual ramp comes from `M201 X Y Z`: the per-joint
        acceleration caps, which the planner applies on top (planner.cpp: a block's acceleration is cut so
        no axis exceeds its cap) and which live in RAM only. `M205 X/Z` (jerk: the speed a move may start
        or stop at without ramping) is RAM only too. So changing smoothness writes nothing to EEPROM.
        """
        if not getattr(self, "_travel_ceiling_set", False):
            self.serial.command(f"M204 T{self.TRAVEL_ACCEL_CEILING:g}")
            self._travel_ceiling_set = True
        self.set_ramps(self.joint_accel, self.joint_jerk)

    def set_ramps(self, accel: float, jerk: float) -> None:
        """RAM-only ramp change (M201 caps + M205 jerk); see configure_motion."""
        accel = min(accel, self.TRAVEL_ACCEL_CEILING)
        self.joint_accel, self.joint_jerk = accel, jerk
        self.serial.command(f"M201 X{accel:g} Y{accel:g} Z{accel:g}")
        self.serial.command(f"M205 X{jerk:g} Z{jerk:g}")

    def _joint_order(self, q0, q1, joints: list[int]) -> list[int]:
        """An order for one-joint-at-a-time moves whose every pose along the way is reachable.

        Each leg is checked at 1 deg steps, not just at its ends: the measured envelope is
        interpolated between rows, so a leg can leave it in the middle.
        """
        for order in itertools.permutations(joints):
            q = np.array(q0, float)
            try:
                for i in order:
                    self._check_sweep(q, i, q1[i])
                    q[i] = q1[i]
                return list(order)
            except Unreachable as e:
                last = e
                continue
        if len(joints) == 1:
            raise last
        raise Unreachable(f"no safe way from {np.round(q0, 1)} to {np.round(q1, 1)} deg one joint at a time ({last})")

    def _check_sweep(self, q, i: int, to: float, step: float = 1.0) -> None:
        """Every pose of joint i going from q[i] to `to`, others fixed, at `step` deg (the start excluded)."""
        n = max(1, int(np.ceil(abs(to - q[i]) / step)))
        p = np.array(q, float)
        for k in range(1, n + 1):
            p[i] = q[i] + (to - q[i]) * k / n
            self._check_joints(p)

    def joint_range(self, i: int, q_deg, step: float = 0.5) -> tuple[float, float] | None:
        """The (lo, hi) deg joint i can take with the other joints at q_deg: every check applied
        (firmware limits, measured envelope, reach, floor), 0.25 deg inside the edges. The interval
        around q_deg[i] if that is valid, else the widest one; None if there is none."""
        lo_box, hi_box = np.rad2deg([self.geo.base_limits, self.geo.lower_limits, self.geo.upper_limits][i])
        vals = np.arange(np.ceil(lo_box / step) * step, hi_box + 1e-9, step)
        ok = []
        for v in vals:
            p = np.array(q_deg, float)
            p[i] = v
            try:
                self._check_joints(p)
                ok.append(True)
            except Unreachable:
                ok.append(False)
        runs, start = [], None
        for k, good in enumerate(ok):
            if good and start is None:
                start = vals[k]
            if start is not None and (not good or k == len(ok) - 1):
                runs.append((start, vals[k] if good else vals[k - 1]))
                start = None
        if not runs:
            return None
        # A 0.25 deg cushion: a joint put exactly on an edge reads back a hair past it (P2220 is rounded to
        # 0.01 mm), and the next move from there would be refused as starting out of range.
        runs = [(float(lo) + 0.25, float(hi) - 0.25) for lo, hi in runs if hi - lo > 0.5]
        if not runs:
            return None
        for lo, hi in runs:
            if lo - 0.25 - 1e-9 <= q_deg[i] <= hi + 0.25 + 1e-9:
                return lo, hi
        return max(runs, key=lambda r: r[1] - r[0])

    # ------------------------------------------------------------- limit finding
    def creep_joint(self, i: int, target: float, speed: float = 4.0, window: float = 0.5,
                    min_progress: float = 0.3, startup: float = 0.3, stop=None) -> tuple[float, bool]:
        """Drive joint i toward `target` deg, watching its encoder; stop at a stall.

        For measuring the arm's real limits inside the firmware's box (the measured envelope is not
        applied; the firmware's limits are). The joint is sent the whole way as one slow G2202
        while P2200 is polled; if over the last `window` s the encoder covered less than
        `min_progress` of what the commanded speed should give, the joint has hit something: the move
        is aborted (M410, which the firmware acts on at once) and the firmware's position is resynced
        from the encoders (M17), because the stepper lost steps against the stop.
        Returns (encoder angle where it ended, stalled?). `stop()` returning True (the UI's Stop button)
        aborts the same way and raises CreepStopped.
        """
        name = ("base", "shoulder", "elbow")[i]
        # Stay inside the firmware's own limits, start and target. Its encoder readings are clamped at
        # those limits (a joint past one reads as if stopped), and G2202 recomputes every joint from the
        # firmware's IK, which fails outside them and leaves garbage targets (2026-12-08: the arm hung).
        plan = self.commanded_joints()
        goal = plan.copy()
        goal[i] = target
        for label, p in (("current pose", plan), ("target", goal)):
            try:
                check_joint_limits(self.geo, np.deg2rad(p))
                self._check_reach(fk(self.geo, np.deg2rad(p)), margin=0.0)
            except Unreachable as e:
                raise Unreachable(f"creep {name}: {label} {np.round(p, 1)} deg is outside the firmware's limits ({e})") from None
        enc0 = self.get_joints()
        offset = enc0[i] - plan[i]  # encoder vs plan, at rest
        start = enc0[i]
        if abs(target - (start - offset)) < 0.05:
            return start, False
        sign = np.sign(target - (start - offset))
        fw_target = target + 90.0 if i == 0 else target
        self.serial.command(f"G2202 N{i} V{fw_target:.2f} F{speed * 60:.1f}")
        t0 = time.monotonic()
        hist = [(0.0, start)]
        timeout = abs(target - start) / speed + speed / self.joint_accel + self.move_timeout + 2.0
        while True:
            time.sleep(0.05)
            t, enc = time.monotonic() - t0, self.get_joints()
            q = enc[i]
            hist.append((t, q))
            if stop is not None and stop():
                self.serial.command("M410")
                self.serial.command("M17", timeout=5.0)
                raise CreepStopped(f"stopped while moving the {name}")
            moved = np.abs(enc - enc0)
            moved[i] = 0.0
            if moved.max() > 2.0:
                # Only joint i was sent, yet another one moved: it was dragged. Seen 2026-12-10 lowering the
                # shoulder with the elbow at ~0 deg: at shoulder ~30 deg the linkage reached its own limit and
                # pushed the elbow 3 deg. That is a stop of joint i (a coupled one), so: abort the move, re-read
                # every encoder into the firmware's position (M17: the dragged motor lost its steps) and report
                # a stall, so the survey backs off and goes on. Only a large or impossible jump (> 10 deg) still
                # stops everything.
                self.serial.command("M410")
                others = ", ".join(("base", "shoulder", "elbow")[j] for j in range(3) if moved[j] > 2.0)
                if moved.max() > 10.0:
                    raise SwiftError(f"{name} creep: the {others} moved too ({np.round(enc0, 1)} -> "
                                     f"{np.round(enc, 1)} deg). Stopped; power-cycle the arm")
                self.serial.command("M17", timeout=5.0)
                q = self.get_joints()[i]
                log.warning("%s creep dragged the %s (%s -> %s deg): treating it as the %s's stop at %.1f deg",
                            name, others, np.round(enc0, 1), np.round(enc, 1), name, q)
                return q, True
            if abs(q - (target + offset)) < 0.5:
                self._wait_stationary(self.move_timeout)
                return self.get_joints()[i], False
            if t > window + startup:  # give the ramp and serial latency time first
                past = next(v for tt, v in reversed(hist) if tt <= t - window)
                if sign * (q - past) < min_progress * speed * window:
                    self.serial.command("M410")
                    self.serial.command("M17", timeout=5.0)  # waits 1 s, then re-reads the encoders
                    q = self.get_joints()[i]
                    log.info("%s stalled at %.1f deg (heading for %.1f)", name, q, target)
                    return q, True
            if t > timeout:
                self.serial.command("M410")
                self.serial.command("M17", timeout=5.0)
                raise SwiftError(f"{name} creep toward {target:.1f} deg did not finish in {timeout:.0f} s")

    def _check_reach(self, fw, margin: float | None = None) -> None:
        slack = firmware_reach_slack(fw, self.geo)
        need = self.reach_margin if margin is None else margin
        if slack < need:
            raise Unreachable(f"too close to the base for the firmware at this height ({slack:.1f} mm clear, "
                              f"{need:g} needed)")

    def _check_joints(self, q_deg) -> None:
        """Raise Unreachable unless joints (yaw, a, b) in deg are a pose the firmware and our floor allow."""
        q = np.deg2rad(q_deg)
        try:
            check_joint_limits(self.geo, q)
            fw = fk(self.geo, q)
            ik(self.geo, fw)
            self._check_reach(fw)
            if self.envelope is not None:
                self.envelope.check(q_deg)
        except Unreachable as e:
            raise Unreachable(f"joints {np.round(q_deg, 1)} deg: {e}") from None
        z = self.from_firmware(fw)[2]
        if z < self.z_floor:
            raise Unreachable(f"joints {np.round(q_deg, 1)} deg put the tool at z {z:.1f} mm, below the floor")

    # ------------------------------------------------------------- end effector
    def set_wrist(self, angle_deg: float) -> None:
        """Wrist servo, our angle 0 = aligned with the arm. The servo does not report when it arrives."""
        v = float(np.clip(angle_deg + self._wrist_center, 0.0, 180.0))
        self.serial.command(f"G2202 N3 V{v:.1f}")
        self._wrist = angle_deg

    def set_suction(self, on: bool) -> None:
        self.serial.command(f"M2231 V{int(on)}")

    def set_gripper(self, closed: bool) -> None:
        self.serial.command(f"M2232 V{int(closed)}")

    def gripper_state(self) -> str:
        """The claw as P2232 reports it: "idle" (V0), "moving" (V1) or "holding" (V2, closed on something).
        It doesn't say open or closed: the controller remembers what it last commanded."""
        return {"V0": "idle", "V1": "moving", "V2": "holding"}.get(self.serial.command("P2232")[0], "unknown")

    def suction_limit_switch(self) -> bool:
        return self.serial.command("P2233")[0] == "V1"

    def wait(self, seconds: float) -> None:
        time.sleep(seconds)

    # ------------------------------------------------------------- lifecycle
    def park(self, speed: float | None = None) -> None:
        """Leave the arm low. Opening the port resets the firmware and the arm falls to the table.
        Never refused by the measured envelope: parking must always work (firmware limits still apply)."""
        self.move_to(self.park_target, speed=speed, envelope=False)

    def detach(self) -> None:
        """Power off the joint motors so the arm can be moved by hand. It will sag: support it."""
        self.serial.command("M2019")

    def attach(self) -> None:
        self.serial.command("M17")

    def close(self) -> None:
        self.serial.close()
