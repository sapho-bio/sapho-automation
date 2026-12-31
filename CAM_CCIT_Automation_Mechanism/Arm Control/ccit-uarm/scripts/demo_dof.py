"""Demonstrate each degree of freedom of the uArm Swift Pro, one at a time.

    uv run python scripts/demo_dof.py                 # all four joints on the real arm
    uv run python scripts/demo_dof.py --fake          # the same against the in-memory FakeSwift
    uv run python scripts/demo_dof.py --only base wrist
    uv run python scripts/demo_dof.py --pump          # also pulse the suction pump at the end

From a neutral pose (yaw 0, lower arm a = 70 deg, upper arm b = 30 deg) it sweeps:
    1. base        yaw   0 -> +A -> -A -> 0          (rotation about the vertical axis)
    2. lower arm   a     70 -> 70+A -> 70-A -> 70    (shoulder: the rear link raises / lowers)
    3. upper arm   b     30 -> 30-A -> 30+A -> 30    (elbow: the front link lifts / dips)
    4. wrist       servo 0 -> +A -> -A -> 0          (end-effector rotation)
while holding every other joint still. After each extreme it prints the commanded joints next
to the encoder readings (P2200), so you can see the joint tracked and the others did not move.
Each sweep leg is one firmware joint move (G2202): one ramp up, a steady cruise, one ramp down.

Clear the workspace and keep a hand near the power switch. Opening the port resets the arm and
it drops to the table, so start with the arm low. The script parks the arm low at the end, and
on Ctrl-C or an error.
"""

import argparse
import logging

import numpy as np

from ccit_uarm.hw.swift_serial import SwiftError
from ccit_uarm.kinematics import Unreachable
from ccit_uarm.robot.hw_robot import HOME, HardwareRobot

NEUTRAL = np.array([0.0, 70.0, 30.0])  # yaw, a, b (deg): mid-range for every joint, tool ~256 mm out, ~86 mm up
JOINTS = {"base": 0, "lower": 1, "upper": 2}
LABELS = {"base": "base yaw", "lower": "lower arm (shoulder) a", "upper": "upper arm (elbow) b"}


def report(r: HardwareRobot, moving: int) -> None:
    cmd, meas = r.commanded_joints(), r.get_joints()
    cells = []
    for i, name in enumerate(("yaw", "a", "b")):
        mark = "*" if i == moving else " "
        cells.append(f"{mark}{name} {cmd[i]:7.2f} (enc {meas[i]:7.2f})")
    print("      " + "   ".join(cells))


def sweep_joint(r: HardwareRobot, name: str, amp: float, joint_speed: float) -> None:
    i = JOINTS[name]
    sign = -1.0 if name == "upper" else 1.0  # b is measured downward: lift the front link first
    # Fit the sweep inside what this joint may do from the neutral pose (measured limits, firmware, reach).
    lo, hi = r.joint_range(i, NEUTRAL)
    up, down = min(amp, hi - NEUTRAL[i]), min(amp, NEUTRAL[i] - lo)
    note = "" if min(up, down) >= amp - 1e-9 else f" (shrunk to fit the allowed {lo:.1f} to {hi:.1f})"
    print(f"\n[{name}] {LABELS[name]}: -{down:.1f} / +{up:.1f} deg{note}")
    for delta in ((up, -down, 0.0) if sign > 0 else (-down, up, 0.0)):
        q = NEUTRAL.copy()
        q[i] += delta
        print(f"   -> {LABELS[name]} = {q[i]:.1f} deg")
        r.move_joints(q, joint_speed=joint_speed)  # one joint changes: one smooth firmware joint move
        report(r, i)


def sweep_wrist(r: HardwareRobot, amp: float) -> None:
    print(f"\n[wrist] end-effector servo: +/-{amp:g} deg")
    for a in (amp, -amp, 0.0):
        print(f"   -> wrist = {a:+.1f} deg")
        r.set_wrist(a)
        r.wait(1.0)  # the servo does not report arrival


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", help="serial device; default: find by USB ID")
    ap.add_argument("--fake", action="store_true", help="run against the in-memory FakeSwift, no arm needed")
    ap.add_argument("--only", nargs="+", choices=["base", "lower", "upper", "wrist"], help="subset of joints")
    ap.add_argument("--base-amp", type=float, default=30.0, help="base sweep, deg (default 30)")
    ap.add_argument("--arm-amp", type=float, default=15.0, help="lower/upper arm sweep, deg (default 15)")
    ap.add_argument("--wrist-amp", type=float, default=45.0, help="wrist sweep, deg (default 45)")
    ap.add_argument("--speed", type=float, default=30.0, help="mm/s for the Cartesian home move (capped by hardware.max_speed)")
    ap.add_argument("--joint-speed", type=float, help="deg/s for the joint sweeps (default hardware.joint_speed)")
    ap.add_argument("--pump", action="store_true", help="pulse the suction pump for 1 s at the end")
    ap.add_argument("-y", "--yes", action="store_true", help="don't wait for Enter before moving")
    ap.add_argument("-v", action="store_true", help="log every serial line")
    args = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.v else logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    todo = args.only or ["base", "lower", "upper", "wrist"]

    transport = None
    if args.fake:
        from ccit_uarm.hw.fake_swift import FakeSwift

        transport = FakeSwift(moving_polls=2)
    r = HardwareRobot(port=args.port, transport=transport)
    print(f"device: {r.info}   12V power: {r.powered}")
    print(f"encoder joints (yaw, a, b): {np.round(r.get_joints(), 2)} deg")
    if not r.powered:
        r.close()
        raise SystemExit("12 V power is not connected: plug in the arm's adapter and switch it on.")

    if not (args.yes or args.fake):
        input("\nClear the workspace, then press Enter to start (Ctrl-C to abort) ")
    try:
        print(f"\nhoming to {HOME} (Cartesian), then to the neutral pose {NEUTRAL} deg (joint space)")
        r.move_to(HOME, speed=args.speed)
        r.set_wrist(0)
        r.move_joints(NEUTRAL, joint_speed=args.joint_speed)
        report(r, -1)

        for name in todo:
            if name == "wrist":
                sweep_wrist(r, args.wrist_amp)
            else:
                amp = args.base_amp if name == "base" else args.arm_amp
                sweep_joint(r, name, amp, args.joint_speed)

        if args.pump:
            print("\n[pump] on for 1 s")
            r.set_suction(True)
            r.wait(1.0)
            r.set_suction(False)
        print("\ndone: parking")
    except (KeyboardInterrupt, SwiftError, Unreachable) as e:
        print(f"\nstopped ({type(e).__name__}: {e}): parking")
        raise
    finally:
        try:
            r.set_suction(False)
            r.park(speed=args.speed)
        finally:
            r.close()


if __name__ == "__main__":
    try:
        main()
    except (SwiftError, Unreachable) as e:
        raise SystemExit(f"uArm error: {e}")
    except KeyboardInterrupt:
        raise SystemExit(130)
