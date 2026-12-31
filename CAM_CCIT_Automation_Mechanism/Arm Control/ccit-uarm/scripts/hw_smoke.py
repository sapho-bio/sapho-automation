"""Session H1 smoke test on the real uArm Swift Pro.

    uv run python scripts/hw_smoke.py --info            # connect, print device info, exit
    uv run python scripts/hw_smoke.py                   # home, square at safe height, wrist, pump
    uv run python scripts/hw_smoke.py --repeats 10      # acceptance: 5-waypoint path x10, P2220 vs commanded
    uv run python scripts/hw_smoke.py --fake            # the same against FakeSwift, no arm needed
    uv run python scripts/hw_smoke.py --switch          # poll the limit switch for 15 s: press the cup by hand

Clear the workspace first and keep a hand near the power switch. Opening the port resets the
arm and it drops, so start with the arm parked low (the script parks it at the end).
"""

import argparse
import logging
import time

import numpy as np

from ccit_uarm.hw.swift_serial import SwiftError, SwiftTimeout
from ccit_uarm.robot.hw_robot import HOME, HardwareRobot

# Home plus a tilted square: 5 waypoints the firmware accepts (upper arm never above horizontal).
PATH = [HOME, HOME + (40, -40, 0), HOME + (40, 40, 0), HOME + (0, 40, -30), HOME + (0, -40, -30)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", help="serial device; default: find by USB ID")
    ap.add_argument("--fake", action="store_true", help="run against the in-memory FakeSwift")
    ap.add_argument("--info", action="store_true", help="only connect and print device info")
    ap.add_argument("--switch", action="store_true", help="poll P2233 for 15 s and print every change")
    ap.add_argument("--speed", type=float, default=30.0, help="mm/s (capped by config hardware.max_speed)")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--no-pump", action="store_true")
    ap.add_argument("-v", action="store_true", help="log every serial line")
    args = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.v else logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    transport = None
    if args.fake:
        from ccit_uarm.hw.fake_swift import FakeSwift

        transport = FakeSwift(moving_polls=2)
    r = HardwareRobot(port=args.port, transport=transport)
    print(f"device: {r.info}   12V power: {r.powered}")
    print(f"position (our frame): {np.round(r.get_position(), 2)}   joints B/L/R: {np.round(r.joint_angles_deg(), 2)}")
    print(f"limit switch: {r.suction_limit_switch()}")
    if args.info:
        r.close()
        return
    if args.switch:
        print("polling for 20 s: push the suction head's barrel up, and flip the mode switch on the back")
        last, t0 = None, time.monotonic()
        while time.monotonic() - t0 < 20:
            # P2233 is the tip switch (port PG3); pin 11 is the suction/gripper mode switch on the back.
            v = (r.serial.command("P2233")[0], r.serial.command("P2240 N11")[0])
            if v != last:
                print(f"  t={time.monotonic() - t0:5.2f}  tip switch P2233 -> {v[0]}   back mode switch pin 11 -> {v[1]}")
                last = v
            time.sleep(0.05)
        r.close()
        return

    print(f"\nhoming to {HOME} at {args.speed} mm/s")
    r.move_to(HOME, speed=args.speed)
    r.set_wrist(0)

    errors, timeouts, t_move = [], 0, []
    for rep in range(args.repeats):
        for wp in PATH:
            t0 = time.monotonic()
            try:
                r.move_to(wp, speed=args.speed)
            except SwiftTimeout as e:
                timeouts += 1
                print(f"  TIMEOUT {e}")
                continue
            t_move.append(time.monotonic() - t0)
            err = r.get_position() - wp
            errors.append(np.linalg.norm(err))
            print(f"  rep {rep} -> {np.round(wp, 1)}  err {np.round(err, 2)} mm  {t_move[-1]:.2f} s")

    print("\nwrist 0 -> 30 -> -30 -> 0")
    for a in (30, -30, 0):
        r.set_wrist(a)
        r.wait(0.5)
    if not args.no_pump:
        print("pump on for 1 s")
        r.set_suction(True)
        r.wait(1.0)
        r.set_suction(False)
    r.park(speed=args.speed)

    errors = np.array(errors)
    print(f"\n{len(errors)} moves: max |P2220 - target| {errors.max():.2f} mm, mean {errors.mean():.2f} mm, "
          f"{timeouts} timeouts, mean move {np.mean(t_move):.2f} s")
    ok = errors.max() <= 0.5 and timeouts == 0
    print("ACCEPTANCE:", "PASS" if ok else "FAIL", "(criterion: +/-0.5 mm, no timeouts)")
    r.close()


if __name__ == "__main__":
    try:
        main()
    except SwiftError as e:
        raise SystemExit(f"uArm error: {e}")
