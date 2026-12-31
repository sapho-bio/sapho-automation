"""Measure the uArm's real joint limits and save them to config/joint_limits.yaml.

    uv run python scripts/measure_limits.py --fake         # dry run against the in-memory arm
    uv run python scripts/measure_limits.py                # real arm: survey, save to out/ to review
    uv run python scripts/measure_limits.py --write        # ... and install as config/joint_limits.yaml
    uv run python scripts/measure_limits.py --no-base --upper 30 60 --lower 60 90   # a partial survey

Each joint creeps slowly (default 4 deg/s) toward and past the firmware's limit constants while
its encoder is watched. The moment the encoder stops following, the move is aborted and the
firmware's position is re-read from the encoders, then the joint backs off 3 deg. The shoulder
is surveyed at several elbow angles (--upper) and the elbow at several shoulder angles (--lower),
because one joint's range depends on the other's: on 2026-12-08 the shoulder stopped at 78 deg
with the elbow above 45 deg, inside the firmware's 0-130 deg.

The tool tip is never driven closer than --table-margin mm (default 30) above the table, by the model: a sweep that
gets there ends with reason "table", not "stall". Clear the arm's whole reach, keep a hand on the
power switch, and expect brief clicking when a joint reaches its stop: that is the stepper slipping,
and the script aborts within about half a second. Ctrl-C stops everything and parks the arm.
A full survey takes roughly 10-15 minutes.
"""

import argparse
import logging
from datetime import datetime

from ccit_uarm import config
from ccit_uarm.hw.limits import LIMITS_FILE
from ccit_uarm.hw.swift_serial import SwiftError
from ccit_uarm.kinematics import Unreachable
from ccit_uarm.robot.hw_robot import HOME, HardwareRobot
from ccit_uarm.robot.limit_finder import LimitFinder


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", help="serial device; default: find by USB ID")
    ap.add_argument("--fake", action="store_true", help="run against the in-memory FakeSwift with made-up stops")
    ap.add_argument("--upper", type=float, nargs="+", default=[0, 15, 30, 45, 60, 75],
                    help="elbow angles (deg) at which to measure the shoulder's range")
    ap.add_argument("--lower", type=float, nargs="+", default=[20, 40, 60, 80, 100, 120],
                    help="shoulder angles (deg) at which to measure the elbow's range")
    ap.add_argument("--no-base", action="store_true", help="skip the base sweep")
    ap.add_argument("--speed", type=float, default=4.0, help="creep speed, deg/s (default 4)")
    ap.add_argument("--table-margin", type=float, default=30.0,
                    help="closest the tool tip may get to the table by the model, mm (default 30)")
    ap.add_argument("--margin", type=float, default=3.0, help="safety margin stored with the limits, deg")
    ap.add_argument("--write", action="store_true", help=f"install the result as {LIMITS_FILE.relative_to(config.REPO_ROOT)}")
    ap.add_argument("-y", "--yes", action="store_true", help="don't wait for Enter before moving")
    ap.add_argument("-v", action="store_true", help="log every serial line")
    args = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.v else logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    transport, creep_kw = None, {}
    if args.fake:
        from ccit_uarm.hw.fake_swift import FakeSwift, demo_stops

        transport = FakeSwift(moving_polls=1)
        transport.free = demo_stops
        creep_kw = {"window": 0.1, "startup": 0.05}  # the fake moves instantly
    r = HardwareRobot(port=args.port, transport=transport)
    r.envelope = None  # measure with the firmware's constants only, never with old measurements
    if not r.powered:
        r.close()
        raise SystemExit("12 V power is not connected: plug in the arm's adapter and switch it on.")
    print(f"device: {r.info}")
    if not (args.yes or args.fake):
        input("\nClear the arm's whole reach and keep a hand near the power switch. Press Enter to start ")

    finder = LimitFinder(r, speed=args.speed, table_margin=args.table_margin, **creep_kw)
    out = config.REPO_ROOT / "out" / f"joint_limits_{datetime.now():%Y%m%d_%H%M}.yaml"
    out.parent.mkdir(exist_ok=True)

    def save(env, final=False):
        """Saved after every sweep: nothing measured is lost if the run stops later (2026-12-08 it did)."""
        env.margin_deg = args.margin
        env.meta["complete"] = final
        env.save(out)

    env = None
    try:
        r.move_to(HOME)
        env = finder.measure(args.upper, args.lower, base=not args.no_base, on_progress=save)
        save(env, final=True)
        print(f"\nsaved {out.relative_to(config.REPO_ROOT)}")
        if args.write:
            env.save(LIMITS_FILE)
            print(f"installed as {LIMITS_FILE.relative_to(config.REPO_ROOT)}: every move is now checked against it")
        else:
            print("review it, then rerun with --write (or copy it to config/joint_limits.yaml) to use it")
    except (KeyboardInterrupt, SwiftError, Unreachable) as e:
        print(f"\nstopped ({type(e).__name__}: {e})")
        if out.exists():
            print(f"the sweeps finished so far are in {out.relative_to(config.REPO_ROOT)} (marked complete: false)")
        try:
            r.serial.command("M410")
            r.serial.command("M17", timeout=5.0)
        except SwiftError:
            pass
        raise
    finally:
        try:
            print("parking...")
            r.park()
        except (SwiftError, Unreachable) as e:
            print(f"could not park ({e}): power-cycle the arm, it will settle on the table")
        finally:
            r.close()


if __name__ == "__main__":
    try:
        main()
    except (SwiftError, Unreachable) as e:
        raise SystemExit(f"uArm error: {e}")
    except KeyboardInterrupt:
        raise SystemExit(130)
