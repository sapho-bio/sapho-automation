"""The arm-control logic behind the web UI, free of any UI toolkit.

One `Controller` owns the `HardwareRobot`. Everything that talks to the arm runs on a single worker
thread, one action at a time (`submit`); the web server only reads `snapshot()` and asks for `preview`
/ `plan_path`, which are pure computations. All the safety checks are HardwareRobot's own (firmware
limits and reach, the measured envelope, the floor); nothing here relaxes them.
"""

import logging
import threading
import time
from dataclasses import asdict

import numpy as np

import yaml

from ccit_uarm import config, positions
from ccit_uarm.hw.swift_serial import SwiftError
from ccit_uarm.kinematics import Unreachable, fk, ik
from ccit_uarm.robot.hw_robot import HardwareRobot
from ccit_uarm.robot.target_finder import Stopped, TargetFinder
from ccit_uarm.hw.fake_swift import demo_stops
from ccit_uarm.hw.limits import LIMITS_FILE, JointEnvelope
from ccit_uarm.robot.hw_robot import CreepStopped
from ccit_uarm.robot.limit_finder import LimitFinder
from ccit_uarm.script.engine import ScriptHost
from ccit_uarm.vision.lid_learning import LidLearner
from ccit_uarm.vision import vial_lids
from ccit_uarm.vision.custom_targets import TARGETS_FILE, TargetBook, check_name
from ccit_uarm.jobs import JOBS_FILE, SHEET_LABEL_RE, TOOL_NAMES, TOOL_OPS, clean, describe, load_jobs, save_jobs, unroll
from ccit_uarm.vision.sheet import COLS, ROWS, label_of, parse_label
from ccit_uarm.vision.sheet_map import MAP_FILE, SheetMap
from ccit_uarm.web.camera import CameraFeed

log = logging.getLogger(__name__)
JOINTS = ("yaw", "a", "b")
SETTINGS_FILE = config.CONFIG_DIR / "web_settings.yaml"
# Browsers throttle timers in background tabs to about once a minute, so a page left in the background
# polls rarely: anything much under 2 min could disconnect the arm while the tab is still open.
MIN_IDLE_MINUTES, MAX_IDLE_MINUTES = 2.0, 24 * 60.0
DEFAULT_SETTINGS = {"auto_disconnect": True, "idle_minutes": 30.0, "motion": "fast",
                    "tool": "suction",  # the fitted end effector: "suction" or "gripper" (the claw)
                    "claw_dz": None,    # the claw's fingertips - the cup tip, mm, as measured (None: config's)
                    "claw_grip": None}  # the claw's grip centre off the wrist axis, as measured: {offset: [r, t], sign}
TOOL_LABELS = {"suction": "Suction cup", "gripper": "Claw"}
# Motion profiles (Settings): top speeds and the firmware planner's ramps. "gentle" is what smoothed the motion on
# 2026-12-08 (the user then found it too slow, 2026-12-10); "max" is the firmware's own normal-mode ramps
# (uArmParams.h: 200 deg/s^2, jerk 5). The firmware's speed caps are far above all of these (Configuration.h:
# 2000 per joint axis), so the steppers are the limit: if they skip (clicking, the arm ending off target, the
# lost-steps warning), choose a gentler profile. accel_mm: G0's ramp at the tool for time estimates; 25 mm/s^2
# was measured at 30 deg/s^2, so it scales with the joint ramp.
MOTION_PROFILES = {
    "gentle": {"label": "Gentle (smoothest)", "max_speed": 50.0, "max_joint_speed": 20.0, "joint_accel": 30.0, "joint_jerk": 1.0},
    "normal": {"label": "Normal", "max_speed": 80.0, "max_joint_speed": 35.0, "joint_accel": 80.0, "joint_jerk": 2.0},
    "fast": {"label": "Fast", "max_speed": 120.0, "max_joint_speed": 50.0, "joint_accel": 140.0, "joint_jerk": 3.0},
    "max": {"label": "Maximum (firmware ramps)", "max_speed": 150.0, "max_joint_speed": 60.0, "joint_accel": 200.0, "joint_jerk": 5.0},
}
FINDER_LOG = config.REPO_ROOT / "data" / "finder_log"  # real camera views + corrections, to tune recognition
CALIBRATION_FILE = config.CONFIG_DIR / "target_calibration.yaml"  # the last calibration run's measured targets
CALIBRATION_LOG = config.REPO_ROOT / "data" / "calibrations"       # every run, as CSV


class GripFailed(Exception):
    """The claw closed but never reported holding anything."""


class Busy(Exception):
    """The arm is already doing something."""


def fit_grip_offset(cal) -> tuple[np.ndarray, float, float]:
    """The grip centre's offset from the wrist axis, from wrist-axis points `cal` [(axis xy, wrist deg)] taken
    with the centre over one mark: axis_k + R(yaw_k + s w_k) d = mark, linear in (d, mark) for each turn sense s;
    the sense that fits better wins. Returns (d as radial, tangential at wrist 0; s; rms misfit mm)."""
    best = None
    for s in (1.0, -1.0):
        A, b = [], []
        for xy, w in cal:
            a = np.arctan2(xy[1], xy[0]) + s * np.deg2rad(w)
            c, sn = np.cos(a), np.sin(a)
            A += [[c, -sn, -1.0, 0.0], [sn, c, 0.0, -1.0]]
            b += [-xy[0], -xy[1]]
        A, b = np.asarray(A), np.asarray(b)
        x, *_ = np.linalg.lstsq(A, b, rcond=None)
        res = float(np.sqrt(np.mean((A @ x - b) ** 2)))
        if best is None or res < best[2]:
            best = (x[:2], s, res)
    return best


class Controller:
    def __init__(self, port: str | None = None, fake: bool = False, camera_port: str | None = None):
        self.port, self.fake = port, fake
        self.camera = CameraFeed(camera_port, fake=fake, render=self._fake_view if fake else None)
        self.finder: TargetFinder | None = None
        self.find_stop = threading.Event()
        self.vision: dict | None = None  # the finder's last look, drawn over the video
        self.find_wanted: str | None = None  # the target the last Find was asked for
        # --fake keeps its taught sheet apart from the real one's
        self._sheet_base = config.REPO_ROOT / "out" / "sheet_map_fake.yaml" if fake else MAP_FILE
        if fake:
            self._sheet_base.parent.mkdir(exist_ok=True)
            # Lid colours taught against the fake camera stay out of the real ones.
            vial_lids.LID_FILE = config.REPO_ROOT / "out" / "lid_colors_fake.yaml"
            vial_lids.SAMPLE_DIR = config.REPO_ROOT / "out" / "lid_samples_fake"
        self.learner = LidLearner(config.REPO_ROOT / "out" / "lid_learning_fake.yaml" if fake else None)
        # What the arm does on its own for the linked software (script/engine.py); started by the server.
        out = config.REPO_ROOT / "out"
        self.script = ScriptHost(self, state_path=out / "script_state_fake.yaml" if fake else None)
        vial_lids.LEARNER = self.learner  # the lid steps learn from use (vision/lid_learning.py)
        self.r: HardwareRobot | None = None
        self.io = threading.Lock()  # held while anything talks to the arm
        self.busy_label: str | None = None
        self.status, self.status_kind = "Starting...", "info"
        self.connect_error: str | None = None
        self.current_q = np.zeros(3)  # planned joints: where timed moves start from
        self.measured = None  # (yaw, a, b, wrist) from the encoders, refreshed when idle
        self.stop_requested = threading.Event()
        self.suction_stop = threading.Event()
        self._workspace = None  # (robot, workspace()) cached per connection
        self.job_stop = threading.Event()
        self.job_go = threading.Event()   # a "go" for the job's current Wait-for-go step
        self.job_waiting = None           # {"step", "of", "message", "since"} while a job waits for a go
        self.limit_run = None  # the last limit test from the UI: plan, log, result (for review / install)
        self.limit_out_dir = config.REPO_ROOT / "out"  # where limit tests are saved (joint_limits_<time>.yaml)
        self.limits_file = config.REPO_ROOT / "out" / "joint_limits_fake.yaml" if fake else LIMITS_FILE
        self.jobs_file = config.REPO_ROOT / "out" / "jobs_fake.yaml" if fake else JOBS_FILE
        self.calibration_file = config.REPO_ROOT / "out" / "target_calibration_fake.yaml" if fake else CALIBRATION_FILE
        self.jobs = load_jobs(self.jobs_file)
        self.book = TargetBook(config.REPO_ROOT / "out" / "custom_targets_fake.yaml" if fake else TARGETS_FILE)
        try:
            self.calibration = yaml.safe_load(open(self.calibration_file)) or None
        except FileNotFoundError:
            self.calibration = None
        self.suction_state = {"pump": None, "switch": None}  # last read: pump "off"/"on"/"grabbing", tip switch
        self.claw_state = {"closed": None, "state": None}  # last commanded open/closed; P2232's idle/moving/holding
        self.positions = positions.load()
        self.paths = positions.load_paths()
        self.settings = self._load_settings()
        if self.settings.get("tool") not in TOOL_LABELS:
            self.settings["tool"] = "suction"
        self.sheet_file = self._sheet_for(self.tool)
        self.last_seen = time.monotonic()
        self.closed = False

    # ------------------------------------------------------------- settings
    @staticmethod
    def _load_settings() -> dict:
        s = dict(DEFAULT_SETTINGS)
        try:
            s.update(yaml.safe_load(SETTINGS_FILE.read_text()) or {})
        except FileNotFoundError:
            pass
        except (OSError, yaml.YAMLError) as e:
            log.warning("ignoring %s: %s", SETTINGS_FILE, e)
        return s

    def update_settings(self, auto_disconnect: bool, idle_minutes: float) -> None:
        """Auto-disconnect: park, let go of the arm and stop the controller when no page has checked in
        for `idle_minutes`. Saved, so it holds for the next launch too."""
        if not MIN_IDLE_MINUTES <= idle_minutes <= MAX_IDLE_MINUTES:
            raise ValueError(f"the auto-disconnect time must be {MIN_IDLE_MINUTES:g} to {MAX_IDLE_MINUTES:g} minutes "
                             f"(browsers check in rarely from background tabs, so shorter could cut off an open page)")
        self.settings = {**self.settings, "auto_disconnect": bool(auto_disconnect), "idle_minutes": float(idle_minutes)}
        self._save_settings()
        self.status, self.status_kind = (
            f"Auto-disconnect on: {idle_minutes:g} min after the page is closed." if auto_disconnect
            else "Auto-disconnect off: the controller keeps the arm until you press Disconnect."), "ok"

    def _save_settings(self) -> None:
        SETTINGS_FILE.write_text("# Web UI settings (saved from the page's Settings).\n" + yaml.safe_dump(self.settings))

    def set_motion(self, name: str) -> None:
        """Choose a motion profile (MOTION_PROFILES); saved, and applied to the arm now if it's connected."""
        if name not in MOTION_PROFILES:
            raise ValueError(f"unknown motion profile {name}")
        if self.busy_label is not None:
            raise Busy(f"the arm is busy ({self.busy_label}): change the speed when it has stopped")
        self.settings = {**self.settings, "motion": name}
        self._save_settings()
        if self.r is not None:
            with self.io:
                self._apply_motion()
        p = MOTION_PROFILES[name]
        self.status, self.status_kind = (f"Speed: {p['label']}: up to {p['max_speed']:g} mm/s and {p['max_joint_speed']:g} "
                                         f"deg/s, ramps {p['joint_accel']:g} deg/s^2.", "ok")

    # ------------------------------------------------------------- the end effector fitted
    @property
    def tool(self) -> str:
        return self.settings.get("tool", "suction")

    def _sheet_for(self, tool: str):
        """Each tool keeps its own camera calibration (the camera mount can change with the tool, and heights are
        the tool tip's): the suction cup's in sheet_map.yaml, the claw's in sheet_map_claw.yaml. A new claw file
        starts from the cup's sheet position and lens, not its camera offset or image scales."""
        if tool == "suction":
            return self._sheet_base
        path = self._sheet_base.with_name(self._sheet_base.stem + "_claw.yaml")
        if not path.exists():
            base = SheetMap.load(self._sheet_base)
            SheetMap(points=dict(base.points), angle_deg=base.angle_deg, k1=base.k1).save(path)
        return path

    def _apply_tool(self) -> None:
        if self.r is not None:
            dz = self.settings.get("claw_dz") if self.tool == "gripper" else None
            self.r.set_tool(self.tool, dz)
            g = self.settings.get("claw_grip") if self.tool == "gripper" else None
            self.r.set_grip_offset(g["offset"], g["sign"]) if g else self.r.set_grip_offset((0.0, 0.0))
            self.finder = None  # its view of the tool point changes with this
            self._workspace = None

    # ------------------------------------------------------------- moving without leaving the limits
    def _leg(self, q0, q1, together: bool = True) -> str | None:
        """How the arm can go from joints q0 to q1 (deg) inside every limit: "line" (all joints together, the
        tool on a straight line), "joints" (one joint at a time, in a safe order), or None."""
        r = self.r
        if together:
            try:
                r.check_line(q0, q1)
                return "line"
            except Unreachable:
                pass
        try:
            r._check_joints(q1)
            r._joint_order(np.asarray(q0, float), np.asarray(q1, float),
                           [i for i in range(3) if abs(q1[i] - q0[i]) > 1e-3] or [0])
            return "joints"
        except Unreachable:
            return None

    def _route(self, q0, q1, together: bool = True) -> list[tuple[np.ndarray, str]]:
        """Waypoints (joints, how) from q0 to q1 that stay inside every limit (user, 2026-12-16: "auto-correct
        its path"). Straight there if it can; else by way of one or two poses inside the limits: first up and
        over (straight up from here, across, down onto q1), then any pose of a grid over the measured envelope,
        the shortest way (tool path length). Unreachable if there's none."""
        r = self.r
        q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
        how = self._leg(q0, q1, together)
        if how:
            return [(q1, how)]
        r._check_joints(q1)  # the end itself must be allowed (Unreachable with its reason)
        tool = lambda q: r.from_firmware(fk(r.geo, np.deg2rad(q)))
        p0, p1 = tool(q0), tool(q1)

        def joints_at(p):
            try:
                return self.joints_for_xyz(p)
            except (Unreachable, ValueError):
                return None

        cands = []
        # up and over: the usual way round (both ends raised to a common height that each reaches)
        for z in sorted({float(np.clip(z, r.z_floor, 400.0)) for z in
                         (max(p0[2], p1[2]), max(p0[2], p1[2]) + 20, max(p0[2], p1[2]) + 40, 120.0, 150.0)}):
            a, b = joints_at((p0[0], p0[1], z)), joints_at((p1[0], p1[1], z))
            if a is not None and b is not None:
                cands.append([a, b])
        # a grid of poses inside the envelope, at the start's and the end's base angle and halfway
        grid = []
        for yaw in sorted({round(q0[0], 1), round(q1[0], 1), round(0.5 * (q0[0] + q1[0]), 1)}):
            for a in np.arange(40.0, 136.0, 6.0):
                for b in np.arange(0.0, 120.0, 6.0):
                    q = np.array([yaw, a, b])
                    try:
                        r._check_joints(q)
                    except Unreachable:
                        continue
                    grid.append(q)
        cands += [[q] for q in grid]

        def cost(path):
            pts = [p0] + [tool(q) for q in path] + [p1]
            return sum(float(np.linalg.norm(b - a)) for a, b in zip(pts, pts[1:]))

        best = None
        for path in sorted(cands, key=cost):
            if best is not None and cost(path) >= best[0]:
                break
            legs, prev = [], q0
            for q in [*path, q1]:
                h = self._leg(prev, q, together)
                if h is None:
                    break
                legs.append((np.asarray(q, float), h))
                prev = q
            else:
                best = (cost(path), legs)
                break  # sorted by length: the first that works is the shortest
        if best is None:  # two grid poses: one reached from here, one that reaches the end
            from_here = sorted((q for q in grid if self._leg(q0, q, together)), key=lambda q: cost([q]))[:25]
            to_end = sorted((q for q in grid if self._leg(q, q1, together)), key=lambda q: cost([q]))[:25]
            for a in from_here:
                for b in to_end:
                    if self._leg(a, b, together) and (best is None or cost([a, b]) < best[0]):
                        best = (cost([a, b]), [(a, self._leg(q0, a, together)), (b, self._leg(a, b, together)),
                                               (q1, self._leg(b, q1, together))])
        if best is None:
            raise Unreachable(f"no way inside the limits from {np.round(p0, 1)} to {np.round(p1, 1)} mm")
        log.info("route %s -> %s by way of %s", np.round(p0), np.round(p1),
                 [np.round(tool(q)).tolist() for q, _h in best[1][:-1]])
        return best[1]

    def _go_safely(self, q, together: bool = True) -> None:
        """Move to joints q (deg) by a route that stays inside every limit (_route). In the worker."""
        r = self.r
        for qq, how in self._route(r.commanded_joints(), q, together):
            if how == "line":
                r.move_joints_together(qq)
            else:
                r.move_joints(qq)

    def _nearest_z(self, xy, z: float, wrists=None, above: float | None = None, step: float = 2.0) -> float:
        """The Z nearest `z` (higher first on a tie) where the tool point over xy is inside every limit, at each
        of `wrists` (deg; default the wrist now), and higher than `above`. For travel heights, which can
        change (user, 2026-12-16: "avoid positions outside its bounds"). Unreachable if none."""
        r = self.r
        ws = [float(r._wrist)] if wrists is None else [float(w) for w in wrists]

        def ok(zz):
            if zz < r.z_floor or (above is not None and zz <= above):
                return False
            p = np.array([xy[0], xy[1], zz], float)
            try:
                for w in ws:
                    r._check_joints(np.rad2deg(ik(r.geo, r.to_firmware(p, wrist=w))[:3]))
                    r._check_reach(r.to_firmware(p, wrist=w))
            except (Unreachable, ValueError):
                return False
            return True

        for k in range(0, 200):
            for zz in (z + k * step, z - k * step) if k else (z,):
                if ok(zz):
                    return float(zz)
        raise Unreachable(f"nowhere over ({xy[0]:.0f}, {xy[1]:.0f}) is inside the limits"
                          + (f" at wrist {', '.join(f'{w:g}' for w in ws)}°" if r.grip_offset.any() else ""))

    # ------------------------------------------------------------- turning the claw about its grip centre
    def _turn_claw(self, angle: float, go=None) -> None:
        """Turn the wrist to `angle` with the grip centre staying where it is: the other joints move to make
        up for the centre being off the wrist's axis (user, 2026-12-14). If the arm can't do that at this
        height, it first goes straight up or down to the nearest height where it can (user, 2026-12-16).
        In the worker."""
        r = self.r
        go = go or (lambda p: self._go_safely(self.joints_for_xyz(p)))
        here = r.get_position()
        if r.grip_offset.any():
            z = self._nearest_z(here[:2], here[2], [float(r._wrist), angle])
            if abs(z - here[2]) > 0.05:
                log.info("turning the claw to %g: at z %.1f, not %.1f (the limits)", angle, z, here[2])
                here = np.array([here[0], here[1], z])
                go(here)
        r.set_wrist(angle)
        r.wait(0.8)  # the servo doesn't report when it's there
        if r.grip_offset.any() and np.linalg.norm(r.get_position() - here) > 0.05:
            go(here)

    def _highest_z(self, xy, wrists=None, margin: float = 3.0) -> float:
        """The highest Z the tool point reaches straight above xy (mm), going up from the arm's Z now, with
        every limit Move uses, at each of `wrists` (deg; default: the wrist now and 0, so the claw can be
        centred up there: with its grip centre off the wrist axis, turning moves the other joints), less
        `margin` to stay off the limit. Not below the Z now."""
        r = self.r
        z0 = float(r.get_position()[2])
        ws = [float(r._wrist), 0.0] if wrists is None else [float(w) for w in wrists]

        def ok(z):
            p = np.array([xy[0], xy[1], z], float)
            try:
                for w in ws:
                    r._check_target(p)
                    q = np.rad2deg(ik(r.geo, r.to_firmware(p, wrist=w))[:3])
                    r._check_joints(q)
            except (Unreachable, ValueError):
                return False
            return True

        if not ok(z0):
            return z0
        lo, step = z0, 16.0
        while step >= 0.25:  # up in strides while it reaches, halving at the first miss
            if lo + step <= 400.0 and ok(lo + step):
                lo += step
            else:
                step /= 2
        return max(z0, lo - margin)

    def turn_claw(self, angle: float) -> None:
        self._need_tool("gripper", "Turning the claw about its centre")
        if not -90 <= angle <= 90:
            raise ValueError("the wrist turns -90 to 90 degrees")
        self.submit("Turn claw", lambda: (self._turn_claw(angle), f"Claw turned to {angle:g}°, its centre kept "
                                                                  "in place.")[1])

    def set_grip_centre(self, out_mm: float, side_mm: float, sign: float) -> None:
        """Typed-in grip centre (the claw card): mm out along the arm and to the side (+ = counter-clockwise seen
        from above) of the wrist's axis with the wrist at 0, and which way the wrist's angle turns it. For
        trimming a measured one by hand (user, 2026-12-14)."""
        self._need_tool("gripper", "The grip centre")
        if self.busy_label is not None:
            raise Busy(f"the arm is busy ({self.busy_label})")
        for v, what in ((out_mm, "out"), (side_mm, "to the side")):
            if not np.isfinite(v) or abs(v) > 60:
                raise ValueError(f"grip centre {what}: -60 to 60 mm")
        sign = 1.0 if sign >= 0 else -1.0
        self.settings = {**self.settings, "claw_grip": {"offset": [round(float(out_mm), 2), round(float(side_mm), 2)],
                                                        "sign": sign}}
        self._save_settings()
        if self.r is not None:
            with self.io:
                self._apply_tool()
        self.status, self.status_kind = (f"Grip centre set: {out_mm:g} mm out, {side_mm:g} mm to the side of the wrist's "
                                         f"axis ({'counter-' if sign > 0 else ''}clockwise turn).", "ok")

    GRIP_CAL_ANGLES = (0.0, 60.0, -60.0)

    def grip_cal(self, action: str) -> None:
        """Measure where the claw's grip centre is off the wrist axis: the user puts the centre over one mark
        with the wrist at 0, +60 and -60 deg (jogging between); the three wrist-axis points fit the offset
        and which way the wrist turns. action: start / mark / cancel / forget."""
        self._need_tool("gripper", "Measuring the grip centre")
        if action == "forget":
            self.settings = {**self.settings, "claw_grip": None}
            self._save_settings()
            with self.io:
                self._apply_tool()
            self.status, self.status_kind = "Grip centre: back to on the wrist's axis.", "info"
            return
        if action == "cancel":
            self._grip_cal = None
            self.status, self.status_kind = "Grip centre measuring cancelled.", "info"
            return
        if action == "start":
            self._grip_cal = []
            def work():
                self.r.set_wrist(0.0)
                self.r.wait(0.8)
                return ("Grip centre, 1 of 3: jog the claw (closed, just above the table) so its centre is exactly "
                        "over a small mark, then press Mark.")
            return self.submit("Grip centre", work)
        if action != "mark" or getattr(self, "_grip_cal", None) is None:
            raise ValueError("press Measure grip centre first")
        def work():
            cal = self._grip_cal
            cal.append((self.r.axis_position()[:2], float(self.r._wrist)))
            if len(cal) < len(self.GRIP_CAL_ANGLES):
                self.r.set_wrist(self.GRIP_CAL_ANGLES[len(cal)])
                self.r.wait(0.8)
                return (f"Grip centre, {len(cal) + 1} of 3: the claw turned to {self.GRIP_CAL_ANGLES[len(cal)]:g}°. "
                        "Jog it so its centre is back over the mark, then press Mark.")
            self._grip_cal = None
            off, sign, res = fit_grip_offset(cal)
            self.settings = {**self.settings, "claw_grip": {"offset": [round(float(v), 2) for v in off], "sign": sign}}
            self._save_settings()
            self._apply_tool()
            self.r.set_wrist(0.0)
            self.r.wait(0.8)
            return (f"Grip centre measured: {np.hypot(*off):.1f} mm off the wrist's axis ({off[0]:.1f} mm out, "
                    f"{off[1]:.1f} mm to the side; fit within {res:.1f} mm). Turning the claw now keeps it in place.")
        self.submit("Grip centre", work)

    def set_tool(self, tool: str) -> None:
        """The end effector now fitted: positions become its tip's, the camera calibration its own, and only its
        grip controls / job steps run. Saved, so it holds for the next launch."""
        if tool not in TOOL_LABELS:
            raise ValueError(f"unknown tool {tool}")
        if self.busy_label is not None:
            raise Busy(f"the arm is busy ({self.busy_label}): change the tool when it has stopped")
        if tool == self.tool:
            return
        if self.r is not None:
            with self.io:
                if self.tool == "suction":  # don't leave the pump running on a cup that's been taken off
                    try:
                        self.r.set_suction(False)
                    except SwiftError:
                        pass
        self.settings = {**self.settings, "tool": tool}
        self._save_settings()
        self.sheet_file = self._sheet_for(tool)
        self.finder = None  # the next search loads the tool's own calibration
        if self.r is not None:
            with self.io:
                self._apply_tool()
                self._apply_motion()  # the tool's ramps
                self._refresh()
        cal = SheetMap.load(self.sheet_file).camera_offset
        self.status, self.status_kind = (
            f"Tool: {TOOL_LABELS[tool]}. Positions are now its tip's"
            + ("" if cal else "; calibrate the camera offset for it (Find a target, put the tip on it, "
               "Calibrate offset)") + ".", "ok")

    def claw(self, closed: bool) -> None:
        self._need_tool("gripper", "Open / Close")
        def work():
            self.r.set_gripper(closed)
            self.r.wait(config.robot()["tools"]["gripper"]["close_s"])
            self.claw_state["closed"] = closed
            return "Claw closed." if closed else "Claw open."
        self.submit("Close claw" if closed else "Open claw", work)

    def claw_on_table(self) -> None:
        """The user has jogged the claw down until its fingertips just touch the table (z 0): that measures how far
        below the cup's tip they are, saved and used from now on."""
        self._need_tool("gripper", "Measuring the claw")
        if self.r is None:
            raise Busy("the arm is not connected")
        with self.io:
            z = float(self.r.get_position()[2])
            dz = self.r.tool_dz - z
            if abs(dz - (config.robot()["tools"]["suction"]["down_offset"]
                         - config.robot()["tools"]["gripper"]["down_offset"])) > 40:
                raise ValueError(f"that puts the fingertips {-dz:.1f} mm below the cup's tip, far from the expected "
                                 "~15 mm: are they really touching the table?")
            self.settings = {**self.settings, "claw_dz": round(dz, 2)}
            self._save_settings()
            self._apply_tool()
            self._refresh()
        self.status, self.status_kind = (f"Claw measured: fingertips {-dz:.1f} mm below where the cup's tip was; "
                                         "they're at z 0 now.", "ok")

    def _need_tool(self, tool: str, what: str) -> None:
        if self.tool != tool:
            raise ValueError(f"{what} needs {TOOL_NAMES[tool]}, and the tool set is {TOOL_NAMES[self.tool]} "
                             "(Settings: Tool)")

    def claw_down(self, action: str, z: float) -> None:
        """Grip here / Release here from the UI: `_claw_down` in the worker."""
        if action not in ("grip", "release"):
            raise ValueError(f"unknown action {action}")
        self._need_tool("gripper", "Grip / Release")
        self.suction_stop.clear()
        self.submit("Grip" if action == "grip" else "Release", lambda: self._claw_down(action, z))

    def _claw_down(self, action: str, z: float, step: float = 2.0, speed: float = 15.0) -> str:
        """Claw pick ('grip': open, down, close) or place ('release': down, open) at tip height z, then back up to
        where it started, at full speed. The claw can't feel contact, so it goes to exactly z, slowly, in steps
        (Stop works between them), like the cup's feel-down."""
        r = self.r
        name = "Grip" if action == "grip" else "Release"
        start = r.get_position()
        if z < r.z_floor:
            raise ValueError(f"{name}: Z {z:g} is below the claw's floor ({r.z_floor:g} mm)")
        if z > start[2] - 0.5:
            raise ValueError(f"{name}: Z {z:g} isn't below the claw (it's at z {start[2]:.1f}): move it above first")
        self.joints_for_xyz((start[0], start[1], z))  # reachable straight below, or say so before moving
        close_s = config.robot()["tools"]["gripper"]["close_s"]

        def claw(closed):
            r.set_gripper(closed)
            r.wait(close_s)
            self.claw_state["closed"] = closed

        if action == "grip":
            claw(False)
        x, y, zz = start
        while zz > z + 1e-9:
            if self.suction_stop.is_set():
                r.move_to(start)
                raise Stopped(f"{name}: stopped; back at z {start[2]:.1f}.")
            zz = max(z, zz - step)
            r.move_to((x, y, zz), speed=speed)
        held = ""
        if action == "grip":
            # Nothing moves until the claw says it has hold of the vial (user, 2026-12-17): close, then wait for
            # P2232's "holding", steady; a second try if it doesn't come; else open, back up empty, and fail.
            for attempt in (1, 2):
                r.set_gripper(True)
                self.claw_state["closed"] = True
                took = self._wait_for_grip()
                if took is not None:
                    held = f" (holding, {took:.1f} s{' on a second try' if attempt == 2 else ''})"
                    break
                log.warning("grip at z %.1f: no hold after closing (try %d)", z, attempt)
                claw(False)
            else:
                r.move_to(start)
                raise GripFailed(f"{name}: the claw never reported holding the vial at z {z:g} (two tries); "
                                 f"opened and back up to z {start[2]:.1f} without it.")
        else:
            claw(False)
        r.move_to(start)  # full speed
        return (f"{name}: {'closed' if action == 'grip' else 'opened'} at z {z:g}{held}, back up to "
                f"z {start[2]:.1f}.")

    def _wait_for_grip(self) -> float | None:
        """Wait, without moving, until the claw reports a hold (P2232 V2, the firmware's "got something":
        its feedback line) for grip_steady_s, then grip_settle_s more for the fingers to bite. Seconds from
        the close command to the hold, or None after grip_timeout_s. In the worker."""
        r = self.r
        g = config.robot()["tools"]["gripper"]
        timeout, steady = float(g.get("grip_timeout_s", 4.0)), float(g.get("grip_steady_s", 0.3))
        settle, min_close = float(g.get("grip_settle_s", 0.2)), float(g.get("grip_min_s", 0.4))
        t0 = time.monotonic()
        since = None
        while True:
            if self.suction_stop.is_set():
                raise Stopped("Grip: stopped, with the claw closed (not lifted).")
            now = time.monotonic()
            try:
                state = r.gripper_state()
            except SwiftError:
                state = "unknown"
            if state == "holding":
                since = since if since is not None else now
                if now - since >= steady and now - t0 >= min_close:
                    r.wait(settle)
                    return since - t0
            else:
                since = None
            if now - t0 > timeout:
                return None
            r.wait(0.05)

    def _apply_motion(self, name: str | None = None) -> None:
        """Put a motion profile on the arm: the chosen one, or `name` for a while (_gently, a job step's speed).
        Speeds go with each move; the ramps are RAM-only commands (HardwareRobot.set_ramps), re-sent only when
        they change."""
        name = name or self.settings.get("motion", "fast")
        p = MOTION_PROFILES.get(name, MOTION_PROFILES["fast"])
        r = self.r
        r.max_speed = r.default_speed = p["max_speed"]
        r.max_joint_speed = r.joint_speed = p["max_joint_speed"]
        # The claw (and its mount) is heavier than the cup: softer ramps, so the steppers don't skip starting off.
        k = float(config.robot()["tools"].get(self.tool, {}).get("accel_scale", 1.0))
        r.joint_accel, r.joint_jerk = p["joint_accel"] * k, p["joint_jerk"]
        r.accel = 25.0 * r.joint_accel / 30.0
        ramps = (r, r.joint_accel, p["joint_jerk"])
        if getattr(self, "_ramps_sent", None) != ramps:
            r.configure_motion()  # M204 once per connection, then M201 / M205 (RAM)
            self._ramps_sent = ramps
        if self.finder is not None:
            self.finder.speed = p["max_speed"]

    def _search_motion(self, kind: str) -> None:
        """TargetFinder's motion hook: the set speed while getting near, Gentle for the fine moves. Searches
        are dozens of tiny stop-start moves near the end (probes, corrections, each approached from the same
        side); with the Fast profile's ramps every start and stop was a jolt and the arm and camera shook
        (2026-12-10). Gentle ramps make those smooth, and speed hardly matters over a few mm."""
        self._apply_motion("gentle" if kind == "fine" else None)

    def _gently(self, work):
        """Run a search, then make sure the arm is back on the chosen speed (the search switches between
        the set speed and Gentle as it goes: _search_motion)."""
        def run():
            try:
                return work()
            finally:
                self._apply_motion()
        return run

    def _tracking_warning(self) -> str:
        """The steppers run open-loop: if they skipped steps (too fast for the load), the encoders no longer
        agree with where the firmware thinks the arm is."""
        try:
            d = np.abs(self.r.get_joints() - self.r.commanded_joints())
        except (SwiftError, Unreachable, ValueError):
            return ""
        if d.max() > 3.0:  # well above the encoders' agreement with the plan at rest (< 1 deg)
            j = ("base", "shoulder", "elbow")[int(np.argmax(d))]
            return (f" Warning: the {j} is {d.max():.1f} deg away from where it was sent (lost steps?). Press Home, "
                    "and if it happens again choose a gentler speed in Settings.")
        return ""

    # The firmware clamps what it reports to these (raw P2200 B, L, R): a reading at one means "this far or past it".
    ENCODER_CLAMP = ((0.0, 180.0), (0.0, 135.6), (0.0, 119.9))

    def check_encoders(self) -> None:
        """Compare the encoders with where the firmware thinks the arm is, and make the firmware believe the
        encoders (M17). For after a bad disconnect, a knock, or lost steps (user, 2026-12-14). A reading pinned
        at the end of what the firmware can report can't be fixed from here: the joint is past it."""
        def work():
            r = self.r
            raw = r.joint_angles_deg()
            names = ("base", "shoulder", "elbow")
            for v, (lo, hi), n in zip(raw, self.ENCODER_CLAMP, names):
                if v <= lo + 0.3 or v >= hi - 0.3:
                    return (f"The {n} encoder reads {v:.1f}°, the end of what the firmware can report: the joint is "
                            "probably beyond it, and nothing sent now would be right. Switch the arm off (12 V), move it "
                            "by hand to an ordinary pose (lower arm upright, upper arm level, base straight ahead), "
                            "switch it on and Connect again.")
            before = np.abs(r.get_joints() - r.commanded_joints())
            r.attach()  # M17: the firmware re-reads every encoder into its planned position
            r.wait(1.2)
            after = np.abs(r.get_joints() - r.commanded_joints())
            was = ", ".join(f"{n} {d:.1f}°" for n, d in zip(names, before))
            if after.max() > 1.5:
                return (f"The encoders still disagree with the firmware after re-reading them ({after.max():.1f}° off). "
                        "Switch the arm off and on (12 V and USB), then Connect, and check again.")
            return (f"Encoders re-read: the firmware now goes by them (they were off by {was}). "
                    "Press Home before the next move.")
        self.submit("Check encoders", work)

    def _known_targets(self) -> list[str]:
        """Every target name a script may use: taught targets and the sheet's A1-D5."""
        return list(self.book.targets) + [f"{r}{c}" for r in "ABCD" for c in range(1, 6)]

    def check_lid(self, at: str, colors=None, grip_z: float = 30.0) -> dict:
        """Is there a vial on target `at`, and what colour is its lid? The camera goes over the target's saved
        spot (where its vial usually stands, learned) and looks once: the nearest lid of any of `colors` (None:
        every colour) within vial_lids.at_max_mm. Nothing found is an answer, not an error. In the worker
        (a script's `check` step)."""
        lc = config.robot()["vial_lids"]
        lid_z = grip_z + lc["lid_above_grip"]
        txy = np.asarray(self._target_xy(at), float)
        finder = self._finder()
        q, _zs = finder.pose_over(txy + self.learner.prior(at), max(finder.floor(finder.refine_z), lid_z + 25.0))
        finder.motion("coarse")
        finder.move_all(q)
        self._apply_motion()
        finder._need_camera_model()
        bgr = self.camera.fresh_bgr()
        z = float(finder.tool()[2])
        s = finder.scale_at(z - lid_z)
        best = None
        for c in (colors or vial_lids.COLORS):
            for lid in vial_lids.find_lids(bgr, c, s):
                xy = finder.target_xy(lid.px, z - lid_z)
                d = float(np.hypot(*(xy - txy)))
                if d <= lc["at_max_mm"] and (best is None or d < best[0]):
                    best = (d, c, xy, lid)
        h, w = bgr.shape[:2]
        self._vision_report(f"Checking {at}", [] if best is None else [best[3]], None,
                            "vial" if best is None else f"{best[1]} lid", (w, h))
        if best is None:
            return {"found": False, "color": None, "lid_xy": None}
        return {"found": True, "color": best[1], "lid_xy": [round(float(v), 2) for v in best[2]],
                "off_mm": round(best[0], 1)}

    # ------------------------------------------------------------- the script, for the Script tab
    def script_document(self) -> dict:
        """The script file for the editor: its text, its steps in one shape, and what's wrong with it. No file
        yet: the example to start from."""
        from ccit_uarm.script import engine
        path = self.script.path
        exists = path.exists()
        src = path if exists else config.REPO_ROOT / "config" / "script.example.yaml"
        text = src.read_text() if src.exists() else ""
        try:
            data = engine.load_script(src)
            problems = engine.check(data, self._known_targets())
        except (yaml.YAMLError, engine.ScriptError, ValueError, TypeError) as e:
            # The steps editor can't show it: it opens as text, and the editor's Save is off (it would write
            # an empty script over the file: user, 2026-12-16, "all the scripts are gone").
            return {"path": str(path), "exists": exists, "text": text, "data": None, "broken": True,
                    "problems": [f"can't read the file: {e}"], "jobs": sorted(load_jobs(self.jobs_file))}
        return {"path": str(path), "exists": exists, "text": text, "data": engine.normalized(data),
                "problems": problems, "jobs": sorted(load_jobs(self.jobs_file))}

    def _backup_script(self, text: str, keep: int = 50) -> None:
        """The script as it was, before a save replaces it: config/script_backups/script_<when>.yaml, the
        newest `keep`."""
        d = self.script.path.parent / "script_backups"
        d.mkdir(exist_ok=True)
        (d / (time.strftime("script_%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}.yaml")).write_text(text)
        for old in sorted(d.glob("script_*.yaml"))[:-keep]:
            try:
                old.unlink()
            except OSError:
                pass

    def script_check(self, data: dict | None = None, text: str | None = None) -> dict:
        from ccit_uarm.script import engine
        if text is not None:
            try:
                data = yaml.safe_load(text) or {}
            except yaml.YAMLError as e:
                return {"problems": [f"can't read it as YAML: {e}"]}
            if True in data:
                data["on"] = data.pop(True)
            return {"problems": engine.check(data, self._known_targets()), "data": engine.normalized(data)}
        return {"problems": engine.check(data or {}, self._known_targets()), "text": engine.to_yaml(data or {})}

    def script_save(self, data: dict | None = None, text: str | None = None, force: bool = False) -> dict:
        """Write the script (from the editor's steps, or its text as typed) and load it. Refused if it has
        problems, unless `force` (a work in progress); the running script only takes it when it has none."""
        from ccit_uarm.script import engine
        if text is None:
            if not data:
                raise ValueError("nothing to save (the script didn't load): reload the page")
            text = engine.to_yaml(data)
        res = self.script_check(text=text)
        old = self.script.path.read_text() if self.script.path.exists() else ""
        if old.strip() and text.strip() != old.strip():
            self._backup_script(old)
        if res["problems"] and not force:
            raise ValueError("the script has problems: " + "; ".join(res["problems"][:3])
                             + (" ..." if len(res["problems"]) > 3 else ""))
        self.script.path.write_text(text)
        loaded = self.script.reload()
        self.status, self.status_kind = ((f"Script saved; {len(res['problems'])} problem(s) to fix before it runs."
                                          if res["problems"] else "Script saved and loaded."),
                                         "error" if res["problems"] else "ok")
        return {"problems": res["problems"], "loaded": not loaded}

    # ------------------------------------------------------------- connection
    def connect(self) -> None:
        """Open the arm (in the background: it takes a few seconds). Opening the port resets the arm."""
        def work():
            if self.r is not None:  # a stale connection (the arm was reset): let go of its port first
                try:
                    self.r.close()
                except Exception:
                    pass
                self.r = None
            transport = None
            if self.fake:
                from ccit_uarm.hw.fake_swift import FakeSwift

                transport = FakeSwift(moving_polls=1)
                transport.trip_z = 14.0  # the cup's switch trips just above the simulated table
                transport.free = demo_stops  # made-up mechanical stops, for trying the limit test
            self.r = HardwareRobot(port=self.port, transport=transport)
            self._apply_tool()
            self._apply_motion()
            self.connect_error = None
            self._refresh()
            if not self.r.powered:
                return "Connected, but the 12 V power is off: the motors won't move. Switch it on and reconnect."
            return "Connected. Press Home before the first move (the arm dropped when it connected)."

        self.connect_error = None
        self._start("Connecting", work, on_error=self._connect_failed)

    def _lost_arm(self, e: Exception) -> None:
        """The arm's USB device is gone (power-cycled or unplugged; 2026-12-10, during a limit test): let go
        of the dead port so the page offers Connect again, instead of failing on every poll."""
        log.warning("lost the arm's USB connection: %s", e)
        r, self.r = self.r, None
        if r is not None:
            try:
                r.close()
            except Exception:  # the port is already dead
                pass
        self._workspace = None
        self._ramps_sent = None
        self.job_waiting = None
        self.connect_error = "the USB connection dropped (the arm was switched off, reset or unplugged)"
        self.status, self.status_kind = ("Lost the arm's USB connection. When it's back on, press Retry to "
                                         "reconnect."), "error"

    def _connect_failed(self, e: Exception) -> None:
        self.r = None
        self.connect_error = str(e)

    def disconnect(self) -> None:
        """Park the arm and let go of it (and of the camera)."""
        self.camera.close()

        def work():
            if self.r is not None:
                try:
                    self.r.park()
                finally:
                    self.r.close()
                    self.r = None
            self.closed = True
            return "Disconnected: the arm is parked."

        self._start("Parking and disconnecting", work)

    # ------------------------------------------------------------- worker
    def _start(self, label: str, work, on_error=None) -> None:
        if self.busy_label is not None:
            raise Busy(f"the arm is busy ({self.busy_label})")
        self.busy_label = label
        self.status, self.status_kind = f"{label}...", "info"

        def run():
            try:
                with self.io:
                    msg = work()
                    warn = ""
                    if self.r is not None:
                        self._refresh()
                        if self.r.powered and label not in ("Connecting", "Measuring limits", "Park"):
                            warn = self._tracking_warning()
                self.status, self.status_kind = ((msg or f"{label}: done.") + warn), ("error" if warn else "ok")
            except Stopped as e:
                self.status, self.status_kind = (str(e) or f"{label}: stopped."), "info"
            except (SwiftError, Unreachable, ValueError, OSError) as e:
                log.warning("%s failed: %s", label, e)
                self.status, self.status_kind = f"{label} failed: {e}", "error"
                if on_error:
                    on_error(e)
                elif isinstance(e, OSError) and self.r is not None:  # the arm's USB went away mid-action
                    self._lost_arm(e)
            except Exception as e:  # never leave the UI stuck as busy
                log.exception("%s crashed", label)
                self.status, self.status_kind = f"{label} failed: {type(e).__name__}: {e}", "error"
                if on_error:
                    on_error(e)
            finally:
                self.busy_label = None

        threading.Thread(target=run, daemon=True).start()

    def submit(self, label: str, work) -> None:
        if self.r is None:
            raise Busy("the arm is not connected")
        self._start(label, work)

    def _refresh(self) -> None:
        """Re-read the plan and the encoders (caller holds self.io)."""
        self.current_q = self.r.commanded_joints()
        q = self.r.get_joints()
        try:
            wrist = float(self.r.serial.command("P2206 N3")[0].lstrip("V")) - self.r._wrist_center
        except SwiftError:
            wrist = self.r._wrist
        self.measured = (*map(float, q), wrist)
        try:
            if self.tool == "gripper":
                self.claw_state["state"] = self.r.gripper_state()
            else:
                pump = self.r.serial.command("P2231")[0]
                self.suction_state = {"pump": {"V0": "off", "V1": "on", "V2": "grabbing"}.get(pump, pump),
                                      "switch": self.r.suction_limit_switch()}
        except (SwiftError, IndexError):
            pass

    # ------------------------------------------------------------- state for the page
    def snapshot(self) -> dict:
        self.last_seen = time.monotonic()
        if self.r is not None and self.busy_label is None and self.io.acquire(blocking=False):
            try:
                self._refresh()
            except SwiftError as e:
                self.status, self.status_kind = f"Lost contact with the arm: {e}", "error"
            except OSError as e:  # SerialException too: the USB device went away
                self._lost_arm(e)
            finally:
                self.io.release()
        r = self.r
        out = {"connected": r is not None, "busy": self.busy_label, "status": self.status,
               "status_kind": self.status_kind, "connect_error": self.connect_error, "closed": self.closed,
               "camera": self.camera.status(), "vision": self.vision, "suction": self.suction_state,
               "tool": self.tool, "claw": self.claw_state,
               "grip_cal": None if getattr(self, "_grip_cal", None) is None else len(self._grip_cal),
               "jobs": self.jobs, "calibration": self.calibration, "limit_run": self.limit_run,
               "job_waiting": self.job_waiting, "saved_limit_tests": self.saved_limit_tests(),
               "custom_targets": self.book.summary(), "lids": vial_lids.summary(),
               "lid_learning": self.learner.summary(), "script": self.script.status(),
               "sheet": {**(self.finder.sheet if self.finder else SheetMap.load(self.sheet_file)).summary(),
                         "last_find": self.find_wanted,
                         "centred": self.finder.last_centred[0] if self.finder and self.finder.last_centred else None,
                         "offset_used": [float(v) for v in self.finder.offset] if self.finder
                         else (SheetMap.load(self.sheet_file).camera_offset or self._default_cam_offset())},
               "settings": {**self.settings, "min_minutes": MIN_IDLE_MINUTES, "max_minutes": MAX_IDLE_MINUTES,
                            "profiles": MOTION_PROFILES},
               "positions": {n: asdict(p) for n, p in self.positions.items()},
               "paths": {n: [asdict(s) for s in steps] for n, steps in self.paths.items()}}
        if r is not None:
            out.update(info=r.info, powered=r.powered, current=[float(v) for v in self.current_q],
                       wrist=float(r._wrist), measured=self.measured, limits=self.limits(),
                       arm=self.arm_drawing(self.current_q))
        return out

    def limits(self) -> dict:
        r = self.r
        g = r.geo
        box = {k: [float(np.rad2deg(v)) for v in lim] for k, lim in
               (("yaw", g.base_limits), ("a", g.lower_limits), ("b", g.upper_limits))}
        wc = r._wrist_center
        env = r.envelope
        return {"box": box, "wrist": [0.0 - wc, 180.0 - wc], "z_floor": r.z_floor,
                "radius": [g.min_radius, g.max_radius],
                "envelope": None if env is None else self._envelope_dict(env)}

    # ------------------------------------------------------------- retesting the limits
    def measure_limits(self, base: bool, shoulder_at: list, elbow_at: list, speed: float = 4.0,
                       table_margin: float = 30.0) -> None:
        """Re-measure the joint limits from the UI (what scripts/measure_limits.py does): each joint creeps
        slowly past where it's allowed now while its encoder is watched, at the elbow angles in `shoulder_at`
        (shoulder sweeps) and the shoulder angles in `elbow_at` (elbow sweeps). Measured with the firmware's
        constants only, never the old measurements. The result is saved to out/ after every sweep and kept
        for review: nothing changes until install_limits(). The arm ends at home."""
        shoulder_at = sorted({float(v) for v in shoulder_at})
        elbow_at = sorted({float(v) for v in elbow_at})
        if not (base or shoulder_at or elbow_at):
            raise ValueError("choose at least one sweep")
        for v in shoulder_at + elbow_at:
            if not 0.0 <= v <= 135.0:
                raise ValueError(f"{v:g} deg: sweep angles go from 0 to 135")
        if not 1.0 <= speed <= 8.0:
            raise ValueError("creep speed: 1 to 8 deg/s")
        if not 15.0 <= table_margin <= 100.0:
            raise ValueError("table margin: 15 to 100 mm")
        if not self.r.powered:
            raise ValueError("the arm's 12 V power is off")
        self.job_stop.clear()
        stamp = time.strftime("%Y%m%d_%H%M")
        out = self.limit_out_dir / f"joint_limits_{stamp}.yaml"
        out.parent.mkdir(exist_ok=True)
        self.limit_run = {"started": time.strftime("%Y-%m-%d %H:%M"), "file": out.name,
                          "log": [], "complete": False, "result": None, "plan": {
                              "base": base, "shoulder_at": shoulder_at, "elbow_at": elbow_at,
                              "speed": speed, "table_margin": table_margin}}
        run = self.limit_run

        def log_line(msg: str) -> None:
            run["log"].append(msg)
            del run["log"][:-200]
            self.status = f"Measuring limits: {msg.strip()}"
            if self.job_stop.is_set():
                raise CreepStopped("stopped")

        def save(env, final=False):
            env.margin_deg = self.r.envelope.margin_deg if self.r.envelope else 3.0
            env.meta["complete"] = final
            env.save(out)
            run["result"] = self._envelope_dict(env)

        def work():
            r = self.r
            old = r.envelope
            r.envelope = None  # measure with the firmware's constants only
            kw = {"window": 0.1, "startup": 0.05} if self.fake else {}
            finder = LimitFinder(r, speed=speed, table_margin=table_margin, report=log_line,
                                 stop=self.job_stop.is_set, **kw)
            try:
                log_line("going home")
                r.move_to(r.home)
                env = finder.measure(shoulder_at, elbow_at, base=base, on_progress=save)
                save(env, final=True)
                run["complete"] = True
                msg = (f"Limits measured ({len(env.lower_at_upper)} shoulder and {len(env.upper_at_lower)} elbow "
                       f"sweeps{', base' if env.base else ''}). Review them in Limits, then install or merge.")
            except CreepStopped:
                msg = "Limit test stopped; the sweeps finished so far are kept for review."
            finally:
                r.envelope = old
                try:
                    r.move_to(r.home, envelope=False)
                except (Unreachable, SwiftError):
                    pass
            return msg

        self.submit("Measuring limits", work)

    @staticmethod
    def _envelope_dict(env) -> dict:
        return {"meta": env.meta, "margin": env.margin_deg, "base": env.base,
                "shoulder_by_elbow": [asdict(x) for x in sorted(env.lower_at_upper, key=lambda x: x.at)],
                "elbow_by_shoulder": [asdict(x) for x in sorted(env.upper_at_lower, key=lambda x: x.at)]}

    def install_limits(self, mode: str) -> None:
        """Use the last limit test: 'replace' the installed limits with it, or 'merge' it in (its base range
        and its rows replace installed rows within 3 deg of the same angle; other installed rows stay). The
        old file is kept as config/joint_limits_backup_<time>.yaml."""
        run = self.limit_run
        if not run or not run.get("result"):
            raise ValueError("no limit test to install: run one first")
        new = JointEnvelope.load(self.limit_out_dir / run["file"])
        cur = JointEnvelope.load(self.limits_file)
        if mode == "merge" and cur is not None:
            def merged(old_rows, new_rows):
                keep = [o for o in old_rows if all(abs(o.at - n.at) > 3.0 for n in new_rows)]
                return sorted(keep + list(new_rows), key=lambda x: x.at)
            env = JointEnvelope(base=new.base or cur.base,
                                lower_at_upper=merged(cur.lower_at_upper, new.lower_at_upper),
                                upper_at_lower=merged(cur.upper_at_lower, new.upper_at_lower),
                                margin_deg=cur.margin_deg,
                                meta={**cur.meta, "source": f"{cur.meta.get('source', 'earlier runs')}; merged with "
                                      f"{run['file']} ({run['started']})"})
        elif mode in ("replace", "merge"):
            env = new
            env.meta["source"] = f"{run['file']} ({run['started']})"
        else:
            raise ValueError(f"unknown mode {mode}")
        if self.limits_file.exists():
            backup = self.limits_file.with_name(f"joint_limits_backup_{time.strftime('%Y%m%d_%H%M%S')}.yaml")
            backup.write_text(self.limits_file.read_text())
        env.meta.pop("complete", None)
        env.save(self.limits_file)
        self.r.envelope = JointEnvelope.load(self.limits_file)
        self._workspace = None  # the valid region changed
        self.status, self.status_kind = (f"New joint limits installed ({'merged' if mode == 'merge' else 'replaced'}); "
                                         "the old ones are backed up in config/.", "ok")

    def discard_limit_test(self) -> None:
        self.limit_run = None

    def saved_limit_tests(self) -> list[dict]:
        """Earlier limit tests in out/ (each saved after every sweep), newest first, for review after a restart."""
        out = []
        for f in sorted(self.limit_out_dir.glob("joint_limits_2*.yaml"), reverse=True)[:12]:
            try:
                env = JointEnvelope.load(f)
            except Exception:
                continue
            if env is None:
                continue
            out.append({"file": f.name, "complete": bool(env.meta.get("complete")),
                        "rows": len(env.lower_at_upper) + len(env.upper_at_lower), "base": env.base is not None})
        return out

    def review_limit_test(self, file: str) -> None:
        """Load a saved limit test for review / install, as if it had just run."""
        f = (self.limit_out_dir / file).resolve()
        if f.parent != self.limit_out_dir.resolve() or not f.name.startswith("joint_limits_2") or not f.exists():
            raise ValueError("not a saved limit test")
        env = JointEnvelope.load(f)
        if env is None:
            raise ValueError(f"can't read {file}")
        stamp = f.stem.removeprefix("joint_limits_")
        started = f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]} {stamp[9:11]}:{stamp[11:13]}"
        self.limit_run = {"started": started, "file": file, "complete": bool(env.meta.get("complete")),
                          "log": [f"(loaded from {file})"], "result": self._envelope_dict(env), "plan": None}

    # ------------------------------------------------------------- XYZ control
    def workspace(self, step: float = 2.0) -> dict:
        """Where the cup tip may go, for the XYZ tab's picture: in the arm's vertical plane, per height z, the
        ranges of distance r from the base axis that pass every check a move gets (firmware limits and minimum
        reach, the measured joint envelope, the floor), on a `step` mm grid; plus the base's yaw range. None
        of these depend on the yaw, so one plane describes all of it. Computed once per connection (~1 s)."""
        r = self.r
        if r is None:
            raise ValueError("the arm isn't connected")
        if self._workspace is not None and self._workspace[0] is r:
            return self._workspace[1]
        rows = []
        rs = np.arange(0.0, 361.0, step)
        for z in np.arange(-20.0, 341.0, step):
            ok = []
            for rr in rs:
                try:
                    r._check_target(np.array([rr, 0.0, z]))
                    ok.append(True)
                except Unreachable:
                    ok.append(False)
            ivs, start = [], None
            for rr, o in zip(rs, ok + [False]):
                if o and start is None:
                    start = rr
                elif not o and start is not None:
                    ivs.append([float(start - step / 2), float(rr - step / 2)])
                    start = None
            if ivs:
                rows.append([float(z), ivs])
        env = r.envelope
        yaw = [float(np.rad2deg(v)) for v in r.geo.base_limits]
        if env is not None and env.base is not None:
            m = env.margin_deg
            yaw = [max(yaw[0], env.base[0] + m), min(yaw[1], env.base[1] - m)]
        out = {"step": step, "rows": rows, "yaw": yaw}
        self._workspace = (r, out)
        return out


    def joints_for_xyz(self, xyz) -> np.ndarray:
        """Joints (deg) that put the cup tip at xyz (mm, base frame: origin at the centre of the base at table
        level, z up, x along the arm at base 0 deg), or Unreachable with the reason (every limit Move uses)."""
        r = self.r
        p = np.asarray(xyz, float)
        r._check_target(p)
        q = np.rad2deg(ik(r.geo, r.to_firmware(p))[:3])
        r._check_joints(q)
        return q

    def arm_drawing(self, q) -> dict:
        """The arm in its own vertical plane for the XYZ tab's picture: yaw (deg) and the chain shoulder ->
        elbow -> wrist -> cup top -> cup tip as (distance out from the base axis, z) mm, shifted so the tip
        lands exactly on the calibrated cup position. Plus the camera's spot, and the tip in xyz."""
        r = self.r
        g = r.geo
        yaw, a, b = np.deg2rad(np.asarray(q, float)[:3])
        sh = np.array([g.shoulder_offset, g.base_height])
        el = sh + g.lower_arm * np.array([np.cos(a), np.sin(a)])
        wr = el + g.upper_arm * np.array([np.cos(b), -np.sin(b)])
        top = wr + [g.front_offset, 0.0]
        tip = top - [0.0, g.down_offset]
        tool = r.from_firmware(fk(g, [yaw, a, b]))
        d = np.array([np.hypot(*tool[:2]), tool[2]]) - tip
        cam = config.robot()["camera"]
        cam_rz = [float(np.hypot(*tool[:2]) + cam["offset"][0]), float(tool[2] + cam["above_tool"])]
        return {"yaw": float(np.degrees(np.arctan2(tool[1], tool[0]))), "tool": [float(v) for v in tool],
                "chain": [[float(v) for v in p + d] for p in (sh, el, wr, top, tip)],
                "base_top": float(sh[1] + d[1]), "camera": cam_rz, "camera_offset": list(map(float, cam["offset"]))}

    def preview_xyz(self, xyz, duration: float | None) -> dict:
        """What the XYZ tab shows for a typed point: reachable or why not, the joints, how the move goes (a
        straight line of the cup if allowed, else one joint at a time) and its allowed seconds."""
        xyz = [float(v) for v in xyz]
        try:
            q = self.joints_for_xyz(xyz)
        except Unreachable as e:
            return {"ok": False, "reason": str(e), "xyz": xyz}
        pv = self.preview(q, float(self.r._wrist), duration, together=True)
        if pv.get("mode") == "one at a time" and pv.get("note"):
            pv["note"] = pv["note"].replace("joints can't move together here", "the cup can't go there in a "
                                            "straight line").replace("so one at a time", "so the joints move one at a time")
        pv.update(xyz=xyz, joints=[float(v) for v in q], arm=self.arm_drawing(q))
        return pv

    def move_xyz(self, xyz, duration: float) -> None:
        pv = self.preview_xyz(xyz, duration)
        if not pv["ok"]:
            raise ValueError(pv["reason"])
        self.move(pv["joints"], float(self.r._wrist), duration, together=True,
                  label="Move to X {:.1f}, Y {:.1f}, Z {:.1f}".format(*pv["xyz"]))

    # ------------------------------------------------------------- suction cup
    def suction(self, on: bool) -> None:
        self._need_tool("suction", "The pump")
        def work():
            self.r.set_suction(on)
            self.r.wait(0.3 if on else 0.6)  # the release valve needs a moment to let the part go
            self.suction_state["pump"] = "on" if on else "off"
            return "Pump on: the cup is sucking." if on else "Pump off: the cup has let go."
        self.submit("Pump on" if on else "Release", work)

    def cup_touch(self, action: str, depth: float) -> None:
        """Pick here / Place here / Touch from the UI: `_feel_down` in the worker."""
        if action not in ("pick", "place", "touch"):
            raise ValueError(f"unknown action {action}")
        self._need_tool("suction", "Pick / Place / Touch")
        self._feel_down_check(depth)
        self.suction_stop.clear()
        name = {"pick": "Pick", "place": "Place", "touch": "Touch"}[action]
        self.submit(name, lambda: self._feel_down(action, depth)[1])

    def _feel_down_check(self, depth: float) -> None:
        if not 1.0 <= depth <= 200.0:
            raise ValueError("lower at most 1 to 200 mm")
        if self.suction_state.get("switch"):
            raise ValueError("the cup's tip switch already reads pressed: is it resting on something? Lift it first.")

    def _feel_down(self, action: str, depth: float, step: float = 2.0, speed: float = 15.0) -> tuple:
        """Lower the cup straight down from where it is until its tip switch trips (it touched something), at
        most `depth` mm and never below the floor, then: 'pick' (pump on before going down, so it seals on
        contact), 'place' (pump off at contact, so the part is let go), or 'touch' (just measure the height).
        Then back up to the starting height, at full speed. Returns (z where it touched or None, message).

        The only slow motion the arm makes: steps of `step` mm at `speed`, the switch read after each (the
        firmware can't stop a move on it). The switch trips after ~7 mm of the cup's spring compressing
        (sapho-uarm, Oct 2026), so a step past contact only presses the spring a little further; the reported
        height is where it tripped."""
        r = self.r
        name = {"pick": "Pick", "place": "Place", "touch": "Touch"}[action]
        start = r.get_position()
        z_min = max(start[2] - depth, r.z_floor)
        if start[2] - step < z_min:
            raise ValueError(f"{name}: the cup can't go any lower here (floor z {r.z_floor:g} mm)")
        if r.suction_limit_switch():
            raise ValueError(f"{name}: the cup's tip switch already reads pressed: is it resting on something?")

        def pump(on):
            r.set_suction(on)
            self.suction_state["pump"] = "on" if on else "off"

        def back(msg):
            r.move_to(start)  # full speed
            return msg

        if action == "pick":
            pump(True)
        x, y, z = start
        hit = None
        try:
            while z - step >= z_min - 1e-9:
                if self.suction_stop.is_set():
                    if action == "pick":
                        pump(False)
                    raise Stopped(back(f"{name}: stopped; back at z {start[2]:.1f}."))
                z -= step
                r.move_to((x, y, z), speed=speed)
                if r.suction_limit_switch():
                    hit = z
                    break
        except Unreachable as e:
            if action == "pick":  # nothing was picked: don't leave the pump running
                pump(False)
            back("")
            raise ValueError(f"{name}: can't go lower here, {start[2] - z - step:.0f} mm down at z {z + step:.1f}, "
                             f"without touching anything ({e}); back at the starting height") from None
        if hit is None:
            if action == "pick":
                pump(False)
            return None, back(f"{name}: touched nothing within {start[2] - z_min:.0f} mm (down to z {z_min:.1f}); "
                              "back at the starting height.")
        if action == "pick":
            r.wait(0.6)  # let the vacuum build before lifting
        elif action == "place":
            pump(False)
            r.wait(0.6)
        back("")
        what = {"pick": "pump on, lifted back", "place": "released, lifted back", "touch": "back up"}[action]
        return hit, f"{name}: touched at z {hit:.1f} mm (tip switch), {what} to z {start[2]:.1f}."

    def stop_suction(self) -> None:
        self.suction_stop.set()

    # ------------------------------------------------------------- moving at full speed (worker side)
    def _go_xyz_fast(self, xyz) -> None:
        """Cup to xyz as fast as the arm is allowed: one straight line at the top speed, or, where the line
        isn't allowed, one joint at a time at the top joint speed."""
        q = self.joints_for_xyz(xyz)
        try:
            self.r.move_joints_together(q)
        except Unreachable:
            self.r.move_joints(q)

    def _default_cam_offset(self) -> list:
        """Camera centre - tool tip before it's calibrated: the tool's own (the claw's camera looks where it
        grips) or the cup's mount."""
        return list(config.robot()["tools"].get(self.tool, {}).get("camera_offset", config.robot()["camera"]["offset"]))

    def _tool_under_camera(self, txy) -> np.ndarray:
        """Cup xy that puts the camera centre over table point txy (the camera sits `offset` out from the cup,
        turning with the base): TargetFinder's geometry, with the calibrated offset."""
        if self.finder is not None:
            return self.finder.tool_under_camera(np.asarray(txy, float))
        m = SheetMap.load(self.sheet_file)
        cr, ct = m.camera_offset or self._default_cam_offset()
        R = float(np.hypot(*txy))
        rt = np.sqrt(max(R * R - ct * ct, 1.0)) - cr
        if rt <= 0:
            raise ValueError("that point is under the arm's own base")
        yaw = np.arctan2(txy[1], txy[0]) - np.arctan2(ct, rt + cr)
        return rt * np.array([np.cos(yaw), np.sin(yaw)])

    def _target_xy(self, label: str) -> np.ndarray:
        """Table xy of a custom target (where it was taught) or a sheet target (the sheet map, measured by the
        calibration routine)."""
        t = self.book.get(label)
        if t is not None:
            return np.asarray(t.xy, float)
        m = self.finder.sheet if self.finder else SheetMap.load(self.sheet_file)
        p = m.points.get(label)
        if p is None:
            p = m.xy_of(label)
        if p is None:
            raise ValueError("the sheet isn't mapped yet: run the calibration (Jobs tab) or a Find first")
        return np.asarray(p, float)

    # ------------------------------------------------------------- calibration routine
    def calibrate_targets(self) -> None:
        """Home -> saved position 'test_centered' -> map the sheet afresh -> centre the camera exactly on every
        target A1-D5 it can reach, logging each one's table position (and whether the cup can get over it).
        Saved to config/target_calibration.yaml (jobs use these positions, through the sheet map) and as a
        CSV in data/calibrations/."""
        start = self.positions.get("test_centered")
        if start is None:
            raise ValueError("there's no saved position named 'test_centered' (save one on the Joint control tab)")
        finder = self._finder()
        self.find_stop.clear()
        self.job_stop.clear()

        def stop_check():
            if self.job_stop.is_set():
                raise Stopped("Calibration: stopped.")

        def work():
            r = self.r
            self.status = "Calibration: going home..."
            r.move_to(r.home)
            r.set_wrist(0)
            stop_check()
            self.status = "Calibration: going to test_centered..."
            r.move_joints(start.joints)
            stop_check()
            finder.forget_sheet()
            order = [label_of(i, j if i % 2 == 0 else COLS - 1 - j) for i in range(len(ROWS)) for j in range(COLS)]
            results, t0 = {}, time.monotonic()
            for k, lab in enumerate(order):
                stop_check()
                self.status = (f"Calibration: {lab} ({k + 1}/{len(order)})" + ("; mapping the sheet first..." if k == 0
                               else "..."))
                self.find_wanted = lab
                try:
                    res = finder.find(lab)
                except Stopped:
                    raise Stopped("Calibration: stopped.") from None
                except ValueError as e:
                    if k == 0 and finder.sheet.model() is None:
                        raise  # couldn't even map the sheet
                    results[lab] = {"reachable": False, "reason": str(e)}
                    continue
                txy = [float(v) for v in finder.last_txy]
                zs = []
                for z in np.arange(-10.0, 201.0, 5.0):
                    try:
                        self.joints_for_xyz((txy[0], txy[1], z))
                        zs.append(float(z))
                    except Unreachable:
                        pass
                results[lab] = {"reachable": True, "table_xy": [round(v, 2) for v in txy],
                                "camera_error_mm": round(float(res.error_mm), 3), "converged": bool(res.converged),
                                "cup_z_range": [min(zs), max(zs)] if zs else None}
            ok = sorted(l for l, v in results.items() if v["reachable"])
            cal = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(time.monotonic() - t0),
                   "camera_offset": [round(float(v), 2) for v in finder.offset],
                   "camera_offset_calibrated": finder.sheet.camera_offset is not None,
                   "targets": {lab: results[lab] for lab in sorted(results)}}
            self._save_calibration(cal)
            self.status = "Calibration: going home..."
            r.move_to(r.home)
            missed = [l for l in sorted(results) if not results[l]["reachable"]]
            cup = [l for l in ok if not results[l]["cup_z_range"]]
            return (f"Calibration done: {len(ok)} of 20 targets measured" + (f"; out of reach: {', '.join(missed)}"
                    if missed else "") + (f"; the cup can't get over {', '.join(cup)}" if cup else "") + ".")

        self.submit("Calibration", self._gently(work))

    def _save_calibration(self, cal: dict) -> None:
        self.calibration = cal
        f = self.calibration_file
        f.parent.mkdir(exist_ok=True)
        tmp = f.with_suffix(".tmp")
        with open(tmp, "w") as fh:
            fh.write("# Last calibration run (Jobs tab): each sheet target's table position as the camera measured it.\n")
            yaml.safe_dump(cal, fh, sort_keys=False)
        tmp.replace(f)
        if not self.fake:
            CALIBRATION_LOG.mkdir(parents=True, exist_ok=True)
            rows = ["target,reachable,x_mm,y_mm,camera_error_mm,cup_z_min,cup_z_max,reason"]
            for lab, v in cal["targets"].items():
                if v["reachable"]:
                    zr = v["cup_z_range"] or ["", ""]
                    rows.append(f"{lab},yes,{v['table_xy'][0]},{v['table_xy'][1]},{v['camera_error_mm']},{zr[0]},{zr[1]},")
                else:
                    rows.append(f"{lab},no,,,,,,\"{v['reason'].replace(chr(34), chr(39))}\"")
            (CALIBRATION_LOG / time.strftime("calibration_%Y%m%d_%H%M%S.csv")).write_text("\n".join(rows) + "\n")

    # ------------------------------------------------------------- jobs
    def plan_job(self, steps) -> list[dict]:
        """Per step: its description, and an error if it can't run, checked from the arm's current position
        through the steps (each step's end point checked against every limit). Loops are walked twice (the
        second pass starts where the first ended, which is how every later pass starts too); a step's error
        from any pass is reported on it, and its end point is the last pass's."""
        cleaned, out = [], []
        for raw in steps:
            try:
                st = clean(raw)
                cleaned.append(st)
                out.append({"desc": describe(st), "error": None})
            except ValueError as e:
                cleaned.append(None)
                out.append({"desc": str(raw.get("op", "?")), "error": str(e)})
        if any(c is None for c in cleaned):
            return out
        try:
            order = unroll(cleaned, max_times=2)
        except ValueError as e:
            k = int(str(e).split()[1].rstrip(":")) - 1 if str(e).startswith("step ") else 0
            out[k]["error"] = str(e).split(": ", 1)[-1]
            return out
        for (i, _st, _loops), p in zip(order, self._plan_flat([st for _i, st, _l in order])):
            if p["error"] and not out[i]["error"]:
                out[i]["error"] = p["error"]
            out[i]["end"] = p["end"]
        return out

    def _plan_highest(self, pos) -> float:
        """For planning: the highest Z straight above pos (wrist 0), from pos's Z."""
        r = self.r
        z = float(pos[2])
        for top in np.arange(400.0, z, -2.0):
            try:
                self.joints_for_xyz((pos[0], pos[1], top))
                return float(top) - 3.0
            except (Unreachable, ValueError):
                continue
        return z

    def _plan_flat(self, steps) -> list[dict]:
        """plan_job for steps in running order (no loop markers)."""
        out = []
        pos = np.array(self.r.get_position() if self.r else [0.0, 0.0, 0.0], float)
        for raw in steps:
            try:
                st = clean(raw)
            except ValueError as e:
                out.append({"desc": str(raw.get("op", "?")), "error": str(e)})
                continue
            err, op = None, st["op"]
            try:
                if op == "target":
                    if self.book.get(st["label"]) is not None and self.camera.cam is None:
                        raise ValueError(f"{st['label']} is a taught target: it's found with the camera, which isn't "
                                         "connected")
                    xy = self._target_xy(st["label"])
                    pos = np.array([xy[0], xy[1], pos[2] if st["z"] is None else st["z"]])
                    self.joints_for_xyz(pos)
                elif op in ("camera", "camera_xy", "vial", "lidat"):
                    if self.camera.cam is None:
                        raise ValueError("this step uses the camera, which isn't connected")
                    txy = None
                    if op == "lidat":  # the vial hides the target: its saved spot, and the lid there
                        if st["grab"] and self.tool != "gripper":
                            raise ValueError("grabbing the vial needs the claw, and the tool set is "
                                             f"{TOOL_NAMES[self.tool]} (Settings: Tool)")
                        if not SHEET_LABEL_RE.match(st["at"]) and self.book.get(st["at"]) is None:
                            raise ValueError(f"no taught target named '{st['at']}'")
                        t = None
                        txy = self._target_xy(st["at"])
                        z = max(config.robot()["camera"]["refine_z"],
                                st["grip_z"] + config.robot()["vial_lids"]["lid_above_grip"] + 25.0)
                        if st["grab"] and st["grip_z"] < self.r.z_floor:
                            raise ValueError(f"grip Z {st['grip_z']:g} is below the claw's floor ({self.r.z_floor:g} mm)")
                    elif op == "vial":  # ends near the reference target (where the lid is, only the camera knows)
                        if st["grab"] and self.tool != "gripper":
                            raise ValueError("grabbing the vial needs the claw, and the tool set is "
                                             f"{TOOL_NAMES[self.tool]} (Settings: Tool)")
                        t = self.book.get(st["near"])
                        z = config.robot()["camera"]["refine_z"]
                        try:
                            txy = self._target_xy(st["near"])
                        except ValueError:
                            pass
                        if st["grab"] and st["grip_z"] < self.r.z_floor:
                            raise ValueError(f"grip Z {st['grip_z']:g} is below the claw's floor ({self.r.z_floor:g} mm)")
                    elif op == "camera":
                        t = self.book.get(st["label"])
                        z = t.z if t else config.robot()["camera"]["refine_z"]
                        if st.get("z") is not None:
                            z = st["z"]  # searched at its own height first, then straight to this one
                        try:
                            txy = self._target_xy(st["label"])
                        except ValueError:
                            pass  # a sheet target on an unmapped sheet: the camera maps it when it gets there
                    else:
                        txy, z = np.array([st["x"], st["y"]]), st["z"]
                    if txy is not None:
                        xy = self._tool_under_camera(txy)
                        pos = np.array([xy[0], xy[1], z])
                        self.joints_for_xyz(pos)
                elif op == "z":
                    pos = np.array([pos[0], pos[1], st["z"]])
                    self.joints_for_xyz(pos)
                elif op == "xyz":
                    pos = np.array([st["x"], st["y"], st["z"]])
                    self.joints_for_xyz(pos)
                elif op == "place_at":  # claw over the target's saved spot, down, open, back up: ends above it
                    if not SHEET_LABEL_RE.match(st["at"]) and self.book.get(st["at"]) is None:
                        raise ValueError(f"no taught target named '{st['at']}'")
                    txy = self._target_xy(st["at"])
                    tz = st["travel_z"] if st.get("travel_z") is not None else pos[2]
                    tz = self._nearest_z(txy, tz, wrists=[0.0], above=st["z"] + 0.5)  # as the run does
                    pos = np.array([txy[0], txy[1], tz])
                    self.joints_for_xyz(pos)
                    if st["z"] < self.r.z_floor:
                        raise ValueError(f"release Z {st['z']:g} is below the claw's floor ({self.r.z_floor:g} mm)")
                    if st["z"] > tz - 0.5:
                        raise ValueError(f"release Z {st['z']:g} isn't below the travel height (z {tz:.0f})")
                    self.joints_for_xyz((txy[0], txy[1], st["z"]))
                elif op == "sweep":  # ends somewhere along the path: checked as if at its last position
                    if self.camera.cam is None:
                        raise ValueError("this step uses the camera, which isn't connected")
                    if st.get("color") and st["grab"] and self.tool != "gripper":
                        raise ValueError("grabbing the vial needs the claw, and the tool set is "
                                         f"{TOOL_NAMES[self.tool]} (Settings: Tool)")
                    if st.get("label") and not SHEET_LABEL_RE.match(st["label"]) and self.book.get(st["label"]) is None:
                        raise ValueError(f"no taught target named '{st['label']}'")
                    q = np.asarray(self._sweep_waypoints(st["path"])[-1], float)
                    pos = self.r.from_firmware(fk(self.r.geo, np.deg2rad(q)))
                elif op == "position":
                    p = self.positions.get(st["name"])
                    if p is None:
                        raise ValueError(f"no saved position named '{st['name']}'")
                    self.r._check_joints(np.asarray(p.joints, float))
                    pos = self.r.from_firmware(fk(self.r.geo, np.deg2rad(p.joints)))
                elif op == "home":
                    pos = np.array(self.r.home, float)
                elif op == "park":
                    pos = np.array(self.r.park_target, float)
                elif op in ("pick", "place"):
                    if pos[2] - 2.0 < self.r.z_floor:
                        raise ValueError("the cup is already at the floor here")
                elif op == "lift":  # as high as it reaches there (planned with the wrist at 0)
                    pos = np.array([pos[0], pos[1], max(pos[2], self._plan_highest(pos))])
                elif op in ("grip", "release"):
                    if st["z"] < self.r.z_floor:
                        raise ValueError(f"Z {st['z']:g} is below the claw's floor ({self.r.z_floor:g} mm)")
                    if st["z"] > pos[2] - 0.5:
                        raise ValueError(f"Z {st['z']:g} isn't below where the claw is then (z {pos[2]:.0f}): "
                                         "move it above first")
                    self.joints_for_xyz((pos[0], pos[1], st["z"]))
                for tool, ops in TOOL_OPS.items():
                    if op in ops and tool != self.tool:
                        raise ValueError(f"this step needs {TOOL_NAMES[tool]}, and the tool set is "
                                         f"{TOOL_NAMES[self.tool]} (Settings: Tool)")
            except (Unreachable, ValueError) as e:
                err = str(e)
            out.append({"desc": describe(st), "error": err, "end": [float(v) for v in pos]})
        return out

    def run_job(self, steps, name: str = "Job", together: bool = True) -> None:
        """Run steps in order, loops unrolled. `together`: moves go with all joints at once (the cup in a straight
        line, one at a time only where the line isn't allowed); else one joint at a time, every move."""
        work = self.job_work(steps, name, together)
        self.job_stop.clear()
        self.suction_stop.clear()
        self.find_stop.clear()
        self.submit(f"Job '{name}'" if name != "Job" else "Job", work)

    def job_work(self, steps, name: str = "Job", together: bool = True):
        """The work of running `steps` (checked first: raises ValueError naming the step that can't run), for
        the worker thread: run_job submits it; a script (script/engine.py) calls it inside its own work."""
        steps = [clean(s) for s in steps]
        if not steps:
            raise ValueError("the job has no steps")
        order = unroll(steps)
        for k, p in enumerate(self.plan_job(steps)):
            if p["error"]:
                raise ValueError(f"step {k + 1} ({p['desc']}): {p['error']}")
        label = f"Job '{name}'" if name != "Job" else "Job"

        def work():
            try:
                return steps_run()
            finally:
                self._apply_motion()  # back to the chosen speed after a step with its own

        def go_q(q):
            self._go_safely(q, together)

        def go_xyz(xyz):
            go_q(self.joints_for_xyz(xyz))

        r = self.r

        def steps_run():
            t0 = time.monotonic()
            for k, st, loops in order:
                where = "".join(f" (loop {a}/{b})" for a, b in loops)
                if self.job_stop.is_set():
                    raise Stopped(f"{label}: stopped before step {k + 1} of {len(steps)}{where}.")
                self.status = f"{label}: step {k + 1}/{len(steps)}{where}: {describe(st)}..."
                op = st["op"]
                self._apply_motion(st.get("speed"))  # the step's own speed, else the chosen one
                pos = r.get_position()
                if op == "target":
                    t = self.book.get(st["label"])
                    if t is not None:  # a taught mark: find it with the camera, then the cup over it
                        try:
                            xy, _e, _mm = self._finder().find_custom(t, self.book.patch(t))
                        except Stopped:
                            raise Stopped(f"{label}: stopped at step {k + 1} of {len(steps)}.") from None
                        self._apply_motion(st.get("speed"))
                    else:
                        xy = self._target_xy(st["label"])
                    go_xyz((xy[0], xy[1], pos[2] if st["z"] is None else st["z"]))
                elif op == "camera":
                    t = self.book.get(st["label"])
                    finder = self._finder()
                    if st.get("z") is not None:
                        # The set Z is a floor for the whole search (user, 2026-12-11): start by going straight
                        # up to it if the cup is lower, then search no lower than it.
                        here = r.get_position()
                        if here[2] < st["z"]:
                            go_xyz((here[0], here[1], st["z"]))
                        finder.min_z = st["z"]
                    try:
                        if t is not None:
                            finder.find_custom(t, self.book.patch(t))
                        else:
                            finder.find(st["label"])
                    except Stopped:
                        raise Stopped(f"{label}: stopped at step {k + 1} of {len(steps)}.") from None
                    finally:
                        finder.min_z = None
                    self._apply_motion(st.get("speed"))  # the search set its own speeds
                    if st.get("z") is not None:
                        # Usually already there (the search's lowest height is the set Z; it ends higher only
                        # where the arm can't reach the target at that Z). The camera looks straight down, so the
                        # cup keeps its xy and the camera stays centred.
                        here = r.get_position()
                        go_xyz((here[0], here[1], st["z"]))
                elif op == "camera_xy":
                    xy = self._tool_under_camera(np.array([st["x"], st["y"]]))
                    go_xyz(r.to_current_wrist((xy[0], xy[1], st["z"]), 0.0))
                elif op == "sweep":
                    try:
                        self._sweep(st["path"], label=st.get("label"), color=st.get("color"),
                                    grip_z=st.get("grip_z"), grab=bool(st.get("grab")), go=go_xyz)
                    except Stopped:
                        raise Stopped(f"{label}: stopped at step {k + 1} of {len(steps)}.") from None
                elif op == "place_at":
                    # Blind: the held vial blocks the camera. The target's table point is where it was taught /
                    # mapped (the camera's centre then); the claw's tip goes straight over it.
                    txy = self._target_xy(st["at"])
                    here = r.get_position()
                    tz = st["travel_z"] if st.get("travel_z") is not None else here[2]
                    # A travel height the arm can't hold over the target is moved to the nearest it can, above
                    # the release height (user, 2026-12-16).
                    tz = self._nearest_z(txy, tz, above=st["z"] + 0.5)
                    if st.get("travel_z") is not None and here[2] < tz:
                        try:
                            go_xyz((here[0], here[1], tz))  # up first: don't sweep the vial across at a low height
                        except Unreachable:
                            pass  # not straight up here: the route to the target finds its own way
                    go_xyz((txy[0], txy[1], tz))
                    try:
                        self._claw_down("release", st["z"])
                    except Stopped:
                        raise Stopped(f"{label}: stopped at step {k + 1} of {len(steps)}.") from None
                elif op == "lidat":
                    if st["grab"]:
                        self._need_tool("gripper", "Grabbing the vial")
                    lc = config.robot()["vial_lids"]
                    lid_z = st["grip_z"] + lc["lid_above_grip"]
                    txy = self._target_xy(st["at"])  # where the target was taught / mapped: the vial hides it now
                    finder = self._finder()
                    try:
                        # Straight over where this target's vial has usually stood (learned), so the lid starts
                        # near the middle of the picture.
                        q, _zs = finder.pose_over(txy + self.learner.prior(st["at"]),
                                                  max(finder.floor(finder.refine_z), lid_z + 25.0))
                        finder.motion("coarse")
                        finder.move_all(q)
                        lid_xy, _e, _mm = finder.find_lid(st["color"], txy, lid_z, lc["at_max_mm"], near_name=st["at"])
                    except Stopped:
                        raise Stopped(f"{label}: stopped at step {k + 1} of {len(steps)}.") from None
                    self.learner.learn_prior(st["at"], np.asarray(lid_xy) - txy)
                    self.learner.save()
                    self._apply_motion(st.get("speed"))
                    here = r.get_position()
                    if np.hypot(*(np.asarray(lid_xy) - here[:2])) > 0.05:
                        go_xyz((lid_xy[0], lid_xy[1], here[2]))
                    if st.get("wrist") is not None:
                        # Crowded vials: the fingers turned to go down in the gaps, and the whole arm moves so the
                        # grip centre stays over the lid (user, 2026-12-14).
                        self._turn_claw(st["wrist"], go=go_xyz)
                    if st["grab"]:
                        try:
                            self._claw_down("grip", st["grip_z"])
                        except Stopped:
                            raise Stopped(f"{label}: stopped at step {k + 1} of {len(steps)}.") from None
                elif op == "vial":
                    if st["grab"]:
                        self._need_tool("gripper", "Grabbing the vial")
                    finder = self._finder()
                    t = self.book.get(st["near"])
                    lc = config.robot()["vial_lids"]
                    try:
                        if t is not None:
                            finder.find_custom(t, self.book.patch(t))
                        else:
                            finder.find(st["near"])
                        lid_xy, _e, e_mm = finder.find_lid(st["color"], finder.last_txy, st["grip_z"] + lc["lid_above_grip"],
                                                           lc["max_distance_mm"], near_name=st["near"])
                    except Stopped:
                        raise Stopped(f"{label}: stopped at step {k + 1} of {len(steps)}.") from None
                    self._apply_motion(st.get("speed"))
                    # The camera is centred on the lid; put the claw where the camera looks (the same place when
                    # the camera looks where the claw grips; else this moves by the calibrated offset).
                    here = r.get_position()
                    if np.hypot(*(np.asarray(lid_xy) - here[:2])) > 0.05:
                        go_xyz((lid_xy[0], lid_xy[1], here[2]))
                    if st["grab"]:
                        try:
                            self._claw_down("grip", st["grip_z"])
                        except Stopped:
                            raise Stopped(f"{label}: stopped at step {k + 1} of {len(steps)}.") from None
                elif op == "z":
                    go_xyz((pos[0], pos[1], st["z"]))
                elif op == "xyz":
                    go_xyz((st["x"], st["y"], st["z"]))
                elif op == "position":
                    p = self.positions[st["name"]]
                    go_q(p.joints)
                    r.set_wrist(p.wrist)
                elif op == "home":
                    go_xyz(r.home)
                    r.set_wrist(0)
                elif op == "park":
                    r.park()
                elif op in ("pick", "place"):
                    hit, msg = self._feel_down(op, st["depth"])
                    if hit is None:
                        raise ValueError(f"step {k + 1}: {msg} Job stopped.")
                elif op == "wait":
                    end = time.monotonic() + st["seconds"]
                    while time.monotonic() < end and not self.job_stop.is_set():
                        time.sleep(0.05)
                elif op == "gate":
                    self._wait_for_go(label, k, len(steps), st["message"])
                elif op == "pump":
                    r.set_suction(st["on"])
                    self.suction_state["pump"] = "on" if st["on"] else "off"
                    r.wait(0.3 if st["on"] else 0.6)
                elif op in ("grip", "release"):
                    try:
                        self._claw_down(op, st["z"])
                    except Stopped:
                        raise Stopped(f"{label}: stopped at step {k + 1} of {len(steps)}.") from None
                elif op == "claw":
                    r.set_gripper(st["closed"])
                    r.wait(config.robot()["tools"]["gripper"]["close_s"])
                    self.claw_state["closed"] = st["closed"]
                elif op == "lift":
                    here = r.get_position()
                    top = self._highest_z(here[:2])
                    if top > here[2] + 0.5:
                        go_xyz((here[0], here[1], top))
                elif op == "wrist":
                    if self.tool == "gripper":
                        self._turn_claw(st["angle"], go=go_xyz)  # its grip centre kept in place
                    else:
                        r.set_wrist(st["angle"])
                        r.wait(0.4)  # the servo doesn't report when it gets there
            loops = sum(1 for st in steps if st["op"] == "repeat")
            return (f"{label}: all {len(steps)} steps done" + (f" ({len(order)} with the loops)" if loops else "")
                    + f" in {time.monotonic() - t0:.1f} s.")

        return work

    # ------------------------------------------------------------- jogging
    JOINT_NAMES = ("base", "shoulder", "elbow", "wrist")

    def jog(self, kind: str, axis: int, delta: float) -> None:
        """Nudge the arm from where it is: one joint by `delta` deg (kind "joint": base, shoulder, elbow,
        wrist), or the cup along X / Y / Z by `delta` mm (kind "xyz"). Every limit applies, as for any move;
        at the set speed."""
        if kind not in ("joint", "xyz") or not 0 <= int(axis) <= (3 if kind == "joint" else 2):
            raise ValueError("unknown jog axis")
        if not 0 < abs(delta) <= 50:
            raise ValueError("jog step: up to 50 deg / mm")
        axis = int(axis)
        r = self.r

        def work():
            if kind == "joint":
                name = self.JOINT_NAMES[axis]
                if axis == 3:
                    lo, hi = self.limits()["wrist"]
                    w = float(np.clip(r._wrist + delta, lo, hi))
                    if abs(w - r._wrist) < 1e-6:
                        raise ValueError(f"the wrist is at its limit ({w:g} deg)")
                    r.set_wrist(w)
                    return f"Jog: wrist {w:.1f} deg."
                q = r.commanded_joints()
                q[axis] += delta
                try:
                    r.move_joints(q)
                except Unreachable as e:
                    raise ValueError(f"can't jog the {name} {delta:+g} deg from here: {e}") from None
                return f"Jog: {name} {q[axis]:.1f} deg ({delta:+g})."
            p = np.array(r.get_position(), float)
            p[axis] += delta
            try:
                self._go_xyz_fast(p)
            except Unreachable as e:
                raise ValueError(f"can't jog {'XYZ'[axis]} {delta:+g} mm from here: {e}") from None
            return f"Jog: cup at X {p[0]:.1f}, Y {p[1]:.1f}, Z {p[2]:.1f} mm."

        self.submit("Jog", work)

    def _wait_for_go(self, label: str, k: int, n: int, message: str) -> None:
        """Hold the job until continue_job() (Space / Continue on the page, or POST /api/job/continue). A go
        given before the job got here doesn't count: it is cleared on arrival."""
        self.job_go.clear()
        self.job_waiting = {"step": k + 1, "of": n, "message": message, "since": time.time()}
        self.status = (f"{label}: step {k + 1}/{n}: waiting for your go" + (f" ({message})" if message else "")
                       + ": press Space or Continue.")
        self.status_kind = "info"
        try:
            while not self.job_go.wait(0.05):
                if self.job_stop.is_set():
                    raise Stopped(f"{label}: stopped while waiting for a go at step {k + 1} of {n}.")
        finally:
            self.job_waiting = None

    def continue_job(self) -> dict:
        """The go for a job waiting at a Wait-for-go step. Works while the arm is busy (it is: running the job)."""
        w = self.job_waiting
        if w is None:
            raise ValueError("no job is waiting for a go")
        self.job_go.set()
        return {"released": w["step"]}

    def stop_job(self) -> None:
        """Stop a job or the calibration: at the next step, and inside a feel-down or a Find."""
        self.job_stop.set()
        self.suction_stop.set()
        self.find_stop.set()

    def save_job(self, name: str, steps, together: bool = True) -> None:
        name = name.strip()
        if not name:
            raise ValueError("give the job a name")
        self.jobs[name] = {"together": bool(together), "steps": [clean(s) for s in steps]}
        save_jobs(self.jobs, self.jobs_file)
        self.status, self.status_kind = f"Saved job '{name}' ({len(steps)} steps).", "ok"

    def delete_job(self, name: str) -> None:
        if self.jobs.pop(name, None) is not None:
            save_jobs(self.jobs, self.jobs_file)
            self.status, self.status_kind = f"Deleted job '{name}'.", "info"

    # ------------------------------------------------------------- planning (pure)
    def leg_limits(self, q0, q1, together: bool) -> tuple[str, tuple[float, float], str | None]:
        """How a move q0 -> q1 will go and its allowed seconds; falls back to one joint at a time when the
        straight line isn't allowed (with the reason)."""
        note = None
        if together:
            try:
                return "together", self.r.line_duration_limits(q0, q1), None
            except Unreachable as e:
                note = f"joints can't move together here ({e}), so one at a time"
        return "one at a time", self.r.duration_limits(q0, q1), note

    def preview(self, q, wrist: float, duration: float | None, together: bool) -> dict:
        """Everything the joint panel shows for typed targets: per-joint allowed ranges, reachability and
        tool position, how the move would go and the allowed time, checked against `duration`."""
        r = self.r
        q = [float(v) for v in q]
        ranges = {}
        for i, key in enumerate(JOINTS):
            rg = r.joint_range(i, q)
            ranges[key] = None if rg is None else [rg[0], rg[1]]
        wl = self.limits()["wrist"]
        out = {"ranges": ranges, "wrist_range": wl, "ok": True, "reason": None, "tool": None}
        try:
            if not wl[0] <= wrist <= wl[1]:
                raise Unreachable(f"wrist {wrist:g} deg is outside {wl[0]:.0f} to {wl[1]:.0f}")
            r._check_joints(q)
            p = r.from_firmware(fk(r.geo, np.deg2rad(q)))
            out["tool"] = [float(v) for v in p]
        except Unreachable as e:
            out.update(ok=False, reason=str(e))
            return out
        mode, lim, note = self.leg_limits(self.current_q, q, together)
        lim = (float(lim[0]), float(lim[1]))
        out.update(mode=mode, time_range=list(lim), note=note, moves=bool(lim[1] > 0))
        if mode != "together" and lim[1] > 0:
            try:
                r.check_leg(self.current_q, q)
            except Unreachable as e:
                out.update(ok=False, reason=str(e))
        out["time_ok"] = bool((lim[1] == 0) or (duration is not None and lim[0] - 1e-6 <= duration <= lim[1] + 1e-6))
        return out

    def plan_path(self, steps, together: bool) -> list[dict]:
        """Per leg, chained from the arm's current pose: how it goes, allowed seconds, and any error."""
        out, q = [], np.array(self.current_q, float)
        for name, secs in steps:
            p = self.positions.get(name)
            if p is None:
                out.append({"mode": None, "time_range": [0, 0], "error": f"no saved position named '{name}'",
                            "missing": True})
                continue
            q1 = np.array(p.joints, float)
            err = None
            try:
                r_ = self.r
                r_._check_joints(q1)
                mode, lim, _note = self.leg_limits(q, q1, together)
                if mode != "together":
                    r_.check_leg(q, q1)
            except Unreachable as e:
                mode, lim, err = "one at a time", (0.0, 0.0), str(e)
            if err is None and secs > 0 and lim[1] > 0 and not lim[0] - 1e-6 <= secs <= lim[1] + 1e-6:
                err = f"{secs:g} s is outside {lim[0]:.2f} to {lim[1]:.1f} s for this leg"
            out.append({"mode": mode, "time_range": [float(lim[0]), float(lim[1])], "error": err, "missing": False})
            q = q1
        return out

    # ------------------------------------------------------------- actions (worker)
    def _go(self, mode: str, q1, duration: float) -> float:
        """Timed move from where the arm really is (time clamped into what that allows); seconds taken."""
        r = self.r
        q0 = r.commanded_joints()
        t0 = time.monotonic()
        lim = r.line_duration_limits(q0, q1) if mode == "together" else r.duration_limits(q0, q1)
        if lim[1] <= 0:
            return 0.0
        if mode == "together":
            r.move_joints_together(q1, duration=float(np.clip(duration, *lim)))
        else:
            r.move_joints(q1, duration=float(np.clip(duration, *lim)))
        return time.monotonic() - t0

    def move(self, q, wrist: float, duration: float, together: bool, label: str = "Move") -> None:
        pv = self.preview(q, wrist, duration, together)
        if not pv["ok"]:
            raise ValueError(pv["reason"])
        if not pv["time_ok"]:
            lo, hi = pv["time_range"]
            raise ValueError(f"move time {duration:g} s is outside {lo:.2f} to {hi:.1f} s for this move")
        mode = pv["mode"]

        def work():
            took = self._go(mode, q, duration)
            self.r.set_wrist(wrist)
            self.r.wait(0.8)
            done = f"{label}: done"
            if took:
                done += f", {mode}, took {took:.1f} s (asked {duration:g})"
            return done + (f". Note: {pv['note']}" if pv.get("note") else ".")

        self.submit(label, work)

    def home(self) -> None:
        """Home gently and check it got there. Home usually starts from wherever the arm dropped when it connected,
        and with the claw's extra weight a fast start made the steppers skip and the elbow end against its stop,
        off target (2026-12-11). If the encoders disagree afterwards, take their reading as the truth (M17) and go
        again from there."""
        def work():
            r = self.r
            self._apply_motion("gentle")
            note = ""
            r.set_wrist(0)  # first: with the claw's grip centre off the wrist axis, home depends on the wrist
            try:
                for attempt in range(3):
                    r.move_to(r.home)
                    try:
                        off = float(np.max(np.abs(r.get_joints() - r.commanded_joints())))
                    except (SwiftError, Unreachable, ValueError):
                        break
                    if off <= 3.0:
                        break
                    note = f" (it was {off:.0f} deg off after the first try: re-read the encoders and went again)"
                    r.attach()  # M17: the firmware's position becomes what the encoders say
            finally:
                self._apply_motion()
            return "Home: done" + note + "." + self._tracking_warning()
        self.submit("Home", work)

    def park(self) -> None:
        self.submit("Park", lambda: (self.r.park(), "Park: done.")[1])

    def run_path(self, steps, together: bool, label: str = "Path") -> None:
        plan = self.plan_path(steps, together)
        for k, ((name, _s), leg) in enumerate(zip(steps, plan)):
            if leg["error"]:
                raise ValueError(f"leg {k + 1} to '{name}': {leg['error']}")
        legs = [(name, secs, self.positions[name], leg["mode"]) for (name, secs), leg in zip(steps, plan)]
        self.stop_requested.clear()

        def work():
            took = []
            for k, (name, secs, p, mode) in enumerate(legs):
                if self.stop_requested.is_set():
                    return f"{label}: stopped after leg {k} of {len(legs)}."
                how = f"in {secs:g} s" if secs > 0 else "as fast as allowed"
                self.status = f"{label}: leg {k + 1}/{len(legs)} to '{name}' {how} ({mode})..."
                t0 = time.monotonic()
                if abs(p.wrist - self.r._wrist) > 0.05:
                    self.r.set_wrist(p.wrist)
                if not self._go(mode, p.joints, secs):  # secs 0: clamped up to the fastest the leg allows
                    self.r.wait(max(secs - (time.monotonic() - t0), 0.8))  # wrist only: hold the leg's time
                took.append(time.monotonic() - t0)
            self.r.wait(0.5)
            return f"{label}: finished all {len(legs)} legs; took " + ", ".join(f"{t:.1f}" for t in took) + " s."

        self.submit(label, work)

    def stop_after_leg(self) -> None:
        self.stop_requested.set()

    # ------------------------------------------------------------- camera targets
    def _fake_view(self):
        """--fake: the simulated sheet as seen from the fake arm's pose (read without the serial link)."""
        r = self.r
        if r is None:
            return None
        from ccit_uarm.vision.sim import SimView

        if not hasattr(self, "_sim"):
            self._sim = SimView()
            # A few capped vials standing in the gaps between the sheet's targets, for the "Nearest vial" step.
            t, lab = self._sim.targets(), {"red": "C3", "yellow": "B2", "blue": "B4", "white": "C2", "grey": "D4"}
            bgr = {"red": (40, 40, 200), "yellow": (40, 210, 230), "blue": (190, 90, 30), "white": (245, 245, 245),
                   "grey": (128, 128, 128)}
            self._sim.lids = [(*(t[l] + [25.0, 25.0]), 20.0, 42.0, bgr[c]) for c, l in lab.items()]
        return self._sim.render_bgr(r.frame.from_firmware(r.serial.ser.pos))  # the camera's pose: the cup frame

    def _vision_report(self, phase, marks, labelled, target, size, target_px=None) -> None:
        """What the finder just saw, for the page's overlay: rings, their labels (survey view), the target
        (named in the survey view; tracked, at `target_px`, while steering)."""
        out = {"phase": phase, "target": target, "size": list(size) if size else None, "t": time.time(),
               "marks": [{"u": float(m.u), "v": float(m.v), **({"r": float(m.diam_px) / 2} if hasattr(m, "diam_px") else {})}
                         for m in marks], "labels": [],
               "target_px": list(target_px) if target_px else None}
        if labelled is not None and size:
            w, h = size
            for name, (u, v, seen) in labelled.nodes.items():
                if -20 < u < w + 20 and -20 < v < h + 20:
                    out["labels"].append({"label": name, "u": u, "v": v, "seen": bool(seen)})
            out["ambiguous"] = bool(labelled.ambiguous)
        self.vision = out
        if self.busy_label:
            self.status = f"{phase}..."

    def find_target(self, label: str) -> None:
        """Find target `label` on the calibration sheet with the wrist camera and centre the camera over it."""
        r, c = parse_label(label)
        label = f"{'ABCD'[r]}{c + 1}"
        finder = self._finder()
        self.find_stop.clear()
        self.find_wanted = label
        self.submit(f"Find {label}", self._gently(lambda: self._find(finder, label)))

    def _finder(self) -> TargetFinder:
        if self.camera.cam is None:
            raise ValueError("the camera isn't connected")
        if self.finder is None or self.finder.r is not self.r:
            log_dir = None if self.fake else FINDER_LOG
            self.finder = TargetFinder(self.r, self.camera.fresh_gray, report=self._vision_report, stop=self.find_stop,
                                       sheet_file=self.sheet_file, log_dir=log_dir, motion=self._search_motion,
                                       grab_color=self.camera.fresh_bgr)
        return self.finder

    def _find(self, finder: TargetFinder, label: str) -> str:
        try:
            res = finder.find(label)
        except Stopped:
            return f"Stopped looking for {label}."
        x, y, z = res.tool
        how = ""
        if not res.converged:
            return (f"Over {label}{how}, but only to within {res.error_mm:.2f} mm ({res.error_px:.1f} px): the arm "
                    f"couldn't get closer in {res.moves} moves. Press Find and centre again to retry.")
        return (f"Centred on {label}{how}: within {res.error_mm:.2f} mm ({res.error_px:.2f} px), cup at "
                f"x {x:.1f}, y {y:.1f}, z {z:.1f} mm, {res.moves} moves. Is it right? Confirm or correct it below.")

    def cup_to_target(self, label: str, z: float) -> None:
        """Put the suction cup (not the camera) over a sheet target: centre the camera on it (Find), then move
        the cup to the table point the camera measured, at height z, or the nearest height the arm allows."""
        r_, c_ = parse_label(label)
        label = f"{'ABCD'[r_]}{c_ + 1}"
        finder = self._finder()
        self.find_stop.clear()
        self.find_wanted = label

        def work():
            try:
                res = finder.find(label)
            except Stopped:
                return f"Stopped looking for {label}."
            txy = finder.last_txy
            self._apply_motion()  # the search is over: the cup's move at the chosen speed
            zz = self._cup_over(txy, z, label)
            off = finder.offset
            msg = (f"Cup over {label} at x {txy[0]:.1f}, y {txy[1]:.1f}, z {zz:.1f} mm"
                   + (f" (z {z:g} isn't reachable there)" if abs(zz - z) > 0.5 else "")
                   + f". The camera centred within {res.error_mm:.2f} mm; the cup is placed from the camera's offset "
                   f"({off[0]:.1f} mm out, {off[1]:.1f} mm to the side, "
                   + ("calibrated)." if finder.sheet.camera_offset is not None else "not yet checked on this arm: see the "
                      "Cup offset row under the camera)."))
            return msg

        self.submit(f"Find {label}", self._gently(work))

    def _cup_over(self, txy, z: float, what: str) -> float:
        """Move the cup over table point txy at height z, or the nearest height the arm allows (within 80 mm);
        returns the height it went to."""
        last = None
        for dz in sorted(np.arange(-80.0, 80.1, 5.0), key=lambda d: (abs(d), -d)):
            try:
                q = self.joints_for_xyz((txy[0], txy[1], z + dz))
                break
            except Unreachable as e:
                last = last or e  # the reason at the asked height
        else:
            raise ValueError(f"the camera found {what}, but the cup can't get over it at any height from "
                             f"{z - 80:g} to {z + 80:g} mm (at z {z:g}: {last})")
        try:
            self.r.move_joints_together(q)
        except Unreachable:
            self.r.move_joints(q)
        return float(self.r.get_position()[2])

    # ------------------------------------------------------------- custom targets
    def teach_custom(self, name: str) -> None:
        """Teach the mark under the crosshair as target `name`: its table point and its picture."""
        name = check_name(name)
        finder = self._finder()
        finder._need_camera_model()

        def work():
            gray = finder._frame(f"Teaching {name}", name)
            z = float(self.r.get_position()[2])
            xy = finder._camera_xy()
            t = self.book.teach(name, gray, finder.centre, xy, z, finder.scale_at(z))
            return (f"Taught {t.name}: the mark under the crosshair is at x {t.xy[0]:.1f}, y {t.xy[1]:.1f} mm "
                    f"(camera at z {z:.0f}). Go / Cup over now find it with the camera.")

        self.submit(f"Teach {name}", work)

    def delete_custom(self, name: str) -> None:
        self.book.delete(name)
        self.status, self.status_kind = f"Deleted target {name}.", "info"

    def go_custom(self, name: str, mode: str, z: float = 60.0) -> None:
        """Find custom target `name` with the camera and centre on it; mode 'cup' then puts the cup over it."""
        t = self.book.get(name)
        if t is None:
            raise ValueError(f"no target named {name}")
        if mode not in ("camera", "cup"):
            raise ValueError(f"unknown mode {mode}")
        finder = self._finder()
        self.find_stop.clear()

        def work():
            try:
                txy, e_px, e_mm = finder.find_custom(t, self.book.patch(t))
            except Stopped:
                return f"Stopped looking for {t.name}."
            if mode == "camera":
                return f"Camera over {t.name}: within {e_mm:.2f} mm ({e_px:.1f} px), at x {txy[0]:.1f}, y {txy[1]:.1f} mm."
            self._apply_motion()
            zz = self._cup_over(txy, z, t.name)
            return (f"Cup over {t.name} at x {txy[0]:.1f}, y {txy[1]:.1f}, z {zz:.1f} mm"
                    + (f" (z {z:g} isn't reachable there)" if abs(zz - z) > 0.5 else "")
                    + f"; the camera centred on it within {e_mm:.2f} mm.")

        self.submit(f"Find {t.name}", self._gently(work))

    # ------------------------------------------------------------- teaching lid colours (Targets tab)
    def _lid_scale(self, lid_z: float) -> float:
        """px / mm at the lids' tops from where the camera is: the finder's fitted camera if it has one, else
        config's (f over the camera's height above the lid)."""
        z = float(self.r.get_position()[2])
        try:
            f = self._finder()
            f._need_camera_model()
            return float(f.scale_at(z - lid_z))
        except ValueError:
            cam = config.robot()["camera"]
            return cam["f_px"] / max(10.0, z + cam["above_tool"] - self.r.tool_dz - lid_z)

    def lid_train(self, color: str, u: float, v: float, lid_z: float) -> None:
        """The user clicked a `color` lid in the camera picture: teach the colour from its pixels."""
        if color not in vial_lids.COLORS:
            raise ValueError(f"unknown lid colour {color}")
        if self.camera.cam is None:
            raise ValueError("the camera isn't connected")

        def work():
            s = self._lid_scale(lid_z)
            bgr = self.camera.fresh_bgr()
            info = vial_lids.train(bgr, u, v, color, s)
            near = [c for c in vial_lids.circles(bgr, 2.0 * s, 22.0 * s) if np.hypot(u - c[0], v - c[1]) < 0.7 * c[2]]
            if near:  # the clicked lid's circle: a sample for the learned model too
                cu, cv_, cr = max(near, key=lambda c: c[2])
                self.learner.learn_lid(color, bgr, (cu, cv_), 2 * cr)
                self.learner.save()
            lids = vial_lids.find_lids(bgr, color, s)
            h, w = bgr.shape[:2]
            self._vision_report(f"{color} lids", lids, None, f"{color} lid", (w, h))
            n = info["clicks"]
            return (f"Taught {color} from that lid ({info['diameter_mm']:.1f} mm across; {n} lid{'s' if n != 1 else ''} "
                    f"so far). Now {len(lids)} {color} lid{'s' if len(lids) != 1 else ''} in view: click any it misses.")

        self.submit(f"Teach {color}", work)

    def lid_test(self, color: str, lid_z: float) -> None:
        """Show which `color` lids the camera finds in the current picture."""
        if color not in vial_lids.COLORS:
            raise ValueError(f"unknown lid colour {color}")
        if self.camera.cam is None:
            raise ValueError("the camera isn't connected")

        def work():
            s = self._lid_scale(lid_z)
            bgr = self.camera.fresh_bgr()
            lids = vial_lids.find_lids(bgr, color, s)
            h, w = bgr.shape[:2]
            self._vision_report(f"{color} lids", lids, None, f"{color} lid", (w, h))
            if not lids:
                return f"No {color} lids found in this picture."
            sizes = ", ".join(f"{l.diam_px / s:.0f}" for l in lids)
            return f"{len(lids)} {color} lid{'s' if len(lids) != 1 else ''} found ({sizes} mm across), circled."

        self.submit(f"Test {color}", work)

    def lid_learning_reset(self) -> None:
        self.learner.reset()
        self.status, self.status_kind = "Lid learning reset: colours back to what was taught, moves to the camera model.", "info"

    def lid_forget(self, color: str) -> None:
        if color not in vial_lids.COLORS:
            raise ValueError(f"unknown lid colour {color}")
        vial_lids.forget(color)
        self.status, self.status_kind = f"Forgot the taught {color}: back to the first guess.", "info"

    # ------------------------------------------------------------- sweeping a path for a target
    def _sweep_waypoints(self, path: str) -> list:
        steps = self.paths.get(path)
        if steps is None:
            raise ValueError(f"no saved path named '{path}'")
        out = []
        for s in steps:
            p = self.positions.get(s.position)
            if p is None:
                raise ValueError(f"path '{path}' uses the position '{s.position}', which isn't saved any more")
            self.r._check_joints(np.asarray(p.joints, float))
            out.append(p.joints)
        if not out:
            raise ValueError(f"path '{path}' has no positions")
        return out

    def _sweep(self, path: str, label: str | None = None, color: str | None = None,
               grip_z: float | None = None, grab: bool = False, go=None) -> str:
        """Move along saved path `path`, looking, until the camera sees `label` (a taught mark, or a sheet
        target: then the sheet) or a `color` lid; then centre on it as the camera / vial steps do. For a lid:
        the claw over it, and a claw pick at grip_z if `grab`. In the worker."""
        wps = self._sweep_waypoints(path)
        finder = self._finder()
        step = float(config.robot().get("sweep", {}).get("step_mm", 40.0))
        if color is not None:
            if grab:
                self._need_tool("gripper", "Grabbing the vial")
            lid_z = grip_z + config.robot()["vial_lids"]["lid_above_grip"]
            xy = finder.sweep(wps, lambda ph: finder.spot_lid(color, lid_z, ph), step, what=f"a {color} lid")
            if xy is None:
                raise ValueError(f"didn't see a {color} lid anywhere along the path '{path}'")
            lid_xy, _e, _mm = finder.find_lid(color, xy, lid_z, 40.0, near_name="where the sweep saw it")
            self._apply_motion()
            here = self.r.get_position()
            if np.hypot(*(np.asarray(lid_xy) - here[:2])) > 0.05:
                (go or (lambda p: self.r.move_to(p)))((lid_xy[0], lid_xy[1], here[2]))
            if grab:
                self._claw_down("grip", grip_z)
            return f"Swept '{path}': found a {color} lid at x {lid_xy[0]:.0f}, y {lid_xy[1]:.0f}" + (
                ", gripped it." if grab else "; the claw is over it.")
        t = self.book.get(label)
        if t is not None:
            patch = self.book.patch(t)
            xy = finder.sweep(wps, lambda ph: finder.spot_custom(t, patch, ph), step, what=t.name)
            if xy is None:
                raise ValueError(f"didn't see {t.name} anywhere along the path '{path}'")
            got, _e, _mm = finder.find_custom(t, patch, start_xy=xy)
            moved = float(np.hypot(*(np.asarray(got) - np.asarray(t.xy))))
            note = ""
            if moved > 3.0:  # the tape was moved: remember where it is now
                self.book.relocate(t.name, got)
                note = f" It was {moved:.0f} mm from where it was taught: its position is updated."
            return f"Swept '{path}': camera over {t.name}.{note}"
        seen = finder.sweep(wps, lambda ph: True if finder.spot_rings(ph) else None, step, what="the sheet")
        if seen is None:
            raise ValueError(f"didn't see the calibration sheet anywhere along the path '{path}'")
        finder.find(label)
        return f"Swept '{path}': the sheet came into view; camera over {label}."

    def sweep(self, path: str, label: str) -> None:
        """Targets tab: sweep a saved path for a target and centre the camera on it."""
        raw = label.strip()
        label = label_of(*parse_label(raw)) if SHEET_LABEL_RE.match(raw) else check_name(raw)
        if self.camera.cam is None:
            raise ValueError("the camera isn't connected")
        self.find_stop.clear()
        self.submit(f"Sweep for {label}", self._gently(lambda: self._sweep(path, label=label)))

    def click_centre(self, u: float, v: float) -> None:
        """Clicked on the camera picture: put the camera over that point."""
        finder = self._finder()

        def work():
            txy = finder.centre_on_pixel(u, v)
            return f"Camera over the clicked point (x {txy[0]:.1f}, y {txy[1]:.1f} mm). Click again to refine."

        self.submit("Centre on click", self._gently(work))

    def calibrate_cup_offset(self) -> None:
        """The cup tip has been put exactly on the target the camera last centred on: measure the offset."""
        finder = self._finder()
        old, new = finder.calibrate_offset(self.r.get_position()[:2])
        self.status, self.status_kind = (
            f"Cup offset saved: the camera is {new[0]:.1f} mm out and {new[1]:.1f} mm to the side of the cup (was "
            f"{old[0]:.1f} / {old[1]:.1f}). Cup over target now uses it.", "ok")

    def correct_target(self, actual: str) -> None:
        """The user says which target the camera is really over: teach the sheet's position from it, then, if
        that isn't the one they asked for, go on to the one they asked for."""
        r, c = parse_label(actual)
        actual = f"{'ABCD'[r]}{c + 1}"
        finder = self._finder()
        self.find_stop.clear()
        wanted = self.find_wanted

        def work():
            actual_, believed, _xy = finder.teach(actual)
            taught = ("Sheet map renamed to match." if believed not in (None, actual_) else "Sheet map updated.")
            if finder.dropped:
                taught += (f" Dropped {', '.join(finder.dropped)}: {'it' if len(finder.dropped) == 1 else 'they'} "
                           "didn't fit with this one.")
            said = "Confirmed" if believed in (None, actual_) else f"Corrected: this is {actual_}, not {believed}"
            if wanted and wanted != actual_:
                self.status = f"{said}. {taught} Going to {wanted}..."
                return f"{said}. {taught} " + self._find(finder, wanted)
            return f"{said}: the camera is over {actual_}. {taught}"

        self.submit(f"Find: teaching {actual}", self._gently(work))

    def forget_sheet(self) -> None:
        finder = self._finder() if self.camera.cam is not None and self.r is not None else None
        if finder is not None:
            finder.forget_sheet()
        else:
            m = SheetMap.load(self.sheet_file)
            m.points.clear()
            m.angle_deg = None
            m.save(self.sheet_file)
        self.status, self.status_kind = "Forgot the sheet's position: the next Find maps it again.", "info"

    def stop_find(self) -> None:
        self.find_stop.set()

    # ------------------------------------------------------------- saved positions and paths
    def save_position(self, name: str) -> None:
        name = name.strip()
        if not name:
            raise ValueError("type a name for the position first")

        def work():
            q = self.r.commanded_joints()
            self.positions[name] = positions.Position(float(q[0]), float(q[1]), float(q[2]), float(self.r._wrist))
            positions.save(self.positions)
            return f"Saved position '{name}'."
        self.submit(f"Save '{name}'", work)

    def delete_position(self, name: str) -> None:
        self.positions.pop(name, None)
        positions.save(self.positions)
        self.status, self.status_kind = f"Deleted position '{name}'.", "info"

    def save_path(self, name: str, steps) -> None:
        name = name.strip()
        if not name:
            raise ValueError("type a name for the path first")
        if not steps:
            raise ValueError("the path is empty: add steps before saving it")
        self.paths[name] = [positions.Step(str(n), float(s)) for n, s in steps]
        positions.save_paths(self.paths)
        self.status, self.status_kind = f"Saved path '{name}' ({len(steps)} legs).", "ok"

    def delete_path(self, name: str) -> None:
        self.paths.pop(name, None)
        positions.save_paths(self.paths)
        self.status, self.status_kind = f"Deleted path '{name}'.", "info"
