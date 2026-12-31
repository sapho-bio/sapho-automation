"""Find a labelled target on the calibration sheet with the wrist camera and centre the camera over it.

1. Survey: lift the camera to `survey_z` where a good part of the sheet is in view, and find the rings.
2. Learn how the image moves with the arm (the image Jacobian J, px per mm of radial / tangential tool
   motion) from small probe moves while tracking the ring nearest the centre (as sapho-uarm's
   hw_camera_calib.py did). J also says which way in the image is away from the arm, which fixes the
   sheet's orientation (top edge faces the arm), so the rings can be named by the layout (vision/sheet.py).
3. Go over it: from the survey view, work out where the target is on the table, and move the whole arm
   (base, shoulder and elbow together, one straight move) to the pose that puts the camera straight over it:
   at `refine_z` (where the camera is focused) if the arm reaches the target there, else at the nearest height
   it can (lower reaches closer to the base). Then refine: each look re-measures the target's place on the
   table and the arm moves to the pose over it, until it is within 0.6 px of the image centre.

Every pose is checked against the arm's limits before it is sent. The camera looks straight down (the
parallel linkage keeps the end effector level) and turns with the base, so its Jacobian is nearly the same
everywhere in the radial / tangential basis, and scales with 1 / camera height. The wrist servo only turns
the cup, not the camera, so it doesn't help.
"""

import json
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Event

import cv2

import numpy as np

from ccit_uarm import config
from ccit_uarm.vision import crosshair
from ccit_uarm.kinematics import Unreachable, fk, ik
from ccit_uarm.vision.sheet import COLS, PITCH, ROWS, Labelled, label_of, parse_label
from ccit_uarm.vision.sheet_map import SheetMap


class Stopped(Exception):
    pass


class OutOfReach(ValueError):
    """A move the arm can't make: the camera can't get over that point."""


def radial_basis(xy) -> tuple[np.ndarray, np.ndarray]:
    yaw = np.arctan2(xy[1], xy[0])
    return np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])


@dataclass
class Result:
    label: str
    tool: tuple          # where the cup tip ended, base frame mm
    error_px: float      # target's distance from the image centre at the end
    error_mm: float
    moves: int
    converged: bool = True  # got within the tolerance (else: the closest the arm could get)


class TargetFinder:
    def __init__(self, robot, grab, report=None, stop: Event | None = None, sheet_file: Path | None = None,
                 log_dir: Path | None = None, motion=None, grab_color=None):
        """`grab()` returns a grayscale frame taken after the arm stopped moving. `sheet_file`: where the
        sheet's taught position is kept (None: in memory only). `log_dir`: save every survey view and
        correction there, as real images to tune the recognition with. `motion(kind)` is called before
        moves with kind "coarse" (getting near: travel, mapping views, the move over the target, corrections
        while still more than a few mm off) or "fine" (small moves where accuracy counts: the probe moves
        and the last corrections), so the caller can use its set speed for the first and smooth, gentle
        ramps for the second (user, 2026-12-10: fast everywhere made the fine moves shake)."""
        self.motion = motion or (lambda kind: None)
        cam = config.robot()["camera"]
        self.r, self.grab = robot, grab
        self.grab_color = grab_color  # () -> BGR frame, for find_lid
        self.report = report or (lambda **kw: None)
        self.stop = stop or Event()
        # The camera's height above the tool tip: config's is above the cup's; the claw's fingertips are lower
        # (a first guess either way: camera_model fits it to the ring sizes it measures).
        self.f_px, self.above = cam["f_px"], cam["above_tool"] - float(getattr(robot, "tool_dz", 0.0))
        self.survey_z, self.refine_z = cam["survey_z"], cam["refine_z"]
        self.speed = cam["servo_speed"]
        # Camera centre - tool tip, radial / tangential mm: the tool's own default (the claw's camera looks where
        # it grips), else the cup's mount; a calibrated one (below) wins.
        tool_cfg = config.robot()["tools"].get(getattr(robot, "tool", "suction"), {})
        self.offset = np.asarray(tool_cfg.get("camera_offset", cam["offset"]), float)
        self.lowest_z, self.highest_z = cam["lowest_z"], cam["highest_z"]
        # The lowest tool z a search may use (None: lowest_z). A job's "camera over target" step sets it so the
        # camera never dips below the step's height while it searches (user, 2026-12-11).
        self.min_z: float | None = None
        self.tol_px = cam.get("centre_tol_px", 0.3)
        self.cam_J = None  # (camera Jacobian, z it was learned at)
        self.centre = np.array([160.0, 120.0])
        self.sheet_file, self.log_dir = sheet_file, log_dir
        self.sheet = SheetMap.load(sheet_file) if sheet_file else SheetMap()
        if self.sheet.camera_J is not None:  # measured in an earlier session
            self.cam_J = (np.array(self.sheet.camera_J, float), float(self.sheet.camera_J_z))
        self.angle_deg = None  # where rows A -> D run on the table, from the last survey
        self.last = None       # (label, table xy) where the last find ended
        self.dropped = []
        self.k1 = self.sheet.k1 or 0.0
        if self.sheet.camera_offset is not None:  # calibrated in the UI (calibrate_offset): wins over the config
            self.offset = np.asarray(self.sheet.camera_offset, float)
        self.last_centred = None  # (label, tool xyz) where the last find centred the camera  # lens distortion (undistort), measured from the rings' sizes
        self._k1_obs = []
        self._gray = None      # confirmed targets the last teach dropped as contradicting it
        self.J = None
        self.survey = None  # (joints, z, J) where J was learned
        self.moves = 0

    # ------------------------------------------------------------- helpers
    def check(self) -> None:
        if self.stop.is_set():
            raise Stopped("stopped")

    # The camera is on the arm, not the wrist: with the claw's grip centre off the wrist axis, turning the
    # wrist moves the tool point but not the camera. So the finder works in tool positions for the wrist at 0
    # (the camera's offset and image motion belong to those) and converts at the robot (2026-12-14).
    def _ref(self) -> bool:
        return bool(getattr(self.r, "grip_offset", np.zeros(2)).any())

    def tool(self) -> np.ndarray:
        p = self.r.get_position()
        return self.r.from_firmware(self.r.to_firmware(p), wrist=0.0) if self._ref() else p

    def _fk_tool(self, q) -> np.ndarray:
        fw = fk(self.r.geo, np.deg2rad(q))
        return self.r.from_firmware(fw, wrist=0.0) if self._ref() else self.r.from_firmware(fw)

    def _move_to(self, pos, speed=None) -> None:
        self.r.move_to(self.r.to_current_wrist(pos, 0.0) if self._ref() else pos, speed=speed)

    def scale_at(self, z: float) -> float:
        """px per mm on the table with the cup tip at height z: a pinhole, s = f / (z + a), fitted to the scales
        measured from the printed rings (`add_scale`). With measurements from one height only, a (the camera's
        height above the cup tip) is the configured one; with none yet, f is the configured one too. The
        configured f was calculated, not measured, and the real camera's scale came out about twice it
        (2026-12-08), so the measurements always win."""
        f, a = self.camera_model()
        return f / (z + a)

    def camera_model(self) -> tuple[float, float]:
        S = np.array(self.sheet.scale_samples[-40:], float).reshape(-1, 2)
        if not len(S):
            return self.f_px, self.above
        z, sc = S[:, 0], S[:, 1]
        if np.ptp(z) >= 15:  # 1/s = (z + a) / f: a straight line in z
            k, c = np.polyfit(z, 1.0 / sc, 1)
            if k > 0 and 0 <= c / k <= 200:
                return 1.0 / k, c / k
        return float(np.median(sc * (z + self.above))), self.above

    def add_scale(self, z: float, s: float) -> None:
        if np.isfinite(s) and s > 0:
            self.sheet.scale_samples.append([float(z), float(s)])
            del self.sheet.scale_samples[:-40]

    def measure_scale(self, gray, z: float) -> None:
        """First look with no scale known: search a wide range of template sizes, then measure the best
        matches' rings exactly. Raises if no target is in view."""
        s0 = crosshair.best_scale(gray)
        marks = crosshair.find_multi(gray, np.arange(0.85, 1.2, 0.05) * s0)
        im = crosshair.ink(gray)
        h, w = gray.shape
        # Lens distortion shrinks things off-centre, and scale_at is the scale at the image centre: measure the
        # target nearest the centre.
        marks.sort(key=lambda m: np.hypot(m.u - w / 2, m.v - h / 2))
        got = [r.px_per_mm for r in (crosshair.refine(gray, m, _ink=im) for m in marks[:3]) if r is not None]
        if not got:
            self._no_view(gray, z, "first look", marks=len(marks), scale=s0)
        self.add_scale(z, float(got[0]))
        self.learn_distortion(gray, marks)
        self._save_sheet()

    def look(self, z: float, phase: str, target: str | None = None, label_view: bool = True):
        """Grab a frame and find the rings; report them for the overlay if `label_view` (while tracking, the
        steering code reports the tracked target itself: `report_target`)."""
        self.check()
        gray = self.grab()
        h, w = gray.shape
        self._gray = gray
        if not self.sheet.scale_samples:
            self.measure_scale(gray, z)
        # Detections are in pixel-index coordinates (pixel i's centre is at i), so the image's middle, where the
        # page's crosshair is drawn, is at (w - 1) / 2: w / 2 put the target half a pixel off in u and v.
        self.centre = np.array([(w - 1) / 2, (h - 1) / 2])
        s = self.scale_at(z)
        marks = crosshair.find_multi(gray, np.arange(0.8, 1.26, 0.05) * s)
        if label_view:
            self.report(phase=phase, marks=marks, labelled=None, target=target, size=(w, h))
        self._last = (phase, marks, target, (w, h))
        return marks, None, self.centre, (w, h)

    def report_target(self, p) -> None:
        phase, marks, target, size = self._last
        self.report(phase=phase, marks=marks, labelled=None, target=target, size=size,
                    target_px=None if p is None else (float(p[0]), float(p[1])))

    def move_rt(self, d_rt, z: float) -> None:
        """Move the tool by d (mm, radial / tangential at the current pose) at height z."""
        self.check()
        xy = self.tool()[:2]
        ur, ut = radial_basis(xy)
        t = xy + d_rt[0] * ur + d_rt[1] * ut
        try:
            self._move_to((t[0], t[1], z), speed=self.speed)
        except Unreachable as e:
            raise OutOfReach(f"the camera can't get there: the target is out of the arm's reach ({e})") from None
        self.moves += 1

    def floor(self, z: float) -> float:
        """z, raised to min_z if one is set."""
        return float(z) if self.min_z is None else max(float(z), float(self.min_z))

    def go_to_height(self, z: float) -> float:
        """Lift / lower the tool to z where it is (or as high as reachable down to refine_z, never below min_z)."""
        x, y, _ = self.tool()
        z = self.floor(z)
        for zz in [z] + list(np.arange(z - 10, self.floor(self.refine_z) - 1e-6, -10)):
            try:
                self._move_to((x, y, float(zz)), speed=self.speed)
                return float(zz)
            except Unreachable:  # try lower
                continue
        raise ValueError(f"can't raise the camera above the sheet here (tool at {x:.0f}, {y:.0f})")

    @staticmethod
    def nearest(marks, p, radius: float):
        if not marks:
            return None
        best = min(marks, key=lambda m: np.hypot(m.u - p[0], m.v - p[1]))
        return best if np.hypot(best.u - p[0], best.v - p[1]) <= radius else None

    # ------------------------------------------------------------- steps
    @staticmethod
    def shift(before, after, radius: float):
        """Median image displacement between two sets of detections: each ring matched to its nearest
        neighbour within `radius` (much less than the ring spacing). One missed detection doesn't matter."""
        d = []
        for m in before:
            hit = TargetFinder.nearest(after, (m.u, m.v), radius)
            if hit is not None:
                d.append((hit.u - m.u, hit.v - m.v))
        return np.median(np.array(d), axis=0) if len(d) >= 2 else None

    def _undistorted(self, marks):
        return [crosshair.Mark(*self.undistort((m.u, m.v)), m.score, m.px_per_mm) for m in marks]

    def learn_jacobian(self, z: float, step: float = 10.0) -> None:
        """J from +-step probe moves along radial and tangential, from the median shift of all the rings."""
        marks0, _, _centre, _ = self.look(z, "Learning how the image moves")
        marks0 = self._undistorted(marks0)
        if len(marks0) < 2:
            self._no_view(self._gray, z, "learning the image motion", marks=len(marks0), scale=self.scale_at(z))
        px = self.scale_at(z)
        cols = []
        for axis in (np.array([1.0, 0.0]), np.array([0.0, 1.0])):
            seen = []
            for sign in (1, -1):
                self.move_rt(sign * step * axis, z)
                m, *_ = self.look(z, "Learning how the image moves")
                sh = self.shift(marks0, self._undistorted(m), 2.0 * step * px + 4)
                self.move_rt(-sign * step * axis, z)
                if sh is None:
                    raise ValueError("lost the targets during the probe moves: is the sheet flat and well lit?")
                seen.append(sh)
            cols.append((seen[0] - seen[1]) / (2 * step))
        J = np.array(cols).T
        scale = np.sqrt(abs(np.linalg.det(J)))
        if not 0.5 * px < scale < 2.0 * px:
            raise ValueError(f"the image moved {scale:.2f} px/mm with the arm, expected ~{px:.2f}: check the camera")
        self.J = J
        rt = np.hypot(*self.tool()[:2])
        self.cam_J = (J @ np.diag([1.0, rt / (rt + self.offset[0])]), z)
        self.sheet.camera_J, self.sheet.camera_J_z = self.cam_J[0].tolist(), float(z)
        self._save_sheet()
        self.survey = (self.r.commanded_joints(), z, J, self.cam_J)  # later searches start from here, with this J

    # ------------------------------------------------------------- where things are on the table
    def cam_offset_at(self, xy) -> np.ndarray:
        """Camera centre minus cup tip (xy, mm) with the tool at xy: the mount turns with the base yaw."""
        ur, ut = radial_basis(xy)
        return self.offset[0] * ur + self.offset[1] * ut

    def Jc_at(self, z: float) -> np.ndarray:
        """Image shift (px) per mm of *camera* motion (radial / tangential) at tool height z.

        J was learned from tool moves; a tangential tool move of d at radius r swings the camera, which sits
        `offset` further out, by d (r + offset) / r. Dividing that out gives a camera Jacobian that holds at any
        radius, so far moves can be planned from it."""
        Jc, z0 = self.cam_J
        return Jc * self.scale_at(z) / self.scale_at(z0)

    # ------------------------------------------------------------- lens distortion
    def undistort(self, p) -> np.ndarray:
        """Pixel as a distortion-free lens would have put it: p_u = c + (p - c) / (1 + k1 r^2), r the distance
        from the centre in focal lengths. The 2.8 mm lens shrinks things toward the edges by ~10% (the page edge
        bends visibly), which put far rings several mm off on the table without this."""
        d = np.asarray(p, float) - self.centre
        r2 = float(d @ d) / self.camera_model()[0] ** 2
        return self.centre + d / (1.0 + self.k1 * r2)

    def distort(self, pu) -> np.ndarray:
        """Inverse of `undistort`: solve r_u = r_d / (1 + k r_d^2) for r_d by bisection (monotonic up to its pole
        for barrel distortion, k < 0; capped at its maximum for k > 0)."""
        d_u = np.asarray(pu, float) - self.centre
        ru = float(np.hypot(*d_u))
        k = self.k1 / self.camera_model()[0] ** 2
        if ru < 1e-9 or k == 0:
            return self.centre + d_u
        hi = np.sqrt(-1.0 / k) * (1 - 1e-9) if k < 0 else 1.0 / np.sqrt(k)
        lo = 0.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if mid / (1 + k * mid * mid) < ru else (lo, mid)
        return self.centre + d_u * (0.5 * (lo + hi) / ru)

    def learn_distortion(self, gray, marks) -> None:
        """k1 from how much smaller the rings come out off-centre: each ring's fitted size against the centre's
        scale, by the model's mean magnification ((1 + k1 r^2)^2 / (1 - k1 r^2) radially, 1 + k1 r^2 around),
        fitted over every ring measured so far this session."""
        h, w = gray.shape
        c = np.array([(w - 1) / 2, (h - 1) / 2])
        f = self.camera_model()[0]
        im = crosshair.ink(gray)
        meas = [(m, crosshair.refine(gray, m, _ink=im)) for m in marks]
        meas = [(np.array([r.u, r.v]), r.px_per_mm) for _m, r in meas if r is not None]
        if len(meas) < 2:
            return
        # the scale at the centre: from the most central ring, corrected by the current k1
        p0, s0 = min(meas, key=lambda t: np.linalg.norm(t[0] - c))
        for p, s in meas:
            self._k1_obs.append(((np.sum((p - c) ** 2) - np.sum((p0 - c) ** 2)) / f ** 2,
                                 np.sum((p0 - c) ** 2) / f ** 2, s / s0))
        obs = np.array(self._k1_obs[-200:])
        if np.max(obs[:, 0] + obs[:, 1]) < 0.05:  # nothing far enough out to tell
            return

        def mag(k, r2):
            return 0.5 * ((1 + k * r2) ** 2 / (1 - k * r2) + (1 + k * r2))

        ks = np.arange(-0.6, 0.2001, 0.005)
        err = [np.sum((mag(k, obs[:, 0] + obs[:, 1]) / mag(k, obs[:, 1]) - obs[:, 2]) ** 2) for k in ks]
        self.k1 = float(ks[int(np.argmin(err))])
        self.sheet.k1 = self.k1

    def target_xy(self, p, z: float) -> np.ndarray:
        """Base-frame xy (mm) of what is seen at pixel p with the tool at height z where it is now."""
        xy = self.tool()[:2]
        ur, ut = radial_basis(xy)
        rel = -np.linalg.solve(self.Jc_at(z), self.undistort(p) - self.centre)  # target - camera, r / t
        return xy + self.cam_offset_at(xy) + rel[0] * ur + rel[1] * ut

    def predict_px(self, txy, z: float) -> np.ndarray:
        """Where the table point txy should appear in the image from the current pose (inverse of target_xy)."""
        xy = self.tool()[:2]
        ur, ut = radial_basis(xy)
        d = np.asarray(txy) - (xy + self.cam_offset_at(xy))
        return self.distort(self.centre - self.Jc_at(z) @ np.array([d @ ur, d @ ut]))

    def tool_under_camera(self, txy) -> np.ndarray:
        """Tool xy that puts the camera centre exactly over table point txy. The camera sits `offset` out
        from the cup along the arm, so the base yaw, the reach and the height all change together."""
        cr, ct = self.offset
        R = np.hypot(*txy)
        rt = np.sqrt(max(R * R - ct * ct, 1.0)) - cr
        if rt <= 0:
            raise OutOfReach("that point is under the arm's own base")
        yaw = np.arctan2(txy[1], txy[0]) - np.arctan2(ct, rt + cr)
        return rt * np.array([np.cos(yaw), np.sin(yaw)])

    def heights(self, prefer: float):
        """Tool heights to try, nearest `prefer` first: lower reaches closer to the base, higher farther out."""
        lo = self.floor(self.lowest_z)
        zs = np.arange(lo, max(self.highest_z, lo) + 1e-6, 5.0)
        prefer = self.floor(prefer)
        return sorted(zs, key=lambda zz: (abs(zz - prefer), zz))

    def joints_for(self, pos) -> np.ndarray:
        """Joints (yaw, a, b) in deg that put the tool at `pos` (our frame), or Unreachable."""
        self.r._check_target(np.asarray(pos, float))  # every limit the arm's own moves use
        fw = self.r.to_firmware(pos, wrist=0.0) if self._ref() else self.r.to_firmware(pos)
        q = np.rad2deg(ik(self.r.geo, fw)[:3])
        self.r._check_joints(q)  # and the round trip through FK: a pose right on a limit can fail it
        return q

    def pose_over(self, txy, prefer: float, any_height: bool = True):
        """(joints, z) with the camera straight over table point txy, at height `prefer` if the arm can reach
        that there, else the nearest height it can (within lowest_z .. highest_z)."""
        try:
            xy = self.tool_under_camera(txy)
        except OutOfReach:
            xy = None
        last = None
        for z in (self.heights(prefer) if any_height else [self.floor(prefer)]):
            if xy is None:
                break
            try:
                return self.joints_for((xy[0], xy[1], z)), float(z)
            except Unreachable as e:
                last = e
        lo = self.floor(self.lowest_z)
        raise OutOfReach(f"the camera can't get over that point: it is out of the arm's reach at every height "
                         f"from {lo:g} to {max(self.highest_z, lo):g} mm ({last})")

    def move_all(self, q) -> None:
        """Move every joint at once to q (one straight, checked move); one joint at a time if the straight line
        would leave the limits. Tiny corrections go straight to the firmware (below move_joints_together's
        no-move threshold, which would skip them)."""
        self.check()
        r = self.r
        pos = self._fk_tool(q)
        if np.linalg.norm(pos - self.tool()) < 5.0:
            self._move_to(pos, speed=self.speed)
        else:
            try:
                r.move_joints_together(q, speed=self.speed)
            except Unreachable:
                if self.min_z is None:
                    r.move_joints(q)
                else:
                    # One joint at a time can swing the camera below min_z: go straight up / down to the new
                    # height first, then straight across (both legs stay at or above it).
                    here = self.tool()
                    try:
                        self._move_to((here[0], here[1], pos[2]), speed=self.speed)
                        self._move_to(pos, speed=self.speed)
                    except Unreachable as e:
                        raise OutOfReach(f"the camera can't get there without going below Z {self.min_z:g} "
                                         f"({e})") from None
        self.moves += 1

    def track(self, z: float, label: str, expect, radius: float, fine: bool, phase: str):
        """The tracked target's pixel (or None if it isn't near `expect`). Fine: the exact ring-fit centre
        (crosshair.refine), from frames taken until two in a row agree within 0.25 px, so a picture taken while
        the arm still sways after stopping doesn't count; their mean is returned."""
        prev = None
        p = None
        for _ in range(4 if fine else 1):
            marks, _l, _c, _s = self.look(z, phase, label, label_view=False)
            hit = self.nearest(marks, expect if prev is None else prev, radius)
            if hit is None:
                return None
            p = np.array([hit.u, hit.v])
            if not fine:
                return p
            ref = crosshair.refine(self._gray, hit)
            if ref is not None:
                p = np.array([ref.u, ref.v])
                self.add_scale(z, ref.px_per_mm)
            if prev is not None and np.hypot(*(p - prev)) < 0.25:
                return 0.5 * (p + prev)
            prev = p
        return p

    def centre_over(self, label: str, txy, z: float, tol_px: float, max_iter: int = 15) -> float:
        """Put the camera straight over `label` (estimated at table point txy) at height z and refine: each
        look re-measures where the target is on the table, and the whole arm (base, shoulder, elbow) moves to
        the pose that puts the camera over it. Returns the final error in px.

        The target is tracked, not re-labelled: it should appear where `predict_px` says, and the ring nearest
        that is it (re-labelling partial views picked a neighbour once in testing, 2026-12-08). A small error
        in the camera offset hardly matters: it biases the estimate and the pose the same way, so they cancel.

        Close in (fine): the centre comes from fitting the rings exactly, from a settled picture; every
        correction arrives from the same side (`approach`), so the gears' backlash is the same each time and
        cancels instead of making the arm hop back and forth around the target. (Updating the image Jacobian from
        each correction's effect, Broyden-style, was tried in simulation, 2026-12-08: with arm noise it made
        things worse, so the corrections use the survey's Jacobian, scaled to the height.)
        """
        err, misses = np.inf, 0
        n_fine = 0
        for _ in range(max_iter):
            expect = self.predict_px(txy, z)
            fine = err < 8.0
            spacing = PITCH * np.sqrt(abs(np.linalg.det(self.Jc_at(z))))
            # Wider search on a first look or after a miss (the far move from the survey can land ~15 mm off when
            # the configured camera height or offset is a little wrong); still well inside half the 50 mm pitch.
            radius = (0.3 if np.isfinite(err) and misses == 0 else 0.45) * spacing
            p = self.track(z, label, expect, radius, fine, f"Centring on {label}" + (" (fine)" if fine else ""))
            centre = self.centre
            if p is None:
                misses += 1
                if misses > 2:
                    raise ValueError(f"lost sight of {label}")
                self.report_target(expect)
                err = float(np.hypot(*(expect - centre)))
            else:
                misses = 0
                self.report_target(p)
                n_fine += fine
                txy = self.target_xy(p, z)
                err = float(np.hypot(*(p - centre)))
            self.last_txy = np.asarray(txy, float)
            # The arm's own repeatability may not allow tol_px every time: after a few fine tries, accept twice it.
            if p is not None and (err <= tol_px or (n_fine >= 5 and err <= 2 * tol_px)):
                return err
            q, _z = self.pose_over(txy, z, any_height=False)
            if fine or err < 8.0:  # near: smooth, small moves, each arriving from the same side
                self.motion("fine")
                self.approach(q, z)
            else:
                self.motion("coarse")
                self.move_all(q)
        return err

    def approach(self, q, z: float, back: float = 1.5) -> None:
        """Go to joints q arriving from the same side every time: first to a point `back` mm short of it
        (inward and clockwise), then straight on. With backlash in the joints' gears the arm stops a fixed
        amount short of where it's told when it always arrives moving the same way, and a fixed offset is
        measured and corrected by the next look; arriving from different sides would change it every move."""
        self.check()
        r = self.r
        pos = self._fk_tool(q)
        ur, ut = radial_basis(pos[:2])
        pre = pos.copy()
        pre[:2] -= back * (ur + ut) / np.sqrt(2.0)
        try:
            self._move_to(pre, speed=self.speed)
            self.moves += 1
        except Unreachable:
            pass  # at the edge of the reach: just go straight there
        self._move_to(pos, speed=self.speed)
        self.moves += 1

    def find(self, label: str) -> Result:
        label = label_of(*parse_label(label))
        self.moves = 0
        if self.sheet.model() is None or self.cam_J is None:
            # First search on this sheet: learn the image motion, then map where every target is.
            self.motion("coarse")
            z = self.go_to_height(self.survey_z)
            self.motion("fine")  # the probe moves: small, and the image motion is measured from them
            while True:  # the probe moves may not fit at the top of the reach: lower and retry
                try:
                    self.learn_jacobian(z)
                    break
                except OutOfReach:
                    if z - 10 < self.floor(self.refine_z):
                        raise
                    z = self.go_to_height(z - 10)
            self.map_sheet(z, label)
        return self._go_and_centre(label, self.sheet.xy_of(label), taught=True)

    # ------------------------------------------------------------- mapping the sheet
    def _camera_xy(self) -> np.ndarray:
        xy = self.tool()[:2]
        return xy + self.cam_offset_at(xy)

    def report_map(self, phase: str, marks, target) -> None:
        """Show the mapped targets' names over the current view."""
        nodes = {}
        for r in range(len(ROWS)):
            for c in range(COLS):
                lab = label_of(r, c)
                u, v = self.predict_px(self.sheet.xy_of(lab), float(self.tool()[2]))
                nodes[lab] = (float(u), float(v), True)
        h, w = self._gray.shape
        self.report(phase=phase, marks=marks, target=target, size=(w, h),
                    labelled=Labelled(nodes, False, len(marks), np.zeros(2), np.zeros(2)))

    def map_sheet(self, z: float, target: str | None = None, max_looks: int = 14) -> None:
        """Find every target's place on the table by looking around, and save it as the sheet map.

        The real camera sees only ~2 x 2 targets at a time (2026-12-08), and from a piece of the grid you can't
        tell which rows and columns it is (reading the 4 mm labels was tried on a real frame: too blurry to
        trust). So: put every ring seen on the table (through the measured image motion), fit the 50 mm
        lattice, and look past the outermost rows / columns found so far, nearest first, until all 4 rows and
        5 columns have been seen. Then the names follow: rows A -> D run away from the arm (the sheet's top
        edge faces it), columns 1 -> 5 counter-clockwise. Positions are good to a few mm (lens distortion off
        the image centre); the centring corrects that."""
        pts: list[np.ndarray] = []   # table xy of the rings found
        views: list[tuple] = []      # (camera xy, radial basis, half-width mm, half-height mm) of each look
        phase = "Mapping the sheet"

        self.motion("coarse")  # moving between views: the set speed

        def look_here():
            z = float(self.tool()[2])
            marks, _l, _c, (w, h) = self.look(z, phase, target, label_view=False)
            self.report(phase=phase, marks=marks, labelled=None, target=target, size=(w, h))
            self._log("map", self._gray, z, target=target, marks=[[m.u, m.v] for m in marks])
            self.learn_distortion(self._gray, marks)
            for m in marks:
                xy = self.target_xy((m.u, m.v), z)
                if all(np.linalg.norm(xy - q) > 0.3 * PITCH for q in pts):
                    pts.append(xy)
            s = self.scale_at(z)
            views.append((self._camera_xy(), radial_basis(self.tool()[:2]), w / 2 / s - 12, h / 2 / s - 12))

        def viewed(xy) -> bool:
            for cam, (ur, ut), hw, hh in views:
                d = xy - cam
                if abs(d @ ur) < hw and abs(d @ ut) < hh:  # image u ~ radial, v ~ tangential (either sign)
                    return True
            return False

        def offsets(lat):
            """(first row's index, first column's index) once the names are settled, else None. Settled along an
            axis when all of it has been seen (4 rows / 5 columns), or when blank paper was seen past one end:
            then the rest lies past the other end (row A can be too close to the arm to see). Blank means every
            node of that line the camera has looked at shows no ring, and at least two of them (or all, if the
            grid seen so far is one wide), so one ring lost in glare can't decide it."""
            o, a, b, ij = lat
            rows, cols = sorted(set(ij[:, 0])), sorted(set(ij[:, 1]))

            def blank(nodes):
                seen = [xy for xy in (o + i * a + j * b for i, j in nodes) if viewed(xy)]
                return len(seen) >= min(2, len(nodes)) and all(
                    min(np.linalg.norm(xy - q) for q in pts) > 0.3 * PITCH for xy in seen)

            def settle(have, n, line):
                if len(have) == n:
                    return have[0]
                if blank(line(have[-1] + 1)):
                    return have[-1] - (n - 1)
                if blank(line(have[0] - 1)):
                    return have[0]
                return None

            r0 = settle(rows, len(ROWS), lambda i: [(i, j) for j in cols])
            c0 = settle(cols, COLS, lambda j: [(i, j) for i in rows])
            return None if r0 is None or c0 is None else (r0, c0)

        look_here()
        for _ in range(max_looks):
            lat = self._lattice(pts)
            if lat is None:
                self._no_view(self._gray, z, "mapping the sheet", marks=len(pts), scale=self.scale_at(z))
            o, a, b, ij = lat
            rows, cols = sorted(set(ij[:, 0])), sorted(set(ij[:, 1]))
            if len(rows) > len(ROWS) or len(cols) > COLS:
                raise ValueError("found more rows or columns of targets than the sheet has: is something else with "
                                 "rings in view?")
            if offsets(lat) is not None and len(rows) == len(ROWS) and len(cols) == COLS:
                break
            cand = []
            if len(rows) < len(ROWS):
                cand += [(rows[0] - 1, c) for c in cols] + [(rows[-1] + 1, c) for c in cols]
            if len(cols) < COLS:
                cand += [(r, cols[0] - 1) for r in rows] + [(r, cols[-1] + 1) for r in rows]
            cam = self._camera_xy()
            cand = [o + i * a + j * b for i, j in cand]
            cand = [xy for xy in cand if not viewed(xy)]
            cand.sort(key=lambda xy: np.linalg.norm(xy - cam))
            moved = False
            for xy in cand:
                # Straight over it if the arm can; else from further out along the arm, with it off-centre.
                for back in (0.0, 25.0, 40.0):
                    try:
                        q, _zz = self.pose_over(xy + back * radial_basis(xy)[0], z)
                    except OutOfReach:
                        continue
                    self.move_all(q)
                    look_here()
                    moved = True
                    break
                if moved:
                    break
                views.append((xy, radial_basis(xy), 1.0, 1.0))  # can't look there: don't try again
            if not moved:
                if offsets(lat) is not None:
                    break  # settled by blank paper past one end
                break
        lat = self._lattice(pts)
        o, a, b, ij = lat
        rows, cols = sorted(set(ij[:, 0])), sorted(set(ij[:, 1]))
        off = offsets(lat)
        if off is None:
            raise ValueError(f"mapped {len(pts)} targets in {len(rows)} rows and {len(cols)} columns, but couldn't see "
                             "enough of the 4 x 5 grid to name them: is all of the sheet within the camera's reach?")
        self.sheet.points.clear()
        for xy, (i, j) in zip(pts, ij):
            self.sheet.points[label_of(i - off[0], j - off[1])] = [float(xy[0]), float(xy[1])]
        self.sheet.angle_deg = float(np.degrees(np.arctan2(a[1], a[0])))
        self._save_sheet()
        self.report_map("Mapped the sheet", [], target)

    @staticmethod
    def _lattice(pts):
        """Fit the 50 mm lattice to table points: (origin, row step a, column step b, integer indices), with a
        pointing away from the arm and b counter-clockwise around it (a rotated +90 deg). None if no points."""
        if not pts:
            return None
        P = np.array(pts)
        c = P.mean(0)
        out = c / max(np.linalg.norm(c), 1e-9)  # away from the arm, at the sheet
        th = np.arctan2(out[1], out[0])
        if len(P) >= 2:  # the grid's direction from the neighbour vectors, modulo 90 deg
            d = (P[None] - P[:, None]).reshape(-1, 2)
            n = np.linalg.norm(d, axis=1)
            d = d[(n > 0.7 * PITCH) & (n < 1.3 * PITCH)]
            if len(d):
                ang = np.arctan2(d[:, 1], d[:, 0])
                m = np.angle(np.mean(np.exp(4j * ang))) / 4  # one of the 4 axis directions
                k = np.round((th - m) / (np.pi / 2))     # the one nearest "away from the arm"
                th = m + k * np.pi / 2
        a = PITCH * np.array([np.cos(th), np.sin(th)])
        b = np.array([-a[1], a[0]])
        L = np.column_stack([a, b])
        o = P[0]
        for _ in range(2):
            ij = np.rint(np.linalg.solve(L, (P - o).T).T).astype(int)
            o = np.mean(P - ij @ L.T, axis=0)
        return o, a, b, ij

    def _go_and_centre(self, label: str, txy, taught: bool) -> Result:
        # One move of the whole arm to the pose with the camera straight over it, at the focus height if the
        # arm reaches that there, else the nearest height it can (lower reaches closer to the base).
        try:
            q, zz = self.pose_over(txy, self.refine_z)
        except OutOfReach as e:
            raise ValueError(f"{label}: {e}") from None
        self.report(phase=f"Moving over {label}", marks=[], labelled=None, target=label, size=None)
        self.motion("coarse")  # the one big move over the target: at the set speed
        self.move_all(q)
        try:
            try:
                err = self.centre_over(label, txy, zz, tol_px=self.tol_px)
            except ValueError as e:
                if taught and "lost sight" in str(e):
                    raise ValueError(f"no target where the sheet map puts {label}: if the sheet has moved, "
                                     "press Forget sheet position and Find again (it maps the sheet afresh)") from None
                raise
        except OutOfReach as e:
            raise ValueError(f"{label}: {e}") from None
        finally:
            if self.survey is not None:
                self.J = self.survey[2]  # the survey pose's J, for the next search
        px = np.sqrt(abs(np.linalg.det(self.Jc_at(zz))))
        self.last = (label, self.last_txy)
        self.last_centred = (label, self.tool().copy())
        if err <= 2 * self.tol_px and label in self.sheet.points:
            self.sheet.points[label] = [float(v) for v in self.last_txy]  # measured close up: better than the map's
        self._save_sheet()  # keeps the measured image scales (and the map) for the next session
        t = self.tool()
        return Result(label, tuple(float(v) for v in t), err, err / px, self.moves, err <= 2 * self.tol_px + 1e-9)

    # ------------------------------------------------------------- teaching the sheet's position
    def teach(self, actual: str) -> tuple[str, str | None, np.ndarray]:
        """The user says the camera is over target `actual`. Measure the ring nearest the image centre (the
        arm may have been moved by hand since), and add it to the sheet map. Returns (actual, what the finder
        believed was there, table xy)."""
        actual = label_of(*parse_label(actual))
        if self.cam_J is None:
            raise ValueError("find a target first, so the camera's image motion is known")
        z = float(self.tool()[2])
        marks, _l, centre, _s = self.look(z, f"Checking which target is under the camera", actual,
                                          label_view=False)
        spacing = PITCH * np.sqrt(abs(np.linalg.det(self.Jc_at(z))))
        hit = self.nearest(marks, centre, 0.3 * spacing)
        if hit is None:
            raise ValueError("there's no target near the middle of the image: put the camera over one first")
        self.report_target((hit.u, hit.v))
        txy = self.target_xy((hit.u, hit.v), z)
        believed = None
        if self.sheet.model() is not None:
            believed = self.sheet.label_near(txy)
        elif self.last is not None and np.linalg.norm(np.asarray(self.last[1]) - txy) < 0.3 * PITCH:
            believed = self.last[0]
        self.dropped = self.sheet.confirm(actual, txy,
                                          self.angle_deg if self.angle_deg is not None else self.sheet.angle_deg)
        if self.sheet.model() is None:
            del self.sheet.points[actual]
            raise ValueError("can't tell which way the sheet's rows run yet: use Find and centre once first")
        self._save_sheet()
        self._log("correction", self.grab(), z, target=actual, believed=believed, table_xy=txy.tolist())
        return actual, believed, txy

    def forget_sheet(self) -> None:
        """The sheet has moved: drop its taught position (the camera's image motion is kept)."""
        self.sheet.points.clear()
        self.sheet.angle_deg = None
        self.survey = None  # the next search surveys afresh
        self._save_sheet()

    def _save_sheet(self) -> None:
        if self.sheet_file:
            self.sheet.save(self.sheet_file)

    def _no_view(self, gray, z: float, where: str, **meta) -> None:
        """Raise "no targets in view", keeping the frame (data/finder_log/*_noview.png) to see why."""
        self._log("noview", gray, z, where=where, **meta)
        raise ValueError(f"No targets in view ({where}, tool z {z:.0f}). Move the camera over the sheet (Go to a "
                         "saved position, or Move) and try again. The camera's view is saved in data/finder_log.")

    def _log(self, kind: str, gray, z: float, **meta) -> None:
        """Keep the real camera view and what was made of it, for tuning the recognition later."""
        if self.log_dir is None:
            return
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            stem = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}_{kind}"
            cv2.imwrite(str(self.log_dir / f"{stem}.png"), gray)
            meta.update(kind=kind, tool=[float(v) for v in self.tool()], z=z,
                        J=None if self.J is None else np.asarray(self.J).tolist(),
                        camera_J=None if self.cam_J is None else self.Jc_at(z).tolist())
            (self.log_dir / f"{stem}.json").write_text(json.dumps(meta, indent=1, default=float))
        except Exception:  # logging must never stop the arm's work
            pass

    # ------------------------------------------------------------- the cup, not the camera
    def calibrate_offset(self, cup_xy) -> tuple[np.ndarray, np.ndarray]:
        """The user has put the cup tip exactly on the target the camera last centred on (`last_centred`):
        that measures the camera's offset from the cup. With the camera centred from tool pose P1, the target
        is at T = P1 + c(P1) + rel (rel: the tiny leftover centring error, already in last_txy); with the cup on
        it, T = cup. So c = cup - last_txy + c_old, in the radial / tangential basis at P1.

        The sheet map's positions came through the old offset, so each is moved by the change, turned to its
        own place around the base. Returns (old, new) offsets."""
        if self.last_centred is None or self.last_txy is None:
            raise ValueError("Find and centre a target with the camera first")
        _label, p1 = self.last_centred
        ur, ut = radial_basis(p1[:2])
        c_old = self.offset.copy()
        cw = np.asarray(cup_xy, float)[:2] - self.last_txy + self.cam_offset_at(p1[:2])
        c_new = np.array([cw @ ur, cw @ ut])
        if not 20.0 <= c_new[0] <= 80.0 or abs(c_new[1]) > 25.0 or np.linalg.norm(c_new - c_old) > 15.0:
            raise ValueError(f"that would put the camera {c_new[0]:.1f} mm out and {c_new[1]:.1f} mm to the side of "
                             f"the cup (was {c_old[0]:.1f} / {c_old[1]:.1f}): is the cup really on the target the camera "
                             "last centred on?")
        d = c_new - c_old
        for lab, xy in self.sheet.points.items():
            u, t = radial_basis(np.asarray(xy))
            self.sheet.points[lab] = [float(v) for v in np.asarray(xy) + d[0] * u + d[1] * t]
        self.last_txy = self.last_txy + d[0] * ur + d[1] * ut
        self.offset = c_new
        self.sheet.camera_offset = [float(v) for v in c_new]
        self._save_sheet()
        return c_old, c_new

    # ------------------------------------------------------------- custom targets (vision/custom_targets.py)
    def _need_camera_model(self) -> None:
        if self.cam_J is None:
            raise ValueError("the camera isn't calibrated yet: run the calibration (Jobs tab) or a Find and centre "
                             "on the sheet once, so the arm knows how the image moves")

    def _frame(self, phase: str, target: str | None):
        self.check()
        gray = self.grab()
        h, w = gray.shape
        self._gray = gray
        self.centre = np.array([(w - 1) / 2, (h - 1) / 2])
        self._last = (phase, [], target, (w, h))
        return gray

    def centre_on_pixel(self, u: float, v: float) -> np.ndarray:
        """Put the camera over what is at pixel (u, v) of the current view (one move: click again to refine).
        For teaching custom targets: click the mark in the camera picture."""
        self._need_camera_model()
        gray = self._frame("Centring on the clicked point", None)
        z = float(self.tool()[2])
        h, w = gray.shape
        if not (0 <= u <= w - 1 and 0 <= v <= h - 1):
            raise ValueError("that point is outside the camera picture")
        txy = self.target_xy((u, v), z)
        q, _z = self.pose_over(txy, z, any_height=False)
        far = np.hypot(u - self.centre[0], v - self.centre[1]) > 8.0
        self.motion("coarse" if far else "fine")
        if far:
            self.move_all(q)
        else:
            self.approach(q, z)
        return txy

    # ------------------------------------------------------------- vial lids
    def find_lid(self, color: str, near_xy, lid_z: float, max_dist: float, near_name: str = "the target",
                 tol_px: float = 1.0, max_iter: int = 10) -> tuple[np.ndarray, float, float]:
        """Centre the camera on the `color` vial lid nearest table point `near_xy` (within `max_dist` mm), its top
        at height `lid_z`. Starts from where the camera is (usually just centred on the reference target); if
        no such lid is in view, looks again from survey height. Returns (lid xy, error px, error mm).

        Lid tops stand well above the table, nearer the camera: a pixel there is a smaller step on the lid's
        plane than on the table's. The camera model is for the table, so the lid plane is seen as the table
        would be with the tool lid_z lower (scale_at / Jc_at / target_xy at z - lid_z).

        Once a lid is chosen, it's followed by its picture, not its colour (user, 2026-12-14: the arm kept
        "losing sight" of lids while moving to them). Auto exposure changes with what's in view (a grey cap
        over the white sheet went white over the dark mat), and the first move can land well off (the
        camera looks across, not straight down), so after each move the lid's last picture is matched over
        most of the frame (normalised correlation shrugs off exposure), its centre refined on the cap's circle
        edge, and the colour detector is only the fallback."""
        from ccit_uarm.vision import vial_lids
        from ccit_uarm.vision.vial_lids import circles, find_lids, refine_circle
        learner = vial_lids.LEARNER
        k = learner.gain if learner is not None else 1.0  # learned image motion / the model's

        def lid_at(px, z):
            """The lid's table xy from its pixel, the camera model's step corrected by the learned gain."""
            cam = self._camera_xy()
            return cam + (self.target_xy(px, z - lid_z) - cam) / k

        self._need_camera_model()
        if self.grab_color is None:
            raise ValueError("finding lids needs the camera's colour picture")
        near_xy = np.asarray(near_xy, float)

        def look(phase):
            self.check()
            bgr = self.grab_color()
            h, w = bgr.shape[:2]
            self.centre = np.array([(w - 1) / 2, (h - 1) / 2])
            z = float(self.tool()[2])
            lids = find_lids(bgr, color, self.scale_at(z - lid_z))
            self._last = (phase, lids, f"{color} lid", (w, h))
            self.report(phase=phase, marks=lids, labelled=None, target=f"{color} lid", size=(w, h))
            return bgr, z, lids

        def nearest(bgr, z, lids):
            got = [(float(np.hypot(*(self.target_xy(l.px, z - lid_z) - near_xy))), l) for l in lids]
            got = [g for g in got if g[0] <= max_dist]
            return min(got, key=lambda g: g[0]) if got else None

        bgr, z, lids = look(f"Looking for a {color} lid near {near_name}")
        best = nearest(bgr, z, lids)
        if best is None:  # not in this view: a wider one from higher up, over the reference target
            try:
                q, _z = self.pose_over(near_xy, self.survey_z)
                self.motion("coarse")
                self.move_all(q)
                bgr, z, lids = look(f"Looking for a {color} lid near {near_name} (wider view)")
                best = nearest(bgr, z, lids)
            except OutOfReach:
                pass
        if best is None:
            self._log("nolid", bgr, z, color=color, near=near_xy.tolist(), lids=len(lids))
            raise ValueError(f"no {color} lid within {max_dist:g} mm of {near_name}" + (
                f" ({len(lids)} farther away)" if lids else "") + ". The camera's view is saved in data/finder_log.")
        lid_xy = lid_at(best[1].px, z)
        diam = best[1].diam_px
        first_px, first_z = best[1].px.copy(), z  # to learn the motion gain from the first move
        tmpl = self._lid_patch(bgr, best[1].px, diam)
        # Centre from refine_z (the lens's focus), or the step's floor; never closer than 25 mm above the lids.
        zs = max(self.floor(self.refine_z) if self.min_z is None else self.floor(z), lid_z + 25.0)
        err, learned = np.inf, False
        for _k in range(max_iter):
            try:
                q, zs = self.pose_over(lid_xy, zs, any_height=False)
            except OutOfReach:
                q, zs = self.pose_over(lid_xy, zs)
            if err < 8.0:
                self.motion("fine")
                self.approach(q, zs)
            else:
                self.motion("coarse")
                self.move_all(q)
            z_was = z
            bgr, z, lids = look(f"Centring on the {color} lid" + (" (fine)" if err < 8.0 else ""))
            if abs(z - z_was) > 1.0:  # looking from another height (the first look was from higher up): the lid
                f = self.scale_at(z - lid_z) / self.scale_at(z_was - lid_z)  # looks this much bigger / smaller
                diam *= f
                th, tw = (max(9, int(round(n * f)) | 1) for n in tmpl.shape)
                tmpl = cv2.resize(tmpl, (tw, th), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
            expect = self.predict_px(lid_xy, z - lid_z)
            px = self._track_lid(bgr, tmpl, expect, diam, lids, circles)
            if px is not None:  # sub-pixel, on the lid's rim
                px = np.array(refine_circle(bgr, px[0], px[1], diam / 2)[:2])
            if px is None:
                self._log("nolid", bgr, z, color=color, expect=expect.tolist(), lids=len(lids))
                raise ValueError(f"lost sight of the {color} lid while centring on it (the view is saved in "
                                 "data/finder_log)")
            near_lids = [l for l in lids if np.hypot(*(l.px - px)) < 0.5 * diam]
            if near_lids:
                diam = 0.5 * diam + 0.5 * near_lids[0].diam_px
            tmpl = self._lid_patch(bgr, px, diam)  # its look from here on (exposure, view angle drift)
            self.report_target(px)
            if learner is not None and first_px is not None:
                if abs(z - first_z) < 1.0:  # same height: the move meant the lid to go to the centre
                    learner.learn_gain((self.centre - first_px) / k, px - first_px)  # model-predicted vs seen
                first_px = None
            err = float(np.hypot(*(px - self.centre)))
            lid_xy = lid_at(px, z)
            if err <= 2.0 and learner is not None and not learned:
                learner.learn_lid(color, bgr, px, diam)  # a lid it centred on: learn its look (once per run)
                learned = True
            if err <= tol_px:
                break
        self.last_txy = lid_xy
        if learner is not None:
            learner.save()
        return lid_xy, err, err / self.scale_at(z - lid_z)

    # ------------------------------------------------------------- sweeping a path to spot a target
    def sweep(self, waypoints, spot, step_mm: float = 40.0, what: str = "the target"):
        """Move along saved joint poses `waypoints` (joint-space legs, cut into steps of at most `step_mm` of
        tool travel), looking at every stop: `spot(phase)` returns something once it sees what it's after,
        and the sweep stops there and returns it (None: the path ended without seeing it). For targets that
        aren't where the arm expects them (a moved tape, a sheet not in the first view, vials put down
        anywhere): the user sets where to look (user, 2026-12-14)."""
        r = self.r
        if not waypoints:
            raise ValueError("the sweep's path has no positions")
        self.motion("coarse")
        q_now = None
        for i, q1 in enumerate(np.asarray(w, float) for w in waypoints):
            if q_now is None:
                legs = [q1]  # the first position: straight there
            else:
                p0 = self._fk_tool(q_now)
                p1 = self._fk_tool(q1)
                n = max(1, int(np.ceil(np.linalg.norm(p1 - p0) / step_mm)))
                legs = [q_now + (q1 - q_now) * (k / n) for k in range(1, n + 1)]
            for k, q in enumerate(legs):
                self.check()
                self.move_all(q)
                found = spot(f"Sweeping for {what}: position {i + 1}/{len(waypoints)}"
                             + (f", step {k + 1}/{len(legs)}" if len(legs) > 1 else ""))
                if found is not None:
                    return found
            q_now = q1
        return None

    def spot_custom(self, t, patch, phase: str, min_score: float = 0.6):
        """Taught target `t` anywhere in this view: its table xy, or None. (Stricter than centring's 0.55:
        a sweep looks at many views, and a wrong match would send the arm after it.)"""
        from ccit_uarm.vision.custom_targets import match

        self._need_camera_model()
        gray = self._frame(phase, t.name)
        z = float(self.tool()[2])
        k = self.scale_at(z) / (t.px_per_mm if t.px_per_mm > 0 else self.scale_at(float(t.z)))
        if abs(k - 1.0) > 0.03:
            h, w = (max(15, int(round(n * k)) | 1) for n in patch.shape)
            patch = cv2.resize(patch, (w, h), interpolation=cv2.INTER_AREA)
        h, w = gray.shape
        m = match(gray, patch, self.centre, float(max(w, h)))
        if m is None or m[1] < min_score:
            return None
        self.report_target(m[0])
        return self.target_xy(m[0], z)

    def spot_rings(self, phase: str) -> bool:
        """Any calibration-sheet ring in this view (measured, not just a template's guess)."""
        self.check()
        gray = self.grab()
        h, w = gray.shape
        self.centre = np.array([(w - 1) / 2, (h - 1) / 2])
        try:
            s0 = crosshair.best_scale(gray)
            marks = crosshair.find_multi(gray, np.arange(0.85, 1.2, 0.05) * s0)
        except Exception:  # noqa: BLE001 (nothing ring-like at all)
            marks = []
        self.report(phase=phase, marks=marks, labelled=None, target=None, size=(w, h))
        im = crosshair.ink(gray) if marks else None
        return any(crosshair.refine(gray, m, _ink=im) is not None for m in marks[:4])

    def spot_lid(self, color: str, lid_z: float, phase: str):
        """The `color` lid nearest the image centre in this view: its table xy, or None."""
        from ccit_uarm.vision.vial_lids import find_lids

        self._need_camera_model()
        bgr = self.grab_color()
        h, w = bgr.shape[:2]
        self.centre = np.array([(w - 1) / 2, (h - 1) / 2])
        z = float(self.tool()[2])
        lids = find_lids(bgr, color, self.scale_at(z - lid_z))
        self.report(phase=phase, marks=lids, labelled=None, target=f"{color} lid", size=(w, h))
        if not lids:
            return None
        lid = min(lids, key=lambda l: float(np.hypot(*(l.px - self.centre))))
        return self.target_xy(lid.px, z - lid_z)

    @staticmethod
    def _lid_patch(bgr, px, diam):
        """Grayscale picture of the lid and a little around it (its rim's contrast is what matches)."""
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        h, w = g.shape
        half = int(round(0.7 * diam))
        u, v = int(round(px[0])), int(round(px[1]))
        half = max(6, min(half, u, v, w - 1 - u, h - 1 - v))  # a lid near the edge: a smaller patch
        return g[v - half:v + half + 1, u - half:u + half + 1].copy()

    @staticmethod
    def _track_lid(bgr, tmpl, expect, diam, lids, circles_fn, min_score: float = 0.45, sure_score: float = 0.7):
        """The lid in a new frame (None: not found). Its last picture is matched over the whole frame, preferring
        peaks near where it should be (the move can land far off); a lid-sized circle edge at the peak gives the
        centre. Without one, only a strong match counts. Then the lid-sized circle nearest `expect`, then the
        colour detection nearest it (auto exposure can turn the picture, and so the match, poor)."""
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        h, w = g.shape
        th, tw = tmpl.shape
        cs = [np.array(c[:2]) for c in circles_fn(bgr, 0.35 * diam, 0.65 * diam)]
        if th < h and tw < w:
            res = cv2.matchTemplate(g, tmpl, cv2.TM_CCOEFF_NORMED)
            yy, xx = np.mgrid[0:res.shape[0], 0:res.shape[1]]
            d = np.hypot(xx + tw // 2 - expect[0], yy + th // 2 - expect[1])
            j = np.unravel_index(int(np.argmax(res - 0.15 * (d / (0.5 * w)) ** 2)), res.shape)
            peak = np.array([j[1] + tw // 2, j[0] + th // 2], float)
            if res[j] >= min_score:
                at = [c for c in cs if np.hypot(*(c - peak)) < 0.3 * diam]
                if at:
                    return min(at, key=lambda c: float(np.hypot(*(c - peak))))
                near = [l.px for l in lids if np.hypot(*(l.px - peak)) < 0.3 * diam]
                if near:
                    return near[0]
                if res[j] >= sure_score:
                    return peak
        for cands in (cs, [l.px for l in lids]):
            cands = [c for c in cands if np.hypot(*(c - expect)) < 0.45 * w]
            if cands:
                return min(cands, key=lambda c: float(np.hypot(*(c - expect))))
        return None

    def find_custom(self, t, patch, tol_px: float = 0.5, max_iter: int = 12, start_xy=None) -> tuple[np.ndarray, float, float]:
        """Centre the camera on custom target `t` (its taught picture `patch`): go over its taught table point
        at its taught height (the set speed), find the picture in the view, and correct with small, gentle moves
        until it's within `tol_px` of the crosshair (twice that after 5 tries, as in centre_over). Returns
        (the target's table point, error px, error mm). The picture must match at least 0.55 (normalised
        correlation): a tape moved more than ~2 cm, or covered, says so instead of centring on something else."""
        from ccit_uarm.vision.custom_targets import match

        self._need_camera_model()
        z = self.floor(t.z)
        txy = np.asarray(t.xy if start_xy is None else start_xy, float)  # start_xy: where a sweep spotted it
        # The picture's scale here vs when taught (higher up, another tool's camera mount): resize it to match.
        k = self.scale_at(z) / (t.px_per_mm if t.px_per_mm > 0 else self.scale_at(float(t.z)))
        if abs(k - 1.0) > 0.03:
            h, w = (max(15, int(round(n * k)) | 1) for n in patch.shape)
            patch = cv2.resize(patch, (w, h), interpolation=cv2.INTER_AREA)
        try:
            q, _z = self.pose_over(txy, z, any_height=False)
        except OutOfReach as e:
            raise ValueError(f"{t.name}: {e}") from None
        self.motion("coarse")
        self.move_all(q)
        err, n_fine, best = np.inf, 0, 0.0
        s = self.scale_at(z)
        for k in range(max_iter):
            fine = err < 8.0
            expect = self.predict_px(txy, z)
            radius = (22.0 if k == 0 else 8.0 if fine else 12.0) * s  # mm of slack, in pixels
            p = prev = None
            for _ in range(4 if fine else 1):  # fine: until two settled frames agree
                gray = self._frame(f"Centring on {t.name}" + (" (fine)" if fine else ""), t.name)
                m = match(gray, patch, expect if prev is None else prev, radius if prev is None else 4.0)
                if m is None or m[1] < 0.55:
                    best = max(best, m[1] if m else 0.0)
                    p = None
                    break
                p = m[0]
                if not fine or (prev is not None and np.hypot(*(p - prev)) < 0.25):
                    if prev is not None:
                        p = 0.5 * (p + prev)
                    break
                prev = p
            if p is None:
                raise ValueError(f"can't see {t.name} where it was taught (best match {best:.2f} of 1): has the tape "
                                 "moved more than about 2 cm, or is it covered? Teach it again if it was moved.")
            self.report_target(p)
            n_fine += fine
            err = float(np.hypot(*(p - self.centre)))
            txy = self.target_xy(p, z)
            if err <= tol_px or (n_fine >= 5 and err <= 2 * tol_px):
                break
            q, _z = self.pose_over(txy, z, any_height=False)
            if err < 8.0:
                self.motion("fine")
                self.approach(q, z)
            else:
                self.motion("coarse")
                self.move_all(q)
        self.last_txy = txy
        return txy, err, err / s
