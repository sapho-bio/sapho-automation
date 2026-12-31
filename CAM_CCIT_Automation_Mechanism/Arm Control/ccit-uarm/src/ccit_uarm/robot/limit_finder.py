"""Measure the arm's real joint envelope by creeping each joint until it stalls.

Every move here goes through `HardwareRobot.creep_joint` (slow, encoder-watched, aborted at a
stall), and every sweep is cut short where the tool would come within `table_margin` mm of the
table, so the arm can bump its own stops but not the table. Used by scripts/measure_limits.py.
"""

import dataclasses
from collections.abc import Callable

import numpy as np

from ccit_uarm.hw.limits import JointEnvelope, Row
from ccit_uarm.hw.frame import firmware_reach_slack
from ccit_uarm.kinematics import Unreachable, check_joint_limits, fk

BASE, LOWER, UPPER = 0, 1, 2


class LimitFinder:
    def __init__(self, robot, speed: float = 4.0, table_margin: float = 30.0, backoff: float = 3.0,
                 search: dict | None = None, report: Callable[[str], None] = print, **creep_kw):
        self.r = robot
        self.speed = speed
        self.table_margin = table_margin
        self.backoff = backoff  # deg to step back off a stop before the next move
        # Search only inside the firmware's own limits (less `fw_margin`): beyond them its encoder readings
        # are clamped and G2202 breaks (see HardwareRobot.creep_joint), and its G0 won't go there anyway.
        self.fw_margin = 0.5
        geo = robot.geo
        box = [np.rad2deg(lim) for lim in (geo.base_limits, geo.lower_limits, geo.upper_limits)]
        self.search = search or {j: (lo + self.fw_margin, hi - self.fw_margin) for j, (lo, hi) in enumerate(box)}
        self.report = report
        self.creep_kw = creep_kw  # passed to creep_joint (window, startup, stop)

    # ------------------------------------------------------------- geometry
    def tool_z(self, q) -> float:
        """Our-frame tool height for joints (yaw, a, b) deg."""
        return float(self.r.from_firmware(fk(self.r.geo, np.deg2rad(q)))[2])

    def fw_ok(self, q) -> bool:
        """Joints q (deg) are inside the firmware's limits (incl. the elbow interior), with most of fw_margin
        to spare. Not all of it: a pose put exactly at a search bound reads back a hair outside it (P2220 is
        rounded to 0.01 mm)."""
        m = np.deg2rad(0.6 * self.fw_margin)
        g = self.r.geo
        shrunk = dataclasses.replace(g, **{k: (getattr(g, k)[0] + m, getattr(g, k)[1] - m) for k in
                                           ("base_limits", "lower_limits", "upper_limits", "interior_limits")})
        try:
            check_joint_limits(shrunk, np.deg2rad(q))
        except Unreachable:
            return False
        return firmware_reach_slack(fk(g, np.deg2rad(q)), g) >= 2.0  # its height-dependent minimum reach

    def table_guard(self, q, i: int, target: float, step: float = 0.5) -> tuple[float, str]:
        """How far joint i may go toward `target`: until the tool would come within table_margin of the
        table ("table") or the pose would leave the firmware's limits ("firmware"); else ("end")."""
        floor = self.r.z_floor + self.table_margin
        if abs(target - q[i]) < 1e-6:
            return target, "end"
        p = np.array(q, float)
        last = q[i]
        for v in np.arange(q[i], target, step * np.sign(target - q[i]))[1:].tolist() + [target]:
            p[i] = v
            if self.tool_z(p) < floor:
                return last, "table"
            if not self.fw_ok(p):
                return last, "firmware"
            last = v
        return target, "end"

    # ------------------------------------------------------------- moves
    def joints(self) -> np.ndarray:
        return self.r.get_joints()

    def go(self, i: int, target: float) -> tuple[float, str]:
        """Creep joint i toward target. Returns (where it ended, why): stall / table / firmware / end."""
        q = self.r.commanded_joints()
        guarded, why = self.table_guard(q, i, target)
        end, stalled = self.r.creep_joint(i, guarded, speed=self.speed, **self.creep_kw)
        return end, "stall" if stalled else why

    def back_off(self, i: int, stop: float, toward: float) -> None:
        """Step joint i a few degrees off a stop, toward `toward`."""
        self.go(i, stop + self.backoff * np.sign(toward - stop))

    def sweep(self, i: int) -> tuple[float, str, float, str]:
        """Joint i's (lo, why_lo, hi, why_hi) with the other joints where they are; ends in the middle."""
        start = self.joints()[i]
        lo, why_lo = self.go(i, self.search[i][0])
        why_lo = "firmware" if why_lo == "end" else why_lo  # the search bounds are the firmware's limits
        if why_lo == "stall":
            self.back_off(i, lo, start)
        self.go(i, start)
        hi, why_hi = self.go(i, self.search[i][1])
        why_hi = "firmware" if why_hi == "end" else why_hi
        if why_hi == "stall":
            self.back_off(i, hi, start)
        self.go(i, 0.5 * (lo + hi))
        return lo, why_lo, hi, why_hi

    def position_for(self, i: int, at: float, tries: int = 3, spacing: float = 15.0) -> bool:
        """Put the *other* arm joint at `at` deg, choosing joint i's value so the elbow stays clear of its
        firmware limits and the tool stays above the table guard. Candidates go from the middle of that
        safe set outward; if a joint stalls on the way, it backs off and tries the next (up to `tries`,
        `spacing` deg apart). False if none works (logged)."""
        other = UPPER if i == LOWER else LOWER
        names = ("base", "shoulder", "elbow")
        at = float(np.clip(at, *self.search[other]))  # e.g. elbow 0 -> 0.5, just inside the firmware's limit
        floor = self.r.z_floor + self.table_margin + 10.0
        valid = []
        for v in np.arange(0.0, 131.0, 1.0):
            p = self.joints()
            p[i], p[other] = v, at
            if 15.0 <= 180.0 - p[LOWER] - p[UPPER] <= 146.0 and self.tool_z(p) >= floor and self.fw_ok(p):
                valid.append(float(v))
        if not valid:
            self.report(f"   skip: no pose keeps the tool {self.table_margin + 10:g} mm above the table "
                        f"with the {names[other]} at {at:g} deg")
            return False
        mid = 0.5 * (valid[0] + valid[-1])
        candidates = []
        for v in sorted(valid, key=lambda v: abs(v - mid)):
            if all(abs(v - c) >= spacing for c in candidates):
                candidates.append(v)
            if len(candidates) == tries:
                break
        for v in candidates:
            q = self.joints()
            order = ((i, v), (other, at)) if self._safer_first(q, i, v) else ((other, at), (i, v))
            for j, target in order:
                end, why = self.go(j, target)
                if abs(end - target) > 1.0:
                    self.report(f"   {names[j]} stopped at {end:.1f} deg on the way to {target:.1f} ({why})")
                    if why == "stall":
                        self.back_off(j, end, q[j])
                    break
            else:
                return True
        self.report(f"   skip: could not reach the {names[other]} at {at:g} deg")
        return False

    def _safer_first(self, q, i: int, v: float) -> bool:
        """Move joint i first if that intermediate pose keeps the tool higher than the alternative."""
        p1 = q.copy()
        p1[i] = v
        return self.tool_z(p1) >= self.tool_z(q)

    # ------------------------------------------------------------- the survey
    def measure(self, upper_grid, lower_grid, base: bool = True,
                on_progress: Callable[[JointEnvelope], None] | None = None) -> JointEnvelope:
        """The survey. `on_progress(env)` is called after every sweep, so a caller can save as it goes."""
        env = JointEnvelope(meta={"speed_deg_s": self.speed, "table_margin_mm": self.table_margin,
                                  "arm": dict(getattr(self.r, "info", {}))})
        progress = on_progress or (lambda _e: None)
        if base:
            self.report("base:")
            lo, why_lo, hi, why_hi = self.sweep(BASE)
            self.go(BASE, 0.0)
            env.base = (lo, hi)
            self.report(f"   {lo:.1f} ({why_lo}) to {hi:.1f} ({why_hi}) deg")
            progress(env)
        for name, i, at_joint, grid, rows in (("shoulder", LOWER, "elbow", upper_grid, env.lower_at_upper),
                                              ("elbow", UPPER, "shoulder", lower_grid, env.upper_at_lower)):
            for at in grid:
                self.report(f"{name} with {at_joint} at {at:g} deg:")
                if not self.position_for(i, at):
                    continue
                lo, why_lo, hi, why_hi = self.sweep(i)
                at_real = self.joints()[UPPER if i == LOWER else LOWER]
                rows.append(Row(at=float(at_real), lo=float(lo), hi=float(hi), why_lo=why_lo, why_hi=why_hi))
                self.report(f"   {lo:.1f} ({why_lo}) to {hi:.1f} ({why_hi}) deg")
                progress(env)
        return env
