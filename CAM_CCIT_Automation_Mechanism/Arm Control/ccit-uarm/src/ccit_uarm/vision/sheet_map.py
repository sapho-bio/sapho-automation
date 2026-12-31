"""Where the calibration sheet lies on the table, taught by the user's corrections in the UI.

Naming rings from the grid layout alone (vision/sheet.py) can be off by a row or a column when only part of
the sheet is in view. Once the user has said which target the camera is really over ("this is B3"), the
sheet's place on the table is known, and every target's table position follows from the 50 mm grid: the
finder then goes straight there and never has to name rings again.

One confirmed target fixes the position; the grid's direction comes from the survey (where the rows run in
the image). Two or more fix the direction too, by fitting the printed 50 mm grid (its spacing fixed, so a
wrongly named target shows up as a misfit and is dropped instead of stretching the grid). Three or more that
aren't in a line also settle which way the columns run, in case the sheet is not the way the layout assumes.
Saved in config/sheet_map.yaml, along with the camera's measured image motion (so a new session needs no
probe moves). Forget it when the sheet or the camera is moved.
"""

from dataclasses import dataclass, field

import numpy as np
import yaml

from ccit_uarm import config
from ccit_uarm.vision.sheet import COLS, PITCH, ROWS, label_of, parse_label

MAP_FILE = config.CONFIG_DIR / "sheet_map.yaml"


def _rot90(v: np.ndarray) -> np.ndarray:
    return np.array([-v[1], v[0]])


@dataclass
class SheetMap:
    points: dict = field(default_factory=dict)  # label -> table xy (mm), each confirmed by the user
    angle_deg: float | None = None  # direction rows A -> D run on the table, from the survey
    camera_J: list | None = None    # image px per mm of camera motion (radial / tangential) ...
    camera_J_z: float | None = None  # ... at this tool height
    scale_samples: list = field(default_factory=list)  # [tool z, measured px/mm] from the printed rings
    k1: float | None = None  # the lens's barrel distortion, measured from the rings (TargetFinder.undistort)
    camera_offset: list | None = None  # camera centre - cup tip, radial / tangential mm, as calibrated in the UI

    # ------------------------------------------------------------- fit
    def _fit(self, flip: bool):
        """Best rotation + shift of the printed 50 mm grid onto the confirmed points (2-D Kabsch; the spacing
        is fixed, so a wrongly named point can't be absorbed by stretching the grid). Returns (A1's xy, row
        step, rms)."""
        sgn = -1.0 if flip else 1.0
        g = np.array([[r * PITCH, 0.0] for r, _c in self._cells()]) + \
            np.array([[0.0, sgn * c * PITCH] for _r, c in self._cells()])  # (along rows, along columns)
        xy = np.array(list(self.points.values()), float)
        gc, xc = g - g.mean(0), xy - xy.mean(0)
        th = np.arctan2(np.sum(gc[:, 0] * xc[:, 1] - gc[:, 1] * xc[:, 0]), np.sum(gc * xc))
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        o = xy.mean(0) - R @ g.mean(0)
        res = xy - (o + g @ R.T)
        return o, PITCH * np.array([np.cos(th), np.sin(th)]), float(np.sqrt(np.mean(np.sum(res ** 2, 1))))

    def _cells(self) -> np.ndarray:
        return np.array([parse_label(lab) for lab in self.points], float)

    def model(self):
        """(origin = A1's xy, row step s, columns = rot90(s) or -rot90(s)), or None if nothing is known."""
        if not self.points:
            return None
        cells = self._cells()
        if len(self.points) == 1:
            if self.angle_deg is None:
                return None
            th = np.deg2rad(self.angle_deg)
            s = PITCH * np.array([np.cos(th), np.sin(th)])
            lab, xy = next(iter(self.points.items()))
            r, c = parse_label(lab)
            return np.asarray(xy) - r * s - c * _rot90(s), s, 1.0
        flip = False
        if np.linalg.matrix_rank(cells - cells[0]) == 2:  # not in a line: handedness is measurable
            e0, e1 = self._fit(False)[2], self._fit(True)[2]
            flip = e1 < 0.5 * e0
        o, s, _e = self._fit(flip)
        return o, s, -1.0 if flip else 1.0

    def xy_of(self, label: str) -> np.ndarray | None:
        m = self.model()
        if m is None:
            return None
        o, s, sgn = m
        r, c = parse_label(label)
        return o + r * s + c * sgn * _rot90(s)

    def residual(self) -> float | None:
        """Largest distance (mm) of a confirmed point from the fitted grid: a few mm or more means a bad correction."""
        if len(self.points) < 2:
            return None
        return max(np.linalg.norm(self.xy_of(lab) - np.asarray(xy)) for lab, xy in self.points.items())

    def label_near(self, xy, radius: float = 0.3 * PITCH) -> str | None:
        """The target the map puts within `radius` of table point xy."""
        best = None
        for r in range(len(ROWS)):
            for c in range(COLS):
                lab = label_of(r, c)
                d = np.linalg.norm(self.xy_of(lab) - np.asarray(xy))
                if d <= radius and (best is None or d < best[0]):
                    best = (d, lab)
        return None if best is None else best[1]

    # ------------------------------------------------------------- teach
    def confirm(self, label: str, xy, angle_deg: float | None = None) -> list:
        """The camera is over `label`, at table point xy. If the map had another name here, every point is
        renamed by that shift; older points that still disagree (a name that no longer fits the grid) are
        dropped: the newest word wins. Returns the dropped labels."""
        label = label_of(*parse_label(label))
        xy = np.asarray(xy, float)
        if angle_deg is not None and self.angle_deg is None:
            self.angle_deg = float(angle_deg)
        # The map puts another name here: the whole grid was named off by some rows / columns (a partial view
        # can be). Rename every point by that shift, so one correction fixes all of them.
        if self.model() is not None:
            here = self.label_near(xy)
            if here is not None and here != label:
                (r1, c1), (r0, c0) = parse_label(label), parse_label(here)
                moved = {}
                for lab, p in self.points.items():
                    r, c = parse_label(lab)
                    r, c = r + r1 - r0, c + c1 - c0
                    if 0 <= r < len(ROWS) and 0 <= c < COLS:
                        moved[label_of(r, c)] = p
                self.points = moved
        for lab in list(self.points):
            if lab == label or np.linalg.norm(np.asarray(self.points[lab]) - xy) < 0.5 * PITCH:
                del self.points[lab]
        self.points[label] = [float(xy[0]), float(xy[1])]
        # Points that contradict the newest one were named wrongly: drop the oldest until the rest agree.
        dropped = []
        while len(self.points) > 1 and self.residual() > 0.2 * PITCH:
            old = next(iter(self.points))
            dropped.append(old)
            del self.points[old]
        return dropped

    # ------------------------------------------------------------- files
    @classmethod
    def load(cls, path=MAP_FILE) -> "SheetMap":
        try:
            d = yaml.safe_load(open(path)) or {}
        except FileNotFoundError:
            return cls()
        return cls(points={k: list(map(float, v)) for k, v in (d.get("points") or {}).items()},
                   angle_deg=d.get("angle_deg"), camera_J=d.get("camera_J"), camera_J_z=d.get("camera_J_z"),
                   scale_samples=[list(map(float, x)) for x in (d.get("scale_samples") or [])], k1=d.get("k1"),
                   camera_offset=d.get("camera_offset"))

    def save(self, path=MAP_FILE) -> None:
        d = {"points": self.points, "angle_deg": self.angle_deg, "camera_J": self.camera_J,
             "camera_J_z": self.camera_J_z, "scale_samples": self.scale_samples, "k1": self.k1,
             "camera_offset": self.camera_offset}
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w") as f:
            f.write("# Where the calibration sheet lies (vision/sheet_map.py). Written by the UI's target corrections.\n"
                    "# Delete this file (or press Forget sheet position) when the sheet or the camera is moved.\n")
            yaml.safe_dump(d, f, sort_keys=False)
        tmp.replace(path)

    def summary(self) -> dict:
        return {"points": sorted(self.points), "n": len(self.points), "registered": self.model() is not None,
                "cup_offset": self.camera_offset,
                "residual_mm": self.residual(), "camera_known": self.camera_J is not None}
