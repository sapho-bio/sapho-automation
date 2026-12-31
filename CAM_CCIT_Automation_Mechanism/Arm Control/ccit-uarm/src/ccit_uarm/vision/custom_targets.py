"""Custom targets: marks the user draws (Sharpie on blue painter's tape, with a label) and teaches the arm.

Teaching stores where the mark is on the table (the camera centre's table point, through the camera
calibration) and a picture of it: a square patch of the camera image around the crosshair, taken at a known
height. Finding it again is template matching: the camera goes back over the stored point at the same height
(so the same scale and, the camera turning with the base, the same rotation), the patch is found in the live
image by normalised cross-correlation (lighting changes don't matter; the label in the patch keeps it from
locking onto a similar mark nearby), and the arm centres on it. Any mark shape works; a cross or a circled dot
centres best.

Saved in config/custom_targets.yaml, the patches as PNGs in config/targets/.
"""

import re
import time
from dataclasses import asdict, dataclass

import cv2
import numpy as np
import yaml

from ccit_uarm import config

TARGETS_FILE = config.CONFIG_DIR / "custom_targets.yaml"
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _-]{0,31}$")
SHEET_LABEL_RE = re.compile(r"^[A-Da-d][1-5]$")  # the calibration sheet's own targets


@dataclass
class CustomTarget:
    name: str
    xy: list           # table point (mm, base frame) under the camera centre when taught
    z: float           # tool height it was taught at (the patch's scale belongs to it)
    template: str      # PNG file name, in the targets folder
    taught: str = ""
    px_per_mm: float = 0.0


def check_name(name: str) -> str:
    name = name.strip()
    if not NAME_RE.match(name):
        raise ValueError("a target's name: 1 to 32 letters, digits, spaces, _ or -, starting with a letter or digit")
    if SHEET_LABEL_RE.match(name):
        raise ValueError(f"{name} is a calibration-sheet target's name: choose another")
    return name


class TargetBook:
    """The taught targets, on disk."""

    def __init__(self, path=TARGETS_FILE):
        self.path = path
        self.dir = path.parent / "targets"
        self.targets: dict[str, CustomTarget] = {}
        try:
            d = yaml.safe_load(open(path)) or {}
        except FileNotFoundError:
            d = {}
        for name, v in d.items():
            try:
                self.targets[str(name)] = CustomTarget(name=str(name), **v)
            except TypeError:
                continue

    def get(self, name: str) -> CustomTarget | None:
        t = self.targets.get(name)
        if t is None:  # case-insensitive, the way people type labels
            t = next((v for k, v in self.targets.items() if k.lower() == name.strip().lower()), None)
        return t

    def patch(self, t: CustomTarget) -> np.ndarray:
        im = cv2.imread(str(self.dir / t.template), cv2.IMREAD_GRAYSCALE)
        if im is None:
            raise ValueError(f"target {t.name}: its picture ({t.template}) is missing: teach it again")
        return im

    def teach(self, name: str, gray: np.ndarray, centre, xy, z: float, px_per_mm: float, half: int = 48) -> CustomTarget:
        """Store the patch of `gray` around `centre` (pixel-index coordinates) as target `name`."""
        name = check_name(name)
        h, w = gray.shape
        cx, cy = int(round(centre[0])), int(round(centre[1]))
        half = min(half, cx, cy, w - 1 - cx, h - 1 - cy)
        if half < 16:
            raise ValueError("the crosshair is too close to the image edge to take the target's picture")
        patch = gray[cy - half:cy + half + 1, cx - half:cx + half + 1]
        if float(patch.std()) < 6.0:
            raise ValueError("there's nothing under the crosshair to recognise (a plain area): centre it on the mark")
        self.dir.mkdir(parents=True, exist_ok=True)
        fname = re.sub(r"[^A-Za-z0-9_-]", "_", name) + ".png"
        cv2.imwrite(str(self.dir / fname), patch)
        t = CustomTarget(name=name, xy=[round(float(xy[0]), 3), round(float(xy[1]), 3)], z=round(float(z), 2),
                         template=fname, taught=time.strftime("%Y-%m-%d %H:%M"), px_per_mm=round(float(px_per_mm), 4))
        old = self.get(name)
        if old is not None:
            self.targets.pop(old.name, None)
        self.targets[name] = t
        self.save()
        return t

    def relocate(self, name: str, xy) -> None:
        """The mark was found somewhere else (a sweep): remember where, so the next Go starts there."""
        t = self.get(name)
        if t is None:
            raise ValueError(f"no target named {name}")
        t.xy = [float(xy[0]), float(xy[1])]
        self.save()

    def delete(self, name: str) -> None:
        t = self.get(name)
        if t is None:
            raise ValueError(f"no target named {name}")
        self.targets.pop(t.name)
        try:
            (self.dir / t.template).unlink()
        except FileNotFoundError:
            pass
        self.save()

    def save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w") as f:
            f.write("# Custom targets taught in the UI (vision/custom_targets.py): the table point under the camera,\n"
                    "# the height it was taught at, and its picture in targets/.\n")
            yaml.safe_dump({k: {kk: vv for kk, vv in asdict(v).items() if kk != "name"} for k, v in self.targets.items()},
                           f, sort_keys=False)
        tmp.replace(self.path)

    def summary(self) -> list[dict]:
        return [asdict(t) for t in self.targets.values()]


def match(gray: np.ndarray, patch: np.ndarray, expect, radius: float) -> tuple[np.ndarray, float] | None:
    """Where `patch`'s centre is in `gray` (pixel-index coordinates, sub-pixel), searching within `radius` px
    of `expect`, and the match score (normalised correlation, 1 = identical). None if it doesn't fit there."""
    ph, pw = patch.shape
    h, w = gray.shape
    x0 = int(max(0, np.floor(expect[0] - radius - pw / 2)))
    y0 = int(max(0, np.floor(expect[1] - radius - ph / 2)))
    x1 = int(min(w, np.ceil(expect[0] + radius + pw / 2) + 1))
    y1 = int(min(h, np.ceil(expect[1] + radius + ph / 2) + 1))
    if x1 - x0 < pw + 2 or y1 - y0 < ph + 2:
        return None
    res = cv2.matchTemplate(gray[y0:y1, x0:x1], patch, cv2.TM_CCOEFF_NORMED)
    _mn, score, _ml, (mx, my) = cv2.minMaxLoc(res)

    def sub(a, b, c):  # parabola through three samples: the peak's offset
        den = a - 2 * b + c
        return 0.0 if abs(den) < 1e-9 else float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))

    dx = sub(res[my, mx - 1], res[my, mx], res[my, mx + 1]) if 0 < mx < res.shape[1] - 1 else 0.0
    dy = sub(res[my - 1, mx], res[my, mx], res[my + 1, mx]) if 0 < my < res.shape[0] - 1 else 0.0
    p = np.array([x0 + mx + dx + (pw - 1) / 2, y0 + my + dy + (ph - 1) / 2])
    return p, float(score)
