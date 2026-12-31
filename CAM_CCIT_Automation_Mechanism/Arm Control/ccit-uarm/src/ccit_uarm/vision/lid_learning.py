"""Learning from use for the lid steps: colour models that adapt, and motion that gets smoother.

Light on purpose (no training runs, no GPU), all updated after each lid the arm centres on:

1. Colour, as foreground / background histograms. For each lid colour, a histogram of the lid's pixels and
   one of the pixels just around it (HSV, 18 x 8 x 8 bins), both with exponential forgetting so old lighting
   fades. A pixel's lid-ness is the log-likelihood ratio log(P(colour | lid) / P(colour | around)), as in
   histogram-based trackers (Collins et al., "On-line selection of discriminative tracking features"). Unlike
   the fixed HSV boxes, the background histogram learns what lids sit *on* (the mat, the sheet, its grey
   shadow band), so those stop counting even when they're close in colour. Only lids the arm actually
   centred on (converged, on a circle edge) are learned from: a tracker that learns from its own mistakes
   drifts.

2. Motion gain: how far the lid really moves in the picture per commanded mm, against the camera model's
   prediction (a scalar, recursive average with forgetting; a one-number cousin of the online image-Jacobian
   estimates of uncalibrated visual servoing). Wrong lid height or camera tilt shows up as over- or
   undershoot on the first move; dividing moves by the learned gain takes it out, so later runs need fewer
   corrections.

3. Where each target's vial usually stands relative to the target's saved spot ("Look for lid colour at"),
   averaged: the camera goes straight over the vial instead of the target, so the lid starts near the middle.
"""

import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from ccit_uarm import config

BINS = (18, 8, 8)            # H (0-180), S, V
FORGET = 0.85                # each new lid's weight against the history (older lids fade ~15% per update)
MIN_LIDS = 2                 # learned lids before a colour's model is used
GAIN_FORGET = 0.7
PRIOR_FORGET = 0.6


def _bins(hsv: np.ndarray) -> np.ndarray:
    h = np.minimum(hsv[..., 0].astype(np.int32) * BINS[0] // 180, BINS[0] - 1)
    s = hsv[..., 1].astype(np.int32) * BINS[1] // 256
    v = hsv[..., 2].astype(np.int32) * BINS[2] // 256
    return (h * BINS[1] + s) * BINS[2] + v


def _disc(shape, u, v, r0, r1=None):
    h, w = shape[:2]
    yy, xx = np.ogrid[0:h, 0:w]
    d = np.hypot(xx - u, yy - v)
    return d <= r0 if r1 is None else (d >= r0) & (d <= r1)


class LidLearner:
    def __init__(self, path: Path | None = None):
        self.path = Path(path or config.REPO_ROOT / "config" / "lid_learning.yaml")
        self.hist_path = self.path.with_suffix(".npz")
        n = int(np.prod(BINS))
        self.fg = {}                     # colour -> (n,) normalised histogram of lid pixels
        self.bg = {}                     # colour -> (n,) of pixels around lids
        self.lids = {}                   # colour -> lids learned from
        self.gain, self.gain_n = 1.0, 0  # observed / predicted image motion
        self.priors = {}                 # target -> [dx, dy, n]: the vial's usual spot off the target's
        self._n = n
        self.load()

    # ------------------------------------------------------------- storage
    def load(self) -> None:
        if self.path.exists():
            d = yaml.safe_load(self.path.read_text()) or {}
            self.lids = {str(k): int(v) for k, v in (d.get("lids") or {}).items()}
            self.gain, self.gain_n = float(d.get("gain", 1.0)), int(d.get("gain_n", 0))
            self.priors = {str(k): [float(v[0]), float(v[1]), int(v[2])] for k, v in (d.get("priors") or {}).items()}
        if self.hist_path.exists():
            z = np.load(self.hist_path)
            for k in z.files:
                kind, c = k.split("_", 1)
                (self.fg if kind == "fg" else self.bg)[c] = z[k].astype(np.float64)

    def save(self) -> None:
        self.path.write_text("# Learned from use by the lid steps (vision/lid_learning.py). Delete to start over.\n"
                             + yaml.safe_dump({"lids": self.lids, "gain": round(self.gain, 4), "gain_n": self.gain_n,
                                               "priors": {k: [round(v[0], 2), round(v[1], 2), v[2]]
                                                          for k, v in self.priors.items()},
                                               "updated": time.strftime("%Y-%m-%d %H:%M")}, sort_keys=True))
        arrays = {f"fg_{c}": h for c, h in self.fg.items()} | {f"bg_{c}": h for c, h in self.bg.items()}
        with open(self.hist_path, "wb") as f:  # np.savez adds .npz to a name without it; a file object keeps ours
            np.savez_compressed(f, **arrays)

    def reset(self) -> None:
        self.fg, self.bg, self.lids, self.priors = {}, {}, {}, {}
        self.gain, self.gain_n = 1.0, 0
        self.save()

    # ------------------------------------------------------------- 1. colour
    def ready(self, color: str) -> bool:
        return self.lids.get(color, 0) >= MIN_LIDS and color in self.fg

    def learn_lid(self, color: str, bgr: np.ndarray, px, diam_px: float) -> None:
        """A lid the arm centred on: its inside joins the colour's lid histogram, the ring around it the
        background one."""
        r = diam_px / 2
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        b = _bins(hsv)
        inside = _disc(b.shape, px[0], px[1], 0.7 * r)
        around = _disc(b.shape, px[0], px[1], 1.3 * r, 2.2 * r)
        if inside.sum() < 20 or around.sum() < 20:
            return
        for store, m in ((self.fg, inside), (self.bg, around)):
            h = np.bincount(b[m], minlength=self._n).astype(np.float64)
            h /= h.sum()
            store[color] = h if color not in store else FORGET * store[color] + (1 - FORGET) * h
        self.lids[color] = self.lids.get(color, 0) + 1

    def llr(self, bgr: np.ndarray, color: str) -> np.ndarray:
        """Log-likelihood ratio, lid vs around, per pixel (0 = no evidence either way)."""
        eps = 1.0 / self._n
        table = np.log((self.fg[color] + eps) / (self.bg.get(color, np.zeros(self._n)) + eps))
        return table[_bins(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV))]

    def mask(self, bgr: np.ndarray, color: str, threshold: float = 1.0) -> np.ndarray:
        m = (self.llr(bgr, color) > threshold).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        return cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    # ------------------------------------------------------------- 2. motion gain
    def learn_gain(self, wanted_px, seen_px) -> None:
        """A move meant to shift the lid by `wanted_px` in the picture shifted it by `seen_px`."""
        wanted, seen = np.asarray(wanted_px, float), np.asarray(seen_px, float)
        n2 = float(wanted @ wanted)
        if n2 < 15.0 ** 2:  # too small a move to say anything
            return
        k = float(np.clip((seen @ wanted) / n2, 0.4, 2.5))
        self.gain = k if self.gain_n == 0 else GAIN_FORGET * self.gain + (1 - GAIN_FORGET) * k
        self.gain = float(np.clip(self.gain, 0.5, 2.0))
        self.gain_n += 1

    # ------------------------------------------------------------- 3. where vials stand
    def prior(self, target: str) -> np.ndarray:
        p = self.priors.get(target)
        return np.zeros(2) if p is None else np.array(p[:2])

    def learn_prior(self, target: str, offset) -> None:
        offset = np.asarray(offset, float)
        if np.hypot(*offset) > 40.0:
            return
        p = self.priors.get(target)
        if p is None:
            self.priors[target] = [float(offset[0]), float(offset[1]), 1]
        else:
            xy = PRIOR_FORGET * np.array(p[:2]) + (1 - PRIOR_FORGET) * offset
            self.priors[target] = [float(xy[0]), float(xy[1]), p[2] + 1]

    def summary(self) -> dict:
        return {"lids": dict(self.lids), "gain": round(self.gain, 3), "gain_n": self.gain_n,
                "ready": [c for c in self.lids if self.ready(c)],
                "priors": {k: [round(v[0], 1), round(v[1], 1), v[2]] for k, v in self.priors.items()}}
