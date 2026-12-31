"""Vial lids by colour, in a wrist-camera frame (BGR).

A lid is found two ways, its size what a vial cap should be at the camera's height. (1) A round blob of one
colour. (2) A circle's edge (Hough) whose inside is mostly the colour and differs from what's around it: this
is what finds grey (aluminium) caps, whose colour runs into the paper's grey shadows and glare so no blob of
their colour stands alone (user's frame, 2026-12-14). The circle test also skips the sheet's printed rings:
their inside is the same paper as their outside. The colour test
is in HSV: config/robot.yaml `vial_lids` has first guesses, and colours taught on real lids (Targets tab: click a
lid in the camera picture; `train`) replace them. The shape test (filled circle: area / its enclosing circle's
area) is what keeps blue painter's tape, which is square, from counting as a blue lid. White and grey lids need a
background that isn't white or grey to stand out from.
"""

import time
from dataclasses import dataclass

import cv2
import numpy as np
import yaml

from ccit_uarm import config

LID_FILE = config.REPO_ROOT / "config" / "lid_colors.yaml"  # what's been taught: boxes, sizes, clicks
SAMPLE_DIR = config.REPO_ROOT / "config" / "lid_samples"     # the taught pixels (HSV), <colour>.npy
PER_CLICK = 400                                              # pixels kept from each click

COLORS = ("red", "yellow", "blue", "white", "grey")
LEARNER = None  # a lid_learning.LidLearner (set by the controller): once a colour has learned lids, its model is used


@dataclass
class Lid:
    u: float          # centre, pixels
    v: float
    diam_px: float
    fill: float       # blob area / its enclosing circle's: 1 for a disc, 0.64 for a square

    @property
    def px(self) -> np.ndarray:
        return np.array([self.u, self.v])


def load_taught(path=None) -> dict:
    path = path or LID_FILE
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text()) or {}


def settings(path=None) -> dict:
    """config's vial_lids, with every taught colour's boxes in place of the guessed ones, and the lid sizes
    taught (if any) setting the size range."""
    st = dict(config.robot()["vial_lids"])
    taught = load_taught(path)
    st["colors"] = {**st["colors"], **{c: t["boxes"] for c, t in taught.items() if c in COLORS}}
    # Each taught colour's lid sizes set its own size range (a grey cap needn't be the size of a red one). Wide:
    # the mm come through the camera model's scale at the lids, which can be off by a third (the learned move
    # gain on the real arm came out 1.41, 2026-12-14), and a too-tight range dropped real caps.
    st["sizes"] = {c: list(st["diameter_mm"]) for c in COLORS}
    for c, t in taught.items():
        d = t.get("diameters_mm", [])
        if c in COLORS and d:
            st["sizes"][c] = [max(4.0, 0.55 * min(d)), 1.6 * max(d)]
    return st


def circles(bgr: np.ndarray, rmin: float, rmax: float) -> list[tuple[float, float, float]]:
    """Circle edges in the frame with radius rmin..rmax px: (u, v, r)."""
    g = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (5, 5), 1.2)
    c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT_ALT, dp=1.5, minDist=max(4.0, rmin), param1=100, param2=0.7,
                         minRadius=max(3, int(rmin)), maxRadius=max(4, int(np.ceil(rmax))))
    out = [] if c is None else [tuple(map(float, x)) for x in c[0]]
    # One pass reports one circle per centre, so a septum hid the cap rim around it (2026-12-14, a close view):
    # look again around each circle for a bigger one on the same centre. (The detector wants headroom past
    # the radius it's after: a 58 px rim was missed searched up to 64 and found up to 69.)
    h, w = g.shape
    for u, v, r in list(out):
        if 1.35 * r >= rmax:
            continue
        half = int(np.ceil(rmax * 1.35))
        x0, y0 = max(0, int(u) - half), max(0, int(v) - half)
        roi = g[y0:min(h, int(v) + half + 1), x0:min(w, int(u) + half + 1)]
        c2 = cv2.HoughCircles(roi, cv2.HOUGH_GRADIENT_ALT, dp=1.5, minDist=max(4.0, r), param1=100, param2=0.7,
                              minRadius=int(1.35 * r), maxRadius=int(np.ceil(rmax * 1.25)))
        for x in ([] if c2 is None else c2[0]):
            cu, cv_, cr = float(x[0]) + x0, float(x[1]) + y0, float(x[2])
            if cr <= rmax * 1.05 and np.hypot(cu - u, cv_ - v) < 0.25 * cr and not any(
                    abs(cr - o[2]) < 0.15 * o[2] and np.hypot(cu - o[0], cv_ - o[1]) < 0.3 * o[2] for o in out):
                out.append((cu, cv_, min(cr, rmax)))
    return out


def refine_circle(bgr: np.ndarray, u: float, v: float, r: float, rounds: int = 2):
    """Sub-pixel centre (u, v, r) of the circle edge near (u, v, r): a least-squares circle (Kasa fit) through
    the strong edges in a band around it. Hough's centre is only good to its accumulator's step (1.5 px here),
    which kept the final centring hopping around a 1 px goal."""
    g = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (3, 3), 0.8)
    e = cv2.Canny(g, 40, 100)
    ys, xs = np.nonzero(e)
    for _ in range(rounds):
        d = np.hypot(xs - u, ys - v)
        m = np.abs(d - r) < max(2.5, 0.18 * r)
        if m.sum() < 12:
            break
        x, y = xs[m].astype(float), ys[m].astype(float)
        A = np.column_stack([x, y, np.ones_like(x)])
        sol, *_ = np.linalg.lstsq(A, x * x + y * y, rcond=None)
        cu, cv_ = sol[0] / 2, sol[1] / 2
        rr = float(np.sqrt(max(1.0, sol[2] + cu * cu + cv_ * cv_)))
        if np.hypot(cu - u, cv_ - v) > 0.3 * r or abs(rr - r) > 0.3 * r:
            break  # it fitted something else: keep the last
        u, v, r = float(cu), float(cv_), rr
    return u, v, r


def _line(gray: np.ndarray, u: float, v: float, r: float, dark: float = 40.0) -> bool:
    """Is the circle at (u, v, r) a dark line (darker than both just inside and just outside)?"""
    h, w = gray.shape
    yy, xx = np.ogrid[0:h, 0:w]
    d = np.hypot(xx - u, yy - v)
    rim = gray[np.abs(d - r) < max(2.0, 0.08 * r)]
    ins, out = gray[(d > 0.8 * r) & (d < 0.9 * r)], gray[(d > 1.12 * r) & (d < 1.25 * r)]
    if rim.size < 10 or ins.size < 10 or out.size < 10:
        return False
    return float(np.percentile(rim, 25)) < min(float(np.median(ins)), float(np.median(out))) - dark


def _inked(gray: np.ndarray, u: float, v: float, r: float, dark: float = 40.0) -> bool:
    """Is the circle at (u, v, r) a line drawn on the surface (a Sharpie ring round a tape mark: its rim far
    darker than both just inside and just outside) rather than a lid's edge (a step from one shade to
    another)? A hand-drawn ring next to a vial passed the grey lid tests (user's frame, 2026-12-14)."""
    if not _line(gray, u, v, r, dark):
        return False
    # A silver cap on white paper has a dark rim too (its shadowed side wall, user's frames 2026-12-15), but a
    # cap has its septum in the middle: a round patch on the same centre, a third to a half of its size.
    return not _has_septum(gray, u, v, r)


def _has_septum(gray: np.ndarray, u: float, v: float, r: float) -> bool:
    h, w = gray.shape
    half = int(np.ceil(r))
    x0, y0 = max(0, int(u) - half), max(0, int(v) - half)
    roi = np.ascontiguousarray(gray[y0:min(h, int(v) + half + 1), x0:min(w, int(u) + half + 1)])
    roi = cv2.GaussianBlur(roi.astype(np.uint8), (5, 5), 1.2)
    c = cv2.HoughCircles(roi, cv2.HOUGH_GRADIENT_ALT, dp=1.5, minDist=2.0, param1=100, param2=0.7,
                         minRadius=max(3, int(0.25 * r)), maxRadius=max(4, int(np.ceil(0.6 * r))))
    # ... a patch (an edge from one shade to another), not another drawn ring inside (a printed target's rings)
    return c is not None and any(np.hypot(x[0] + x0 - u, x[1] + y0 - v) < 0.4 * r
                                 and not _line(gray, x[0] + x0, x[1] + y0, x[2]) for x in c[0])  # a tilted cap's rim and septum aren't quite concentric in view


def _disc(shape, u, v, r0, r1=None):
    h, w = shape[:2]
    yy, xx = np.ogrid[0:h, 0:w]
    d = np.hypot(xx - u, yy - v)
    return d <= r0 if r1 is None else (d >= r0) & (d <= r1)


def mask(bgr: np.ndarray, color: str, st: dict | None = None) -> np.ndarray:
    """The pixels that are `color` (uint8 0 / 255), cleaned of specks and small holes."""
    if color not in COLORS:
        raise ValueError(f"unknown lid colour {color}: one of {', '.join(COLORS)}")
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in (st or settings())["colors"][color]:  # each colour is one or more HSV boxes (red wraps around 180)
        m |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))


def find_lids(bgr: np.ndarray, color: str, px_per_mm: float) -> list[Lid]:
    """Round `color` blobs of a lid's size at `px_per_mm` (the scale at the lids' height), biggest first."""
    st = settings()
    dmin, dmax = (d * px_per_mm for d in st["sizes"][color])
    h, w = bgr.shape[:2]
    out = []
    # (2) circle edges, inside mostly the colour and unlike the outside; the biggest of concentric ones (a cap's
    # rim, not the septum or crimp ring inside it).
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # The taught colour ranges always count; a learned model (from use) can only add to them. Used alone, a
    # model learned mostly from grey septa missed the silver caps around them (user's frames, 2026-12-14).
    box = np.zeros((h, w), np.uint8)
    for lo, hi in st["colors"][color]:
        box |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    learned = LEARNER is not None and LEARNER.ready(color)
    if learned:
        llr = LEARNER.llr(bgr, color)
        lmask = LEARNER.mask(bgr, color)
    for u, v, r in sorted(circles(bgr, dmin / 2, dmax / 2), key=lambda c: -c[2]):
        if u - r < 0 or v - r < 0 or u + r > w - 1 or v + r > h - 1:
            continue
        if any(np.hypot(u - l.u, v - l.v) < l.diam_px / 2 for l in out):
            continue
        inside, ring = _disc(box.shape, u, v, 0.75 * r), _disc(box.shape, u, v, 1.25 * r, 1.6 * r)
        med = np.median(hsv[inside], 0).astype(np.uint8)[None, None, :]
        by_box = (box[inside].mean() / 255 >= st.get("circle_color_frac", 0.6)
                  and any(cv2.inRange(med, np.array(lo, np.uint8), np.array(hi, np.uint8))[0, 0]
                          for lo, hi in st["colors"][color]))
        by_model = learned and (lmask[inside].mean() / 255 >= 0.4 and float(np.median(llr[inside])) > 0.3
                                and float(np.median(llr[ring])) < 0.0)  # like its lids, unlike their surroundings
        if not (by_box or by_model):
            continue
        if _inked(gray, u, v, r):
            continue  # a drawn or printed circle (a tape mark's ring), not a lid's rim
        diff = np.linalg.norm(np.median(bgr[inside], 0).astype(float) - np.median(bgr[ring], 0).astype(float))
        # A silver cap on white paper is only a little darker than the paper (27-39 in the user's frames,
        # 2026-12-15), but it has a septum in it: a lid's inside has structure (or the learned model says lid).
        textured = float(gray[inside].std()) >= st.get("circle_texture", 35.0) or by_model
        if diff < st.get("circle_contrast", 45.0) and not (textured and diff >= st.get("circle_contrast_min", 18.0)):
            continue
        out.append(Lid(u, v, 2.0 * r, 1.0))
    # (1) round blobs of the colour (white and grey blobs run into the paper and its shadows: circles only)
    masks = ([] if color in ("white", "grey") else [mask(bgr, color, st)]) + ([lmask] if learned else [])
    contours = [c for m in masks for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]]
    for c in contours:
        area = cv2.contourArea(c)
        if area < 12:
            continue
        (u, v), r = cv2.minEnclosingCircle(c)
        if not dmin <= 2 * r <= dmax:
            continue
        fill = float(area / (np.pi * r * r))
        if fill < st["min_fill"]:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if x <= 0 or y <= 0 or x + bw >= w or y + bh >= h:  # cut off by the frame's edge: its centre is unknown
            continue
        m = cv2.moments(c)
        lid = Lid(float(m["m10"] / m["m00"]), float(m["m01"] / m["m00"]), 2.0 * r, fill)
        if not any(np.hypot(lid.u - l.u, lid.v - l.v) < max(l.diam_px, lid.diam_px) / 2 for l in out):
            out.append(lid)
    out.sort(key=lambda l: -l.diam_px)
    return out


# ----------------------------------------------------------------- teaching colours on real lids
def _hue_dist(h, h0):
    d = np.abs(h.astype(np.int16) - int(h0))
    return np.minimum(d, 180 - d)


def lid_region(bgr: np.ndarray, u: float, v: float, px_per_mm: float) -> np.ndarray:
    """The clicked lid's pixels (bool mask): the blob of similar colour around (u, v), connected to it.
    Saturated colours are grown by hue, white / grey ones by brightness."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]
    ui, vi = int(round(u)), int(round(v))
    if not (0 <= ui < w and 0 <= vi < h):
        raise ValueError("that click is outside the picture")
    seed = hsv[max(0, vi - 2):vi + 3, max(0, ui - 2):ui + 3].reshape(-1, 3)
    hs = int(np.median(seed[:, 0])) if seed[:, 1].mean() >= 50 else None
    ss, vs = float(np.median(seed[:, 1])), float(np.median(seed[:, 2]))
    if hs is not None:
        like = (_hue_dist(hsv[..., 0], hs) <= 12) & (hsv[..., 1] >= max(35.0, ss * 0.45)) & (hsv[..., 2] >= vs * 0.35)
    else:
        like = (hsv[..., 1] <= max(60.0, ss + 30)) & (np.abs(hsv[..., 2].astype(np.float32) - vs) <= 35)
    # Only near the click: a lid is at most ~40 mm across.
    yy, xx = np.mgrid[0:h, 0:w]
    like &= np.hypot(xx - u, yy - v) <= 25.0 * px_per_mm
    m = cv2.morphologyEx(like.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    n, lab = cv2.connectedComponents(m)
    k = lab[vi, ui]
    if k == 0:  # the click landed on a speck the cleaning removed: the nearest blob within 4 px
        near = lab[max(0, vi - 4):vi + 5, max(0, ui - 4):ui + 5]
        k = int(np.bincount(near[near > 0]).argmax()) if (near > 0).any() else 0
    if k == 0:
        raise ValueError("no lid there: click the middle of a lid")
    return lab == k


def boxes_from(hsv: np.ndarray) -> list:
    """HSV boxes holding the taught pixels with a margin: hue around its circular mean (two boxes where it
    wraps past 0 / 180, as red does), any hue for white / grey."""
    hsv = np.asarray(hsv, np.float64)
    if np.median(hsv[:, 1]) < 50:  # white / grey: hue means nothing, and brightness is what tells them apart,
        # so a tighter fit (glare on an aluminium cap would otherwise stretch grey up into white)
        s_hi = np.percentile(hsv[:, 1], 95)
        v_lo, v_hi = np.percentile(hsv[:, 2], [5, 95])
        return [[[0, 0, int(max(0, v_lo - 15))], [180, int(min(255, s_hi + 15)), int(min(255, v_hi + 15))]]]
    s_lo, s_hi = np.percentile(hsv[:, 1], [2, 98])
    v_lo, v_hi = np.percentile(hsv[:, 2], [2, 98])
    lo_sv = [max(0, s_lo - 20), max(0, v_lo - 30)]
    hi_sv = [min(255, s_hi + 20), min(255, v_hi + 30)]
    lo_sv[0] = max(lo_sv[0], 40)   # keep greys out of a colour
    ang = hsv[:, 0] * (2 * np.pi / 180)
    h0 = (np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) / 2) % 180
    d = (hsv[:, 0] - h0 + 90) % 180 - 90
    half = float(max(6.0, np.percentile(np.abs(d), 98) + 4))
    lo, hi = h0 - half, h0 + half
    sv = lambda hl, hh: [[int(hl), *map(int, lo_sv)], [int(np.ceil(hh)), *map(int, hi_sv)]]
    if lo < 0:
        return [sv(0, hi), sv(180 + lo, 180)]
    if hi > 180:
        return [sv(lo, 180), sv(0, hi - 180)]
    return [sv(lo, hi)]


def train(bgr: np.ndarray, u: float, v: float, color: str, px_per_mm: float, path=None, sample_dir=None) -> dict:
    """Teach `color` from the lid clicked at (u, v): its pixels join the colour's earlier ones, the colour's
    boxes are refitted, and the lid's size is kept. Returns that colour's summary."""
    if color not in COLORS:
        raise ValueError(f"unknown lid colour {color}: one of {', '.join(COLORS)}")
    path, sample_dir = path or LID_FILE, sample_dir or SAMPLE_DIR
    # The lid's rim as a circle around the click, if there is one (the biggest: a cap, not its septum); else the
    # blob of similar colour around the click (it can leak into a background of the same colour).
    h, w = bgr.shape[:2]
    around = [c for c in circles(bgr, 2.0 * px_per_mm, 22.0 * px_per_mm)
              if np.hypot(u - c[0], v - c[1]) < 0.7 * c[2]
              and c[0] - c[2] >= 0 and c[1] - c[2] >= 0 and c[0] + c[2] <= w - 1 and c[1] + c[2] <= h - 1]
    if around:
        cu, cv_, cr = max(around, key=lambda c: c[2])
        region = _disc(bgr.shape, cu, cv_, 0.8 * cr)
    else:
        region = lid_region(bgr, u, v, px_per_mm)
    pts = np.column_stack(np.nonzero(region))[:, ::-1].astype(np.float32)
    (_cu, _cv), r = cv2.minEnclosingCircle(pts)
    diam_mm = (2 * cr if around else 2 * r) / px_per_mm
    if region.sum() < 15 or diam_mm < 4:
        raise ValueError(f"that's too small for a lid ({diam_mm:.1f} mm): click the middle of a lid")
    if diam_mm > 45:
        raise ValueError(f"that patch is {diam_mm:.0f} mm across, bigger than a lid: it's probably the background. "
                         "Click a lid that stands out from what's around it")
    inner = cv2.erode(region.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)  # leave out the rim
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[inner if inner.sum() >= 15 else region]
    rng = np.random.default_rng(len(hsv))
    hsv = hsv[rng.choice(len(hsv), min(PER_CLICK, len(hsv)), replace=False)]
    sample_dir.mkdir(parents=True, exist_ok=True)
    f = sample_dir / f"{color}.npy"
    allpx = np.vstack([np.load(f), hsv]) if f.exists() else hsv
    np.save(f, allpx.astype(np.uint8))
    taught = load_taught(path)
    t = taught.get(color, {})
    swatch = cv2.cvtColor(np.median(allpx, axis=0).astype(np.uint8)[None, None, :], cv2.COLOR_HSV2BGR)[0, 0]
    taught[color] = {"boxes": boxes_from(allpx), "clicks": int(t.get("clicks", 0)) + 1,
                     "diameters_mm": [*t.get("diameters_mm", []), round(float(diam_mm), 1)][-12:],
                     "swatch_bgr": [int(x) for x in swatch], "when": time.strftime("%Y-%m-%d %H:%M")}
    path.write_text("# Vial lid colours taught on real lids (Targets tab). Delete a colour to go back to config's guess.\n"
                    + yaml.safe_dump(taught, sort_keys=True))
    return {"color": color, **taught[color], "diameter_mm": round(float(diam_mm), 1)}


def forget(color: str, path=None, sample_dir=None) -> None:
    path, sample_dir = path or LID_FILE, sample_dir or SAMPLE_DIR
    taught = load_taught(path)
    taught.pop(color, None)
    path.write_text("# Vial lid colours taught on real lids (Targets tab). Delete a colour to go back to config's guess.\n"
                    + yaml.safe_dump(taught, sort_keys=True))
    (sample_dir / f"{color}.npy").unlink(missing_ok=True)


def summary(path=None) -> list[dict]:
    taught = load_taught(path)
    return [{"color": c, "taught": c in taught, **({k: taught[c][k] for k in ("clicks", "diameters_mm", "swatch_bgr",
            "when")} if c in taught else {})} for c in COLORS]
