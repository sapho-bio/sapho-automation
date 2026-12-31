"""Find the printed targets of the calibration sheet in a wrist-camera frame.

Ported from sapho-uarm (perception/crosshair.py, which found them reliably on this camera in Oct 2026).
Each target is a crosshair with three rings (10 / 12 / 16 mm). Normalised template matching against the
rendered rings (the cross is left out: it rotates with the base yaw, the rings don't), on a black-hat
image so glare and uneven lighting don't matter, then a parabola fit around each peak for a sub-pixel centre.
"""

from dataclasses import dataclass

import cv2
import numpy as np

RINGS_MM = (10.0, 12.0, 16.0)  # diameters, as printed
ARM_MM = 9.0  # cross half-length


@dataclass
class Mark:
    u: float  # px, right
    v: float  # px, down
    score: float
    px_per_mm: float = 0.0  # the template scale that matched


def template(px_per_mm: float) -> np.ndarray:
    half = int(np.ceil((max(RINGS_MM) / 2 + 1.5) * px_per_mm))
    t = np.zeros((2 * half + 1, 2 * half + 1), np.float32)
    s = 16  # cv2 sub-pixel drawing: coordinates in 1/16 px
    c = half * s
    for d in RINGS_MM:
        cv2.circle(t, (c, c), int(d / 2 * px_per_mm * s), 1.0, 1, cv2.LINE_AA, 4)
    return cv2.GaussianBlur(t, (0, 0), 0.7)


def ink(gray: np.ndarray) -> np.ndarray:
    """Black-hat: dark strokes thinner than the kernel turn bright on a flat background."""
    return cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))).astype(np.float32)


def find(gray: np.ndarray, px_per_mm: float, min_score: float = 0.45, _ink=None) -> list[Mark]:
    """Every target at one template scale, best first."""
    im = ink(gray) if _ink is None else _ink
    t = template(px_per_mm)
    if t.shape[0] >= min(im.shape):
        return []
    r = cv2.matchTemplate(im, t, cv2.TM_CCOEFF_NORMED)
    off = t.shape[0] // 2
    peaks = (r >= min_score) & (r == cv2.dilate(r, np.ones((15, 15), np.uint8)))
    marks = []
    for y, x in zip(*np.nonzero(peaks)):
        du = dv = 0.0
        if 0 < x < r.shape[1] - 1 and 0 < y < r.shape[0] - 1:
            lx, cx, rx = r[y, x - 1], r[y, x], r[y, x + 1]
            ly, ry = r[y - 1, x], r[y + 1, x]
            du = 0.5 * (lx - rx) / (lx - 2 * cx + rx) if lx - 2 * cx + rx < 0 else 0.0
            dv = 0.5 * (ly - ry) / (ly - 2 * cx + ry) if ly - 2 * cx + ry < 0 else 0.0
        marks.append(Mark(x + off + du, y + off + dv, float(r[y, x]), px_per_mm))
    return sorted(marks, key=lambda m: -m.score)


def ring_contrast(im: np.ndarray, u: float, v: float, px_per_mm: float, sectors: int = 8) -> float:
    """How much a candidate looks like the three concentric rings all the way round: ink on the ring radii
    minus ink between and around them, per angular sector, taking a low quantile over the sectors. A label
    block or a stray blob next to a target lights up one sector at most, so it scores low."""
    ang = np.linspace(0, 2 * np.pi, sectors * 6, endpoint=False)
    def sample(r_mm):
        x = u + r_mm * px_per_mm * np.cos(ang)
        y = v + r_mm * px_per_mm * np.sin(ang)
        ok = (x >= 0) & (y >= 0) & (x < im.shape[1] - 1) & (y < im.shape[0] - 1)
        x, y = np.clip(x, 0, im.shape[1] - 1.001), np.clip(y, 0, im.shape[0] - 1.001)
        x0, y0 = x.astype(int), y.astype(int)
        fx, fy = x - x0, y - y0
        val = (im[y0, x0] * (1 - fx) * (1 - fy) + im[y0, x0 + 1] * fx * (1 - fy)
               + im[y0 + 1, x0] * (1 - fx) * fy + im[y0 + 1, x0 + 1] * fx * fy)
        return np.where(ok, val, np.nan)
    on = np.nanmean([sample(d / 2) for d in RINGS_MM], axis=0)
    off = np.nanmean([sample(r) for r in (3.2, 7.0, 10.6)], axis=0)
    per = np.nanmean((on - off).reshape(sectors, -1), axis=1)
    scale = np.nanmax(im) or 1.0
    return float(np.nanquantile(per, 0.25) / scale) if np.isfinite(per).sum() >= sectors // 2 else 0.0


def find_multi(gray: np.ndarray, scales, min_score: float = 0.25, min_contrast: float = 0.04,
               merge_px: float = 6.0) -> list[Mark]:
    """Targets at any of several scales (the wide lens shrinks things toward the image edges): template
    candidates, kept only if they look like full rings (`ring_contrast`), merged within a ring's radius."""
    im = ink(gray)
    cands = []
    for s in scales:
        for m in find(gray, s, min_score, _ink=im):
            c = ring_contrast(im, m.u, m.v, s)
            if c >= min_contrast:
                m.score = c
                cands.append(m)
    cands.sort(key=lambda m: -m.score)
    kept: list[Mark] = []
    for m in cands:
        # Within the outer ring's radius it's the same target (targets are 50 mm apart): on real frames a second,
        # weaker match sat ~10 px off a ring toward its label.
        if all(np.hypot(m.u - k.u, m.v - k.v) > max(merge_px, 0.5 * max(RINGS_MM) * k.px_per_mm) for k in kept):
            kept.append(m)
    return kept


def best_scale(gray: np.ndarray, scales=None) -> float:
    """The px/mm at which candidates look most like full rings (mean `ring_contrast` of the best three): for a
    first look, before the image scale is known. Template scores alone pick tiny scales on the real camera's
    glare and paper texture (2026-12-08 frames); ring contrast doesn't."""
    if scales is None:
        scales = np.exp(np.arange(np.log(0.8), np.log(6.0), 0.05))
    im = ink(gray)
    best, best_c = float(scales[0]), -1.0
    for s in scales:
        cs = sorted((ring_contrast(im, m.u, m.v, s) for m in find(gray, s, 0.25, _ink=im)), reverse=True)
        c = float(np.mean(cs[:3])) if cs else 0.0
        if c > best_c:
            best, best_c = float(s), c
    return best


def _bilinear(im: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h, w = im.shape
    ok = (x >= 0) & (y >= 0) & (x < w - 1) & (y < h - 1)
    x, y = np.clip(x, 0, w - 1.001), np.clip(y, 0, h - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = x - x0, y - y0
    v = (im[y0, x0] * (1 - fx) * (1 - fy) + im[y0, x0 + 1] * fx * (1 - fy)
         + im[y0 + 1, x0] * (1 - fx) * fy + im[y0 + 1, x0 + 1] * fx * fy)
    return np.where(ok, v, np.nan)


def refine(gray: np.ndarray, m: Mark, rays: int = 90, _ink=None) -> Mark | None:
    """A more exact centre for one target: find each ring's stroke along rays from the rough centre (sub-pixel
    peak of the ink profile), then fit circles with one common centre to all those points by least squares.

    Template matching's peak is good to a few tenths of a pixel; this uses hundreds of edge points, so it is
    good to a few hundredths and doesn't care if the template's scale is slightly off. Rays along the cross's
    arms (ink all the way along) and rays with no clear stroke are dropped, then outliers. The 10 and 12 mm
    rings merge into one stroke when they are less than ~3 px apart; they are fitted as one ring then.
    The returned Mark's px_per_mm is measured from the 16 mm ring's fitted radius.
    Returns None if too few strokes were found (the caller keeps the rough centre)."""
    im = ink(gray) if _ink is None else _ink
    s = m.px_per_mm
    if s <= 0:
        return None
    if (RINGS_MM[1] - RINGS_MM[0]) / 2 * s >= 3.0:
        bands = [(d / 2 - 0.45, d / 2 + 0.45) for d in RINGS_MM]
    else:
        bands = [(RINGS_MM[0] / 2 - 0.7, RINGS_MM[1] / 2 + 0.7), (RINGS_MM[2] / 2 - 1.0, RINGS_MM[2] / 2 + 1.0)]
    u, v = m.u, m.v
    for _ in range(2):  # the second pass samples around the refined centre
        ang = np.linspace(0, 2 * np.pi, rays, endpoint=False)
        ca, sa = np.cos(ang), np.sin(ang)
        pts, ring = [], []
        for k, (r0, r1) in enumerate(bands):
            rr = np.arange(r0 * s, r1 * s, 0.25)
            prof = _bilinear(im, u + np.outer(ca, rr), v + np.outer(sa, rr))  # rays x radii
            for i in range(rays):
                p = prof[i]
                if np.isnan(p).any():
                    continue
                j = int(np.argmax(p))
                if j == 0 or j == len(p) - 1:
                    continue
                lo, pk = float(np.min(p)), float(p[j])
                if pk - lo < 0.35 * pk or pk <= 0:  # flat: no stroke, or along a cross arm
                    continue
                a, b, c = p[j - 1], p[j], p[j + 1]
                den = a - 2 * b + c
                dj = 0.5 * (a - c) / den if den < 0 else 0.0
                r = rr[j] + np.clip(dj, -1, 1) * 0.25
                pts.append((u + r * ca[i], v + r * sa[i]))
                ring.append(k)
        if len(pts) < 0.4 * rays:
            return None
        P, K = np.array(pts), np.array(ring)
        keep = np.ones(len(P), bool)
        for _it in range(3):
            # x^2 + y^2 = 2 cx x + 2 cy y + c_k  (one c per ring): linear least squares
            A = np.zeros((len(P), 2 + len(bands)))
            A[:, 0], A[:, 1] = 2 * P[:, 0], 2 * P[:, 1]
            A[np.arange(len(P)), 2 + K] = 1.0
            y = (P ** 2).sum(1)
            sol, *_ = np.linalg.lstsq(A[keep], y[keep], rcond=None)
            cx, cy = sol[:2]
            rad = np.sqrt(np.maximum(sol[2 + K] + cx * cx + cy * cy, 0))
            res = np.hypot(P[:, 0] - cx, P[:, 1] - cy) - rad
            mad = np.median(np.abs(res[keep])) + 1e-3
            keep = np.abs(res) < 3.0 * 1.4826 * mad + 0.1
        if keep.sum() < 0.3 * rays or np.hypot(cx - m.u, cy - m.v) > 0.25 * RINGS_MM[0] * s:
            return None
        u, v = float(cx), float(cy)
        outer = rad[K == len(bands) - 1]
    # The outer ring's fitted radius gives the image scale here, measured: no camera model needed.
    s_meas = float(np.median(outer)) / (RINGS_MM[-1] / 2) if len(outer) else s
    return Mark(u, v, m.score, s_meas)
