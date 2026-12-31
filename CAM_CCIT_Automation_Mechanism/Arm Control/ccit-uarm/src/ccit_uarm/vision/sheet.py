"""The calibration sheet's layout, and labelling the targets seen in a frame by fitting that layout.

The sheet (sapho-uarm `hw_calibrate.py sheet`): targets A1-D5, rows A-D top to bottom, columns 1-5 left to
right, 50 mm pitch, placed with its top edge facing the arm. Its 4 mm labels are only a few pixels tall at
viewing height, too small to read reliably, so labels come from the layout instead: the image Jacobian J
(px per mm of radial / tangential tool motion, measured by probe moves) says which way in the image is away
from the arm (row A -> D) and which way is counter-clockwise around it (column 1 -> 5). Detected rings are
put on that lattice, and the 4 x 5 extent decides which ring is which.

Image convention: a fixed point on the table moves by J @ d in the image when the tool moves by d (mm,
radial / tangential), so a point at offset w from the camera's view centre sits at pixel centre - J @ w.
"""

from dataclasses import dataclass

import numpy as np

PITCH, ROWS, COLS = 50.0, "ABCD", 5
# The page around the grid, in lattice units (rows down, columns right, from target A1): the 250 x 195 mm
# page has its grid centre 125 mm from the left edge and 92 mm from the top edge.
PAGE_ROWS = ((75.0 - 92.0) / PITCH, (75.0 + 103.0) / PITCH)       # top edge, bottom edge
PAGE_COLS = (-25.0 / PITCH, (COLS - 1) + 25.0 / PITCH)           # left edge, right edge
LABELS = [f"{r}{c + 1}" for r in ROWS for c in range(COLS)]


def label_of(row: int, col: int) -> str:
    return f"{ROWS[row]}{col + 1}"


def parse_label(text: str) -> tuple[int, int]:
    t = text.strip().upper()
    if len(t) != 2 or t[0] not in ROWS or not t[1].isdigit() or not 1 <= int(t[1]) <= COLS:
        raise ValueError(f"'{text}' isn't a target on the sheet: use A1 to {ROWS[-1]}{COLS}")
    return ROWS.index(t[0]), int(t[1]) - 1


@dataclass
class Labelled:
    nodes: dict          # label -> (u, v, detected): every target's pixel, predicted where not seen
    ambiguous: bool      # more than one placement of the 4 x 5 grid explains what's in view equally well
    n_detected: int
    row_step: np.ndarray  # px per row (A -> D)
    col_step: np.ndarray  # px per column (1 -> 5)


def align_to_data(pts: np.ndarray, row_step, col_step):
    """Turn the J-predicted lattice steps to the grid's actual direction in the image.

    The vectors between neighbouring rings run along the grid; their angle modulo 90 deg, relative to the
    predicted row step, is the sheet's rotation from facing the arm squarely (assumed within +-45 deg: the
    top edge faces the arm). Both steps turn by it, so a mirrored camera stays mirrored.
    """
    pitch = 0.5 * (np.linalg.norm(row_step) + np.linalg.norm(col_step))
    a0 = np.arctan2(row_step[1], row_step[0])
    angles, lengths = [], []
    for i, p in enumerate(pts):
        d = pts - p
        n = np.linalg.norm(d, axis=1)
        for j in np.argsort(n)[1:5]:
            if 0.6 * pitch < n[j] < 1.4 * pitch:
                angles.append(np.arctan2(d[j, 1], d[j, 0]) - a0)
                lengths.append(n[j])
    if len(angles) < 2:
        return row_step, col_step
    z = np.mean(np.exp(4j * np.array(angles)))  # angle x 4: the four grid directions coincide
    if abs(z) < 0.5:  # no consistent direction (clutter): keep the prediction
        return row_step, col_step
    th = np.angle(z) / 4
    c, s = np.cos(th), np.sin(th)
    R = np.array([[c, -s], [s, c]])
    k = np.median(lengths) / pitch  # the actual spacing too
    return k * (R @ row_step), k * (R @ col_step)


def paper_mask(gray: np.ndarray) -> np.ndarray:
    """Where the white page is: the bright class of an Otsu threshold."""
    import cv2

    blur = cv2.GaussianBlur(gray, (0, 0), 2.0)
    _t, m = cv2.threshold(blur, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return m.astype(bool)


def page_agreement(paper: np.ndarray, p0, row_step, col_step, r0: int, c0: int) -> float:
    """Fraction of pixels where the page outline predicted by a grid placement agrees with `paper`."""
    import cv2

    corners = [p0 + (r - r0) * row_step + (c - c0) * col_step
               for r, c in ((PAGE_ROWS[0], PAGE_COLS[0]), (PAGE_ROWS[0], PAGE_COLS[1]),
                            (PAGE_ROWS[1], PAGE_COLS[1]), (PAGE_ROWS[1], PAGE_COLS[0]))]
    pred = np.zeros(paper.shape, np.uint8)
    cv2.fillPoly(pred, [np.round(np.array(corners) * 8).astype(np.int32)], 1, shift=3)
    return float(np.mean(pred.astype(bool) == paper))


def label_marks(points: np.ndarray, J: np.ndarray, centre, size, margin: float = 14.0,
                paper: np.ndarray | None = None) -> Labelled | None:
    """Put detected target centres (N x 2 px) on the sheet's lattice and name them.

    Lattice steps start from J (row = +radial, column = +tangential, PITCH apart) and are refined by an
    affine fit to the detections. The grid's placement is the integer shift that keeps every detection on
    the 4 x 5 sheet while predicting the fewest targets that should be visible but weren't found; among
    equals, the one whose page outline best matches the white paper in view (`paper`, from paper_mask).
    A partial view of the grid alone can't tell which rows / columns it shows; the page edges can.
    """
    pts = np.asarray(points, float).reshape(-1, 2)
    if len(pts) == 0:
        return None
    centre = np.asarray(centre, float)
    row_step, col_step = -J[:, 0] * PITCH, -J[:, 1] * PITCH
    row_step, col_step = align_to_data(pts, row_step, col_step)
    anchor = pts[np.argmin(np.linalg.norm(pts - centre, axis=1))]
    p0 = anchor.copy()
    for _ in range(3):  # assign integer lattice coordinates, then refit the lattice to them
        L = np.column_stack([row_step, col_step])
        ij = np.rint(np.linalg.solve(L, (pts - p0).T).T).astype(int)
        A = np.column_stack([np.ones(len(pts)), ij])
        if len(np.unique(ij, axis=0)) >= 3 and np.linalg.matrix_rank(A) == 3:
            sol, *_ = np.linalg.lstsq(A, pts, rcond=None)
            p0, row_step, col_step = sol[0], sol[1], sol[2]
    L = np.column_stack([row_step, col_step])
    ij = np.rint(np.linalg.solve(L, (pts - p0).T).T).astype(int)
    # Drop detections that don't sit on the lattice (clutter): more than 30% of a step off a node.
    resid = np.linalg.norm(pts - (p0 + ij @ L.T), axis=1)
    keep = resid < 0.3 * min(np.linalg.norm(row_step), np.linalg.norm(col_step))
    pts, ij = pts[keep], ij[keep]
    if len(pts) == 0:
        return None
    w, h = size
    best, scores = None, []
    for r0 in range(-ij[:, 0].min(), len(ROWS) - ij[:, 0].max()):
        for c0 in range(-ij[:, 1].min(), COLS - ij[:, 1].max()):
            seen = {(i + r0, j + c0) for i, j in ij}
            missing = 0
            for r in range(len(ROWS)):
                for c in range(COLS):
                    u, v = p0 + (r - r0) * row_step + (c - c0) * col_step
                    if (r, c) not in seen and margin < u < w - margin and margin < v < h - margin:
                        missing += 1
            agree = page_agreement(paper, p0, row_step, col_step, r0, c0) if paper is not None else 0.0
            key = (missing, -round(agree, 2))  # agreement to 1%: closer than that is a tie
            scores.append(key)
            if best is None or key < best[0]:
                best = (key, r0, c0)
    if best is None:  # detections span more than the sheet: not this sheet's lattice
        return None
    _, r0, c0 = best
    nodes = {}
    found = {(i + r0, j + c0): pts[k] for k, (i, j) in enumerate(ij)}
    for r in range(len(ROWS)):
        for c in range(COLS):
            if (r, c) in found:
                u, v = found[(r, c)]
                nodes[label_of(r, c)] = (float(u), float(v), True)
            else:
                u, v = p0 + (r - r0) * row_step + (c - c0) * col_step
                nodes[label_of(r, c)] = (float(u), float(v), False)
    return Labelled(nodes, ambiguous=scores.count(best[0]) > 1, n_detected=len(pts),
                    row_step=row_step, col_step=col_step)
