"""A rendered stand-in for the wrist camera looking down at the calibration sheet: for tests and `--fake`.

Pinhole camera looking straight down from the tool (plus a fixed mount offset), turning with the base yaw,
with some barrel distortion like the real 2.8 mm lens. The sheet as printed (sapho-uarm `hw_calibrate.py
sheet`): 250 x 195 mm page, rings 10 / 12 / 16 mm and a +-9 mm cross per target, 0.15 mm lines, and a label
block up and right of each target (clutter for the detector, as the real 4 mm text is).
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

from ccit_uarm.vision.sheet import COLS, PITCH, ROWS


@dataclass
class SimView:
    sheet_xy: tuple = (235.0, 10.0)   # base-frame position of the grid centre, mm
    sheet_deg: float = 4.0           # sheet rotation from facing the arm squarely
    cam_radial: float = 46.5         # camera centre - cup, mm (sapho-uarm mount 2 fit)
    cam_tangential: float = 1.5
    cam_above_tool: float = 12.0     # camera height above the cup tip, mm (fitted to real frames, 2026-12-08)
    f_px: float = 257.0              # fitted to real frames (2026-12-08)
    k1: float = -0.3                 # barrel distortion, normalised radius (the real page edge bends visibly)
    size: tuple = (320, 240)
    mirror: bool = False             # flip the image, to test that nothing assumes a handedness
    # Capped vials standing on the table: (x, y, lid diameter, lid top height, (B, G, R)), mm. render_bgr draws
    # their lids (render, the grayscale view, leaves them out: the sheet tests don't need them).
    lids: list = field(default_factory=list)

    def targets(self) -> dict:
        """Base-frame xy of every target."""
        th = np.deg2rad(self.sheet_deg)
        # Sheet frame: x right, y up the page (toward the arm). Facing the arm squarely at the grid centre's
        # bearing: +y points at the base, +x is counter-clockwise around it.
        b = np.arctan2(self.sheet_xy[1], self.sheet_xy[0]) + th
        ey = -np.array([np.cos(b), np.sin(b)])
        ex = np.array([-np.sin(b), np.cos(b)])
        out = {}
        for i, r in enumerate(ROWS):
            for c in range(COLS):
                sx, sy = (c - (COLS - 1) / 2) * PITCH, ((len(ROWS) - 1) / 2 - i) * PITCH
                out[f"{r}{c + 1}"] = np.asarray(self.sheet_xy) + sx * ex + sy * ey
        return out

    def render(self, tool_xyz, rng=None) -> np.ndarray:
        """Grayscale frame (uint8) seen with the cup tip at `tool_xyz` (base frame, mm)."""
        rng = rng or np.random.default_rng(0)
        w, h = self.size
        x, y, z = tool_xyz
        yaw = np.arctan2(y, x)
        ur, ut = np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])
        cam = np.array([x, y]) + self.cam_radial * ur + self.cam_tangential * ut
        hc = z + self.cam_above_tool
        ss = 3  # supersample so 0.15 mm lines still darken pixels in proportion
        us, vs = np.meshgrid((np.arange(w * ss) + 0.5) / ss, (np.arange(h * ss) + 0.5) / ss)
        xn, yn = (us - w / 2) / self.f_px, (vs - h / 2) / self.f_px
        r2 = xn * xn + yn * yn
        und = 1.0 / (1.0 + self.k1 * r2)  # inverse of the barrel model, close enough for a test image
        xn, yn = xn * und, yn * und
        if self.mirror:
            xn = -xn
        # Image right = +radial, image down = -tangential (config: camera looks down, image up = +y).
        wx = cam[0] + hc * (xn * ur[0] - yn * ut[0])
        wy = cam[1] + hc * (xn * ur[1] - yn * ut[1])
        img = np.full(wx.shape, 0.42, np.float32)  # wooden table
        th = np.deg2rad(self.sheet_deg)
        b = np.arctan2(self.sheet_xy[1], self.sheet_xy[0]) + th
        ey = -np.array([np.cos(b), np.sin(b)])
        ex = np.array([-np.sin(b), np.cos(b)])
        sx = (wx - self.sheet_xy[0]) * ex[0] + (wy - self.sheet_xy[1]) * ex[1]
        sy = (wx - self.sheet_xy[0]) * ey[0] + (wy - self.sheet_xy[1]) * ey[1]
        page = (np.abs(sx) < 125) & (sy < 92) & (sy > 92 - 195)
        img[page] = 0.92
        lw = 0.15
        for (tx, ty) in [((c - (COLS - 1) / 2) * PITCH, ((len(ROWS) - 1) / 2 - i) * PITCH)
                         for i in range(len(ROWS)) for c in range(COLS)]:
            dx, dy = sx - tx, sy - ty
            near = (np.abs(dx) < 12) & (np.abs(dy) < 12)
            if not near.any():
                continue
            d = np.hypot(dx, dy)
            ink = np.zeros_like(img, bool)
            for dia in (10.0, 12.0, 16.0):
                ink |= np.abs(d - dia / 2) < lw / 2
            ink |= ((np.abs(dy) < lw / 2) & (np.abs(dx) < 9)) | ((np.abs(dx) < lw / 2) & (np.abs(dy) < 9))
            img[ink & page] = 0.08
            label = (dx > 6) & (dx < 11) & (dy > 6) & (dy < 10) & page  # the label's text, as a hatch
            img[label & ((np.floor(dx * 3) % 2) == 0)] = 0.25
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        img = cv2.GaussianBlur(img, (0, 0), 0.6)
        img = img + rng.normal(0, 0.015, img.shape).astype(np.float32)
        return np.clip(img * 255, 0, 255).astype(np.uint8)

    def render_bgr(self, tool_xyz, rng=None) -> np.ndarray:
        """Colour frame: the grayscale view, plus the vial lids seen from above (perspective: a lid's top is
        nearer the camera than the table, so it shows bigger and shifted outward from the image centre)."""
        img = cv2.cvtColor(self.render(tool_xyz, rng), cv2.COLOR_GRAY2BGR)
        if not self.lids:
            return img
        w, h = self.size
        x, y, z = tool_xyz
        yaw = np.arctan2(y, x)
        ur, ut = np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])
        cam = np.array([x, y]) + self.cam_radial * ur + self.cam_tangential * ut
        hc = z + self.cam_above_tool
        us, vs = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        xn, yn = (us - w / 2) / self.f_px, (vs - h / 2) / self.f_px
        und = 1.0 / (1.0 + self.k1 * (xn * xn + yn * yn))
        xn, yn = xn * und, yn * und
        if self.mirror:
            xn = -xn
        for lx, ly, dia, top, bgr in sorted(self.lids, key=lambda l: l[3]):  # taller lids drawn last (on top)
            d = hc - top
            if d <= 1.0:
                continue
            wx = cam[0] + d * (xn * ur[0] - yn * ut[0])
            wy = cam[1] + d * (xn * ur[1] - yn * ut[1])
            r = np.hypot(wx - lx, wy - ly)
            on = r < dia / 2
            shade = np.clip(1.0 - 0.25 * (r / (dia / 2)) ** 2, 0, 1)[on]  # a little darker at the rim
            img[on] = (np.asarray(bgr, float)[None, :] * shade[:, None]).astype(np.uint8)
        return img

    def project(self, tool_xyz, xy) -> np.ndarray:
        """Pixel (index coordinates: pixel i's centre is i) where table point xy appears from `tool_xyz`:
        the exact inverse of `render`'s mapping, for checking accuracy in tests."""
        w, h = self.size
        x, y, z = tool_xyz
        yaw = np.arctan2(y, x)
        ur, ut = np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])
        cam = np.array([x, y]) + self.cam_radial * ur + self.cam_tangential * ut
        rel = np.asarray(xy, float) - cam
        hc = z + self.cam_above_tool
        xu, yu = rel @ ur / hc, -(rel @ ut) / hc  # undistorted normalised coords
        if self.mirror:
            xu = -xu
        xd, yd = xu, yu  # render: undistorted = distorted / (1 + k1 r_d^2); invert by fixed point
        for _ in range(50):
            f = 1.0 + self.k1 * (xd * xd + yd * yd)
            xd, yd = xu * f, yu * f
        if self.mirror:
            xd = -xd
        return np.array([w / 2 + self.f_px * xd - 0.5, h / 2 + self.f_px * yd - 0.5])
