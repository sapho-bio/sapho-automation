"""The map between our base frame and the Swift Pro firmware's Cartesian frame: a kinematic error model.

The firmware turns a Cartesian target into joint angles with its own constants, and its encoders (AS5600)
report the angles it reached (P2200 pushed through `kinematics.fk` reproduces P2220 to 0.01 mm, H3). The
real arm then puts the tool where *its* geometry says, which differs: encoder zeros, link lengths and the
tool's front offset are a little off. So the map is: firmware xyz -> firmware joints (firmware IK) ->
corrected joints -> our xyz (true geometry), plus a table-height offset.

    a = a_fw + d_lower_deg,  b = b_fw + d_upper_deg
    lower_arm, upper_arm, front_offset = firmware's + d_lower_arm, d_upper_arm, d_front
    z = fk z + z_offset;  yaw = yaw_fw + yaw_deg

Why not a Cartesian correction: H2's camera run (2026-10-07) showed a reach error that curves with distance
(+1.8 / -1.2 / +1 mm near / mid / far) and the touch-offs a z error growing ~7.5 mm per 100 mm of reach.
One encoder-zero error explains both; a straight-line correction left 1.0 mm RMS, this leaves 0.28 mm.

Fitted by sapho-uarm's `scripts/hw_calibrate.py fit` (session H2, 2026-10-08). Works on single points and (N, 3) arrays.
"""

import dataclasses
from dataclasses import dataclass

import numpy as np

from ccit_uarm import config
from ccit_uarm.kinematics import ArmGeometry

PARAMS = ("d_lower_deg", "d_upper_deg", "d_lower_arm", "d_upper_arm", "d_front", "z_offset", "yaw_deg")


def firmware_geometry() -> ArmGeometry:
    """The geometry the firmware's IK uses: our link constants with its tool offsets (normal mode) and its
    tighter joint limits, so `kinematics.ik(firmware_geometry(), p)` refuses what the firmware would skip."""
    fg = config.robot()["hardware"]["firmware_geometry"]
    over = {k: tuple(np.deg2rad(v)) if k.endswith("limits") else v for k, v in fg.items()}
    return dataclasses.replace(ArmGeometry.from_config("suction"), **over)


def firmware_reach_slack(fw_xyz, geo: ArmGeometry | None = None) -> float:
    """mm by which firmware xyz clears the firmware's height-dependent minimum reach (negative = refused).

    fw 3.2 `inverse_kinematics` returns -1 when `s - front_offset < get_radius_from_height(z + down_offset)`
    (Marlin_main.cpp): close to the base, and more so low down. It is not a joint limit, so the
    joint-limit checks miss it. On 2026-12-08 the limit survey parked the arm at shoulder 80 / elbow 89.3
    deg (39.8 mm out of the 55.1 required); the next G2202 was built from that failed IK and the
    firmware hung, likely after driving the tool into the table.
    """
    g = geo or firmware_geometry()
    x, y, z = fw_xyz
    zw = z + g.down_offset
    if zw > 111.70:
        r = np.sqrt(max(158.8**2 - (215.87 - zw) ** 2, 0.0)) - 33.26
    else:
        r = np.sqrt(max(225.0**2 - (zw + 20.88) ** 2, 0.0)) - 97.45
    return float(np.hypot(x, y) - g.front_offset - (r - 44.5))


def _fk(g: ArmGeometry, a, b):
    stretch = g.shoulder_offset + g.lower_arm * np.cos(a) + g.upper_arm * np.cos(b) + g.front_offset
    z = g.base_height + g.lower_arm * np.sin(a) - g.upper_arm * np.sin(b) - g.down_offset
    return stretch, z


def _ik(g: ArmGeometry, stretch, z):
    """`kinematics.ik` on arrays, elbow-up, without limit checks (the targets were checked already)."""
    s = stretch - g.shoulder_offset - g.front_offset
    h = z + g.down_offset - g.base_height
    L1, L2 = g.lower_arm, g.upper_arm
    d = np.hypot(s, h)
    a = np.arctan2(h, s) + np.arccos(np.clip((L1**2 + d**2 - L2**2) / (2 * L1 * d), -1, 1))
    b = np.arctan2(-(h - L1 * np.sin(a)), s - L1 * np.cos(a))
    return a, b


@dataclass(frozen=True)
class FirmwareFrame:
    d_lower_deg: float = 0.0  # encoder zero error: true lower-arm elevation = firmware's + this
    d_upper_deg: float = 0.0
    d_lower_arm: float = 0.0  # mm, true link length - the firmware's
    d_upper_arm: float = 0.0
    d_front: float = 0.0  # mm, true tool front offset - the firmware's
    z_offset: float = 0.0  # mm, added to the corrected z (table height, down-offset error)
    yaw_deg: float = 0.0  # our yaw = firmware's + this (not observable with a free sheet pose: stays 0)

    @classmethod
    def from_config(cls, frame: dict) -> "FirmwareFrame":
        return cls(**{k: float(frame.get(k, 0.0)) for k in PARAMS})

    def vector(self) -> np.ndarray:
        return np.array([getattr(self, k) for k in PARAMS])

    @classmethod
    def from_vector(cls, v) -> "FirmwareFrame":
        return cls(**dict(zip(PARAMS, map(float, v))))

    def _geometries(self) -> tuple[ArmGeometry, ArmGeometry]:
        fw = firmware_geometry()
        true = dataclasses.replace(fw, lower_arm=fw.lower_arm + self.d_lower_arm, upper_arm=fw.upper_arm + self.d_upper_arm,
                                   front_offset=fw.front_offset + self.d_front)
        return fw, true

    def from_firmware(self, p_fw) -> np.ndarray:
        p = np.asarray(p_fw, float)
        fw, true = self._geometries()
        a, b = _ik(fw, np.hypot(p[..., 0], p[..., 1]), p[..., 2])
        stretch, z = _fk(true, a + np.deg2rad(self.d_lower_deg), b + np.deg2rad(self.d_upper_deg))
        yaw = np.arctan2(p[..., 1], p[..., 0]) + np.deg2rad(self.yaw_deg)
        return np.stack([stretch * np.cos(yaw), stretch * np.sin(yaw), z + self.z_offset], axis=-1)

    def to_firmware(self, p) -> np.ndarray:
        p = np.asarray(p, float)
        fw, true = self._geometries()
        a, b = _ik(true, np.hypot(p[..., 0], p[..., 1]), p[..., 2] - self.z_offset)
        stretch, z = _fk(fw, a - np.deg2rad(self.d_lower_deg), b - np.deg2rad(self.d_upper_deg))
        yaw = np.arctan2(p[..., 1], p[..., 0]) - np.deg2rad(self.yaw_deg)
        return np.stack([stretch * np.cos(yaw), stretch * np.sin(yaw), z], axis=-1)
