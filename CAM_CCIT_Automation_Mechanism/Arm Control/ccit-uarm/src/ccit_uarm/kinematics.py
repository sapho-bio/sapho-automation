"""uArm Swift Pro kinematics in the firmware's Cartesian convention.

Positions are tool-tip coordinates in mm, base frame (see config/robot.yaml).
Joint vector q = (yaw, a, b, wrist_yaw) in radians, where `a` is the lower-arm
elevation, `b` the upper-arm depression (both absolute, from horizontal) and
`wrist_yaw` the end-effector servo (relative to the arm).
"""

from dataclasses import dataclass

import numpy as np

from ccit_uarm import config


class Unreachable(ValueError):
    pass


@dataclass(frozen=True)
class ArmGeometry:
    base_height: float
    shoulder_offset: float
    lower_arm: float
    upper_arm: float
    front_offset: float
    down_offset: float
    lower_limits: tuple[float, float]  # rad
    upper_limits: tuple[float, float]
    interior_limits: tuple[float, float]
    base_limits: tuple[float, float]
    min_radius: float
    max_radius: float

    @classmethod
    def from_config(cls, tool: str = "suction") -> "ArmGeometry":
        k = config.robot()["kinematics"]
        t = config.robot()["tools"][tool]
        rad = lambda lim: tuple(np.deg2rad(lim))  # noqa: E731
        return cls(
            base_height=k["base_height"],
            shoulder_offset=k["shoulder_offset"],
            lower_arm=k["lower_arm"],
            upper_arm=k["upper_arm"],
            front_offset=t["front_offset"],
            down_offset=t["down_offset"],
            lower_limits=rad(k["lower_limits"]),
            upper_limits=rad(k["upper_limits"]),
            interior_limits=rad(k["interior_limits"]),
            base_limits=rad(k["base_limits"]),
            min_radius=k["min_radius"],
            max_radius=k["max_radius"],
        )


def fk(geom: ArmGeometry, q) -> np.ndarray:
    """Tool-tip position (mm) for joints q = (yaw, a, b[, wrist_yaw])."""
    yaw, a, b = q[0], q[1], q[2]
    stretch = geom.shoulder_offset + geom.lower_arm * np.cos(a) + geom.upper_arm * np.cos(b) + geom.front_offset
    z = geom.base_height + geom.lower_arm * np.sin(a) - geom.upper_arm * np.sin(b) - geom.down_offset
    return np.array([stretch * np.cos(yaw), stretch * np.sin(yaw), z])


def ik(geom: ArmGeometry, pos, wrist_yaw: float = 0.0, check_limits: bool = True) -> np.ndarray:
    """Joints (yaw, a, b, wrist_yaw) placing the tool tip at pos (mm). Raises Unreachable."""
    x, y, z = pos
    r = np.hypot(x, y)
    if check_limits and not (geom.min_radius <= r <= geom.max_radius):
        raise Unreachable(f"radius {r:.1f} mm outside [{geom.min_radius}, {geom.max_radius}]")
    yaw = np.arctan2(y, x)
    s = r - geom.shoulder_offset - geom.front_offset  # horizontal, shoulder -> wrist
    h = z + geom.down_offset - geom.base_height  # vertical, shoulder -> wrist
    L1, L2 = geom.lower_arm, geom.upper_arm
    d = np.hypot(s, h)
    if not (abs(L1 - L2) <= d <= L1 + L2):
        raise Unreachable(f"wrist distance {d:.1f} mm outside the arm's span")
    gamma = np.arctan2(h, s)
    alpha = np.arccos(np.clip((L1**2 + d**2 - L2**2) / (2 * L1 * d), -1, 1))
    a = gamma + alpha  # elbow-up
    b = np.arctan2(-(h - L1 * np.sin(a)), s - L1 * np.cos(a))
    q = np.array([yaw, a, b, wrist_yaw])
    if check_limits:
        try:
            check_joint_limits(geom, q)
        except Unreachable as e:
            raise Unreachable(f"({x:.1f}, {y:.1f}, {z:.1f}): {e}") from None
    return q


def check_joint_limits(geom: ArmGeometry, q) -> None:
    yaw, a, b = q[0], q[1], q[2]
    interior = np.pi - a - b
    for label, v, (lo, hi) in [
        ("base", yaw, geom.base_limits),
        ("lower arm", a, geom.lower_limits),
        ("upper arm", b, geom.upper_limits),
        ("elbow interior", interior, geom.interior_limits),
    ]:
        if not (lo - 1e-9 <= v <= hi + 1e-9):
            raise Unreachable(f"{label} angle {np.rad2deg(v):.1f} deg outside [{np.rad2deg(lo):.1f}, {np.rad2deg(hi):.1f}]")


def reachable(geom: ArmGeometry, pos) -> bool:
    try:
        ik(geom, pos)
        return True
    except Unreachable:
        return False
