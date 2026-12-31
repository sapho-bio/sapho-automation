"""Hardware-agnostic robot API.

The API mirrors what the uArm Swift Pro firmware exposes over serial G-code, so
higher-level code (vial-switching sequences) stays independent of the transport:

    move_to            G0 X Y Z F       (blocking; mm, speed in mm/s)
    get_position       P2220            (the firmware's belief, from its own FK)
    set_wrist          G2202 N3 V
    set_suction        M2231 V1/V0
    set_gripper        M2232 V1/V0
    suction_limit_switch  P2233
"""

from abc import ABC, abstractmethod

import numpy as np


class RobotInterface(ABC):
    tool: str

    @abstractmethod
    def move_to(self, pos, speed: float | None = None) -> None:
        """Straight-line move of the tool tip to pos (mm). Raises kinematics.Unreachable."""

    @abstractmethod
    def get_position(self) -> np.ndarray:
        """Tool-tip position (mm) as the robot believes it to be."""

    @abstractmethod
    def set_wrist(self, angle_deg: float) -> None:
        """End-effector servo angle relative to the arm (0 = aligned)."""

    @abstractmethod
    def set_suction(self, on: bool) -> None: ...

    @abstractmethod
    def set_gripper(self, closed: bool) -> None: ...

    @abstractmethod
    def suction_limit_switch(self) -> bool:
        """True while the suction cup is pressed against something."""

    @abstractmethod
    def wait(self, seconds: float) -> None: ...

    def descend_until_contact(self, z_min: float, step: float = 1.0, speed: float = 20.0) -> float | None:
        """Step down until the limit switch trips. Returns the contact z (mm), or None."""
        x, y, z = self.get_position()
        while z - step >= z_min:
            z -= step
            self.move_to((x, y, z), speed=speed)
            if self.suction_limit_switch():
                return z
        return None
