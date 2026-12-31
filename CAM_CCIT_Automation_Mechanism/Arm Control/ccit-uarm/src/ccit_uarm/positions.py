"""Named arm positions (config/positions.yaml) and named paths of them (config/paths.yaml), saved from
the joint UI and reusable by sequencing code.

Stored as joint angles (yaw, a, b, wrist) in degrees, the firmware convention the UI shows, not as
Cartesian points: joint angles replay exactly, with no IK ambiguity or frame-calibration drift.
"""

from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from ccit_uarm import config

POSITIONS_FILE = config.CONFIG_DIR / "positions.yaml"
HEADER = ("# Named uArm positions, saved from scripts/joint_ui.py. Joint angles in degrees:\n"
          "# yaw = base (0 = straight ahead), a = shoulder / lower arm, b = elbow / upper arm, wrist = servo (0 = centred).\n")


@dataclass
class Position:
    yaw: float
    a: float
    b: float
    wrist: float = 0.0

    @property
    def joints(self) -> tuple[float, float, float]:
        return self.yaw, self.a, self.b


def load(path: Path | None = None) -> dict[str, Position]:
    """All saved positions by name, in file order (empty if there's no file yet)."""
    path = Path(path or POSITIONS_FILE)
    if not path.exists():
        return {}
    d = yaml.safe_load(path.read_text()) or {}
    return {str(name): Position(**p) for name, p in d.items()}


def save(positions: dict[str, Position], path: Path | None = None) -> None:
    """Write all positions. Via a temporary file, so a crash mid-write can't lose the existing ones."""
    path = Path(path or POSITIONS_FILE)
    body = {name: {k: round(float(v), 2) for k, v in asdict(p).items()} for name, p in positions.items()}
    tmp = path.with_suffix(".yaml.tmp")
    tmp.write_text(HEADER + yaml.safe_dump(body, sort_keys=False))
    tmp.replace(path)


# ------------------------------------------------------------- paths
PATHS_FILE = config.CONFIG_DIR / "paths.yaml"
PATHS_HEADER = ("# Named paths of saved positions (config/positions.yaml), saved from scripts/joint_ui.py.\n"
                "# Each step: the position's name and the leg's time in seconds. Steps refer to positions by name,\n"
                "# so updating a saved position changes every path that uses it.\n")


@dataclass
class Step:
    position: str
    seconds: float


def load_paths(path: Path | None = None) -> dict[str, list[Step]]:
    """All saved paths by name, in file order (empty if there's no file yet)."""
    path = Path(path or PATHS_FILE)
    if not path.exists():
        return {}
    d = yaml.safe_load(path.read_text()) or {}
    return {str(name): [Step(str(s["position"]), float(s["seconds"])) for s in steps or []] for name, steps in d.items()}


def save_paths(paths: dict[str, list[Step]], path: Path | None = None) -> None:
    """Write all paths, via a temporary file like `save`."""
    path = Path(path or PATHS_FILE)
    body = {name: [{"position": s.position, "seconds": round(float(s.seconds), 3)} for s in steps]
            for name, steps in paths.items()}
    tmp = path.with_suffix(".yaml.tmp")
    tmp.write_text(PATHS_HEADER + yaml.safe_dump(body, sort_keys=False))
    tmp.replace(path)
