"""Config loading. YAML files live in <repo>/config and use mm / deg."""

from functools import cache
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "config"


@cache
def load(name: str) -> dict:
    """Load config/<name>.yaml (cached; treat the result as read-only)."""
    with open(CONFIG_DIR / f"{name}.yaml") as f:
        return yaml.safe_load(f)


def robot() -> dict:
    return load("robot")
