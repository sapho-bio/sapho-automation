"""The arm's measured joint envelope (config/joint_limits.yaml, written by scripts/measure_limits.py).

The firmware's limit constants (a 0-130, b 0-90, elbow interior 10-151 deg) are a box. The real
arm's reach is not: on 2026-12-08 the shoulder stopped physically at a = 78 deg with the elbow
above 45 deg, well inside that box. So the shoulder's range is measured at several elbow angles
(`lower_at_upper`), the elbow's at several shoulder angles (`upper_at_lower`), and the base once.
A pose must sit inside both, by `margin_deg`; between two measured rows the stricter one
applies. Outside the measured rows nothing is allowed: unexplored is not safe.
"""

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import yaml

from ccit_uarm import config
from ccit_uarm.kinematics import Unreachable

LIMITS_FILE = config.CONFIG_DIR / "joint_limits.yaml"


@dataclass
class Row:
    """At `at` deg of the other joint, this joint stopped at `lo` / `hi` deg, for the reasons given
    (`stall`: the joint physically stopped; `table`: the sweep was ended to keep the tool off the
    table; `firmware`: the firmware's own limit, beyond which it can't go; `end`: nothing stopped it)."""

    at: float
    lo: float
    hi: float
    why_lo: str = "stall"
    why_hi: str = "stall"


@dataclass
class JointEnvelope:
    base: tuple[float, float] | None = None
    lower_at_upper: list[Row] = field(default_factory=list)  # shoulder a ranges, by elbow b
    upper_at_lower: list[Row] = field(default_factory=list)  # elbow b ranges, by shoulder a
    margin_deg: float = 3.0
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------- queries
    @staticmethod
    def _range(rows: list[Row], at: float) -> tuple[float, float] | None:
        """This joint's (lo, hi) at `at` deg of the other; None outside the measured rows.

        Between two rows the stricter of the two applies, not a linear blend: a stop can appear
        abruptly (the shoulder's jumped from ~48 to 78 deg between elbow 45 and 60), and
        unexplored is not safe. More rows (--upper / --lower) loosen this.
        """
        if not rows:
            return None
        rows = sorted(rows, key=lambda r: r.at)
        if not rows[0].at - 1e-9 <= at <= rows[-1].at + 1e-9:
            return None
        for r in rows:
            if abs(r.at - at) < 1e-9:
                return r.lo, r.hi
        k = next(k for k, r in enumerate(rows) if r.at > at)
        left, right = rows[k - 1], rows[k]
        return max(left.lo, right.lo), min(left.hi, right.hi)

    def check(self, q_deg) -> None:
        """Raise Unreachable unless joints (yaw, a, b) in deg are inside the envelope by the margin."""
        yaw, a, b = (float(v) for v in q_deg[:3])
        m = self.margin_deg
        if self.base is not None and not self.base[0] + m - 1e-9 <= yaw <= self.base[1] - m + 1e-9:
            raise Unreachable(f"base {yaw:.1f} deg is outside the measured range "
                              f"{self.base[0] + m:.1f} to {self.base[1] - m:.1f} (incl. {m:g} deg margin)")
        for name, v, rows, other, at in (("shoulder (a)", a, self.lower_at_upper, "elbow", b),
                                         ("elbow (b)", b, self.upper_at_lower, "shoulder", a)):
            if not rows:
                continue
            r = self._range(rows, at)
            if r is None:
                span = (min(x.at for x in rows), max(x.at for x in rows))
                raise Unreachable(f"{other} {at:.1f} deg is outside the measured {span[0]:.0f} to {span[1]:.0f} deg")
            if not r[0] + m - 1e-9 <= v <= r[1] - m + 1e-9:
                raise Unreachable(f"{name} {v:.1f} deg is outside the measured {r[0] + m:.1f} to {r[1] - m:.1f} "
                                  f"at {other} {at:.1f} deg (incl. {m:g} deg margin)")

    # ------------------------------------------------------------- persistence
    @classmethod
    def load(cls, path: Path | None = None) -> "JointEnvelope | None":
        path = path or LIMITS_FILE
        if not Path(path).exists():
            return None
        d = yaml.safe_load(Path(path).read_text()) or {}
        rows = lambda key: [Row(**r) for r in d.get(key, [])]  # noqa: E731
        return cls(base=tuple(d["base"]["range"]) if d.get("base") else None,
                   lower_at_upper=rows("lower_at_upper"), upper_at_lower=rows("upper_at_lower"),
                   margin_deg=d.get("margin_deg", 3.0), meta=d.get("meta", {}))

    def save(self, path: Path | None = None) -> None:
        path = path or LIMITS_FILE
        row = lambda r: {"at": round(float(r.at), 2), "lo": round(float(r.lo), 2), "hi": round(float(r.hi), 2),  # noqa: E731
                         "why_lo": r.why_lo, "why_hi": r.why_hi}
        d = {"meta": {"measured": date.today().isoformat(), **self.meta},
             "margin_deg": self.margin_deg,
             "base": {"range": [round(float(v), 2) for v in self.base]} if self.base else None,
             "lower_at_upper": [row(r) for r in sorted(self.lower_at_upper, key=lambda r: r.at)],
             "upper_at_lower": [row(r) for r in sorted(self.upper_at_lower, key=lambda r: r.at)]}
        header = ("# Measured joint envelope of this uArm (scripts/measure_limits.py). Degrees, firmware joint convention:\n"
                  "# yaw = base (0 = straight ahead), a = shoulder / lower arm, b = elbow / upper arm.\n"
                  "# lower_at_upper: shoulder range [lo, hi] at elbow angle `at`; upper_at_lower: elbow range at shoulder `at`.\n"
                  "# why: stall = joint physically stopped; table = sweep ended to keep the tool off the table;\n"
                  "#      firmware = the firmware's own limit (it can't go further); end = nothing stopped it.\n"
                  "#      Moves must stay margin_deg inside.\n")
        Path(path).write_text(header + yaml.safe_dump(d, sort_keys=False))
