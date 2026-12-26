"""Net Given Away: open net at release against this goalie's usual from that spot."""

import numpy as np
import numpy.typing as npt
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, computed_field

from .cleaning import CleanShot
from .core.config import Settings
from .events import GOAL_LINE_X_FT
from .readiness import measure_readiness

_Array = npt.NDArray[np.float64]


class ShotScore(BaseModel):
    """Net Given Away for one shot."""

    model_config = ConfigDict(frozen=True)

    shot_number: str = Field(description="Shot identifier, e.g. S0001.")
    distance_ft: float = Field(
        description="Release point's distance from the net centre, on the ice."
    )
    angle_deg: float = Field(
        description="Release point's angle off straight out from the net: 0 is "
        "straight on, 90 is along the goal line."
    )
    open_pct: float = Field(
        description="Share of the net the body leaves open, seen from the release "
        "point, 0 to 100."
    )
    usual_pct: float = Field(
        description="Open net this goalie usually leaves from that spot, from the fit."
    )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def score_pts(self) -> float:
        """Net Given Away in percentage points; positive is more open than usual."""
        return self.open_pct - self.usual_pct


class NetGivenAway(BaseModel):
    """Scores for every usable shot, and the fit that sets "usual"."""

    model_config = ConfigDict(frozen=True)

    coefficients: tuple[float, float, float, float] = Field(
        description="usual = a + b·distance + c·angle + d·angle², as (a, b, c, d)."
    )
    r_squared: float = Field(
        description="Share of open net explained by shooter position, 0 to 1."
    )
    shots: list[ShotScore] = Field(
        description="One score per usable shot, in file-name order."
    )


def score_shots(cleaned: list[CleanShot], settings: Settings) -> NetGivenAway:
    """Score every usable shot by how much more net it left open than usual.

    "Usual" is a least-squares fit of open net on shooter distance, angle and
    angle² across the usable shots: this goalie's own usual from that spot. The
    angle² term lets open net stay flat in front of the net and drop at sharp
    angles. Shots with an `unreliable` release are left out: the pose at release
    is unknown.

    Args:
        cleaned: Cleaned shots with their events, from `clean_shots`.
        settings: Application settings; uses the readiness window and the coverage
            tracking error.

    Returns:
        The fit and one score per usable shot.

    Raises:
        ValueError: If no more usable shots than fitted coefficients remain.
    """
    usable = [c for c in cleaned if c.events.release != "unreliable"]
    if len(usable) <= 4:
        raise ValueError(f"only {len(usable)} usable shots: too few to fit 4 terms")

    distance, angle = np.array([_position(c.events.release_xyz) for c in usable]).T
    open_pct = np.array([
        100 - measure_readiness(c, settings).coverage_pct for c in usable
    ])
    coef, usual, r2 = fit_usual(distance, angle, open_pct)
    logger.info(
        f"Scored {len(usable)} shots ({len(cleaned) - len(usable)} unreliable left "
        f"out); shooter position explains {100 * r2:.0f}% of open net"
    )

    return NetGivenAway(
        coefficients=(float(coef[0]), float(coef[1]), float(coef[2]), float(coef[3])),
        r_squared=float(r2),
        shots=[
            ShotScore(
                shot_number=c.shot.metadata.shot_number,
                distance_ft=float(d),
                angle_deg=float(a),
                open_pct=float(o),
                usual_pct=float(u),
            )
            for c, d, a, o, u in zip(
                usable, distance, angle, open_pct, usual, strict=True
            )
        ],
    )


def fit_usual(
    distance: _Array, angle: _Array, open_pct: _Array
) -> tuple[_Array, _Array, float]:
    """Least-squares fit of open net on distance, angle and angle².

    Args:
        distance: Release point distance from the net centre per shot, in ft.
        angle: Release point angle per shot, in degrees (0 straight on).
        open_pct: Open net per shot, 0 to 100.

    Returns:
        Coefficients (a, b, c, d) of a + b·distance + c·angle + d·angle², the
        usual open net per shot, and R².
    """
    design = np.column_stack([np.ones(len(distance)), distance, angle, angle**2])
    coef, *_ = np.linalg.lstsq(design, open_pct, rcond=None)
    usual = design @ coef
    r2 = 1 - ((open_pct - usual) ** 2).sum() / ((open_pct - open_pct.mean()) ** 2).sum()
    return coef, usual, float(r2)


def _position(release_xyz: tuple[float, float, float]) -> tuple[float, float]:
    """Distance (ft) and angle (degrees) of the release point from the net centre."""
    x, y, _ = release_xyz
    out = GOAL_LINE_X_FT - x
    return float(np.hypot(out, y)), float(np.degrees(np.arctan2(abs(y), out)))
