"""Findings behind the report: what drives open net at release, and why it matters."""

from typing import Final

import numpy as np
import numpy.typing as npt
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field

from .cleaning import CleanShot
from .core.config import Settings
from .coverage import GRID_Y_FT, GRID_Z_FT, open_mask, pct_covered
from .events import NET_HALF_WIDTH_FT, NET_HEIGHT_FT
from .net_given_away import _position
from .readiness import Readiness, measure_readiness

_Array = npt.NDArray[np.float64]

# Readiness features tested as drivers. Angle error and lateral speed count by size
# only: 1 ft off to either side is the same miss.
_FEATURES: Final[tuple[str, ...]] = (
    "hip_height_ft",
    "angle_error_ft",
    "depth_ft",
    "stance_width_ft",
    "closing_speed_fts",
    "lateral_speed_fts",
)
_BY_SIZE: Final = frozenset({"angle_error_ft", "lateral_speed_fts"})


class Driver(BaseModel):
    """How strongly one readiness feature goes with open net, at the same shooter spot."""

    model_config = ConfigDict(frozen=True)

    feature: str = Field(description="Readiness field name, e.g. hip_height_ft.")
    rho_all: float = Field(
        description="Partial rank correlation with open net on all usable shots."
    )
    rho_observed: float = Field(
        description="The same on shots whose release was seen, not estimated."
    )


class SpotOpen(BaseModel):
    """How open the spot an on-net shot went to was, against the whole net."""

    model_config = ConfigDict(frozen=True)

    shot_number: str = Field(description="Shot identifier, e.g. S0001.")
    spot_open_pct: float = Field(
        description="Chance the crossing spot was open at release, seen from the "
        "release point, 0 to 100."
    )
    net_open_pct: float = Field(
        description="Share of the whole net open at release, 0 to 100."
    )


class Response(BaseModel):
    """What changed between release and the puck reaching the goalie, for one shot.

    Both moments are seen from the release point, so they compare directly.
    """

    model_config = ConfigDict(frozen=True)

    shot_number: str = Field(description="Shot identifier, e.g. S0001.")
    flight_s: float = Field(description="Time from release to arrival.")
    net_open_release_pct: float = Field(
        description="Share of the whole net open at release, 0 to 100."
    )
    net_open_arrival_pct: float = Field(
        description="Share of the whole net open at arrival, 0 to 100."
    )
    spot_open_release_pct: float = Field(
        description="Chance the crossing spot was open at release, 0 to 100."
    )
    spot_open_arrival_pct: float = Field(
        description="Chance the crossing spot was open at arrival, 0 to 100."
    )


def drivers(cleaned: list[CleanShot], settings: Settings) -> list[Driver]:
    """Rank how each readiness feature goes with open net, shooter position held fixed.

    For each feature: Spearman partial correlation with open net, controlling for
    the release point's distance and angle from the net, the same position terms
    that set "usual" in Net Given Away. Ranks keep one odd shot from swinging the
    result. Positive means more of the feature, more net open. Shots with an
    `unreliable` release are left out.

    Args:
        cleaned: Cleaned shots with their events, from `clean_shots`.
        settings: Application settings; uses the readiness window and the coverage
            tracking error.

    Returns:
        One driver per feature, in `_FEATURES` order.
    """
    usable = [c for c in cleaned if c.events.release != "unreliable"]
    ready = [measure_readiness(c, settings) for c in usable]
    position = np.array([_position(c.events.release_xyz) for c in usable])
    open_pct = np.array([100 - r.coverage_pct for r in ready])
    observed = np.array([r.release == "observed" for r in ready])
    every = np.ones(len(usable), dtype=bool)

    result = []
    for name in _FEATURES:
        values = np.array([_feature(r, name) for r in ready])
        rho_all, rho_obs = (
            _partial_rank(values[m], open_pct[m], position[m])
            for m in (every, observed)
        )
        logger.info(
            f"{name}: {rho_all:+.2f} on {every.sum()} shots, "
            f"{rho_obs:+.2f} on {observed.sum()} observed"
        )
        result.append(Driver(feature=name, rho_all=rho_all, rho_observed=rho_obs))
    return result


def shots_into_holes(cleaned: list[CleanShot], settings: Settings) -> list[SpotOpen]:
    """For each on-net shot, how open its crossing spot was at release.

    On net means the shot crossed the goal line between the posts and under the
    bar. The spot is the 1 in net cell nearest the crossing point, read from the
    open mask seen from the release point with the pose at release. Shots with an
    `unreliable` release are left out.

    Args:
        cleaned: Cleaned shots with their events, from `clean_shots`.
        settings: Application settings; uses the readiness window and the coverage
            tracking error.

    Returns:
        One entry per usable on-net shot, in file-name order.
    """
    result = []
    for c in _on_net(cleaned):
        net, spot = _open_at(c, c.events.release_s, settings)
        result.append(
            SpotOpen(
                shot_number=c.shot.metadata.shot_number,
                spot_open_pct=spot,
                net_open_pct=net,
            )
        )

    spots = np.array([s.spot_open_pct for s in result])
    nets = np.array([s.net_open_pct for s in result])
    logger.info(
        f"{len(result)} on-net shots: spot median {np.median(spots):.0f}% open, whole "
        f"net {np.median(nets):.0f}%; {(spots > nets).sum()} went to a more-open spot"
    )
    return result


def responses(cleaned: list[CleanShot], settings: Settings) -> list[Response]:
    """For each on-net shot, open net and open spot at release and at arrival.

    Arrival is when the puck reached the goalie (`ShotEvents.arrival_s`). Both
    moments are seen from the release point, so the change is the goalie's
    movement, not the puck's. The shots are those of `shots_into_holes`; the
    report picks its case studies from them.

    Args:
        cleaned: Cleaned shots with their events, from `clean_shots`.
        settings: Application settings; uses the coverage tracking error.

    Returns:
        One entry per usable on-net shot, in file-name order.
    """
    result = []
    for c in _on_net(cleaned):
        net_r, spot_r = _open_at(c, c.events.release_s, settings)
        net_a, spot_a = _open_at(c, c.events.arrival_s, settings)
        result.append(
            Response(
                shot_number=c.shot.metadata.shot_number,
                flight_s=c.events.arrival_s - c.events.release_s,
                net_open_release_pct=net_r,
                net_open_arrival_pct=net_a,
                spot_open_release_pct=spot_r,
                spot_open_arrival_pct=spot_a,
            )
        )
    logger.info(f"Response measured on {len(result)} on-net shots")
    return result


def _on_net(cleaned: list[CleanShot]) -> list[CleanShot]:
    """Shots with a usable release that crossed between the posts and under the bar."""
    return [
        c
        for c in cleaned
        if c.events.release != "unreliable"
        and abs(c.events.crossing_y_ft) < NET_HALF_WIDTH_FT
        and c.events.crossing_z_ft <= NET_HEIGHT_FT
    ]


def _open_at(
    clean: CleanShot, time_s: float, settings: Settings
) -> tuple[float, float]:
    """Whole net open and crossing spot open (0 to 100), seen from the release point.

    The pose is the frame at `time_s`. The spot is the 1 in cell nearest the crossing.
    """
    shot, events = clean.shot, clean.events
    puck = np.array(events.release_xyz)
    joints = shot.joints[int(np.searchsorted(shot.time_s, time_s))]
    # ponytail: one 1 in cell, not the puck's 3 in width; fine while the gap is wide
    mask = open_mask(puck, joints, settings)
    row = np.abs(GRID_Z_FT - events.crossing_z_ft).argmin()
    col = np.abs(GRID_Y_FT - events.crossing_y_ft).argmin()
    return 100 - pct_covered(puck, joints, settings), float(100 * mask[row, col])


def _feature(ready: Readiness, name: str) -> float:
    """One readiness feature, by size where the side doesn't matter."""
    value = float(getattr(ready, name))
    return abs(value) if name in _BY_SIZE else value


def _partial_rank(a: _Array, b: _Array, controls: _Array) -> float:
    """Spearman correlation of a and b after removing the controls' ranks from both."""
    design = np.column_stack([np.ones(len(a)), *(_rank(c) for c in controls.T)])

    def residual(v: _Array) -> _Array:
        r = _rank(v)
        return r - design @ np.linalg.lstsq(design, r, rcond=None)[0]

    return float(np.corrcoef(residual(a), residual(b))[0, 1])


def _rank(v: _Array) -> _Array:
    """Ranks 0..n-1 (ties broken by order; continuous measurements rarely tie)."""
    return np.argsort(np.argsort(v)).astype(float)
