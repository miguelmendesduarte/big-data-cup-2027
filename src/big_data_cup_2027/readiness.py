"""How ready the goalie is when the shot is released."""

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field

from .cleaning import CleanShot
from .core.config import Settings
from .coverage import pct_covered
from .events import GOAL_LINE_X_FT, ReleaseKind

_Array = npt.NDArray[np.float64]
_NET_CENTRE = np.array([GOAL_LINE_X_FT, 0.0])


class Readiness(BaseModel):
    """Goalie stance and position at release for one shot.

    "Along" and "across" are relative to the line from the net centre to the puck,
    on the ice (x, y). Across is positive toward +y.
    """

    model_config = ConfigDict(frozen=True)

    release: ReleaseKind = Field(
        description="How the release was found; estimated releases are less certain."
    )
    closing_speed_fts: float = Field(
        description="Mean MID_HIP speed along the line, over the window before "
        "release; positive toward the puck."
    )
    lateral_speed_fts: float = Field(
        description="Mean MID_HIP speed across the line, over the same window: the "
        "slide still unfinished at release."
    )
    stance_width_ft: float = Field(description="Distance between the ankles.")
    hip_height_ft: float = Field(
        description="MID_HIP height above the ice; lower is a deeper crouch."
    )
    depth_ft: float = Field(
        description="Distance of the ankle midpoint from the net centre, along the line."
    )
    angle_error_ft: float = Field(
        description="Offset of the ankle midpoint from the line, across it."
    )
    coverage_pct: float = Field(
        description="Share of the net the body covers, as seen from the puck, 0 to 100."
    )


def measure_readiness(clean: CleanShot, settings: Settings) -> Readiness:
    """Measure the goalie's readiness at release for one shot.

    Everything is taken at the release frame except the hip speeds, which average
    over the `readiness_window_s` before it. The puck is taken where it was last
    seen at or before release, since a hidden release left from there.

    Args:
        clean: Cleaned shot with its events.
        settings: Application settings; uses the readiness window and the coverage
            tracking error.

    Returns:
        The shot's readiness features.

    Raises:
        ValueError: If the window starts before the first frame, or the puck is
            never seen up to release.
    """
    shot, events = clean.shot, clean.events
    name = f"{shot.metadata.participant_id}_{shot.metadata.shot_number}"
    start_s = events.release_s - settings.readiness_window_s
    if start_s < shot.time_s[0]:
        raise ValueError(f"{name}: readiness window starts before the first frame")
    release = int(np.searchsorted(shot.time_s, events.release_s))
    first = int(np.searchsorted(shot.time_s, start_s))

    seen = np.flatnonzero(np.isfinite(shot.puck[: release + 1]).all(axis=1))
    if not seen.size:
        raise ValueError(f"{name}: puck never seen up to release")
    puck = shot.puck[seen[-1]]
    toward = puck[:2] - _NET_CENTRE
    unit = toward / np.linalg.norm(toward)

    hip = shot.joint("MID_HIP")
    left, right = shot.joint("LEFT_ANKLE")[release], shot.joint("RIGHT_ANKLE")[release]
    feet = (left + right)[:2] / 2
    depth, angle = _along_across(feet - _NET_CENTRE, unit)
    window_s = float(shot.time_s[release] - shot.time_s[first])
    closing, lateral = _along_across((hip[release] - hip[first])[:2] / window_s, unit)

    return Readiness(
        release=events.release,
        closing_speed_fts=closing,
        lateral_speed_fts=lateral,
        stance_width_ft=float(np.linalg.norm(left - right)),
        hip_height_ft=float(hip[release, 2]),
        depth_ft=depth,
        angle_error_ft=angle,
        coverage_pct=pct_covered(puck, shot.joints[release], settings),
    )


def _along_across(vector: _Array, unit: _Array) -> tuple[float, float]:
    """Split a 2D vector into its parts along `unit` and across it (positive toward +y)."""
    along = float(vector @ unit)
    across = float(unit[1] * vector[0] - unit[0] * vector[1])
    return along, across
