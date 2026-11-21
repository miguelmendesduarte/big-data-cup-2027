"""Detect shot release and arrival at the goalie from puck tracking."""

from typing import Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, computed_field

from .core.config import Settings
from .loader import Shot

GOAL_LINE_X_FT = 89.0
NET_HALF_WIDTH_FT = 3.0
NET_HEIGHT_FT = 4.0
_GRAVITY_FTS2 = 32.174

ArrivalCause = Literal["turn", "hide", "plane"]
_Array = npt.NDArray[np.float64]


class ShotEvents(BaseModel):
    """Release and arrival of one shot, in seconds on the shot's time axis."""

    model_config = ConfigDict(frozen=True)

    release_s: float = Field(description="Time the puck started speeding up.")
    release_observed: bool = Field(
        description="False if the puck was hidden while speeding up, so release_s "
        "is late."
    )
    arrival_s: float = Field(description="Time the puck reached the goalie.")
    arrival_by: ArrivalCause = Field(
        description="What marked arrival: a sharp turn near the goalie, the puck "
        "disappearing, or the puck passing the goalie's hips."
    )
    arrival_gap_ft: float = Field(
        description="Distance from the puck to the nearest goalie joint at the last "
        "visible frame of the shot."
    )
    crossing_y_ft: float = Field(
        description="Puck y where its pre-contact path meets the goal line."
    )
    crossing_z_ft: float = Field(description="Puck height at that point.")

    @computed_field  # type: ignore[prop-decorator]
    @property
    def on_net(self) -> bool:
        """Whether the pre-contact path enters the net mouth."""
        return (
            abs(self.crossing_y_ft) <= NET_HALF_WIDTH_FT
            and self.crossing_z_ft <= NET_HEIGHT_FT
        )


def detect_events(shot: Shot, settings: Settings) -> ShotEvents:
    """Detect release, arrival and goal-line crossing for one shot.

    Our own definitions, since the data has no event markers:

    - Release: first frame faster than a pass, heading to the net, in front of the
      goalie; then back to where the speed-up began.
    - Arrival: first frame after that where the puck turns sharply near the goalie,
      disappears, or passes the goalie's hips.
    - Crossing: the last pre-contact puck state, extended to the goal line with
      gravity.

    Args:
        shot: Raw shot sequence; only the puck and the goalie's position are used.
        settings: Application settings; uses the event thresholds.

    Returns:
        The shot's events.

    Raises:
        ValueError: If no release or no arrival is found, or the puck is not moving
            toward the net just before arrival.
    """
    name = f"{shot.metadata.participant_id}_{shot.metadata.shot_number}"
    speed = np.linalg.norm(shot.puck_velocity, axis=1)
    hip_x = shot.joint("MID_HIP")[:, 0]

    fast = _first_fast_frame(
        speed,
        shot.puck_velocity[:, 0],
        shot.puck[:, 0] < hip_x - settings.events_release_margin_ft,
        settings.events_release_speed_fts,
    )
    if fast is None:
        raise ValueError(f"{name}: no release found")
    start, observed = _ramp_start(speed, fast)

    found = _arrival(
        shot.puck,
        shot.puck_velocity,
        speed,
        shot.joints,
        hip_x,
        fast,
        settings.events_contact_turn_deg,
        settings.events_contact_near_ft,
    )
    if found is None:
        raise ValueError(f"{name}: no arrival found after release")
    arrival, cause = found

    # Last visible frame, and last frame still on the shot's original path.
    seen = arrival - 1 if cause == "hide" else arrival
    free = arrival if cause == "plane" else arrival - 1
    gap = np.linalg.norm(shot.joints[seen] - shot.puck[seen], axis=1).min()
    crossing = _goal_line_crossing(shot.puck, shot.puck_velocity, fast, free)
    if crossing is None:
        raise ValueError(f"{name}: puck not moving toward the net before arrival")

    return ShotEvents(
        release_s=float(shot.time_s[start]),
        release_observed=observed,
        arrival_s=float(shot.time_s[arrival]),
        arrival_by=cause,
        arrival_gap_ft=float(gap),
        crossing_y_ft=crossing[0],
        crossing_z_ft=crossing[1],
    )


def _first_fast_frame(
    speed: _Array, vx: _Array, in_front: npt.NDArray[np.bool_], min_speed: float
) -> int | None:
    """First frame faster than `min_speed`, heading +x, in front of the goalie."""
    # NaN compares False, so hidden frames never qualify.
    hits = np.flatnonzero((speed > min_speed) & (vx > 0) & in_front)
    return int(hits[0]) if hits.size else None


def _ramp_start(speed: _Array, frame: int) -> tuple[int, bool]:
    """Step back from `frame` while speed keeps falling; flag if a gap cut it short."""
    start = frame
    while start > 0 and speed[start - 1] < speed[start]:
        start -= 1
    observed = start > 0 and not np.isnan(speed[start - 1])
    return start, observed


def _arrival(
    puck: _Array,
    velocity: _Array,
    speed: _Array,
    joints: _Array,
    hip_x: _Array,
    frame: int,
    turn_deg: float,
    near_ft: float,
) -> tuple[int, ArrivalCause] | None:
    """First frame from `frame` where the puck turns near the goalie, hides, or passes the hips."""
    pos, vel = puck[frame:], velocity[frame:]
    gap = np.linalg.norm(joints[frame:] - pos[:, None, :], axis=2).min(axis=1)
    with np.errstate(invalid="ignore"):  # hidden frames give NaN, which never hits
        cos = (vel @ vel[0]) / (speed[frame:] * speed[frame])
    turn = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))

    hits: dict[ArrivalCause, npt.NDArray[np.bool_]] = {
        "turn": (turn > turn_deg) & (gap < near_ft),
        "hide": np.isnan(pos).any(axis=1),
        "plane": pos[:, 0] >= hip_x[frame:],
    }
    firsts = [(int(np.argmax(h)), cause) for cause, h in hits.items() if h.any()]
    if not firsts:
        return None
    offset, cause = min(firsts)
    return frame + offset, cause


def _goal_line_crossing(
    puck: _Array, velocity: _Array, first: int, last: int
) -> tuple[float, float] | None:
    """Extend the latest full puck state in [first, last] to the goal line.

    Returns (y, z) at the goal line, or None if the puck is not moving toward it.
    """
    # Velocity is often missing next to a gap, so take the latest frame with both.
    f = next(
        f
        for f in range(last, first - 1, -1)
        if np.isfinite(puck[f]).all() and np.isfinite(velocity[f]).all()
    )
    x, y, z = puck[f]
    vx, vy, vz = velocity[f]
    if vx <= 0:
        return None
    t = (GOAL_LINE_X_FT - x) / vx
    return float(y + vy * t), float(z + vz * t - 0.5 * _GRAVITY_FTS2 * t**2)
