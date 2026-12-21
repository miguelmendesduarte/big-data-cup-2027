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
_EDGE_FRAMES = 6  # 0.1 s each side of a tracking gap for robust speeds

ArrivalCause = Literal["turn", "hide", "plane"]
ReleaseKind = Literal["observed", "estimated", "unreliable"]
_Array = npt.NDArray[np.float64]


class ShotEvents(BaseModel):
    """Release and arrival of one shot, in seconds on the shot's time axis."""

    model_config = ConfigDict(frozen=True)

    release_s: float = Field(description="Time the puck started speeding up.")
    release: ReleaseKind = Field(
        description="How release_s was found: seen in the data, estimated across a "
        "short tracking gap, or estimated across a long one (too uncertain for "
        "reaction time)."
    )
    release_xyz: tuple[float, float, float] = Field(
        description="Puck position (ft) at release: tracked if observed, otherwise the "
        "point on the shot's line nearest the last sighting."
    )
    release_offset_ft: float = Field(
        description="Distance from the last sighting to the shot's line; 0 when "
        "observed. Large means the puck moved off the line while hidden."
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
      goalie; then back to where the speed-up began. If the puck was hidden during
      the speed-up, release is estimated from the distance between the last
      sighting and the reappearance, at the average of the speeds either side.
    - Release point: the tracked puck at release. If hidden, the shot's line is
      traced back from where the puck reappears and the point nearest the last
      sighting is taken; dribbling while hidden only moves the shooter along it.
    - Arrival: first frame after that where the puck turns sharply near the goalie,
      disappears, or passes the goalie's hips.
    - Crossing: the last pre-contact puck state, extended to the goal line with
      gravity; it never goes below the ice.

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
    kind: ReleaseKind
    if observed:
        release_s, kind = float(shot.time_s[start]), "observed"
        point, offset_ft = shot.puck[start], 0.0
    else:
        release_s, bridged_ft, point, offset_ft = _hidden_release(
            shot.time_s, shot.puck, speed, start
        )
        reliable = bridged_ft <= settings.events_release_reliable_ft
        kind = "estimated" if reliable else "unreliable"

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
        release_s=release_s,
        release=kind,
        release_xyz=(float(point[0]), float(point[1]), float(point[2])),
        release_offset_ft=offset_ft,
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


def _hidden_release(
    time_s: _Array, puck: _Array, speed: _Array, start: int
) -> tuple[float, float, _Array, float]:
    """Estimate a release hidden in a tracking gap ending just before `start`.

    The shot left from where the puck was last seen and sped up evenly from its
    speed then to its speed on reappearing: time = distance / average speed.

    Returns:
        (release time, distance bridged in ft, release point, its offset in ft; see
        `_release_point`). The time is never earlier than the last sighting.
    """
    visible = ~np.isnan(puck).any(axis=1)
    back = start
    while back > 0 and visible[back - 1]:
        back -= 1  # first frame of the visible run after the gap
    last = back - 1
    while last >= 0 and not visible[last]:
        last -= 1
    if last < 0:  # hidden since the first frame: nothing to measure from
        return float(time_s[back]), np.inf, puck[back], np.inf

    bridged = float(np.linalg.norm(puck[back] - puck[last]))
    # Speeds next to a gap are pulled down by the smoothing, so take a few frames:
    # the pass speed as their median, the shot speed as their peak.
    before = speed[max(last + 1 - _EDGE_FRAMES, 0) : last + 1]
    pass_speed = np.nanmedian(before) if np.isfinite(before).any() else 0.0
    shot_speed = np.nanmax(speed[back : start + _EDGE_FRAMES])
    mean_speed = (pass_speed + shot_speed) / 2
    release = float(time_s[back]) - bridged / mean_speed
    point, offset = _release_point(puck, visible, last, back)
    return max(release, float(time_s[last])), bridged, point, offset


def _release_point(
    puck: _Array, visible: npt.NDArray[np.bool_], last: int, back: int
) -> tuple[_Array, float]:
    """Point on the shot's line nearest the last sighting, and its distance from it.

    The line runs, on the ice, from the first sighting after the gap through the
    puck up to `_EDGE_FRAMES` later. The height is kept from the last sighting,
    where the puck sat on the stick.
    """
    end = back
    while end + 1 < len(puck) and visible[end + 1] and end - back < _EDGE_FRAMES:
        end += 1
    if end == back:  # one frame after the gap: no line to trace
        return puck[last], 0.0
    seen, first = puck[last, :2], puck[back, :2]
    unit = (puck[end, :2] - first) / np.linalg.norm(puck[end, :2] - first)
    xy = first + ((seen - first) @ unit) * unit
    return np.array([xy[0], xy[1], puck[last, 2]]), float(np.linalg.norm(seen - xy))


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
    # The ice is a floor: a sliding or landing puck crosses at ice level (no bounce).
    z_line = max(z + vz * t - 0.5 * _GRAVITY_FTS2 * t**2, 0.0)
    return float(y + vy * t), float(z_line)
