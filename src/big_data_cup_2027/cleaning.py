"""Trim a shot to the frames we analyse and remove joint tracking glitches."""

import numpy as np
import numpy.typing as npt
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field

from .core.config import Settings
from .events import ShotEvents, detect_events
from .loader import Shot, load_shots


class CleanShot(BaseModel):
    """A cleaned shot with its events."""

    model_config = ConfigDict(frozen=True)

    shot: Shot = Field(description="Cleaned shot sequence.")
    events: ShotEvents = Field(description="Events detected on the raw shot.")


def clean_shots(settings: Settings) -> list[CleanShot]:
    """Load every shot, detect its events, and clean it.

    Args:
        settings: Application settings; uses the data path and the event and
            cleaning thresholds.

    Returns:
        All cleaned shots, in file-name order.

    Raises:
        ValueError: If any shot has no detectable events or no valid frames.
    """
    cleaned: list[CleanShot] = []
    trimmed = leftover = 0
    for raw in load_shots(settings):
        events = detect_events(raw, settings)
        shot = clean_shot(raw, events, settings)
        cleaned.append(CleanShot(shot=shot, events=events))
        trimmed += int(shot.time_s[0] > raw.time_s[0])
        leftover += int(np.isnan(shot.joints).any(axis=(1, 2)).sum())

    logger.info(
        f"Cleaned {len(cleaned)} shots: {trimmed} start-trimmed, "
        f"{leftover} frames with a NaN joint left"
    )
    return cleaned


def clean_shot(shot: Shot, events: ShotEvents, settings: Settings) -> Shot:
    """Clean one shot. The puck is never changed and nothing is interpolated.

    Steps, in order:

    1. Trim the end: drop frames more than `cleaning_arrival_margin_s` after arrival.
    2. Glitches: set a joint to NaN where it is farther than
       `cleaning_glitch_reach_ft` from the body centre (per-frame median of all
       joints).
    3. Ice floor: raise a joint below the ice to z = 0, keeping its x and y.
    4. Trim the start: begin one frame after the last glitch before release.
    5. A joint still NaN after that stays NaN, and a warning is logged.

    Args:
        shot: Raw shot sequence.
        events: The shot's events, from `detect_events`.
        settings: Application settings; uses the cleaning thresholds.

    Returns:
        The cleaned shot, on the same time axis as the raw one.

    Raises:
        ValueError: If a joint is invalid at release.
    """
    name = f"{shot.metadata.participant_id}_{shot.metadata.shot_number}"
    end = int(
        np.searchsorted(
            shot.time_s,
            events.arrival_s + settings.cleaning_arrival_margin_s,
            side="right",
        )
    )

    joints = shot.joints[:end].copy()
    glitches = _glitches(joints, settings.cleaning_glitch_reach_ft)
    joints[glitches] = np.nan
    # The ice is a floor: tracking pushes folded legs below it in the butterfly.
    below = joints[..., 2] < 0  # NaN compares False, so it stays NaN
    joints[..., 2][below] = 0.0

    # Start after the last glitch before release: a glitch can dip under the reach
    # for a frame, so the first valid frame may still be mid-glitch.
    invalid = np.isnan(joints).any(axis=(1, 2))
    release = int(np.searchsorted(shot.time_s, events.release_s))
    before = np.flatnonzero(invalid[: release + 1])
    start = int(before[-1]) + 1 if before.size else 0
    if start > release:
        raise ValueError(f"{name}: a joint is invalid at release")

    leftover = int(invalid[start:].sum())
    if leftover:
        logger.warning(f"{name}: {leftover} frames still have a NaN joint")
    cut_start = f"{start} at the start for a joint glitch, " if start else ""
    logger.debug(
        f"{name}: kept frames {start}-{end - 1} of {len(shot.time_s)} "
        f"(cut {cut_start}{len(shot.time_s) - end} after arrival), "
        f"{int(below[start:].sum())} joint positions raised to the ice"
    )

    return Shot(
        metadata=shot.metadata,
        time_s=shot.time_s[start:end],
        puck=shot.puck[start:end],
        puck_velocity=shot.puck_velocity[start:end],
        joints=joints[start:],
    )


def _glitches(
    joints: npt.NDArray[np.float64], reach_ft: float
) -> npt.NDArray[np.bool_]:
    """Mask (frames, joints) of joints farther than `reach_ft` from the body centre."""
    # Median, not MID_HIP, so one runaway joint can't drag the centre with it.
    centre = np.nanmedian(joints, axis=1, keepdims=True)
    return np.linalg.norm(joints - centre, axis=2) > reach_ft
