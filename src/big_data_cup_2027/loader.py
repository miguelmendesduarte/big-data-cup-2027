"""Load shot sequences from the competition JSON files."""

from datetime import date
from pathlib import Path
from typing import Literal, get_args

import numpy as np
import numpy.typing as npt
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field

from .core.config import Settings

JointName = Literal[
    "NOSE",
    "LEFT_EYE",
    "RIGHT_EYE",
    "RIGHT_EAR",
    "LEFT_EAR",
    "LEFT_SHOULDER",
    "RIGHT_SHOULDER",
    "LEFT_ELBOW",
    "RIGHT_ELBOW",
    "LEFT_WRIST",
    "RIGHT_WRIST",
    "LEFT_HIP",
    "RIGHT_HIP",
    "LEFT_KNEE",
    "RIGHT_KNEE",
    "LEFT_ANKLE",
    "RIGHT_ANKLE",
    "MID_HIP",
    "NECK",
]
JOINTS: tuple[JointName, ...] = get_args(JointName)

_XYZ = tuple[float, float, float]
_MISSING: _XYZ = (np.nan, np.nan, np.nan)


class ShotMetadata(BaseModel):
    """Session and shot metadata from a sequence file."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    session_date: date = Field(description="Date of the shooting session.")
    participant_id: str = Field(description="Goalie identifier, e.g. P0001.")
    shot_number: str = Field(description="Shot identifier, e.g. S0001.")
    duration_s: float = Field(
        alias="duration__s", description="Sequence duration in seconds."
    )
    goalie_sampling_rate_hz: float = Field(
        alias="goalie_sampling_rate__hz", description="Goalie tracking rate in Hz."
    )
    puck_sampling_rate_hz: float = Field(
        alias="puck_sampling_rate__hz", description="Puck tracking rate in Hz."
    )


# Mirrors of the raw file layout; forbid extras so a format change fails loudly.
class _FrameData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    puck: _XYZ | None
    puck_velocity: _XYZ | None
    goalie: dict[str, _XYZ | None]


class _Frame(BaseModel):
    model_config = ConfigDict(extra="forbid")

    frame: int
    time: int  # milliseconds
    data: _FrameData


class _RawShot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    metadata: ShotMetadata
    tracking: list[_Frame]


class Shot(BaseModel):
    """One shot sequence, goalie and puck on a shared time axis.

    Missing tracking is NaN, never interpolated.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    metadata: ShotMetadata = Field(description="Session and shot metadata.")
    time_s: npt.NDArray[np.float64] = Field(
        description="Frame times in seconds, shape (frames,)."
    )
    puck: npt.NDArray[np.float64] = Field(
        description="Puck position in feet, shape (frames, 3)."
    )
    puck_velocity: npt.NDArray[np.float64] = Field(
        description="Puck velocity in ft/s, shape (frames, 3)."
    )
    joints: npt.NDArray[np.float64] = Field(
        description="Goalie joint positions in feet, shape (frames, joints, 3), "
        "ordered as JOINTS."
    )

    def joint(self, name: JointName) -> npt.NDArray[np.float64]:
        """Return one joint's trajectory.

        Args:
            name: Joint to select.

        Returns:
            Joint position in feet, shape (frames, 3).
        """
        return self.joints[:, JOINTS.index(name)]


def load_shot(path: Path) -> Shot:
    """Load one shot sequence file.

    Args:
        path: Sequence JSON file.

    Returns:
        The parsed shot.

    Raises:
        pydantic.ValidationError: If the file does not match the expected layout.
        ValueError: If the file has no frames, frame indices are not contiguous
            from 0, or a frame's joint set differs from `JOINTS`.
    """
    raw = _RawShot.model_validate_json(path.read_bytes())
    frames = raw.tracking
    if not frames:
        raise ValueError(f"{path.name}: no tracking frames")
    if [f.frame for f in frames] != list(range(len(frames))):
        raise ValueError(f"{path.name}: frame indices are not contiguous from 0")
    for f in frames:
        if f.data.goalie.keys() != set(JOINTS):
            diff = sorted(f.data.goalie.keys() ^ set(JOINTS))
            raise ValueError(f"{path.name} frame {f.frame}: joint mismatch {diff}")

    return Shot(
        metadata=raw.metadata,
        time_s=np.array([f.time for f in frames], dtype=np.float64) / 1000,
        puck=np.array([f.data.puck or _MISSING for f in frames], dtype=np.float64),
        puck_velocity=np.array(
            [f.data.puck_velocity or _MISSING for f in frames], dtype=np.float64
        ),
        joints=np.array(
            [[f.data.goalie[j] or _MISSING for j in JOINTS] for f in frames],
            dtype=np.float64,
        ),
    )


def load_shots(settings: Settings) -> list[Shot]:
    """Load every shot sequence in the raw data folder, in file-name order.

    Args:
        settings: Application settings; uses the raw data path.

    Returns:
        All parsed shots.

    Raises:
        FileNotFoundError: If the folder holds no sequence files.
    """
    paths = sorted(settings.raw_data_path.glob("HK_GL_*.json"))
    if not paths:
        raise FileNotFoundError(f"No shot files in {settings.raw_data_path}")
    shots = [load_shot(p) for p in paths]
    logger.info(f"Loaded {len(shots)} shots from {settings.raw_data_path}")
    return shots
