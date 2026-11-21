"""Application settings and configuration."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from .logs import LogLevel

# Resolved from this file, not the cwd, so it holds from any folder (e.g. notebooks/).
_PROJECT_ROOT = Path(__file__).parents[3]


class Settings(BaseSettings):
    """Application settings and configuration."""

    model_config = SettingsConfigDict(
        env_file=_PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    # Logging
    log_level: LogLevel = Field(
        default=LogLevel.INFO,
        description="Logging level.",
    )
    log_format: str = Field(
        default="{time:DD/MM/YYYY HH:mm:ss} | {level} | {name} | {message}",
        description="Logging message format.",
    )

    # Paths
    base_path: Path = Field(
        default=_PROJECT_ROOT, description="Project root directory."
    )

    # Events
    events_release_speed_fts: float = Field(
        default=50.0,
        gt=0,
        description="Puck speed (ft/s) above which the puck is shot, not passed.",
    )
    events_release_margin_ft: float = Field(
        default=1.0,
        ge=0,
        description="Release must be at least this far (ft) in front of the goalie's "
        "hips, so a bounce off the goalie is not taken as the shot.",
    )
    events_release_reliable_ft: float = Field(
        default=7.0,
        gt=0,
        description="A hidden release is estimated reliably only if the puck reappears "
        "within this distance (ft) of where it was last seen.",
    )
    events_contact_turn_deg: float = Field(
        default=20.0,
        gt=0,
        lt=180,
        description="Change in puck direction (degrees) that counts as contact.",
    )
    events_contact_near_ft: float = Field(
        default=4.0,
        gt=0,
        description="A direction change counts as contact only within this distance "
        "(ft) of a goalie joint.",
    )

    # Cleaning
    cleaning_arrival_margin_s: float = Field(
        default=0.25,
        ge=0,
        description="Seconds kept after the puck reaches the goalie; the rest is cut.",
    )
    cleaning_glitch_reach_ft: float = Field(
        default=5.0,
        gt=0,
        description="A joint farther than this (ft) from the body centre is a "
        "tracking glitch and is set to NaN.",
    )

    # Coverage
    coverage_sigma_ft: float = Field(
        default=0.15,
        gt=0,
        description="Joint tracking error (ft); blurs body edges so a net cell at an "
        "edge counts as partly covered.",
    )

    # Readiness
    readiness_window_s: float = Field(
        default=0.3,
        gt=0,
        description="Seconds before release over which the goalie's hip stability "
        "is measured; kept short so the slide during the pass is not counted.",
    )

    # Visualization
    viz_playback_step: int = Field(
        default=3,
        ge=1,
        description="Animate every n-th frame, each held n times longer, so 3D "
        "playback keeps real time; raise it if playback still lags.",
    )

    @property
    def data_path(self) -> Path:
        """Data directory, relative to the project root."""
        return self.base_path / "data"

    @property
    def raw_data_path(self) -> Path:
        """Raw competition data directory."""
        return self.data_path / "raw"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Retrieve the cached application settings.

    Call `get_settings.cache_clear()` to clear the cached settings if needed.

    Returns:
        Settings: The cached application settings instance.
    """
    return Settings()
