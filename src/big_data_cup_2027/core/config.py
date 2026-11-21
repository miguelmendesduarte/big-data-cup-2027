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
