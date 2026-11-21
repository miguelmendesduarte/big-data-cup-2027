from collections.abc import Iterator
from pathlib import Path

import pytest
from pydantic import ValidationError

from big_data_cup_2027.core.config import Settings, get_settings
from big_data_cup_2027.core.logs import LogLevel

PROJECT_ROOT = Path(__file__).parents[2]
# Captured at import, before the fixture below swaps it out.
DEFAULT_ENV_FILE = Settings.model_config["env_file"]


@pytest.fixture(autouse=True)
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    # No real .env or env vars may leak into settings.
    monkeypatch.setitem(Settings.model_config, "env_file", tmp_path / "missing.env")
    for name in ("LOG_LEVEL", "LOG_FORMAT", "BASE_PATH"):
        monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_defaults() -> None:
    settings = Settings()

    assert settings.log_level is LogLevel.INFO
    assert settings.base_path == PROJECT_ROOT


def test_env_var_overrides_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")

    assert Settings().log_level is LogLevel.DEBUG


def test_default_env_file_is_at_project_root() -> None:
    assert DEFAULT_ENV_FILE == PROJECT_ROOT / ".env"


def test_env_file_is_read_and_unknown_keys_ignored(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("LOG_LEVEL=ERROR\nUNRELATED_KEY=1\n")

    assert Settings(_env_file=env_file).log_level is LogLevel.ERROR


def test_invalid_log_level_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOG_LEVEL", "VERBOSE")

    with pytest.raises(ValidationError):
        Settings()


def test_data_paths_derive_from_base_path(tmp_path: Path) -> None:
    settings = Settings(base_path=tmp_path)

    assert settings.data_path == tmp_path / "data"
    assert settings.raw_data_path == tmp_path / "data" / "raw"


def test_get_settings_is_cached_until_cleared() -> None:
    first = get_settings()

    assert get_settings() is first

    get_settings.cache_clear()

    assert get_settings() is not first
