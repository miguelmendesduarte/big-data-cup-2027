from collections.abc import Iterator
from pathlib import Path

import pytest
from loguru import logger

from big_data_cup_2027.core.logs import LogLevel, configure_logging


@pytest.fixture(autouse=True)
def reset_logger() -> Iterator[None]:
    # Drop sinks added by a test so they don't leak (or hold files open).
    yield
    logger.remove()


def test_writes_formatted_messages_to_stdout(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging(LogLevel.INFO, "{level}|{message}")

    logger.info("hello")

    assert capsys.readouterr().out == "INFO|hello\n"


@pytest.mark.parametrize(
    ("level", "expected"),
    [
        (LogLevel.DEBUG, "debug\nwarning\n"),
        (LogLevel.WARNING, "warning\n"),
        (LogLevel.ERROR, ""),
    ],
)
def test_filters_messages_below_level(
    level: LogLevel, expected: str, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_logging(level, "{message}")

    logger.debug("debug")
    logger.warning("warning")

    assert capsys.readouterr().out == expected


def test_reconfiguring_replaces_previous_sinks(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging(LogLevel.INFO, "{message}")
    configure_logging(LogLevel.INFO, "{message}")

    logger.info("once")

    assert capsys.readouterr().out == "once\n"


def test_log_file_is_written_and_overwritten_each_run(tmp_path: Path) -> None:
    log_file = tmp_path / "run.log"

    configure_logging(LogLevel.INFO, "{message}", log_file)
    logger.info("first run")
    configure_logging(LogLevel.INFO, "{message}", log_file)
    logger.info("second run")
    logger.remove()  # Close the file sink before reading.

    assert log_file.read_text() == "second run\n"
