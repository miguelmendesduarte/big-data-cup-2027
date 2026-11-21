"""Logging configuration and utilities."""

import sys
from enum import StrEnum
from pathlib import Path

from loguru import logger


class LogLevel(StrEnum):
    """Supported logging levels."""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


def configure_logging(
    log_level: LogLevel, log_format: str, log_file: Path | None = None
) -> None:
    """Configure the global logger to write to stdout, and optionally a file.

    Args:
        log_level: Minimum level to emit.
        log_format: Loguru format string for each message.
        log_file: File that also receives the messages, overwritten each run.
    """
    logger.remove()  # Remove the default logger
    logger.add(
        sink=sys.stdout,
        level=log_level,
        format=log_format,
        diagnose=False,
    )
    if log_file is not None:
        logger.add(
            sink=log_file,
            level=log_level,
            format=log_format,
            diagnose=False,
            mode="w",
        )
