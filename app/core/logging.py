"""Reusable standard-library logging configuration."""

import logging


def configure_logging(level: str = "INFO") -> None:
    """Configure application logging without adding request or secret data."""

    normalized_level = level.upper()
    if normalized_level not in {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"}:
        raise ValueError("Unsupported log level")

    logging.basicConfig(
        level=getattr(logging, normalized_level),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
