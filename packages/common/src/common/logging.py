"""Structured JSON logging configured with structlog."""

from __future__ import annotations

import logging
import uuid
from typing import Any

import structlog


def configure_logging(
    service: str,
    log_level: str = "INFO",
    *,
    run_id: str | None = None,
) -> None:
    """Configure structured JSON logging for a service.

    Every log record includes ``service`` and, when bound, ``run_id``,
    ``symbol``, ``strategy``, and ``ts``.
    """
    level = getattr(logging, log_level.upper(), logging.INFO)

    logging.basicConfig(
        format="%(message)s",
        level=level,
    )
    logging.getLogger().setLevel(level)

    def _inject_service(
        _logger: Any, _method_name: str, event_dict: structlog.typing.EventDict
    ) -> structlog.typing.EventDict:
        event_dict.setdefault("service", service)
        return event_dict

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            _inject_service,
            structlog.stdlib.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True, key="logged_at"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=False,
    )

    structlog.contextvars.clear_contextvars()
    if run_id is not None:
        structlog.contextvars.bind_contextvars(run_id=run_id)


def get_logger(
    name: str | None = None, **initial_values: Any
) -> structlog.typing.FilteringBoundLogger:
    """Return a bound structlog logger."""
    logger: structlog.typing.FilteringBoundLogger = structlog.get_logger(name)
    if initial_values:
        logger = logger.bind(**initial_values)
    return logger


def bind_run_id(run_id: str | None = None) -> str:
    """Bind a run identifier into structlog contextvars and return it."""
    resolved = run_id or uuid.uuid4().hex
    structlog.contextvars.bind_contextvars(run_id=resolved)
    return resolved


def bind_context(**kwargs: Any) -> None:
    """Bind additional structured fields (e.g. symbol, strategy, ts) into contextvars."""
    structlog.contextvars.bind_contextvars(**kwargs)


def clear_context() -> None:
    """Clear all structlog contextvars for the current execution context."""
    structlog.contextvars.clear_contextvars()
