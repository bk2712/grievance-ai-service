"""Structured JSON logging with per-request correlation IDs.

A hand-rolled JSON formatter is used instead of python-json-logger so the
service has one fewer runtime dependency. Correlation IDs are threaded
via a contextvar so model code deep in the call stack still gets tagged
with the caller's request_id.
"""
from __future__ import annotations

import json
import logging
import logging.config
import sys
import time
import uuid
from contextvars import ContextVar
from typing import Any

# WHY: contextvar propagates automatically across awaits so an async
# model call inside a request handler inherits the request_id without
# anyone threading it manually.
_request_id_ctx: ContextVar[str] = ContextVar("request_id", default="-")


def set_request_id(request_id: str | None = None) -> str:
    """Set the current request ID; returns the value actually set."""
    rid = request_id or uuid.uuid4().hex
    _request_id_ctx.set(rid)
    return rid


def get_request_id() -> str:
    """Return the current request ID, or '-' if none set."""
    return _request_id_ctx.get()


class JsonFormatter(logging.Formatter):
    """Minimal, dependency-free JSON log formatter."""

    # WHY: these LogRecord attributes are either noisy, redundant with the
    # structured output, or non-serializable — strip them before dumping.
    _RESERVED = {
        "name", "msg", "args", "levelname", "levelno", "pathname", "filename",
        "module", "exc_info", "exc_text", "stack_info", "lineno", "funcName",
        "created", "msecs", "relativeCreated", "thread", "threadName",
        "processName", "process", "message", "asctime", "taskName",
    }

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created))
                  + f".{int(record.msecs):03d}Z",
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "request_id": get_request_id(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        # Attach any extras that the caller passed via `logger.info(..., extra={...})`.
        for key, value in record.__dict__.items():
            if key in self._RESERVED or key.startswith("_"):
                continue
            try:
                json.dumps(value)  # ensure serializable
                payload[key] = value
            except TypeError:
                payload[key] = repr(value)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: str = "INFO") -> None:
    """Install the JSON formatter on the root logger and uvicorn's loggers."""
    config = {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {"json": {"()": JsonFormatter}},
        "handlers": {
            "stdout": {
                "class": "logging.StreamHandler",
                "stream": sys.stdout,
                "formatter": "json",
            }
        },
        "root": {"handlers": ["stdout"], "level": level},
        "loggers": {
            # WHY: uvicorn's default access log is plain text; route it through
            # our formatter so logs stay machine-parseable end-to-end.
            "uvicorn": {"handlers": ["stdout"], "level": level, "propagate": False},
            "uvicorn.access": {"handlers": ["stdout"], "level": level, "propagate": False},
            "uvicorn.error": {"handlers": ["stdout"], "level": level, "propagate": False},
        },
    }
    logging.config.dictConfig(config)
