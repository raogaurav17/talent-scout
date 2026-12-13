"""Structured JSON logging with secret redaction."""
from __future__ import annotations

import json
import logging
import os
import re
import sys

_SECRET_RE = re.compile(r"(app_key|api_key|apikey|authorization)=?[^&\s\"']*", re.I)
_SENSITIVE_FIELDS = {"app_key", "app_id", "api_key", "authorization"}


def redact(text: str) -> str:
    return _SECRET_RE.sub(r"\1=***", str(text))


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {"ts": self.formatTime(record), "level": record.levelname, "logger": record.name,
                   "msg": redact(record.getMessage())}
        payload.update({k: v for k, v in getattr(record, "fields", {}).items() if k not in _SENSITIVE_FIELDS})
        return json.dumps(payload, default=str)


def get_logger(name: str = "talent_scout") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(JsonFormatter())
        logger.addHandler(h)
        logger.setLevel(os.getenv("SCOUT_LOG_LEVEL", "INFO"))
        logger.propagate = False
    return logger


def log_event(event: str, **fields) -> None:
    get_logger().info(event, extra={"fields": fields})
