"""Journalisation structurée: console lisible + JSONL pour rejeu/debug."""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from typing import Any, Optional

_JSONL_FILE: Optional[Any] = None


def setup_logging(level: str = "INFO", jsonl_path: Optional[str] = None) -> logging.Logger:
    """Configure le logger racine du projet.

    Args:
        level: DEBUG / INFO / WARNING / ERROR.
        jsonl_path: si fourni, chaque évènement structuré y est ajouté.
    """
    global _JSONL_FILE

    logger = logging.getLogger("so101")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.handlers.clear()
    logger.propagate = False

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter("[%(asctime)s] %(levelname)-7s %(name)s: %(message)s", "%H:%M:%S")
    )
    logger.addHandler(handler)

    if jsonl_path:
        os.makedirs(os.path.dirname(os.path.abspath(jsonl_path)), exist_ok=True)
        _JSONL_FILE = open(jsonl_path, "a", encoding="utf-8")
        logger.info("Journal JSONL: %s", jsonl_path)

    return logger


def get_logger(name: str = "so101") -> logging.Logger:
    return logging.getLogger(name if name.startswith("so101") else f"so101.{name}")


def log_event(event: str, **fields: Any) -> None:
    """Écrit un évènement structuré (console + JSONL si actif)."""
    payload = {"t": time.time(), "event": event, **fields}
    get_logger("event").info("%s %s", event, json.dumps(fields, default=str, sort_keys=True))
    if _JSONL_FILE is not None:
        _JSONL_FILE.write(json.dumps(payload, default=str) + "\n")
        _JSONL_FILE.flush()


def close_logging() -> None:
    global _JSONL_FILE
    if _JSONL_FILE is not None:
        _JSONL_FILE.close()
        _JSONL_FILE = None
