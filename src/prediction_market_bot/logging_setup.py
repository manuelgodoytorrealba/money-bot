from __future__ import annotations

import json
import logging
from pathlib import Path


def configure_logging(level: str = "INFO", log_dir: str | Path = "logs") -> logging.Logger:
    logs_dir = Path(log_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("prediction_market_bot")
    logger.setLevel(level)
    for handler in list(logger.handlers):
        try:
            handler.close()
        finally:
            logger.removeHandler(handler)

    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s %(message)s",
        "%Y-%m-%dT%H:%M:%SZ",
    )

    file_handler = logging.FileHandler(logs_dir / "app.log")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    return logger


class JsonlAuditLogger:
    def __init__(self, path: str = "logs/events.jsonl") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, event_type: str, payload: dict) -> None:
        record = {"event_type": event_type, **payload}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, default=str) + "\n")
