from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from prediction_market_bot.models.enums import AppMode


@dataclass(slots=True)
class AppConfig:
    env: str
    mode: AppMode
    db_path: Path
    config_path: Path
    log_level: str
    log_dir: Path
    telegram_bot_token: str
    telegram_chat_id: str
    settings: dict[str, Any]

    @property
    def loop_interval_seconds(self) -> int:
        return int(self.settings["system"]["loop_interval_seconds"])

    @property
    def max_cycles(self) -> int:
        return int(os.getenv("APP_MAX_CYCLES", self.settings["system"].get("max_cycles", 0)))

    @property
    def backtest_db_path(self) -> Path:
        return Path(
            os.getenv(
                "APP_BACKTEST_DB_PATH",
                self.settings.get("training", {}).get("backtest_db_path", "data/backtests.db"),
            )
        )

    @property
    def polymarket_paper_db_path(self) -> Path:
        return Path(
            os.getenv(
                "APP_POLYMARKET_PAPER_DB_PATH",
                self.settings.get("polymarket", {}).get("paper_db_path", "data/polymarket_paper.db"),
            )
        )


def load_config() -> AppConfig:
    env = os.getenv("APP_ENV", "dev")
    mode = AppMode(os.getenv("APP_MODE", "paper").lower())
    db_path = Path(os.getenv("APP_DB_PATH", "data/bot.db"))
    config_path = Path(os.getenv("APP_CONFIG_PATH", "config/settings.yaml"))
    log_level = os.getenv("APP_LOG_LEVEL", "INFO")
    log_dir = Path(os.getenv("APP_LOG_DIR", "logs"))
    telegram_bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "")
    telegram_chat_id = os.getenv("TELEGRAM_CHAT_ID", "")

    if not config_path.exists():
        example_path = Path("config/settings.example.yaml")
        if example_path.exists():
            settings = yaml.safe_load(example_path.read_text())
        else:
            raise FileNotFoundError(f"Missing config file: {config_path}")
    else:
        settings = yaml.safe_load(config_path.read_text())

    return AppConfig(
        env=env,
        mode=mode,
        db_path=db_path,
        config_path=config_path,
        log_level=log_level,
        log_dir=log_dir,
        telegram_bot_token=telegram_bot_token,
        telegram_chat_id=telegram_chat_id,
        settings=settings,
    )
