from __future__ import annotations

from prediction_market_bot.adapters.telegram import TelegramClient
from prediction_market_bot.config import load_config
from prediction_market_bot.db import Database
from prediction_market_bot.logging_setup import configure_logging
from prediction_market_bot.models.enums import AppMode
from prediction_market_bot.services.polymarket_runtime import PolymarketRuntimeService


def run(
    *,
    limit: int | None = None,
    snapshot_file: str | None = None,
    use_sample: bool = False,
    once: bool = False,
) -> dict | None:
    config = load_config()
    logger = configure_logging(config.log_level, config.log_dir)
    paper_db = Database(config.polymarket_paper_db_path)
    trust_db = Database(config.backtest_db_path)
    paper_db.initialize()
    trust_db.initialize()
    telegram = TelegramClient(
        config.telegram_bot_token,
        config.telegram_chat_id,
        enabled=bool(config.settings.get("telegram", {}).get("enabled", False)),
    )
    runtime = PolymarketRuntimeService(
        settings=config.settings,
        paper_db=paper_db,
        trust_db=trust_db,
        telegram=telegram,
        logger=logger,
        mode=AppMode.PAPER,
        snapshot_file=snapshot_file,
        use_sample=use_sample,
    )
    try:
        return runtime.run_loop(
            limit=limit,
            once=once,
            max_cycles=config.max_cycles,
        )
    finally:
        paper_db.close()
        trust_db.close()
