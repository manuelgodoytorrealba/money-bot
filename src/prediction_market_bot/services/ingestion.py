from __future__ import annotations

import json
from dataclasses import asdict

from prediction_market_bot.db import Database
from prediction_market_bot.models.core import MarketSnapshot


class MarketStateIngestionService:
    def __init__(self, db: Database) -> None:
        self.db = db

    def record(self, snapshots: list[MarketSnapshot]) -> None:
        for snapshot in snapshots:
            self.db.execute(
                """
                INSERT INTO market_snapshots (
                    market_id, question, market_type, implied_probability, liquidity, snapshot_ts, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snapshot.market_id,
                    snapshot.question,
                    snapshot.market_type,
                    snapshot.implied_probability,
                    snapshot.liquidity,
                    snapshot.timestamp.isoformat(),
                    json.dumps(asdict(snapshot), default=str),
                ),
            )
