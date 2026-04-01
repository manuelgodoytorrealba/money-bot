from __future__ import annotations

import json
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path

from prediction_market_bot.models.core import Evidence, MarketSnapshot


class MarketDataProvider(ABC):
    @abstractmethod
    def fetch(self) -> list[MarketSnapshot]:
        raise NotImplementedError


class MockMarketDataProvider(MarketDataProvider):
    def __init__(self, sample_path: str = "data/sample_markets.json") -> None:
        self.sample_path = Path(sample_path)

    def fetch(self) -> list[MarketSnapshot]:
        payload = json.loads(self.sample_path.read_text())
        snapshots: list[MarketSnapshot] = []
        for item in payload:
            snapshots.append(
                MarketSnapshot(
                    market_id=item["market_id"],
                    question=item["question"],
                    market_type=item["market_type"],
                    implied_probability=float(item["implied_probability"]),
                    liquidity=float(item["liquidity"]),
                    timestamp=datetime.fromisoformat(item["timestamp"].replace("Z", "+00:00")),
                    related_market_ids=item.get("related_market_ids", []),
                    evidence=[Evidence(**evidence) for evidence in item.get("evidence", [])],
                    metadata={},
                )
            )
        return snapshots


class RealMarketDataProvider(MarketDataProvider):
    def fetch(self) -> list[MarketSnapshot]:
        raise NotImplementedError(
            "Integrate a real provider here. Keep parsing isolated from the decision engine."
        )
