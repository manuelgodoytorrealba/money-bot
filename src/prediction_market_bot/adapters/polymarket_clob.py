from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import requests


@dataclass(slots=True)
class PolymarketBookSnapshot:
    token_id: str
    best_bid: float
    best_ask: float
    last_trade_price: float
    bid_size: float
    ask_size: float

    @property
    def spread(self) -> float:
        if self.best_bid <= 0 or self.best_ask <= 0:
            return 1.0
        return max(0.0, self.best_ask - self.best_bid)


class PolymarketClobAdapter:
    def __init__(self, base_url: str = "https://clob.polymarket.com") -> None:
        self.base_url = base_url.rstrip("/")
        self.headers = {
            "User-Agent": "money-bot/0.1 (+https://polymarket.com)",
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Origin": "https://polymarket.com",
            "Referer": "https://polymarket.com/",
        }

    def fetch_books(self, token_ids: list[str]) -> dict[str, PolymarketBookSnapshot]:
        if not token_ids:
            return {}
        payload = [{"token_id": token_id} for token_id in token_ids]
        response = requests.post(
            f"{self.base_url}/books",
            json=payload,
            headers=self.headers,
            timeout=15,
        )
        response.raise_for_status()
        books = response.json()
        if not isinstance(books, list):
            raise ValueError(f"unexpected_clob_books_payload={type(books).__name__}")
        result: dict[str, PolymarketBookSnapshot] = {}
        for item in books:
            if not isinstance(item, dict):
                continue
            token_id = str(item.get("asset_id") or "")
            if not token_id:
                continue
            bids = item.get("bids") or []
            asks = item.get("asks") or []
            best_bid, bid_size = self._best_level(bids, "max")
            best_ask, ask_size = self._best_level(asks, "min")
            last_trade_price = float(item.get("last_trade_price") or 0.0)
            result[token_id] = PolymarketBookSnapshot(
                token_id=token_id,
                best_bid=best_bid,
                best_ask=best_ask,
                last_trade_price=last_trade_price,
                bid_size=bid_size,
                ask_size=ask_size,
            )
        return result

    @staticmethod
    def _best_level(levels: list[dict[str, Any]], mode: str) -> tuple[float, float]:
        parsed: list[tuple[float, float]] = []
        for level in levels:
            try:
                parsed.append((float(level["price"]), float(level.get("size", 0.0))))
            except Exception:
                continue
        if not parsed:
            return 0.0, 0.0
        best = max(parsed, key=lambda item: item[0]) if mode == "max" else min(parsed, key=lambda item: item[0])
        return best
