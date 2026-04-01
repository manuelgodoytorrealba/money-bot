from __future__ import annotations

import asyncio
import json
import logging
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable

from prediction_market_bot.adapters.polymarket_clob import PolymarketBookSnapshot, PolymarketClobAdapter


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(slots=True)
class PolymarketWsMarketSnapshot:
    token_id: str
    best_bid_yes: float
    best_ask_yes: float
    last_trade_price: float
    bid_size: float
    ask_size: float
    last_update: datetime
    source: str

    @property
    def spread(self) -> float:
        if self.best_bid_yes <= 0 or self.best_ask_yes <= 0:
            return 1.0
        return max(0.0, self.best_ask_yes - self.best_bid_yes)


class PolymarketWebSocketAdapter:
    def __init__(
        self,
        base_url: str = "https://clob.polymarket.com",
        ws_url: str = "wss://ws-subscriptions-clob.polymarket.com/ws/market",
        logger: logging.Logger | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.ws_url = ws_url
        self.logger = logger or logging.getLogger(__name__)
        self.clob = PolymarketClobAdapter(self.base_url)
        self._listeners: list[Callable[[PolymarketWsMarketSnapshot], None]] = []
        self._snapshots: dict[str, PolymarketWsMarketSnapshot] = {}
        self._token_ids: list[str] = []
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None

    def register_listener(self, listener: Callable[[PolymarketWsMarketSnapshot], None]) -> None:
        self._listeners.append(listener)

    def bootstrap_books(self, token_ids: list[str]) -> dict[str, PolymarketWsMarketSnapshot]:
        books = self.clob.fetch_books(token_ids)
        for token_id, book in books.items():
            self._update_from_book(book, source="rest_bootstrap")
        return self.snapshot_map()

    def snapshot(self, token_id: str) -> PolymarketWsMarketSnapshot | None:
        with self._lock:
            return self._snapshots.get(token_id)

    def snapshot_map(self) -> dict[str, PolymarketWsMarketSnapshot]:
        with self._lock:
            return dict(self._snapshots)

    def start(self, token_ids: list[str]) -> None:
        self._token_ids = list(dict.fromkeys(token_ids))
        if not self._token_ids:
            return
        self.bootstrap_books(self._token_ids)
        if self._worker and self._worker.is_alive():
            return
        self._stop_event.clear()
        self._worker = threading.Thread(target=self._run_background, daemon=True, name="polymarket-market-ws")
        self._worker.start()

    def update_tokens(self, token_ids: list[str]) -> None:
        new_token_ids = list(dict.fromkeys(token_ids))
        if new_token_ids == self._token_ids:
            return
        self.stop()
        with self._lock:
            self._snapshots = {token_id: snapshot for token_id, snapshot in self._snapshots.items() if token_id in new_token_ids}
        self._token_ids = []
        if new_token_ids:
            self.start(new_token_ids)

    def stop(self) -> None:
        self._stop_event.set()
        if self._worker and self._worker.is_alive():
            self._worker.join(timeout=2.0)

    def _run_background(self) -> None:
        try:
            import websockets  # type: ignore
        except Exception:
            self.logger.info("polymarket websocket dependency unavailable; using bootstrap book snapshots only")
            return
        try:
            asyncio.run(self._run_websocket_loop(websockets))
        except Exception as exc:
            self.logger.warning("polymarket websocket loop failed error=%s", exc)

    async def _run_websocket_loop(self, websockets_module: Any) -> None:
        backoff_seconds = 1.0
        while not self._stop_event.is_set():
            try:
                async with websockets_module.connect(self.ws_url, ping_interval=20, ping_timeout=20) as websocket:
                    await websocket.send(json.dumps(self._subscription_payload(self._token_ids)))
                    self.logger.info("polymarket market websocket connected tokens=%s", len(self._token_ids))
                    backoff_seconds = 1.0
                    while not self._stop_event.is_set():
                        raw = await asyncio.wait_for(websocket.recv(), timeout=30)
                        payload = json.loads(raw)
                        self._handle_message(payload)
            except Exception as exc:
                self.logger.warning("polymarket websocket reconnect in %.1fs error=%s", backoff_seconds, exc)
                await asyncio.sleep(backoff_seconds)
                backoff_seconds = min(10.0, backoff_seconds * 2.0)

    @staticmethod
    def _subscription_payload(token_ids: list[str]) -> dict[str, Any]:
        return {
            "type": "market",
            "assets_ids": token_ids,
            "channels": ["best_bid_ask", "last_trade_price", "orderbook"],
        }

    def _handle_message(self, payload: Any) -> None:
        if isinstance(payload, list):
            for item in payload:
                self._handle_message(item)
            return
        if not isinstance(payload, dict):
            return
        token_id = str(
            payload.get("asset_id")
            or payload.get("assetId")
            or payload.get("token_id")
            or payload.get("tokenId")
            or ""
        ).strip()
        if not token_id:
            nested = payload.get("data")
            if nested is not None:
                self._handle_message(nested)
            return
        best_bid = self._extract_price(payload, primary_keys=("best_bid", "bid", "b", "price_bid"), levels_key="bids", mode="max")
        best_ask = self._extract_price(payload, primary_keys=("best_ask", "ask", "a", "price_ask"), levels_key="asks", mode="min")
        bid_size = self._extract_size(payload, primary_keys=("bid_size", "best_bid_size", "bs"), levels_key="bids", mode="max")
        ask_size = self._extract_size(payload, primary_keys=("ask_size", "best_ask_size", "as"), levels_key="asks", mode="min")
        last_trade_price = self._extract_float(payload, ("last_trade_price", "price", "lastPrice"))
        with self._lock:
            previous = self._snapshots.get(token_id)
        snapshot = PolymarketWsMarketSnapshot(
            token_id=token_id,
            best_bid_yes=best_bid if best_bid > 0 else (previous.best_bid_yes if previous else 0.0),
            best_ask_yes=best_ask if best_ask > 0 else (previous.best_ask_yes if previous else 0.0),
            last_trade_price=last_trade_price if last_trade_price > 0 else (previous.last_trade_price if previous else 0.0),
            bid_size=bid_size if bid_size > 0 else (previous.bid_size if previous else 0.0),
            ask_size=ask_size if ask_size > 0 else (previous.ask_size if previous else 0.0),
            last_update=_utc_now(),
            source="websocket_market",
        )
        self._store_snapshot(snapshot)

    def _update_from_book(self, book: PolymarketBookSnapshot, source: str) -> None:
        snapshot = PolymarketWsMarketSnapshot(
            token_id=book.token_id,
            best_bid_yes=book.best_bid,
            best_ask_yes=book.best_ask,
            last_trade_price=book.last_trade_price,
            bid_size=book.bid_size,
            ask_size=book.ask_size,
            last_update=_utc_now(),
            source=source,
        )
        self._store_snapshot(snapshot)

    def _store_snapshot(self, snapshot: PolymarketWsMarketSnapshot) -> None:
        with self._lock:
            self._snapshots[snapshot.token_id] = snapshot
        for listener in self._listeners:
            try:
                listener(snapshot)
            except Exception:
                continue

    @staticmethod
    def _extract_float(payload: dict[str, Any], keys: tuple[str, ...]) -> float:
        for key in keys:
            value = payload.get(key)
            if value in (None, ""):
                continue
            try:
                return float(value)
            except Exception:
                continue
        return 0.0

    @classmethod
    def _extract_price(
        cls,
        payload: dict[str, Any],
        primary_keys: tuple[str, ...],
        levels_key: str,
        mode: str,
    ) -> float:
        direct = cls._extract_float(payload, primary_keys)
        if direct > 0:
            return direct
        levels = payload.get(levels_key) or []
        parsed: list[float] = []
        if isinstance(levels, list):
            for level in levels:
                if not isinstance(level, dict):
                    continue
                price = cls._extract_float(level, ("price", "p"))
                if price > 0:
                    parsed.append(price)
        if not parsed:
            return 0.0
        return max(parsed) if mode == "max" else min(parsed)

    @classmethod
    def _extract_size(
        cls,
        payload: dict[str, Any],
        primary_keys: tuple[str, ...],
        levels_key: str,
        mode: str,
    ) -> float:
        direct = cls._extract_float(payload, primary_keys)
        if direct > 0:
            return direct
        levels = payload.get(levels_key) or []
        parsed: list[tuple[float, float]] = []
        if isinstance(levels, list):
            for level in levels:
                if not isinstance(level, dict):
                    continue
                price = cls._extract_float(level, ("price", "p"))
                size = cls._extract_float(level, ("size", "s"))
                if price > 0 and size > 0:
                    parsed.append((price, size))
        if not parsed:
            return 0.0
        best = max(parsed, key=lambda item: item[0]) if mode == "max" else min(parsed, key=lambda item: item[0])
        return best[1]
