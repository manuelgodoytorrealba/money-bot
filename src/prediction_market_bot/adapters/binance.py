from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable

import requests


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(slots=True)
class BinanceMarketSnapshot:
    symbol: str
    last_price: float
    best_bid: float
    best_ask: float
    last_update: datetime
    source: str


class BinanceMarketDataAdapter:
    def __init__(
        self,
        symbol: str = "BTCUSDT",
        logger: logging.Logger | None = None,
        rest_poll_interval_seconds: float = 1.0,
        max_trade_history: int = 512,
    ) -> None:
        self.symbol = symbol.upper()
        self.logger = logger or logging.getLogger(__name__)
        self.rest_poll_interval_seconds = max(0.25, float(rest_poll_interval_seconds))
        self.max_trade_history = max(64, int(max_trade_history))
        self.rest_base_url = "https://api.binance.com"
        self.ws_url = f"wss://stream.binance.com:9443/stream?streams={self.symbol.lower()}@trade/{self.symbol.lower()}@bookTicker"

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._listeners: list[Callable[[BinanceMarketSnapshot], None]] = []
        self._trade_prices: deque[tuple[datetime, float]] = deque(maxlen=self.max_trade_history)
        self._last_price = 0.0
        self._best_bid = 0.0
        self._best_ask = 0.0
        self._last_update = _utc_now()
        self._source = "uninitialized"

    def start(self) -> None:
        if self._worker and self._worker.is_alive():
            return
        self._stop_event.clear()
        self.bootstrap_rest()
        self._worker = threading.Thread(target=self._run_background, daemon=True, name=f"binance-{self.symbol.lower()}")
        self._worker.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._worker and self._worker.is_alive():
            self._worker.join(timeout=2.0)

    def bootstrap_rest(self) -> None:
        try:
            price_payload = self._rest_get("/api/v3/ticker/price", {"symbol": self.symbol})
            book_payload = self._rest_get("/api/v3/ticker/bookTicker", {"symbol": self.symbol})
            price = float(price_payload["price"])
            bid = float(book_payload["bidPrice"])
            ask = float(book_payload["askPrice"])
            self._update_trade(price, source="rest_bootstrap")
            self._update_book(bid, ask, source="rest_bootstrap")
        except Exception as exc:
            self.logger.warning("binance rest bootstrap failed symbol=%s error=%s", self.symbol, exc)

    def get_snapshot(self) -> BinanceMarketSnapshot | None:
        with self._lock:
            if self._last_price <= 0:
                return None
            return BinanceMarketSnapshot(
                symbol=self.symbol,
                last_price=self._last_price,
                best_bid=self._best_bid,
                best_ask=self._best_ask,
                last_update=self._last_update,
                source=self._source,
            )

    def recent_trades(self) -> list[tuple[datetime, float]]:
        with self._lock:
            return list(self._trade_prices)

    def register_listener(self, listener: Callable[[BinanceMarketSnapshot], None]) -> None:
        self._listeners.append(listener)

    def _run_background(self) -> None:
        try:
            import websockets  # type: ignore
        except Exception:
            self.logger.info("binance websocket dependency unavailable; falling back to REST polling")
            self._run_rest_poll_loop()
            return

        try:
            asyncio.run(self._run_websocket_loop(websockets))
        except Exception as exc:
            self.logger.warning("binance websocket loop failed symbol=%s error=%s; falling back to REST", self.symbol, exc)
            self._run_rest_poll_loop()

    async def _run_websocket_loop(self, websockets_module: Any) -> None:
        backoff_seconds = 1.0
        while not self._stop_event.is_set():
            try:
                async with websockets_module.connect(self.ws_url, ping_interval=20, ping_timeout=20) as websocket:
                    self.logger.info("binance websocket connected symbol=%s", self.symbol)
                    backoff_seconds = 1.0
                    while not self._stop_event.is_set():
                        payload_raw = await asyncio.wait_for(websocket.recv(), timeout=30)
                        payload = json.loads(payload_raw)
                        stream = str(payload.get("stream", ""))
                        data = payload.get("data", {})
                        if stream.endswith("@trade"):
                            price = float(data["p"])
                            self._update_trade(price, source="websocket_trade")
                        elif stream.endswith("@bookTicker"):
                            bid = float(data["b"])
                            ask = float(data["a"])
                            self._update_book(bid, ask, source="websocket_book")
            except Exception as exc:
                self.logger.warning(
                    "binance websocket reconnect symbol=%s in %.1fs error=%s",
                    self.symbol,
                    backoff_seconds,
                    exc,
                )
                await asyncio.sleep(backoff_seconds)
                backoff_seconds = min(10.0, backoff_seconds * 2.0)

    def _run_rest_poll_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                price_payload = self._rest_get("/api/v3/ticker/price", {"symbol": self.symbol})
                book_payload = self._rest_get("/api/v3/ticker/bookTicker", {"symbol": self.symbol})
                self._update_trade(float(price_payload["price"]), source="rest_poll")
                self._update_book(float(book_payload["bidPrice"]), float(book_payload["askPrice"]), source="rest_poll")
            except Exception as exc:
                self.logger.warning("binance rest poll failed symbol=%s error=%s", self.symbol, exc)
            self._stop_event.wait(self.rest_poll_interval_seconds)

    def _rest_get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        response = requests.get(
            f"{self.rest_base_url}{path}",
            params=params,
            headers={"User-Agent": "money-bot/0.1"},
            timeout=10,
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError(f"unexpected_binance_payload={type(payload).__name__}")
        return payload

    def _update_trade(self, price: float, source: str) -> None:
        now = _utc_now()
        with self._lock:
            self._last_price = price
            self._last_update = now
            self._source = source
            self._trade_prices.append((now, price))
            snapshot = BinanceMarketSnapshot(
                symbol=self.symbol,
                last_price=self._last_price,
                best_bid=self._best_bid,
                best_ask=self._best_ask,
                last_update=self._last_update,
                source=self._source,
            )
        for listener in self._listeners:
            try:
                listener(snapshot)
            except Exception:
                continue

    def _update_book(self, bid: float, ask: float, source: str) -> None:
        now = _utc_now()
        with self._lock:
            self._best_bid = bid
            self._best_ask = ask
            self._last_update = now
            self._source = source
            snapshot = BinanceMarketSnapshot(
                symbol=self.symbol,
                last_price=self._last_price,
                best_bid=self._best_bid,
                best_ask=self._best_ask,
                last_update=self._last_update,
                source=self._source,
            )
        for listener in self._listeners:
            try:
                listener(snapshot)
            except Exception:
                continue
