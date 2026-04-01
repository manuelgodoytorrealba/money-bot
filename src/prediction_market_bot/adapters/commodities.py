from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

import requests


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(slots=True)
class CommodityMarketSnapshot:
    symbol: str
    last_price: float
    best_bid: float
    best_ask: float
    volume: float
    change_1m: float
    change_5m: float
    change_30m: float
    last_update: datetime
    source: str


class CommodityMarketDataAdapter:
    SYMBOL_MAP = {
        "GOLD": "GC=F",
        "XAUUSD": "GC=F",
        "OIL": "CL=F",
        "WTI": "CL=F",
        "BRENT": "BZ=F",
    }

    def __init__(
        self,
        symbol: str,
        logger: logging.Logger | None = None,
        rest_poll_interval_seconds: float = 5.0,
    ) -> None:
        self.symbol = symbol.upper()
        self.yahoo_symbol = self.SYMBOL_MAP.get(self.symbol, self.symbol)
        self.logger = logger or logging.getLogger(__name__)
        self.rest_poll_interval_seconds = max(1.0, float(rest_poll_interval_seconds))
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._listeners: list[Callable[[CommodityMarketSnapshot], None]] = []
        self._last_price = 0.0
        self._best_bid = 0.0
        self._best_ask = 0.0
        self._last_update = _utc_now()
        self._source = "uninitialized"
        self._volume = 0.0
        self._change_1m = 0.0
        self._change_5m = 0.0
        self._change_30m = 0.0

    def start(self) -> None:
        if self._worker and self._worker.is_alive():
            return
        self._stop_event.clear()
        self.bootstrap_rest()
        self._worker = threading.Thread(target=self._run_rest_poll_loop, daemon=True, name=f"commodity-{self.symbol.lower()}")
        self._worker.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._worker and self._worker.is_alive():
            self._worker.join(timeout=2.0)

    def register_listener(self, listener: Callable[[CommodityMarketSnapshot], None]) -> None:
        self._listeners.append(listener)

    def get_snapshot(self) -> CommodityMarketSnapshot | None:
        with self._lock:
            if self._last_price <= 0:
                return None
            return CommodityMarketSnapshot(
                symbol=self.symbol,
                last_price=self._last_price,
                best_bid=self._best_bid,
                best_ask=self._best_ask,
                volume=self._volume,
                change_1m=self._change_1m,
                change_5m=self._change_5m,
                change_30m=self._change_30m,
                last_update=self._last_update,
                source=self._source,
            )

    def bootstrap_rest(self) -> None:
        try:
            self._refresh_from_rest(source="rest_bootstrap")
        except Exception as exc:
            self.logger.warning("commodity rest bootstrap failed symbol=%s error=%s", self.symbol, exc)

    def _run_rest_poll_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._refresh_from_rest(source="rest_poll")
            except Exception as exc:
                self.logger.warning("commodity rest poll failed symbol=%s error=%s", self.symbol, exc)
            self._stop_event.wait(self.rest_poll_interval_seconds)

    def _refresh_from_rest(self, source: str) -> None:
        response = requests.get(
            f"https://query1.finance.yahoo.com/v8/finance/chart/{self.yahoo_symbol}",
            params={"interval": "1m", "range": "1d"},
            headers={"User-Agent": "money-bot/0.1"},
            timeout=10,
        )
        response.raise_for_status()
        payload = response.json()
        result = ((payload.get("chart") or {}).get("result") or [{}])[0]
        meta = result.get("meta") or {}
        indicators = (((result.get("indicators") or {}).get("quote") or [{}])[0]) or {}
        closes = [float(value) for value in (indicators.get("close") or []) if value is not None]
        volumes = [float(value) for value in (indicators.get("volume") or []) if value is not None]
        price = float(meta.get("regularMarketPrice") or meta.get("previousClose") or 0.0)
        bid = float(meta.get("bid") or price)
        ask = float(meta.get("ask") or price)
        volume = volumes[-1] if volumes else 0.0
        change_1m = self._change_from_series(closes, 1)
        change_5m = self._change_from_series(closes, 5)
        change_30m = self._change_from_series(closes, 30)
        now = _utc_now()
        with self._lock:
            self._last_price = price
            self._best_bid = bid if bid > 0 else price
            self._best_ask = ask if ask > 0 else price
            self._volume = volume
            self._change_1m = change_1m
            self._change_5m = change_5m
            self._change_30m = change_30m
            self._last_update = now
            self._source = source
            snapshot = CommodityMarketSnapshot(
                symbol=self.symbol,
                last_price=self._last_price,
                best_bid=self._best_bid,
                best_ask=self._best_ask,
                volume=self._volume,
                change_1m=self._change_1m,
                change_5m=self._change_5m,
                change_30m=self._change_30m,
                last_update=self._last_update,
                source=self._source,
            )
        for listener in self._listeners:
            try:
                listener(snapshot)
            except Exception:
                continue

    @staticmethod
    def _change_from_series(series: list[float], periods: int) -> float:
        if len(series) <= periods:
            return 0.0
        baseline = series[-(periods + 1)]
        latest = series[-1]
        if baseline <= 0:
            return 0.0
        return (latest - baseline) / baseline
