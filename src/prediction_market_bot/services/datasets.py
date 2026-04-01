from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from prediction_market_bot.adapters.historical_data import (
    BinanceHistoricalClient,
    CoinbaseHistoricalClient,
    HistoricalDatasetStorage,
)
from prediction_market_bot.db import Database
from prediction_market_bot.models.core import Candle


class HistoricalDatasetService:
    def __init__(self, db: Database, storage: HistoricalDatasetStorage | None = None) -> None:
        self.db = db
        self.storage = storage or HistoricalDatasetStorage()
        self.binance = BinanceHistoricalClient()
        self.coinbase = CoinbaseHistoricalClient()

    def download(
        self,
        source: str,
        assets: list[str],
        timeframes: list[str],
        start: datetime,
        end: datetime,
    ) -> list[dict]:
        manifests: list[dict] = []
        for asset in assets:
            for timeframe in timeframes:
                candles = self._fetch(source, asset, timeframe, start, end)
                target = self.storage.write_candles(source, asset, timeframe, candles)
                self._store_in_db(candles, target)
                manifests.append(
                    {
                        "source": source,
                        "asset": asset,
                        "timeframe": timeframe,
                        "rows": len(candles),
                        "path": str(target),
                    }
                )
        manifest_path = Path("data/historical") / "manifest.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifests, indent=2))
        return manifests

    def load(self, source: str, asset: str, timeframe: str) -> list[Candle]:
        return self.storage.read_candles(source, asset, timeframe)

    def _fetch(
        self,
        source: str,
        asset: str,
        timeframe: str,
        start: datetime,
        end: datetime,
    ) -> list[Candle]:
        if source == "binance":
            return self.binance.fetch_klines(asset, timeframe, start, end)
        if source == "coinbase":
            return self.coinbase.fetch_candles(asset, timeframe, start, end)
        raise ValueError(f"Unsupported historical source: {source}")

    def _store_in_db(self, candles: list[Candle], path: Path) -> None:
        for candle in candles:
            self.db.execute(
                """
                INSERT OR REPLACE INTO historical_candles (
                    source, asset, timeframe, open_ts, close_ts, open_price, high_price, low_price,
                    close_price, volume, quote_volume, trade_count, taker_buy_volume, is_synthetic, dataset_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    candle.source,
                    candle.asset,
                    candle.timeframe,
                    candle.open_time.isoformat(),
                    candle.close_time.isoformat(),
                    candle.open_price,
                    candle.high_price,
                    candle.low_price,
                    candle.close_price,
                    candle.volume,
                    candle.quote_volume,
                    candle.trade_count,
                    candle.taker_buy_volume,
                    1 if candle.is_synthetic else 0,
                    str(path),
                ),
            )
