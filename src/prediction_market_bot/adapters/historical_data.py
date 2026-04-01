from __future__ import annotations

import csv
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import requests

from prediction_market_bot.models.core import Candle


BINANCE_BASE_URL = "https://api.binance.com/api/v3/klines"
COINBASE_BASE_URL = "https://api.exchange.coinbase.com/products/{product_id}/candles"


class HistoricalDatasetStorage:
    def __init__(self, root_path: str = "data/historical") -> None:
        self.root_path = Path(root_path)
        self.root_path.mkdir(parents=True, exist_ok=True)

    def dataset_path(self, source: str, asset: str, timeframe: str) -> Path:
        target = self.root_path / source / asset
        target.mkdir(parents=True, exist_ok=True)
        return target / f"{timeframe}.csv"

    def write_candles(self, source: str, asset: str, timeframe: str, candles: list[Candle]) -> Path:
        target = self.dataset_path(source, asset, timeframe)
        candles = sorted(candles, key=lambda item: item.open_time)
        with target.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "source",
                    "asset",
                    "timeframe",
                    "open_time",
                    "close_time",
                    "open_price",
                    "high_price",
                    "low_price",
                    "close_price",
                    "volume",
                    "quote_volume",
                    "trade_count",
                    "taker_buy_volume",
                    "is_synthetic",
                ],
            )
            writer.writeheader()
            for candle in candles:
                row = asdict(candle)
                row["open_time"] = candle.open_time.isoformat()
                row["close_time"] = candle.close_time.isoformat()
                writer.writerow(row)
        return target

    def read_candles(self, source: str, asset: str, timeframe: str) -> list[Candle]:
        target = self.dataset_path(source, asset, timeframe)
        if not target.exists():
            raise FileNotFoundError(f"Dataset file not found: {target}")
        candles: list[Candle] = []
        with target.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                candles.append(
                    Candle(
                        source=row["source"],
                        asset=row["asset"],
                        timeframe=row["timeframe"],
                        open_time=datetime.fromisoformat(row["open_time"]),
                        close_time=datetime.fromisoformat(row["close_time"]),
                        open_price=float(row["open_price"]),
                        high_price=float(row["high_price"]),
                        low_price=float(row["low_price"]),
                        close_price=float(row["close_price"]),
                        volume=float(row["volume"]),
                        quote_volume=float(row.get("quote_volume", 0.0)),
                        trade_count=int(row.get("trade_count", 0)),
                        taker_buy_volume=float(row.get("taker_buy_volume", 0.0)),
                        is_synthetic=str(row.get("is_synthetic", "False")).lower() == "true",
                    )
                )
        return candles


class BinanceHistoricalClient:
    INTERVAL_MS = {
        "1m": 60_000,
        "5m": 300_000,
        "15m": 900_000,
        "1h": 3_600_000,
    }

    def __init__(self, session: requests.Session | None = None) -> None:
        self.session = session or requests.Session()

    def fetch_klines(
        self,
        asset: str,
        timeframe: str,
        start: datetime,
        end: datetime,
        limit: int = 1000,
    ) -> list[Candle]:
        if timeframe not in self.INTERVAL_MS:
            raise ValueError(f"Unsupported timeframe for Binance download: {timeframe}")
        candles: list[Candle] = []
        cursor = int(start.timestamp() * 1000)
        end_ms = int(end.timestamp() * 1000)
        step_ms = self.INTERVAL_MS[timeframe] * limit

        while cursor < end_ms:
            params = {
                "symbol": asset,
                "interval": timeframe,
                "startTime": cursor,
                "endTime": min(cursor + step_ms - 1, end_ms),
                "limit": limit,
            }
            response = self.session.get(BINANCE_BASE_URL, params=params, timeout=30)
            response.raise_for_status()
            payload = response.json()
            if not payload:
                break
            batch = [self._parse_row(asset, timeframe, row) for row in payload]
            candles.extend(batch)
            cursor = int(batch[-1].close_time.timestamp() * 1000) + 1
            if len(payload) < limit:
                break
        return candles

    @staticmethod
    def _parse_row(asset: str, timeframe: str, row: list[Any]) -> Candle:
        open_time = datetime.fromtimestamp(int(row[0]) / 1000, tz=UTC)
        close_time = datetime.fromtimestamp(int(row[6]) / 1000, tz=UTC)
        return Candle(
            source="binance",
            asset=asset,
            timeframe=timeframe,
            open_time=open_time,
            close_time=close_time,
            open_price=float(row[1]),
            high_price=float(row[2]),
            low_price=float(row[3]),
            close_price=float(row[4]),
            volume=float(row[5]),
            quote_volume=float(row[7]),
            trade_count=int(row[8]),
            taker_buy_volume=float(row[9]),
            is_synthetic=False,
        )


class CoinbaseHistoricalClient:
    GRANULARITY_SECONDS = {
        "1m": 60,
        "5m": 300,
        "15m": 900,
        "1h": 3600,
    }

    PRODUCT_MAP = {
        "BTCUSDT": "BTC-USD",
        "ETHUSDT": "ETH-USD",
        "ADAUSDT": "ADA-USD",
    }

    def __init__(self, session: requests.Session | None = None) -> None:
        self.session = session or requests.Session()

    def fetch_candles(
        self,
        asset: str,
        timeframe: str,
        start: datetime,
        end: datetime,
        max_points: int = 300,
    ) -> list[Candle]:
        if timeframe not in self.GRANULARITY_SECONDS:
            raise ValueError(f"Unsupported timeframe for Coinbase download: {timeframe}")
        product = self.PRODUCT_MAP.get(asset)
        if not product:
            raise ValueError(f"Unsupported asset for Coinbase download: {asset}")
        granularity = self.GRANULARITY_SECONDS[timeframe]
        candles: list[Candle] = []
        cursor = start
        step = timedelta(seconds=granularity * max_points)
        while cursor < end:
            batch_end = min(cursor + step, end)
            response = self.session.get(
                COINBASE_BASE_URL.format(product_id=product),
                params={
                    "granularity": granularity,
                    "start": cursor.isoformat(),
                    "end": batch_end.isoformat(),
                },
                timeout=30,
            )
            response.raise_for_status()
            payload = response.json()
            if not payload:
                cursor = batch_end
                continue
            batch = [self._parse_row(asset, timeframe, row, granularity) for row in payload]
            candles.extend(batch)
            cursor = batch_end
        candles.sort(key=lambda item: item.open_time)
        return candles

    @staticmethod
    def _parse_row(asset: str, timeframe: str, row: list[Any], granularity: int) -> Candle:
        open_time = datetime.fromtimestamp(int(row[0]), tz=UTC)
        close_time = open_time + timedelta(seconds=granularity)
        return Candle(
            source="coinbase",
            asset=asset,
            timeframe=timeframe,
            open_time=open_time,
            close_time=close_time,
            open_price=float(row[3]),
            high_price=float(row[2]),
            low_price=float(row[1]),
            close_price=float(row[4]),
            volume=float(row[5]) if len(row) > 5 else 0.0,
            is_synthetic=False,
        )
