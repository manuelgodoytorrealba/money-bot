from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prediction_market_bot.adapters.historical_data import HistoricalDatasetStorage
from prediction_market_bot.config import load_config
from prediction_market_bot.db import Database
from prediction_market_bot.services.backtesting import BacktestingService
from prediction_market_bot.services.features import FeatureEngineeringService


class TestFeatureAndBacktest(unittest.TestCase):
    def test_feature_engineering_and_backtest_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            storage = HistoricalDatasetStorage(str(tmp_path / "historical"))
            self._write_dataset(storage, "binance", "BTCUSDT", "1h", base_price=100.0)
            self._write_dataset(storage, "binance", "ETHUSDT", "1h", base_price=50.0)
            self._write_dataset(storage, "binance", "ADAUSDT", "1h", base_price=1.0)

            import os

            os.environ["APP_CONFIG_PATH"] = "config/settings.example.yaml"
            os.environ["APP_DB_PATH"] = str(tmp_path / "test.db")
            config = load_config()
            db = Database(config.db_path)
            db.initialize()

            features = FeatureEngineeringService(config.settings)
            btc_candles = storage.read_candles("binance", "BTCUSDT", "1h")
            vectors = features.build_feature_vectors(btc_candles)
            self.assertGreater(len(vectors), 5)
            self.assertTrue(any(vector.volume_zscore_20 != 0 for vector in vectors))
            self.assertTrue(any(vector.rsi_14 != 50.0 for vector in vectors))
            self.assertTrue(any(vector.regime != "neutral" for vector in vectors))

            service = BacktestingService(config.settings, db)
            service.storage = storage
            service.datasets.storage = storage
            summary = service.run(
                source="binance",
                assets=["BTCUSDT", "ETHUSDT", "ADAUSDT"],
                timeframes=["1h"],
                run_label="fixture_backtest",
            )
            self.assertIn("overall", summary.metrics)
            self.assertGreater(summary.metrics["overall"]["opportunities_count"], 0)
            self.assertIn("by_regime", summary.metrics)
            self.assertIn("calibration_by_bucket", summary.metrics)
            self.assertIn("opportunity_clusters", summary.metrics)
            self.assertTrue((Path("reports/backtests") / f"{summary.run_id}.json").exists())

    def _write_dataset(self, storage: HistoricalDatasetStorage, source: str, asset: str, timeframe: str, base_price: float) -> None:
        target = storage.dataset_path(source, asset, timeframe)
        target.parent.mkdir(parents=True, exist_ok=True)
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
            for index in range(30):
                open_price = base_price * (1 + (index * 0.002))
                close_price = open_price * (1.001 if index % 3 else 0.998)
                writer.writerow(
                    {
                        "source": source,
                        "asset": asset,
                        "timeframe": timeframe,
                        "open_time": f"2025-01-{(index // 24) + 1:02d}T{index % 24:02d}:00:00+00:00",
                        "close_time": f"2025-01-{(index // 24) + 1:02d}T{(index % 24):02d}:59:59+00:00",
                        "open_price": f"{open_price:.6f}",
                        "high_price": f"{open_price * 1.003:.6f}",
                        "low_price": f"{open_price * 0.997:.6f}",
                        "close_price": f"{close_price:.6f}",
                        "volume": f"{1000 + (index * 10):.2f}",
                        "quote_volume": f"{(1000 + (index * 10)) * open_price:.2f}",
                        "trade_count": f"{100 + index}",
                        "taker_buy_volume": f"{500 + (index * 5):.2f}",
                        "is_synthetic": "False",
                    }
                )


if __name__ == "__main__":
    unittest.main()
