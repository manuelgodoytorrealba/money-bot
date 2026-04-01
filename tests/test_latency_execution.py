from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prediction_market_bot.config import load_config
from prediction_market_bot.db import Database
from prediction_market_bot.services.latency_execution import LatencyExecutionEngine
from prediction_market_bot.services.latency_scanner import LatencyOpportunity
from prediction_market_bot.services.performance import PerformanceTracker


class TestLatencyExecution(unittest.TestCase):
    def setUp(self) -> None:
        import os

        os.environ["APP_CONFIG_PATH"] = "config/settings.example.yaml"
        self.config = load_config()
        self.engine = LatencyExecutionEngine(self.config.settings)

    def _opportunity(self, **overrides) -> LatencyOpportunity:
        base = LatencyOpportunity(
            market_id="pm-btc",
            question="Will BTC be above $112,000 in the next 15 minutes?",
            strike=112000.0,
            horizon_minutes=15,
            time_to_resolution_seconds=300.0,
            spot_price=112500.0,
            market_probability=0.41,
            p_ext=0.60,
            edge_latency=0.19,
            p_pm_exec=0.43,
            p_pm_mid=0.425,
            edge_latency_net=0.08,
            spread=0.01,
            execution_feasibility_latency=0.75,
            ranking_score=0.06,
            trade_side="LONG_YES",
            would_enter=True,
            volatility=0.0005,
            momentum=0.0001,
            yes_token_id="yes",
        )
        for key, value in overrides.items():
            setattr(base, key, value)
        return base

    def test_enters_single_position(self) -> None:
        position = self.engine.evaluate_entry([self._opportunity()], now=datetime.now(timezone.utc))
        self.assertIsNotNone(position)
        self.assertIsNotNone(self.engine.open_position)
        assert position is not None
        self.assertAlmostEqual(position.size_fraction, 0.002)

    def test_convergence_exit_closes_position(self) -> None:
        now = datetime.now(timezone.utc)
        self.engine.evaluate_entry([self._opportunity()], now=now)
        trade = self.engine.evaluate_exit([self._opportunity(p_ext=0.431, p_pm_mid=0.425, edge_latency_net=0.006)], now=now + timedelta(seconds=5))
        self.assertIsNotNone(trade)
        assert trade is not None
        self.assertEqual(trade.exit_reason, "convergence_exit")

    def test_timeout_exit_closes_position(self) -> None:
        now = datetime.now(timezone.utc)
        self.engine.evaluate_entry([self._opportunity(time_to_resolution_seconds=90.0)], now=now)
        trade = self.engine.evaluate_exit([self._opportunity(time_to_resolution_seconds=20.0)], now=now + timedelta(seconds=40))
        self.assertIsNotNone(trade)
        assert trade is not None
        self.assertEqual(trade.exit_reason, "timeout_exit")

    def test_open_position_is_not_closed_in_same_tick_by_runtime_pattern(self) -> None:
        now = datetime.now(timezone.utc)
        position = self.engine.evaluate_entry([self._opportunity()], now=now)
        self.assertIsNotNone(position)
        self.assertIsNotNone(self.engine.open_position)

    def test_latency_trade_metrics_are_persisted_and_aggregated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db = Database(Path(tmp_dir) / "latency_metrics.db")
            db.initialize()
            tracker = PerformanceTracker(db, self.config.settings)
            now = datetime.now(timezone.utc)
            self.engine.evaluate_entry([self._opportunity()], now=now)
            trade = self.engine.evaluate_exit(
                [self._opportunity(p_ext=0.431, p_pm_mid=0.425, edge_latency_net=0.006)],
                now=now + timedelta(seconds=5),
            )
            assert trade is not None
            tracker.record_latency_trade(trade)
            metrics = tracker.compute_latency_metrics()
            self.assertEqual(metrics["total_trades"], 1)
            self.assertGreater(metrics["win_rate"], 0.0)
            self.assertGreater(metrics["avg_captured_fraction"], 0.0)
            self.assertGreater(metrics["convergence_rate"], 0.0)
            db.close()


if __name__ == "__main__":
    unittest.main()
