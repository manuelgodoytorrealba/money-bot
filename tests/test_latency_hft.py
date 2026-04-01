from __future__ import annotations

import unittest
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prediction_market_bot.adapters.polymarket_ws import PolymarketWsMarketSnapshot
from prediction_market_bot.config import load_config
from prediction_market_bot.db import Database
from prediction_market_bot.services.latency_hft_execution import LatencyHftExecutionEngine
from prediction_market_bot.services.latency_hft_signal import HftMarketDefinition, LatencyHftSignalService
from prediction_market_bot.services.market_regime import MarketRegimeAssessment
from prediction_market_bot.services.macro_signal import MacroSignalService
from prediction_market_bot.services.momentum_signal import MomentumSignalService
from prediction_market_bot.services.polymarket_latency_hft_runtime import PolymarketLatencyHftRuntime
from prediction_market_bot.services.latency_state import LatencySnapshot
from prediction_market_bot.services.performance import PerformanceTracker


class TestLatencyHft(unittest.TestCase):
    def setUp(self) -> None:
        import os

        os.environ["APP_CONFIG_PATH"] = "config/settings.example.yaml"
        self.config = load_config()
        self.signal_service = LatencyHftSignalService(self.config.settings)
        self.macro_signal_service = MacroSignalService(self.config.settings)
        self.momentum_signal_service = MomentumSignalService(self.config.settings)
        self.execution = LatencyHftExecutionEngine(self.config.settings)

    def _market(self) -> HftMarketDefinition:
        return HftMarketDefinition(
            market_id="pm-hft-btc",
            question="Will BTC be above $112,000 in the next 5 minutes?",
            asset_symbol="BTC",
            universe_bucket="ULTRA_FAST",
            strike=112000.0,
            direction="above",
            horizon_minutes=5,
            time_to_resolution_seconds=240.0,
            yes_token_id="yes-token",
            no_token_id="no-token",
            liquidity=50000.0,
            time_sensitivity_score=1.0,
            price_reactivity_score=1.0,
            latency_exploitability_score=1.0,
        )

    def _latency_snapshot(self) -> LatencySnapshot:
        now = datetime.now(timezone.utc)
        return LatencySnapshot(
            price=112400.0,
            best_bid=112399.0,
            best_ask=112401.0,
            volatility=0.0008,
            momentum=0.0012,
            velocity_1s=0.0009,
            velocity_3s=0.0011,
            velocity_5s=0.0013,
            velocity_30s=0.0007,
            sample_size=20,
            last_update=now,
            velocity_500ms=0.0010,
            price_acceleration=0.0002,
            tick_direction_changes=0,
        )

    def _book(self) -> PolymarketWsMarketSnapshot:
        return PolymarketWsMarketSnapshot(
            token_id="yes-token",
            best_bid_yes=0.42,
            best_ask_yes=0.44,
            last_trade_price=0.43,
            bid_size=400.0,
            ask_size=350.0,
            last_update=datetime.now(timezone.utc),
            source="test",
        )

    def test_hft_signal_builds_positive_edge_and_entry(self) -> None:
        signal = self.signal_service.evaluate(
            self._market(),
            self._latency_snapshot(),
            self._book(),
            inventory=0,
            macro_signal=self.macro_signal_service.evaluate("BTC", self._latency_snapshot()),
            momentum_signal=self.momentum_signal_service.evaluate("BTC", self._latency_snapshot()),
        )
        self.assertIsNotNone(signal)
        assert signal is not None
        self.assertEqual(signal.trade_side, "LONG_YES")
        self.assertGreater(signal.edge_latency_net, 0.0)
        self.assertGreater(signal.micro_edge, 0.0)
        self.assertGreater(signal.latency_priority_score, 0.0)
        self.assertGreater(signal.ranking_score, 0.0)
        self.assertGreater(signal.execution_feasibility_latency, 0.0)
        self.assertTrue(signal.would_enter)

    def test_hft_execution_enters_and_exits(self) -> None:
        now = datetime.now(timezone.utc)
        signal = self.signal_service.evaluate(
            self._market(),
            self._latency_snapshot(),
            self._book(),
            inventory=0,
            now=now,
            macro_signal=self.macro_signal_service.evaluate("BTC", self._latency_snapshot()),
            momentum_signal=self.momentum_signal_service.evaluate("BTC", self._latency_snapshot()),
        )
        assert signal is not None
        position = self.execution.evaluate_entry([signal], now=now)
        self.assertIsNotNone(position)
        weaker_signal = self.signal_service.evaluate(
            self._market(),
            self._latency_snapshot(),
            PolymarketWsMarketSnapshot(
                token_id="yes-token",
                best_bid_yes=0.975,
                best_ask_yes=0.985,
                last_trade_price=0.98,
                bid_size=400.0,
                ask_size=350.0,
                last_update=now + timedelta(seconds=3),
                source="test",
            ),
            inventory=1,
            now=now + timedelta(seconds=3),
            macro_signal=self.macro_signal_service.evaluate("BTC", self._latency_snapshot()),
            momentum_signal=self.momentum_signal_service.evaluate("BTC", self._latency_snapshot()),
        )
        assert weaker_signal is not None
        trade = self.execution.evaluate_exit(weaker_signal, now=now + timedelta(seconds=3))
        self.assertIsNotNone(trade)
        assert trade is not None
        self.assertIn(trade.reason, {"convergence_exit", "edge_decay_exit"})
        self.assertGreaterEqual(trade.slippage_cost, 0.0)

    def test_hft_persisted_trade_keeps_entry_edge(self) -> None:
        now = datetime.now(timezone.utc)
        signal = self.signal_service.evaluate(
            self._market(),
            self._latency_snapshot(),
            self._book(),
            inventory=0,
            now=now,
            macro_signal=self.macro_signal_service.evaluate("BTC", self._latency_snapshot()),
            momentum_signal=self.momentum_signal_service.evaluate("BTC", self._latency_snapshot()),
        )
        assert signal is not None
        self.execution.evaluate_entry([signal], now=now)
        weaker_signal = self.signal_service.evaluate(
            self._market(),
            self._latency_snapshot(),
            PolymarketWsMarketSnapshot(
                token_id="yes-token",
                best_bid_yes=0.975,
                best_ask_yes=0.985,
                last_trade_price=0.98,
                bid_size=400.0,
                ask_size=350.0,
                last_update=now + timedelta(seconds=3),
                source="test",
            ),
            inventory=1,
            now=now + timedelta(seconds=3),
            macro_signal=self.macro_signal_service.evaluate("BTC", self._latency_snapshot()),
            momentum_signal=self.momentum_signal_service.evaluate("BTC", self._latency_snapshot()),
        )
        assert weaker_signal is not None
        trade = self.execution.evaluate_exit(weaker_signal, now=now + timedelta(seconds=3))
        assert trade is not None
        with tempfile.TemporaryDirectory() as tmp_dir:
            db = Database(Path(tmp_dir) / "latency_hft_metrics.db")
            db.initialize()
            tracker = PerformanceTracker(db, self.config.settings)
            tracker.record_latency_trade(trade)
            metrics = tracker.compute_latency_metrics()
            self.assertGreater(metrics["avg_edge_at_entry"], 0.0)
            self.assertIn("BTC", metrics["market_type_performance"])
            self.assertIn("BTC", metrics["momentum_performance"])
            self.assertIn("early", metrics["pnl_by_entry_timing"])

    def test_latency_metrics_by_market_and_penalty_trigger(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db = Database(Path(tmp_dir) / "latency_hft_penalty.db")
            db.initialize()
            tracker = PerformanceTracker(db, self.config.settings)
            now = datetime.now(timezone.utc)
            for offset in range(3):
                tracker.record_latency_trade(
                    type(
                        "Trade",
                        (),
                        {
                            "market_id": "polymarket:540844",
                            "direction": "LONG_YES",
                            "entry_price": 0.40,
                            "exit_price": 0.39,
                            "edge_at_entry": 0.4951,
                            "edge_at_exit": 0.5015,
                            "captured_fraction": -0.0129,
                            "mfe": 0.0,
                            "mae": -0.005,
                            "time_in_trade_seconds": 90.0,
                            "exit_reason": "timeout_exit",
                            "closed_at": now + timedelta(seconds=offset),
                            "slippage_cost": 0.0007,
                            "fees_cost": 0.0008,
                            "net_pnl": -0.0041,
                            "expected_pnl": 0.0495,
                            "edge_capture_ratio": -0.0261,
                            "latency_advantage_score": -0.03,
                            "is_event_driven": True,
                            "edge_survival_time_ms": 1000.0,
                        },
                    )()
                )
            by_market = tracker.compute_latency_metrics_by_market()
            self.assertIn("polymarket:540844", by_market)
            self.assertEqual(by_market["polymarket:540844"]["trades_count"], 3)
            runtime = PolymarketLatencyHftRuntime(self.config.settings, db=db)
            runtime._refresh_market_penalties(now)
            self.assertIn("polymarket:540844", runtime.market_penalties)
            signal = self.signal_service.evaluate(
                self._market(),
                self._latency_snapshot(),
                self._book(),
                inventory=0,
                now=now,
                macro_signal=self.macro_signal_service.evaluate("BTC", self._latency_snapshot()),
                momentum_signal=self.momentum_signal_service.evaluate("BTC", self._latency_snapshot()),
            )
            assert signal is not None
            signal.market_id = "polymarket:540844"
            self.assertFalse(runtime._entry_ready(signal, now))
            self.assertEqual(signal.no_trade_reason, "market_penalized_negative_edge")

    def test_hft_blocks_trade_without_momentum(self) -> None:
        now = datetime.now(timezone.utc)
        flat_snapshot = LatencySnapshot(
            price=112400.0,
            best_bid=112399.0,
            best_ask=112401.0,
            volatility=0.0008,
            momentum=0.00001,
            velocity_1s=0.0,
            velocity_3s=0.00001,
            velocity_5s=0.00002,
            velocity_30s=0.00003,
            sample_size=20,
            last_update=now,
        )
        signal = self.signal_service.evaluate(
            self._market(),
            flat_snapshot,
            self._book(),
            inventory=0,
            now=now,
            macro_signal=self.macro_signal_service.evaluate("BTC", flat_snapshot),
            momentum_signal=self.momentum_signal_service.evaluate("BTC", flat_snapshot),
        )
        assert signal is not None
        self.assertFalse(signal.would_enter)
        self.assertEqual(signal.no_trade_reason, "momentum_velocity_too_low")

    def test_hft_blocks_low_activity_regime(self) -> None:
        now = datetime.now(timezone.utc)
        signal = self.signal_service.evaluate(
            self._market(),
            self._latency_snapshot(),
            self._book(),
            inventory=0,
            now=now,
            macro_signal=self.macro_signal_service.evaluate("BTC", self._latency_snapshot()),
            momentum_signal=self.momentum_signal_service.evaluate("BTC", self._latency_snapshot()),
            market_regime=MarketRegimeAssessment(
                regime="LOW_ACTIVITY",
                volatility_1m=0.0001,
                volume_spike=0.1,
                price_range=0.0001,
                trend_strength=0.1,
                asset_score=0.0,
                sudden_volume_spike=False,
                sudden_volatility_increase=False,
                breakout_range_expansion=False,
            ),
        )
        assert signal is not None
        self.assertFalse(signal.would_enter)
        self.assertEqual(signal.no_trade_reason, "market_dead")

    def test_hft_marks_early_entry_for_clean_micro_momentum(self) -> None:
        now = datetime.now(timezone.utc)
        early_snapshot = LatencySnapshot(
            price=112400.0,
            best_bid=112399.0,
            best_ask=112401.0,
            volatility=0.0008,
            momentum=0.0005,
            velocity_1s=0.00010,
            velocity_3s=0.00012,
            velocity_5s=0.00018,
            velocity_30s=0.00020,
            sample_size=20,
            last_update=now,
            velocity_500ms=0.00012,
            price_acceleration=0.00006,
            tick_direction_changes=0,
        )
        signal = self.signal_service.evaluate(
            self._market(),
            early_snapshot,
            self._book(),
            inventory=0,
            now=now,
            macro_signal=self.macro_signal_service.evaluate("BTC", early_snapshot),
            momentum_signal=self.momentum_signal_service.evaluate("BTC", early_snapshot),
        )
        assert signal is not None
        self.assertEqual(signal.entry_type, "EARLY")

    def test_hft_blocks_erratic_micro_momentum(self) -> None:
        now = datetime.now(timezone.utc)
        erratic_snapshot = LatencySnapshot(
            price=112400.0,
            best_bid=112399.0,
            best_ask=112401.0,
            volatility=0.0008,
            momentum=0.0005,
            velocity_1s=0.00010,
            velocity_3s=0.00012,
            velocity_5s=0.00018,
            velocity_30s=0.00020,
            sample_size=20,
            last_update=now,
            velocity_500ms=0.00012,
            price_acceleration=0.00006,
            tick_direction_changes=3,
        )
        signal = self.signal_service.evaluate(
            self._market(),
            erratic_snapshot,
            self._book(),
            inventory=0,
            now=now,
            macro_signal=self.macro_signal_service.evaluate("BTC", erratic_snapshot),
            momentum_signal=self.momentum_signal_service.evaluate("BTC", erratic_snapshot),
        )
        assert signal is not None
        self.assertFalse(signal.would_enter)
        self.assertEqual(signal.no_trade_reason, "micro_momentum_erratic")

    def test_hft_marks_reversal_entry_on_exhaustion(self) -> None:
        now = datetime.now(timezone.utc)
        reversal_snapshot = LatencySnapshot(
            price=112400.0,
            best_bid=112399.0,
            best_ask=112401.0,
            volatility=0.0008,
            momentum=0.0014,
            velocity_1s=0.00035,
            velocity_3s=0.00030,
            velocity_5s=0.00060,
            velocity_30s=0.00050,
            sample_size=20,
            last_update=now,
            velocity_500ms=0.00012,
            price_acceleration=-0.00010,
            tick_direction_changes=0,
        )
        signal = self.signal_service.evaluate(
            self._market(),
            reversal_snapshot,
            self._book(),
            inventory=0,
            now=now,
            macro_signal=self.macro_signal_service.evaluate("BTC", reversal_snapshot),
            momentum_signal=self.momentum_signal_service.evaluate("BTC", reversal_snapshot),
        )
        assert signal is not None
        self.assertEqual(signal.entry_type, "REVERSAL")
        self.assertTrue(signal.reversal_signal)
        self.assertEqual(signal.trade_side, "LONG_NO")

    def test_entry_ready_blocks_late_entry_without_stronger_momentum(self) -> None:
        now = datetime.now(timezone.utc)
        signal = self.signal_service.evaluate(
            self._market(),
            self._latency_snapshot(),
            self._book(),
            inventory=0,
            now=now,
            macro_signal=self.macro_signal_service.evaluate("BTC", self._latency_snapshot()),
            momentum_signal=self.momentum_signal_service.evaluate("BTC", self._latency_snapshot()),
        )
        assert signal is not None
        signal.seconds_to_close = 45.0
        signal.velocity_1s = 0.00016
        signal.velocity_5s = 0.00031
        signal.momentum_strength = 0.30
        runtime = PolymarketLatencyHftRuntime(self.config.settings, mode="momentum_scalping")
        runtime.latest_signals[signal.market_id] = signal
        runtime.edge_history[signal.market_id] = deque([(now, signal.edge_latency_net)] * 3, maxlen=8)
        runtime.edge_positive_since[signal.market_id] = now - timedelta(seconds=1)
        self.assertFalse(runtime._entry_ready(signal, now))
        self.assertEqual(signal.no_trade_reason, "late_entry_momentum_too_low")

    def test_entry_ready_blocks_low_quality_trade(self) -> None:
        now = datetime.now(timezone.utc)
        signal = self.signal_service.evaluate(
            self._market(),
            self._latency_snapshot(),
            self._book(),
            inventory=0,
            now=now,
            macro_signal=self.macro_signal_service.evaluate("BTC", self._latency_snapshot()),
            momentum_signal=self.momentum_signal_service.evaluate("BTC", self._latency_snapshot()),
        )
        assert signal is not None
        signal.trade_quality_score = 0.10
        signal.trade_quality_level = "LOW"
        runtime = PolymarketLatencyHftRuntime(self.config.settings, mode="momentum_scalping")
        runtime.latest_signals[signal.market_id] = signal
        runtime.edge_history[signal.market_id] = deque([(now, signal.edge_latency_net)] * 3, maxlen=8)
        runtime.edge_positive_since[signal.market_id] = now - timedelta(seconds=1)
        self.assertFalse(runtime._entry_ready(signal, now))
        self.assertEqual(signal.no_trade_reason, "trade_quality_too_low")


if __name__ == "__main__":
    unittest.main()
