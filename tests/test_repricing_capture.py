from __future__ import annotations

import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prediction_market_bot.config import load_config
from prediction_market_bot.db import Database
from prediction_market_bot.models.core import DecisionRecord, Evidence, MarketSnapshot
from prediction_market_bot.models.enums import AppMode, DecisionAction
from prediction_market_bot.services.correlation import CorrelatedMarketScanner
from prediction_market_bot.services.decision_engine import DecisionEngine
from prediction_market_bot.services.ev import ExpectedValueGate
from prediction_market_bot.services.execution import ExecutionRouter
from prediction_market_bot.services.opportunity import OpportunityManager
from prediction_market_bot.services.performance import PerformanceTracker
from prediction_market_bot.services.probability import ProbabilityRevisionEngine
from prediction_market_bot.services.repricing import RepricingCaptureEngine
from prediction_market_bot.services.risk import RiskGuardrails
from prediction_market_bot.services.sizing import PositionSizingController


class TestRepricingCapture(unittest.TestCase):
    def setUp(self) -> None:
        os.environ["APP_CONFIG_PATH"] = "config/settings.example.yaml"
        self.config = load_config()

    def _snapshot(self, question: str, slug: str, market_type: str, implied_probability: float, spread: float, end_hours: float) -> MarketSnapshot:
        now = datetime.now(timezone.utc)
        return MarketSnapshot(
            market_id=f"mkt:{slug}",
            question=question,
            market_type=market_type,
            implied_probability=implied_probability,
            liquidity=20000.0,
            timestamp=now,
            evidence=[Evidence("trustworthy_source", 0.8), Evidence("volume_confirmation", 0.7), Evidence("trend_up_strong", 0.7)],
            metadata={
                "asset": slug,
                "timeframe": "event",
                "source": "polymarket",
                "spread_estimate": spread,
                "feature_vector": {
                    "regime": "neutral",
                    "regime_quality": 0.8,
                    "rolling_volatility_10": spread,
                    "liquidity": 20000.0,
                    "volume": 35000.0,
                    "time_to_resolution_hours": end_hours,
                    "category": market_type,
                    "price_deviation": 0.03,
                    "market_probability": implied_probability,
                    "liquidity_score": 0.9,
                    "volatility_score": 0.85,
                    "relative_volume_20": 1.5,
                    "candle_body_ratio": 0.65,
                    "trend_persistence_10": 0.2,
                },
            },
        )

    def test_strategy_segmentation_weather_btc_fast_ignore(self) -> None:
        engine = RepricingCaptureEngine(self.config.settings)
        weather = self._snapshot("What will the high temperature in NYC be tomorrow? 70F to 74F", "nyc-temp-70-74", "weather", 0.46, 0.02, 16)
        btc_fast = self._snapshot("Will BTC be above $112,000 in the next 15 minutes?", "btc-next-15-minutes", "crypto", 0.41, 0.02, 0.25)
        ignore = self._snapshot("Will a celebrity announce a meme coin before Friday?", "celebrity-meme-coin", "macro", 0.63, 0.08, 48)
        self.assertEqual(engine.strategy_slice(weather), "WEATHER")
        self.assertEqual(engine.strategy_slice(btc_fast), "BTC_FAST")
        self.assertEqual(engine.strategy_slice(ignore), "IGNORE")
        self.assertTrue(engine.is_target_slice("WEATHER"))
        self.assertTrue(engine.is_target_slice("BTC_FAST"))
        self.assertFalse(engine.is_target_slice("IGNORE"))

    def test_btc_fast_paper_mode_allows_borderline_execution_for_validation(self) -> None:
        snapshot = self._snapshot("Will BTC be above $112,000 in the next 15 minutes?", "btc-next-15-minutes", "crypto", 0.41, 0.02, 0.25)
        signal = ProbabilityRevisionEngine(self.config.settings).evaluate(snapshot)
        paper_engine = RepricingCaptureEngine(self.config.settings, mode="paper")
        live_engine = RepricingCaptureEngine(self.config.settings, mode="live")

        paper_assessment = paper_engine.assess_entry(snapshot, signal, ev_net=0.018, edge=0.06, reference_time=snapshot.timestamp)
        live_assessment = live_engine.assess_entry(snapshot, signal, ev_net=0.018, edge=0.06, reference_time=snapshot.timestamp)

        self.assertGreaterEqual(paper_assessment.execution_feasibility_score, live_assessment.execution_feasibility_score)
        self.assertIn(paper_assessment.entry_gate_reason, {"repricing_checks_passed", "low_execution_feasibility_btc_fast"})
        self.assertEqual(live_assessment.entry_gate_reason, "low_execution_feasibility_btc_fast")

    def test_btc_fast_paper_mode_relaxes_freshness_and_ev_only_in_paper(self) -> None:
        snapshot = self._snapshot("Will BTC be above $112,000 in the next 15 minutes?", "btc-next-15-minutes", "crypto", 0.41, 0.02, 0.25)
        signal = ProbabilityRevisionEngine(self.config.settings).evaluate(snapshot)
        paper_engine = RepricingCaptureEngine(self.config.settings, mode="paper")
        live_engine = RepricingCaptureEngine(self.config.settings, mode="live")
        stale_reference = snapshot.timestamp + timedelta(seconds=20)

        paper_assessment = paper_engine.assess_entry(snapshot, signal, ev_net=0.0115, edge=0.06, reference_time=stale_reference)
        live_assessment = live_engine.assess_entry(snapshot, signal, ev_net=0.0115, edge=0.06, reference_time=stale_reference)

        self.assertEqual(paper_assessment.entry_gate_reason, "repricing_checks_passed")
        self.assertIn(
            live_assessment.entry_gate_reason,
            {"stale_btc_fast_opportunity", "ev_too_small_btc_fast", "low_execution_feasibility_btc_fast"},
        )

    def test_non_target_slice_rejected_even_with_positive_edge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db = Database(Path(tmp_dir) / "runtime.db")
            db.initialize()
            snapshot = self._snapshot(
                "Will a celebrity announce a meme coin before Friday?",
                "celebrity-meme-coin",
                "macro",
                0.20,
                0.02,
                48,
            )
            engine = DecisionEngine(
                probability=ProbabilityRevisionEngine(self.config.settings),
                ev_gate=ExpectedValueGate(self.config.settings),
                sizing=PositionSizingController(self.config.settings),
                correlation=CorrelatedMarketScanner(self.config.settings),
                risk=RiskGuardrails(self.config.settings, db),
                execution=ExecutionRouter(AppMode.PAPER, self.config.settings, db),
                performance=PerformanceTracker(db),
                opportunity_manager=OpportunityManager(self.config.settings),
                repricing=RepricingCaptureEngine(self.config.settings),
            )
            decision, _, _ = engine.evaluate_snapshot(snapshot, [], reference_time=snapshot.timestamp)
            self.assertEqual(decision.action.value, "reject")
            self.assertEqual(decision.strategy_slice, "IGNORE")
            self.assertEqual(decision.entry_gate_reason, "non_target_strategy_slice")
            db.close()

    def test_directional_short_entry_is_signed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db = Database(Path(tmp_dir) / "runtime.db")
            db.initialize()
            snapshot = self._snapshot(
                "Will BTC be above $112,000 in the next 15 minutes?",
                "btc-next-15-minutes",
                "crypto",
                0.70,
                0.02,
                0.25,
            )
            engine = DecisionEngine(
                probability=ProbabilityRevisionEngine(self.config.settings),
                ev_gate=ExpectedValueGate(self.config.settings),
                sizing=PositionSizingController(self.config.settings),
                correlation=CorrelatedMarketScanner(self.config.settings),
                risk=RiskGuardrails(self.config.settings, db),
                execution=ExecutionRouter(AppMode.PAPER, self.config.settings, db),
                performance=PerformanceTracker(db, self.config.settings),
                opportunity_manager=OpportunityManager(self.config.settings),
                repricing=RepricingCaptureEngine(self.config.settings, mode="paper"),
            )
            decision, order, _ = engine.evaluate_snapshot(snapshot, [], reference_time=snapshot.timestamp)
            self.assertEqual(decision.trade_direction, "short")
            if order is not None:
                self.assertLess(order.size_fraction, 0.0)
                self.assertLess(order.notional, 0.0)
            db.close()

    def test_exit_on_edge_decay(self) -> None:
        engine = RepricingCaptureEngine(self.config.settings)
        context = {
            "entry_probability": 0.40,
            "model_probability": 0.50,
            "edge_at_entry": 0.10,
            "expected_repricing_magnitude": 0.05,
            "expected_repricing_window_seconds": 1800.0,
            "spread_at_entry": 0.02,
            "opened_at": (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat(),
        }
        exit_assessment = engine.assess_exit(context, current_probability=0.48, spread_estimate=0.02, reference_time=datetime.now(timezone.utc))
        self.assertTrue(exit_assessment.should_exit)
        self.assertEqual(exit_assessment.exit_reason, "exit_edge_decay")

    def test_exit_on_timeout(self) -> None:
        engine = RepricingCaptureEngine(self.config.settings)
        context = {
            "entry_probability": 0.40,
            "model_probability": 0.50,
            "edge_at_entry": 0.10,
            "expected_repricing_magnitude": 0.05,
            "expected_repricing_window_seconds": 60.0,
            "spread_at_entry": 0.02,
            "opened_at": (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat(),
        }
        exit_assessment = engine.assess_exit(context, current_probability=0.43, spread_estimate=0.02, reference_time=datetime.now(timezone.utc))
        self.assertTrue(exit_assessment.should_exit)
        self.assertEqual(exit_assessment.exit_reason, "exit_timeout")

    def test_exit_on_spread_deterioration(self) -> None:
        engine = RepricingCaptureEngine(self.config.settings)
        context = {
            "entry_probability": 0.40,
            "model_probability": 0.50,
            "edge_at_entry": 0.10,
            "expected_repricing_magnitude": 0.05,
            "expected_repricing_window_seconds": 600.0,
            "spread_at_entry": 0.02,
            "opened_at": (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat(),
        }
        exit_assessment = engine.assess_exit(context, current_probability=0.41, spread_estimate=0.05, reference_time=datetime.now(timezone.utc))
        self.assertTrue(exit_assessment.should_exit)
        self.assertEqual(exit_assessment.exit_reason, "exit_spread_deterioration")

    def test_repricing_metrics_persisted_with_decision(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db = Database(Path(tmp_dir) / "runtime.db")
            db.initialize()
            tracker = PerformanceTracker(db)
            tracker.record_decision(
                DecisionRecord(
                    market_id="mkt:test",
                    action=DecisionAction.REJECT,
                    rationale="test",
                    model_probability=0.55,
                    market_probability=0.50,
                    expected_value=0.02,
                    edge=0.05,
                    suggested_size_fraction=0.01,
                    allowed_size_fraction=0.0,
                    related_kl_divergence=0.0,
                    timestamp=datetime.now(timezone.utc),
                    strategy_slice="WEATHER",
                    expected_repricing_window_seconds=1800.0,
                    expected_repricing_magnitude=0.03,
                    edge_half_life_estimate_seconds=900.0,
                    execution_feasibility_score=0.7,
                    marketability_score=0.8,
                    opportunity_age_seconds=120.0,
                    opportunity_freshness=0.9,
                    entry_gate_reason="repricing_checks_passed",
                )
            )
            row = db.fetchone("SELECT * FROM repricing_decision_metrics WHERE market_id = ?", ("mkt:test",))
            self.assertIsNotNone(row)
            self.assertEqual(row["strategy_slice"], "WEATHER")
            db.close()

    def test_validation_summary_by_slice_uses_post_entry_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db = Database(Path(tmp_dir) / "runtime.db")
            db.initialize()
            db.execute(
                """
                INSERT INTO repricing_decision_metrics (
                    market_id, created_at, strategy_slice, expected_repricing_window_seconds,
                    expected_repricing_magnitude, edge_half_life_estimate_seconds, execution_feasibility_score,
                    marketability_score, opportunity_age_seconds, opportunity_freshness, entry_gate_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("mkt:weather-1", "2026-03-30T10:00:00+00:00", "WEATHER", 1800.0, 0.03, 900.0, 0.62, 0.80, 0.0, 1.0, "repricing_checks_passed"),
            )
            db.execute(
                """
                INSERT INTO paper_position_validation_metrics (
                    market_id, strategy_slice, opened_at, closed_at, edge_at_entry, market_probability_at_entry,
                    model_probability_at_entry, execution_feasibility_score_at_entry, marketability_score_at_entry,
                    mfe_probability_move, mae_probability_move, time_to_first_favorable_move_seconds, time_to_mfe_seconds,
                    captured_fraction_of_initial_edge, holding_time_seconds, exit_reason, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "mkt:weather-1", "WEATHER", "2026-03-30T10:00:00+00:00", "2026-03-30T10:20:00+00:00",
                    0.04, 0.46, 0.50, 0.62, 0.80, 0.018, -0.006, 120.0, 300.0, 0.45, 1200.0, "exit_timeout",
                    "2026-03-30T10:20:00+00:00",
                ),
            )
            tracker = PerformanceTracker(db)
            summary = tracker.validation_summary_by_slice()
            self.assertAlmostEqual(summary["WEATHER"]["enter_rate"], 1.0)
            self.assertAlmostEqual(summary["WEATHER"]["avg_edge_at_entry"], 0.04)
            self.assertEqual(summary["WEATHER"]["exits_by_reason"]["exit_timeout"], 1)
            db.close()

    def test_validation_summary_by_slice_dedupes_repeated_same_market(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db = Database(Path(tmp_dir) / "runtime.db")
            db.initialize()
            for created_at in ("2026-03-30T10:00:00+00:00", "2026-03-30T10:05:00+00:00"):
                db.execute(
                    """
                    INSERT INTO repricing_decision_metrics (
                        market_id, created_at, strategy_slice, expected_repricing_window_seconds,
                        expected_repricing_magnitude, edge_half_life_estimate_seconds, execution_feasibility_score,
                        marketability_score, opportunity_age_seconds, opportunity_freshness, entry_gate_reason
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    ("mkt:btc-fast-1", created_at, "BTC_FAST", 900.0, 0.07, 420.0, 0.58, 0.89, 0.0, 1.0, "repricing_checks_passed"),
                )
            db.execute(
                """
                INSERT INTO paper_position_validation_metrics (
                    market_id, strategy_slice, opened_at, edge_at_entry, market_probability_at_entry,
                    model_probability_at_entry, execution_feasibility_score_at_entry, marketability_score_at_entry,
                    mfe_probability_move, mae_probability_move, time_to_first_favorable_move_seconds, time_to_mfe_seconds,
                    captured_fraction_of_initial_edge, holding_time_seconds, exit_reason, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("mkt:btc-fast-1", "BTC_FAST", "2026-03-30T10:00:00+00:00", 0.05, 0.41, 0.46, 0.58, 0.89, 0.01, -0.01, 60.0, 120.0, 0.20, 300.0, "", "2026-03-30T10:05:00+00:00"),
            )
            tracker = PerformanceTracker(db)
            summary = tracker.validation_summary_by_slice()
            self.assertEqual(summary["BTC_FAST"]["reviewed_count"], 1)
            self.assertEqual(summary["BTC_FAST"]["entered_count"], 1)
            self.assertAlmostEqual(summary["BTC_FAST"]["enter_rate"], 1.0)
            db.close()

    def test_validation_summary_tracks_long_and_short_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db = Database(Path(tmp_dir) / "runtime.db")
            db.initialize()
            db.execute(
                """
                INSERT INTO repricing_decision_metrics (
                    market_id, created_at, strategy_slice, expected_repricing_window_seconds,
                    expected_repricing_magnitude, edge_half_life_estimate_seconds, execution_feasibility_score,
                    marketability_score, opportunity_age_seconds, opportunity_freshness, entry_gate_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("mkt:btc-long", "2026-03-30T10:00:00+00:00", "BTC_FAST", 900.0, 0.07, 420.0, 0.58, 0.89, 0.0, 1.0, "repricing_checks_passed"),
            )
            db.execute(
                """
                INSERT INTO repricing_decision_metrics (
                    market_id, created_at, strategy_slice, expected_repricing_window_seconds,
                    expected_repricing_magnitude, edge_half_life_estimate_seconds, execution_feasibility_score,
                    marketability_score, opportunity_age_seconds, opportunity_freshness, entry_gate_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("mkt:btc-short", "2026-03-30T10:01:00+00:00", "BTC_FAST", 900.0, 0.07, 420.0, 0.58, 0.89, 0.0, 1.0, "repricing_checks_passed"),
            )
            db.execute(
                """
                INSERT INTO paper_position_validation_metrics (
                    market_id, strategy_slice, opened_at, edge_at_entry, market_probability_at_entry,
                    model_probability_at_entry, execution_feasibility_score_at_entry, marketability_score_at_entry,
                    mfe_probability_move, mae_probability_move, time_to_first_favorable_move_seconds, time_to_mfe_seconds,
                    captured_fraction_of_initial_edge, holding_time_seconds, exit_reason, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("mkt:btc-long", "BTC_FAST", "2026-03-30T10:00:00+00:00", 0.05, 0.41, 0.46, 0.58, 0.89, 0.01, -0.01, 60.0, 120.0, 0.20, 300.0, "", "2026-03-30T10:05:00+00:00"),
            )
            db.execute(
                """
                INSERT INTO paper_position_validation_metrics (
                    market_id, strategy_slice, opened_at, edge_at_entry, market_probability_at_entry,
                    model_probability_at_entry, execution_feasibility_score_at_entry, marketability_score_at_entry,
                    mfe_probability_move, mae_probability_move, time_to_first_favorable_move_seconds, time_to_mfe_seconds,
                    captured_fraction_of_initial_edge, holding_time_seconds, exit_reason, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("mkt:btc-short", "BTC_FAST", "2026-03-30T10:01:00+00:00", -0.04, 0.70, 0.66, 0.60, 0.90, 0.015, -0.008, 45.0, 90.0, 0.25, 280.0, "", "2026-03-30T10:06:00+00:00"),
            )
            tracker = PerformanceTracker(db, self.config.settings)
            summary = tracker.validation_summary_by_slice()
            self.assertEqual(summary["BTC_FAST"]["long_count"], 1)
            self.assertEqual(summary["BTC_FAST"]["short_count"], 1)
            db.close()

    def test_status_includes_recent_exits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db = Database(Path(tmp_dir) / "runtime.db")
            db.initialize()
            db.execute(
                """
                INSERT INTO paper_position_exits (
                    market_id, strategy_slice, opened_at, exited_at, exit_reason, edge_at_entry, edge_at_exit,
                    edge_after_n_cycles, time_to_repricing_seconds, time_to_exit_seconds,
                    captured_fraction_of_expected_repricing, execution_feasibility_score_at_entry,
                    marketability_score_at_entry, pnl_estimate
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("mkt:test", "WEATHER", "2026-03-29T10:00:00+00:00", "2026-03-29T10:30:00+00:00", "exit_timeout", 0.05, 0.01, 0.01, 0.0, 1800.0, 0.2, 0.7, 0.8, 1.5),
            )
            tracker = PerformanceTracker(db)
            status = tracker.summarize_status()
            self.assertEqual(status["last_position_exits"][0]["exit_reason"], "exit_timeout")
            db.close()


if __name__ == "__main__":
    unittest.main()
