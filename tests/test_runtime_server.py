from __future__ import annotations

import io
import logging
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prediction_market_bot.cli import main as cli_main
from prediction_market_bot.adapters.telegram import TelegramClient
from prediction_market_bot.config import load_config
from prediction_market_bot.db import Database
from prediction_market_bot.models.core import Evidence, MarketSnapshot
from prediction_market_bot.models.enums import AppMode
from prediction_market_bot.services.correlation import CorrelatedMarketScanner
from prediction_market_bot.services.decision_engine import DecisionEngine
from prediction_market_bot.services.ev import ExpectedValueGate
from prediction_market_bot.services.execution import ExecutionRouter
from prediction_market_bot.services.opportunity import OpportunityManager
from prediction_market_bot.services.performance import PerformanceTracker
from prediction_market_bot.services.polymarket_runtime import PolymarketRuntimeService
from prediction_market_bot.services.probability import ProbabilityRevisionEngine
from prediction_market_bot.services.risk import RiskGuardrails
from prediction_market_bot.services.sizing import PositionSizingController
from prediction_market_bot.db import Database
from prediction_market_bot.services.polymarket_paper import PolymarketPaperTradingService


class TestRuntimeServer(unittest.TestCase):
    @staticmethod
    def _strong_snapshot() -> MarketSnapshot:
        now = datetime.now(timezone.utc)
        return MarketSnapshot(
            market_id="polymarket:test-enter",
            question="Will BTC be above $112,000 in the next 15 minutes?",
            market_type="crypto",
            implied_probability=0.39,
            liquidity=25000.0,
            timestamp=now,
            evidence=[
                Evidence("trustworthy_source", 0.8),
                Evidence("volume_confirmation", 0.8),
                Evidence("trend_up_strong", 0.8),
            ],
            metadata={
                "asset": "btc-next-15-minutes",
                "timeframe": "event",
                "source": "polymarket",
                "feature_vector": {
                    "regime": "neutral",
                    "regime_quality": 0.82,
                    "rolling_volatility_10": 0.02,
                    "liquidity": 25000.0,
                    "volume": 40000.0,
                    "time_to_resolution_hours": 0.25,
                    "category": "crypto",
                    "price_deviation": 0.025,
                    "market_probability": 0.39,
                    "liquidity_score": 0.90,
                    "volatility_score": 0.85,
                    "relative_volume_20": 1.6,
                    "candle_body_ratio": 0.65,
                    "trend_persistence_10": 0.0,
                },
            },
        )

    def test_run_once_with_sample_records_runtime_cycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            os.environ["APP_CONFIG_PATH"] = "config/settings.example.yaml"
            os.environ["APP_POLYMARKET_PAPER_DB_PATH"] = str(Path(tmp_dir) / "paper.db")
            os.environ["APP_BACKTEST_DB_PATH"] = str(Path(tmp_dir) / "backtest.db")
            os.environ["TELEGRAM_BOT_TOKEN"] = ""
            os.environ["TELEGRAM_CHAT_ID"] = ""
            old_argv = sys.argv[:]
            sys.argv = [
                "main.py",
                "run",
                "--once",
                "--snapshot-file",
                "data/sample_polymarket_markets.json",
                "--limit",
                "3",
            ]
            try:
                cli_main()
            finally:
                sys.argv = old_argv

            config = load_config()
            db = Database(config.polymarket_paper_db_path)
            db.initialize()
            cycle = db.fetchone("SELECT * FROM runtime_cycles ORDER BY id DESC LIMIT 1")
            self.assertIsNotNone(cycle)
            self.assertEqual(cycle["status"], "ok")
            self.assertGreaterEqual(int(cycle["markets_reviewed"]), 1)
            self.assertIn("filtered_non_target_universe", str(cycle["summary_json"]))
            self.assertIn("gate_reasons", str(cycle["summary_json"]))
            self.assertIsNotNone(db.fetchone("SELECT * FROM paper_market_state LIMIT 1"))
            db.close()

    def test_refresh_metrics_command_persists_learned_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            os.environ["APP_CONFIG_PATH"] = "config/settings.example.yaml"
            os.environ["APP_POLYMARKET_PAPER_DB_PATH"] = str(Path(tmp_dir) / "paper.db")
            config = load_config()
            db = Database(config.polymarket_paper_db_path)
            db.initialize()
            now = "2026-03-29T10:00:00+00:00"
            db.execute(
                """
                INSERT INTO decisions (
                    market_id, action, rationale, model_probability, market_probability, expected_value, edge,
                    suggested_size_fraction, allowed_size_fraction, related_kl_divergence, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("pm-x", "enter", "test", 0.61, 0.55, 0.03, 0.06, 0.01, 0.01, 0.0, now),
            )
            db.execute(
                """
                INSERT INTO paper_market_state (
                    market_id, question, market_type, venue, status, end_date, yes_token_id, no_token_id,
                    implied_probability, last_trade_probability, liquidity, volume, snapshot_ts, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("pm-x", "Q", "macro", "polymarket", "active", "", "1", "2", 0.55, 0.55, 5000.0, 7000.0, now, "{}"),
            )
            db.close()

            old_argv = sys.argv[:]
            sys.argv = ["main.py", "refresh-metrics"]
            stdout = io.StringIO()
            try:
                with redirect_stdout(stdout):
                    cli_main()
            finally:
                sys.argv = old_argv
            rendered = stdout.getvalue()
            self.assertIn("decisions_count", rendered)

            db = Database(config.polymarket_paper_db_path)
            db.initialize()
            learned = db.fetchone("SELECT * FROM learned_metrics ORDER BY id DESC LIMIT 1")
            self.assertIsNotNone(learned)
            db.close()

    def test_status_command_prints_last_cycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            os.environ["APP_CONFIG_PATH"] = "config/settings.example.yaml"
            os.environ["APP_POLYMARKET_PAPER_DB_PATH"] = str(Path(tmp_dir) / "paper.db")
            config = load_config()
            db = Database(config.polymarket_paper_db_path)
            db.initialize()
            db.execute(
                """
                INSERT INTO runtime_cycles (
                    cycle_started_at, cycle_completed_at, status, markets_fetched, markets_reviewed,
                    entered_count, rejected_count, provider_errors_json, summary_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("2026-03-29T10:00:00+00:00", "2026-03-29T10:00:01+00:00", "ok", 5, 5, 1, 4, "[]", "{}"),
            )
            db.close()

            old_argv = sys.argv[:]
            sys.argv = ["main.py", "status"]
            stdout = io.StringIO()
            try:
                with redirect_stdout(stdout):
                    cli_main()
            finally:
                sys.argv = old_argv
            rendered = stdout.getvalue()
            self.assertIn("last_cycle", rendered)
            self.assertIn('"markets_fetched": 5', rendered)

    def test_status_includes_validation_summary_by_slice(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            os.environ["APP_CONFIG_PATH"] = "config/settings.example.yaml"
            os.environ["APP_POLYMARKET_PAPER_DB_PATH"] = str(Path(tmp_dir) / "paper.db")
            config = load_config()
            db = Database(config.polymarket_paper_db_path)
            db.initialize()
            db.execute(
                """
                INSERT INTO repricing_decision_metrics (
                    market_id, created_at, strategy_slice, expected_repricing_window_seconds,
                    expected_repricing_magnitude, edge_half_life_estimate_seconds, execution_feasibility_score,
                    marketability_score, opportunity_age_seconds, opportunity_freshness, entry_gate_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("pm-weather", "2026-03-30T10:00:00+00:00", "WEATHER", 1800.0, 0.03, 900.0, 0.61, 0.79, 0.0, 1.0, "repricing_checks_passed"),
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
                ("pm-weather", "WEATHER", "2026-03-30T10:00:00+00:00", 0.05, 0.46, 0.51, 0.61, 0.79, 0.02, -0.01, 90.0, 180.0, 0.40, 900.0, "exit_timeout", "2026-03-30T10:15:00+00:00"),
            )
            db.close()

            old_argv = sys.argv[:]
            sys.argv = ["main.py", "status"]
            stdout = io.StringIO()
            try:
                with redirect_stdout(stdout):
                    cli_main()
            finally:
                sys.argv = old_argv
            rendered = stdout.getvalue()
            self.assertIn("validation_summary_by_slice", rendered)
            self.assertIn('"WEATHER"', rendered)

    def test_status_includes_active_validation_position_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            os.environ["APP_CONFIG_PATH"] = "config/settings.example.yaml"
            os.environ["APP_POLYMARKET_PAPER_DB_PATH"] = str(Path(tmp_dir) / "paper.db")
            config = load_config()
            db = Database(config.polymarket_paper_db_path)
            db.initialize()
            db.execute(
                """
                INSERT INTO positions (market_id, size_fraction, entry_probability, notional, opened_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                ("pm-btc-fast", 0.001, 0.41, 0.5, "2026-03-30T10:00:00+00:00"),
            )
            db.execute(
                """
                INSERT INTO paper_position_context (
                    market_id, strategy_slice, opened_at, entry_probability, model_probability, edge_at_entry,
                    expected_repricing_window_seconds, expected_repricing_magnitude, edge_half_life_estimate_seconds,
                    execution_feasibility_score_at_entry, marketability_score_at_entry, spread_at_entry, last_updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("pm-btc-fast", "BTC_FAST", "2026-03-30T10:00:00+00:00", 0.41, 0.47, 0.06, 900.0, 0.07, 420.0, 0.58, 0.89, 0.02, "2026-03-30T10:00:00+00:00"),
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
                ("pm-btc-fast", "BTC_FAST", "2026-03-30T10:00:00+00:00", 0.06, 0.41, 0.47, 0.58, 0.89, 0.02, -0.01, 45.0, 90.0, 0.33, 300.0, "", "2026-03-30T10:05:00+00:00"),
            )
            db.execute(
                """
                INSERT INTO paper_market_state (
                    market_id, question, market_type, venue, status, end_date, yes_token_id, no_token_id,
                    implied_probability, last_trade_probability, liquidity, volume, snapshot_ts, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("pm-btc-fast", "BTC fast", "crypto", "polymarket", "active", "", "1", "2", 0.435, 0.435, 10000.0, 20000.0, "2026-03-30T10:06:00+00:00", "{}"),
            )
            db.close()

            old_argv = sys.argv[:]
            sys.argv = ["main.py", "status"]
            stdout = io.StringIO()
            try:
                with redirect_stdout(stdout):
                    cli_main()
            finally:
                sys.argv = old_argv
            rendered = stdout.getvalue()
            self.assertIn("validation_open_positions", rendered)
            self.assertIn('"current_mark_probability": 0.435', rendered)
            self.assertIn('"captured_fraction_of_initial_edge_so_far": 0.33', rendered)
            self.assertIn('"paper_equity"', rendered)

    def test_heartbeat_message_is_mobile_readable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            os.environ["APP_CONFIG_PATH"] = "config/settings.example.yaml"
            os.environ["APP_POLYMARKET_PAPER_DB_PATH"] = str(Path(tmp_dir) / "paper.db")
            config = load_config()
            db = Database(config.polymarket_paper_db_path)
            db.initialize()
            db.execute(
                """
                INSERT INTO repricing_decision_metrics (
                    market_id, created_at, strategy_slice, expected_repricing_window_seconds,
                    expected_repricing_magnitude, edge_half_life_estimate_seconds, execution_feasibility_score,
                    marketability_score, opportunity_age_seconds, opportunity_freshness, entry_gate_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("pm-btc-fast", "2026-03-30T10:00:00+00:00", "BTC_FAST", 900.0, 0.07, 420.0, 0.58, 0.89, 0.0, 1.0, "repricing_checks_passed"),
            )
            db.execute(
                """
                INSERT INTO paper_position_context (
                    market_id, strategy_slice, opened_at, entry_probability, model_probability, edge_at_entry,
                    expected_repricing_window_seconds, expected_repricing_magnitude, edge_half_life_estimate_seconds,
                    execution_feasibility_score_at_entry, marketability_score_at_entry, spread_at_entry, last_updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("pm-btc-fast", "BTC_FAST", "2026-03-30T10:00:00+00:00", 0.41, 0.47, 0.06, 900.0, 0.07, 420.0, 0.58, 0.89, 0.02, "2026-03-30T10:00:00+00:00"),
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
                ("pm-btc-fast", "BTC_FAST", "2026-03-30T10:00:00+00:00", 0.06, 0.41, 0.47, 0.58, 0.89, 0.02, -0.01, 45.0, 90.0, 0.33, 300.0, "", "2026-03-30T10:05:00+00:00"),
            )
            db.execute(
                """
                INSERT INTO positions (market_id, size_fraction, entry_probability, notional, opened_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                ("pm-btc-fast", 0.001, 0.41, 0.05, "2026-03-30T10:00:00+00:00"),
            )
            db.execute(
                """
                INSERT INTO paper_market_state (
                    market_id, question, market_type, venue, status, end_date, yes_token_id, no_token_id,
                    implied_probability, last_trade_probability, liquidity, volume, snapshot_ts, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("pm-btc-fast", "BTC fast", "crypto", "polymarket", "active", "", "1", "2", 0.435, 0.435, 10000.0, 20000.0, "2026-03-30T10:06:00+00:00", "{}"),
            )
            service = PolymarketRuntimeService(
                settings=config.settings,
                paper_db=db,
                trust_db=db,
                telegram=TelegramClient("", "", enabled=False),
                logger=logging.getLogger("test_runtime"),
                mode=AppMode.PAPER,
            )
            message = service._format_heartbeat(service.performance.summarize_status())
            self.assertIn("💰 Capital", message)
            self.assertIn("📈 Actividad", message)
            self.assertIn("⏱️ Timing", message)
            self.assertIn("📊 Captura", message)
            self.assertIn("🧭 Posición activa", message)
            db.close()

    def test_entry_alert_message_is_compact_and_structured(self) -> None:
        record = {
            "strategy_slice": "BTC_FAST",
            "trade_direction": "long",
            "market_id": "polymarket:test",
            "market_probability": 0.41,
            "model_probability": 0.47,
            "edge": 0.06,
            "expected_value": 0.03,
            "execution_feasibility_score": 0.58,
            "marketability_score": 0.89,
            "opportunity_freshness": 0.95,
            "expected_repricing_window_seconds": 900.0,
            "edge_half_life_estimate_seconds": 420.0,
            "allowed_size": 0.0012,
            "entry_gate_reason": "repricing_checks_passed",
            "rationale": "risk_checks_passed",
        }
        message = PolymarketRuntimeService._format_entry_alert(record)
        self.assertIn("🟢 Entrada", message)
        self.assertIn("BTC", message)
        self.assertIn("LONG", message)
        self.assertIn("edge 0.060", message)

    def test_no_opportunity_message_contains_gate_diagnostics(self) -> None:
        summary = {
            "markets_reviewed": 3,
            "filtered_non_target_universe": 17,
            "reviewed_by_slice": {"BTC_FAST": 2, "WEATHER": 1},
            "gate_reasons": {"low_execution_feasibility_btc_fast": 2, "stale_weather_opportunity": 1},
            "rationales": {"low_execution_feasibility_btc_fast": 2, "stale_weather_opportunity": 1},
        }
        message = PolymarketRuntimeService._format_no_opportunity(summary)
        self.assertIn("🟡 Sin entradas", message)
        self.assertIn("low_execution_feasibility_btc_fast", message)
        self.assertIn("WEATHER", message)

    def test_mark_to_market_uses_latest_db_state_for_existing_positions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db = Database(Path(tmp_dir) / "paper.db")
            db.initialize()
            db.execute(
                """
                INSERT INTO positions (market_id, size_fraction, entry_probability, notional, opened_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                ("polymarket:held", 0.01, 0.42, 5.0, "2026-03-29T10:00:00+00:00"),
            )
            db.execute(
                """
                INSERT INTO paper_market_state (
                    market_id, question, market_type, venue, status, end_date, yes_token_id, no_token_id,
                    implied_probability, last_trade_probability, liquidity, volume, snapshot_ts, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("polymarket:held", "Held", "macro", "polymarket", "active", "", "1", "2", 0.47, 0.47, 5000.0, 8000.0, "2026-03-29T10:05:00+00:00", "{}"),
            )
            mtm = PolymarketPaperTradingService.mark_to_market(db, {})
            self.assertEqual(len(mtm["positions"]), 1)
            self.assertAlmostEqual(mtm["positions"][0]["mark_probability"], 0.47)
            self.assertEqual(mtm["positions"][0]["mark_source"], "latest_db_state")
            db.close()

    def test_inspect_uses_runtime_db_clone_for_final_decision(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            os.environ["APP_CONFIG_PATH"] = "config/settings.example.yaml"
            os.environ["APP_POLYMARKET_PAPER_DB_PATH"] = str(Path(tmp_dir) / "paper.db")
            config = load_config()
            runtime_db = Database(config.polymarket_paper_db_path)
            runtime_db.initialize()
            now = datetime.now(timezone.utc).isoformat()
            for index in range(config.settings["risk"]["max_trades_per_day"]):
                runtime_db.execute(
                    """
                    INSERT INTO orders (market_id, status, mode, size_fraction, notional, price_probability, notes, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (f"polymarket:prior-{index}", "simulated", "paper", 0.01, 5.0, 0.4, "test", now),
                )

            snapshot = self._strong_snapshot()
            decision_engine = DecisionEngine(
                probability=ProbabilityRevisionEngine(config.settings),
                ev_gate=ExpectedValueGate(config.settings),
                sizing=PositionSizingController(config.settings),
                correlation=CorrelatedMarketScanner(config.settings),
                risk=RiskGuardrails(config.settings, runtime_db),
                execution=ExecutionRouter(AppMode.PAPER, config.settings, runtime_db),
                performance=PerformanceTracker(runtime_db),
                opportunity_manager=OpportunityManager(config.settings),
            )
            expected_decision, _, _ = decision_engine.evaluate_snapshot(snapshot, [], reference_time=snapshot.timestamp)
            self.assertEqual(expected_decision.action.value, "reject")

            old_argv = sys.argv[:]
            sys.argv = ["main.py", "inspect", "--provider", "polymarket", "--limit", "1"]
            stdout = io.StringIO()
            try:
                with patch(
                    "prediction_market_bot.adapters.polymarket.PolymarketPaperMarketDataProvider.fetch",
                    return_value=[snapshot],
                ):
                    with redirect_stdout(stdout):
                        cli_main()
            finally:
                sys.argv = old_argv
            rendered = stdout.getvalue()
            self.assertIn("decision=reject", rendered)
            self.assertIn("allowed_size=0.0000", rendered)
            runtime_db.close()


if __name__ == "__main__":
    unittest.main()
