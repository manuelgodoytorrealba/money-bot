from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prediction_market_bot.cli import main as cli_main
from prediction_market_bot.config import load_config
from prediction_market_bot.adapters.polymarket import PolymarketPaperMarketDataProvider, PolymarketProviderError
from prediction_market_bot.db import Database
from prediction_market_bot.models.core import Evidence, MarketSnapshot
from prediction_market_bot.services.backtesting import BacktestingService
from prediction_market_bot.services.decision_engine import DecisionEngine
from prediction_market_bot.services.ev import ExpectedValueGate
from prediction_market_bot.services.execution import ExecutionRouter
from prediction_market_bot.services.opportunity import OpportunityManager
from prediction_market_bot.services.performance import PerformanceTracker
from prediction_market_bot.services.polymarket_paper import PolymarketPaperTradingService
from prediction_market_bot.services.probability import ProbabilityRevisionEngine
from prediction_market_bot.services.risk import RiskGuardrails
from prediction_market_bot.services.sizing import PositionSizingController
from prediction_market_bot.services.walkforward_trust import WalkForwardTrustState
from prediction_market_bot.services.correlation import CorrelatedMarketScanner
from prediction_market_bot.models.enums import AppMode


class TestOperationalReviewAndPolymarket(unittest.TestCase):
    def test_positive_slice_does_not_appear_in_failure_rank(self) -> None:
        metrics = {
            "GOOD:1h": {
                "realized_pnl": 12.0,
                "profit_factor": 1.4,
                "max_drawdown_fraction": -0.01,
                "calibration_error": 0.70,
            },
            "BAD:1h": {
                "realized_pnl": -2.0,
                "profit_factor": 0.8,
                "max_drawdown_fraction": -0.03,
                "calibration_error": 0.60,
            },
        }
        ranked = BacktestingService._rank_slices(metrics, reverse=False)
        self.assertTrue(any("BAD:1h" in item for item in ranked))
        self.assertFalse(any("GOOD:1h" in item for item in ranked))

    def test_strong_local_context_survives_cold_start(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            os.environ["APP_CONFIG_PATH"] = "config/settings.example.yaml"
            os.environ["APP_DB_PATH"] = str(Path(tmp_dir) / "runtime.db")
            config = load_config()
            db = Database(config.db_path)
            db.initialize()
            trust_state = WalkForwardTrustState(config.settings, db=None)
            probability = ProbabilityRevisionEngine(config.settings, db=db, trust_state=trust_state)
            decision_engine = DecisionEngine(
                probability=probability,
                ev_gate=ExpectedValueGate(config.settings),
                sizing=PositionSizingController(config.settings),
                correlation=CorrelatedMarketScanner(config.settings),
                risk=RiskGuardrails(config.settings, db),
                execution=ExecutionRouter(AppMode.PAPER, config.settings, db),
                performance=PerformanceTracker(db),
                opportunity_manager=OpportunityManager(config.settings),
            )
            base_time = __import__("datetime").datetime.now(__import__("datetime").timezone.utc)
            snapshots = []
            for index in range(4):
                snapshots.append(
                    MarketSnapshot(
                        market_id=f"slice-{index}",
                        question="Test strong local context",
                        market_type="crypto",
                        implied_probability=0.39,
                        liquidity=250000.0,
                        timestamp=base_time,
                        evidence=[
                            Evidence("trend_up_strong", 0.9),
                            Evidence("volume_confirmation", 0.9),
                        ],
                        metadata={
                            "asset": "BTCUSDT",
                            "timeframe": "1h",
                            "slice_quality_score": 0.85,
                            "recent_calibration_error": 0.04,
                            "feature_vector": {
                                "regime": "neutral",
                                "regime_quality": 0.82,
                                "normalized_return_5": 0.95,
                                "breakout_strength_20": 0.35,
                                "rsi_14": 56.0,
                                "ema_distance_long": 0.015,
                                "ema_slope_short_5": 0.010,
                                "trend_persistence_10": 0.85,
                                "wick_imbalance": 0.05,
                                "candle_body_ratio": 0.72,
                                "relative_volume_20": 1.35,
                                "rolling_volatility_10": 0.005,
                            },
                        },
                    )
                )
            actions = []
            for snapshot in snapshots:
                decision, _, _ = decision_engine.evaluate_snapshot(snapshot, [], reference_time=snapshot.timestamp)
                actions.append(decision.action.value)
            self.assertTrue(any(action in {"enter", "scale_in"} for action in actions))

    def test_polymarket_paper_uses_separate_db(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            os.environ["APP_CONFIG_PATH"] = "config/settings.example.yaml"
            backtest_db_path = Path(tmp_dir) / "backtests.db"
            paper_db_path = Path(tmp_dir) / "polymarket.db"
            os.environ["APP_BACKTEST_DB_PATH"] = str(backtest_db_path)
            os.environ["APP_POLYMARKET_PAPER_DB_PATH"] = str(paper_db_path)
            config = load_config()
            backtest_db = Database(config.backtest_db_path)
            paper_db = Database(config.polymarket_paper_db_path)
            backtest_db.initialize()
            paper_db.initialize()
            service = PolymarketPaperTradingService(config.settings, paper_db, trust_db=backtest_db)
            result = service.run_cycle(limit=2, snapshot_file="data/sample_polymarket_markets.json")
            self.assertGreaterEqual(result["markets_reviewed"], 1)
            self.assertIn("data_source=sample_file", result["rendered"])
            self.assertIsNone(backtest_db.fetchone("SELECT * FROM paper_market_state LIMIT 1"))
            self.assertIsNotNone(paper_db.fetchone("SELECT * FROM paper_market_state LIMIT 1"))
            backtest_db.close()
            paper_db.close()

    def test_polymarket_provider_sample_is_explicit(self) -> None:
        os.environ["APP_CONFIG_PATH"] = "config/settings.example.yaml"
        config = load_config()
        provider = PolymarketPaperMarketDataProvider(
            config.settings,
            snapshot_file="data/sample_polymarket_markets.json",
        )
        snapshots = provider.fetch(limit=2)
        self.assertEqual(provider.last_diagnostics.data_source, "sample_file")
        self.assertEqual(len(snapshots), 2)

    def test_polymarket_provider_live_without_snapshot_does_not_fallback(self) -> None:
        os.environ["APP_CONFIG_PATH"] = "config/settings.example.yaml"
        config = load_config()
        provider = PolymarketPaperMarketDataProvider(config.settings)
        with patch.object(provider, "_load_markets", return_value=[{
            "id": "live-1",
            "question": "Live market",
            "slug": "live-market",
            "category": "macro",
            "liquidity": 5000,
            "volume": 7000,
            "outcomes": "[\"Yes\", \"No\"]",
            "outcomePrices": "[\"0.52\", \"0.48\"]",
            "clobTokenIds": "[\"1\", \"2\"]",
            "createdAt": "2026-03-29T10:00:00Z",
            "updatedAt": "2026-03-29T10:05:00Z",
        }]):
            snapshots = provider.fetch(limit=1)
        self.assertEqual(provider.last_diagnostics.data_source, "live_polymarket_api")
        self.assertEqual(len(snapshots), 1)

    def test_polymarket_provider_live_request_uses_headers(self) -> None:
        os.environ["APP_CONFIG_PATH"] = "config/settings.example.yaml"
        config = load_config()
        config.settings["polymarket"]["use_midpoint_prices"] = False
        provider = PolymarketPaperMarketDataProvider(config.settings)

        class _Response:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self):
                return b'[{"id":"live-1","question":"Live market","slug":"live-market","category":"macro","liquidity":5000,"volume":7000,"outcomes":"[\\"Yes\\", \\"No\\"]","outcomePrices":"[\\"0.52\\", \\"0.48\\"]","clobTokenIds":"[\\"1\\", \\"2\\"]","createdAt":"2026-03-29T10:00:00Z","updatedAt":"2026-03-29T10:05:00Z"}]'

        captured = {}

        def _fake_urlopen(request, timeout=15):
            captured["full_url"] = request.full_url
            captured["headers"] = dict(request.header_items())
            return _Response()

        with patch("prediction_market_bot.adapters.polymarket.urlopen", side_effect=_fake_urlopen):
            snapshots = provider.fetch(limit=1)
        self.assertEqual(len(snapshots), 1)
        self.assertIn("markets?active=true&closed=false&limit=8", captured["full_url"])
        lowered_headers = {key.lower(): value for key, value in captured["headers"].items()}
        self.assertIn("user-agent", lowered_headers)
        self.assertEqual(lowered_headers["accept"], "application/json")

    def test_polymarket_provider_live_overfetches_for_target_slice_coverage(self) -> None:
        os.environ["APP_CONFIG_PATH"] = "config/settings.example.yaml"
        config = load_config()
        config.settings["polymarket"]["use_midpoint_prices"] = False
        provider = PolymarketPaperMarketDataProvider(config.settings)
        captured = {}

        def _fake_load_markets(limit, diagnostics):
            captured["limit"] = limit
            return [{
                "id": "live-1",
                "question": "Live market",
                "slug": "live-market",
                "category": "macro",
                "liquidity": 5000,
                "volume": 7000,
                "outcomes": "[\"Yes\", \"No\"]",
                "outcomePrices": "[\"0.52\", \"0.48\"]",
                "clobTokenIds": "[\"1\", \"2\"]",
                "createdAt": "2026-03-29T10:00:00Z",
                "updatedAt": "2026-03-29T10:05:00Z",
            }]

        with patch.object(provider, "_load_markets", side_effect=_fake_load_markets):
            provider.fetch(limit=5)
        self.assertEqual(captured["limit"], 40)

    def test_polymarket_provider_allows_btc_fast_under_two_hours(self) -> None:
        os.environ["APP_CONFIG_PATH"] = "config/settings.example.yaml"
        config = load_config()
        config.settings["polymarket"]["use_midpoint_prices"] = False
        provider = PolymarketPaperMarketDataProvider(config.settings)
        market = {
            "id": "btc-fast-live",
            "question": "Will BTC be above $112,000 in the next 15 minutes?",
            "slug": "btc-above-112k-next-15-minutes",
            "category": "crypto",
            "liquidity": 22000,
            "volume": 54000,
            "outcomes": "[\"Yes\", \"No\"]",
            "outcomePrices": "[\"0.41\", \"0.59\"]",
            "clobTokenIds": "[\"333333\", \"444444\"]",
            "createdAt": "2026-04-01T00:10:00Z",
            "updatedAt": "2026-04-01T00:31:00Z",
            "endDate": "2026-04-01T00:45:00Z",
            "bestBid": "0.40",
            "bestAsk": "0.42",
        }
        snapshot = provider._to_snapshot(market, provider.last_diagnostics)
        self.assertIsNotNone(snapshot)

    def test_polymarket_provider_does_not_false_match_ukraine_as_weather(self) -> None:
        os.environ["APP_CONFIG_PATH"] = "config/settings.example.yaml"
        config = load_config()
        provider = PolymarketPaperMarketDataProvider(config.settings)
        self.assertEqual(
            provider._strategy_slice_for_item(
                {
                    "id": "macro-1",
                    "question": "Russia-Ukraine Ceasefire before GTA VI?",
                    "slug": "russia-ukraine-ceasefire-before-gta-vi",
                    "endDate": "2026-07-31T12:00:00Z",
                }
            ),
            "IGNORE",
        )

    def test_polymarket_provider_fetch_failure_raises_without_fallback(self) -> None:
        os.environ["APP_CONFIG_PATH"] = "config/settings.example.yaml"
        config = load_config()
        provider = PolymarketPaperMarketDataProvider(config.settings)
        with patch.object(provider, "_load_markets", side_effect=PolymarketProviderError("live fetch failed: network_error=offline")):
            with self.assertRaises(PolymarketProviderError):
                provider.fetch(limit=1)

    def test_polymarket_provider_403_is_reported_with_step_and_url(self) -> None:
        os.environ["APP_CONFIG_PATH"] = "config/settings.example.yaml"
        config = load_config()
        provider = PolymarketPaperMarketDataProvider(config.settings)

        def _raising_urlopen(request, timeout=15):
            raise HTTPError(
                request.full_url,
                403,
                "Forbidden",
                hdrs=None,
                fp=io.BytesIO(b'{"error":"forbidden"}'),
            )

        with patch("prediction_market_bot.adapters.polymarket.urlopen", side_effect=_raising_urlopen):
            with self.assertRaises(PolymarketProviderError) as ctx:
                provider.fetch(limit=1)
        message = str(ctx.exception)
        self.assertIn("step=gamma_markets", message)
        self.assertIn("status_code=403", message)
        self.assertIn("body_excerpt=", message)
        self.assertIn("url=https://gamma-api.polymarket.com/markets", message)

    def test_polymarket_provider_empty_live_result_raises(self) -> None:
        os.environ["APP_CONFIG_PATH"] = "config/settings.example.yaml"
        config = load_config()
        provider = PolymarketPaperMarketDataProvider(config.settings)
        with patch.object(provider, "_load_markets", return_value=[]):
            with self.assertRaises(PolymarketProviderError):
                provider.fetch(limit=1)

    def test_inspect_polymarket_reflects_data_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            os.environ["APP_CONFIG_PATH"] = "config/settings.example.yaml"
            os.environ["APP_BACKTEST_DB_PATH"] = str(Path(tmp_dir) / "backtests.db")
            old_argv = sys.argv[:]
            sys.argv = [
                "main.py",
                "inspect",
                "--provider",
                "polymarket",
                "--limit",
                "2",
                "--snapshot-file",
                "data/sample_polymarket_markets.json",
            ]
            stdout = io.StringIO()
            try:
                with redirect_stdout(stdout):
                    cli_main()
            finally:
                sys.argv = old_argv
            rendered = stdout.getvalue()
            self.assertIn("data_source=sample_file", rendered)
            self.assertIn("markets_fetched=", rendered)
            self.assertIn("markets_filtered_out=", rendered)

    def test_polymarket_probabilities_are_not_uniform(self) -> None:
        os.environ["APP_CONFIG_PATH"] = "config/settings.example.yaml"
        config = load_config()
        engine = ProbabilityRevisionEngine(config.settings)
        rich_snapshot = MarketSnapshot(
            market_id="pm-rich",
            question="Rich liquid market",
            market_type="macro",
            implied_probability=0.42,
            liquidity=25000.0,
            timestamp=__import__("datetime").datetime.now(__import__("datetime").timezone.utc),
            evidence=[Evidence("trustworthy_source", 0.8), Evidence("volume_confirmation", 0.7)],
            metadata={
                "asset": "rich-market",
                "timeframe": "event",
                "source": "polymarket",
                "feature_vector": {
                    "regime": "neutral",
                    "regime_quality": 0.70,
                    "rolling_volatility_10": 0.02,
                    "liquidity": 25000.0,
                    "volume": 40000.0,
                    "time_to_resolution_hours": 24.0,
                    "category": "election",
                    "price_deviation": 0.035,
                    "market_probability": 0.42,
                    "liquidity_score": 0.90,
                    "volatility_score": 0.85,
                    "relative_volume_20": 1.6,
                    "candle_body_ratio": 0.6,
                    "trend_persistence_10": 0.0,
                },
            },
        )
        weak_snapshot = MarketSnapshot(
            market_id="pm-weak",
            question="Thin noisy market",
            market_type="macro",
            implied_probability=0.61,
            liquidity=1500.0,
            timestamp=__import__("datetime").datetime.now(__import__("datetime").timezone.utc),
            evidence=[Evidence("weak_source", 0.5)],
            metadata={
                "asset": "weak-market",
                "timeframe": "event",
                "source": "polymarket",
                "feature_vector": {
                    "regime": "neutral",
                    "regime_quality": 0.35,
                    "rolling_volatility_10": 0.11,
                    "liquidity": 1500.0,
                    "volume": 1200.0,
                    "time_to_resolution_hours": 24.0 * 120.0,
                    "category": "crypto",
                    "price_deviation": -0.025,
                    "market_probability": 0.61,
                    "liquidity_score": 0.18,
                    "volatility_score": 0.20,
                    "relative_volume_20": 0.8,
                    "candle_body_ratio": 0.3,
                    "trend_persistence_10": 0.0,
                },
            },
        )
        rich_signal = engine.evaluate(rich_snapshot)
        weak_signal = engine.evaluate(weak_snapshot)
        self.assertNotAlmostEqual(rich_signal.model_probability, weak_signal.model_probability, places=3)
        self.assertGreater(rich_signal.final_score, weak_signal.final_score)
        self.assertGreater(abs(rich_signal.model_probability - rich_snapshot.implied_probability), 0.005)

    def test_inspect_cli_outputs_manual_review(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            os.environ["APP_CONFIG_PATH"] = "config/settings.example.yaml"
            os.environ["APP_BACKTEST_DB_PATH"] = str(Path(tmp_dir) / "backtests.db")
            old_argv = sys.argv[:]
            sys.argv = [
                "main.py",
                "inspect",
                "--provider",
                "polymarket",
                "--snapshot-file",
                "data/sample_polymarket_markets.json",
                "--limit",
                "3",
            ]
            stdout = io.StringIO()
            try:
                with redirect_stdout(stdout):
                    cli_main()
            finally:
                sys.argv = old_argv
            rendered = stdout.getvalue()
            self.assertIn("Manual Review Summary", rendered)
            self.assertIn("strategy_slice=WEATHER", rendered)
            self.assertIn("probability_trust_score", rendered)


if __name__ == "__main__":
    unittest.main()
