from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prediction_market_bot.config import load_config
from prediction_market_bot.db import Database
from prediction_market_bot.models.core import Evidence, MarketSnapshot
from prediction_market_bot.services.decision_engine import DecisionEngine
from prediction_market_bot.services.ev import ExpectedValueGate
from prediction_market_bot.services.execution import ExecutionRouter
from prediction_market_bot.services.opportunity import OpportunityManager
from prediction_market_bot.services.performance import PerformanceTracker
from prediction_market_bot.services.probability import ProbabilityRevisionEngine
from prediction_market_bot.services.risk import RiskGuardrails
from prediction_market_bot.services.sizing import PositionSizingController
from prediction_market_bot.services.walkforward_trust import WalkForwardTrustState
from prediction_market_bot.models.enums import AppMode
from prediction_market_bot.services.correlation import CorrelatedMarketScanner


class TestWalkForwardTrust(unittest.TestCase):
    def test_online_trust_uses_only_past_updates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            os.environ["APP_CONFIG_PATH"] = "config/settings.example.yaml"
            os.environ["APP_DB_PATH"] = str(Path(tmp_dir) / "test.db")
            config = load_config()
            db = Database(config.db_path)
            db.initialize()
            trust_state = WalkForwardTrustState(config.settings, db=None)

            first = trust_state.assess(0.66, "BTCUSDT", "1h", "neutral")
            trust_state.update(0.66, "BTCUSDT", "1h", "neutral", outcome=0, pnl=-1.0)
            second = trust_state.assess(0.66, "BTCUSDT", "1h", "neutral")

            self.assertNotEqual(first["probability_trust_score"], second["probability_trust_score"])
            self.assertLess(second["probability_trust_score"], first["probability_trust_score"])

    def test_low_sample_bootstrap_stays_moderate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            os.environ["APP_CONFIG_PATH"] = "config/settings.example.yaml"
            os.environ["APP_DB_PATH"] = str(Path(tmp_dir) / "test.db")
            config = load_config()
            db = Database(config.db_path)
            db.initialize()
            trust_state = WalkForwardTrustState(config.settings, db=None)
            assessment = trust_state.assess(0.72, "ADAUSDT", "1h", "neutral")
            self.assertGreater(assessment["probability_trust_score"], 0.4)
            self.assertLess(assessment["probability_trust_score"], 0.7)

    def test_scaling_penalized_in_untrusted_bucket(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            os.environ["APP_CONFIG_PATH"] = "config/settings.example.yaml"
            os.environ["APP_DB_PATH"] = str(Path(tmp_dir) / "test.db")
            config = load_config()
            db = Database(config.db_path)
            db.initialize()
            trust_state = WalkForwardTrustState(config.settings, db=None)
            for _ in range(12):
                trust_state.update(0.66, "BTCUSDT", "1h", "neutral", outcome=0, pnl=-1.0)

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
            snapshot = MarketSnapshot(
                market_id="btc-test",
                question="btc higher next bar?",
                market_type="crypto",
                implied_probability=0.41,
                liquidity=100000.0,
                timestamp=__import__("datetime").datetime.now(__import__("datetime").timezone.utc),
                evidence=[
                    Evidence("trend_up_strong", 0.9),
                    Evidence("volume_confirmation", 0.8),
                ],
                metadata={
                    "asset": "BTCUSDT",
                    "timeframe": "1h",
                    "slice_quality_score": 0.8,
                    "recent_calibration_error": 0.1,
                    "feature_vector": {
                        "regime": "neutral",
                        "regime_quality": 0.8,
                        "normalized_return_5": 0.9,
                        "breakout_strength_20": 0.4,
                        "rsi_14": 57.0,
                        "ema_distance_long": 0.02,
                        "ema_slope_short_5": 0.01,
                        "trend_persistence_10": 0.8,
                        "wick_imbalance": 0.02,
                        "candle_body_ratio": 0.7,
                        "relative_volume_20": 1.3,
                        "rolling_volatility_10": 0.006,
                    },
                },
            )
            decision, _, signal = decision_engine.evaluate_snapshot(snapshot, [], reference_time=snapshot.timestamp)
            self.assertLess(signal.probability_trust_score, 0.6)
            self.assertNotEqual(decision.action.value, "scale_in")


if __name__ == "__main__":
    unittest.main()
