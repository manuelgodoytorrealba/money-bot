from __future__ import annotations

import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prediction_market_bot.config import load_config
from prediction_market_bot.models.core import Evidence, MarketSnapshot
from prediction_market_bot.services.probability import ProbabilityRevisionEngine


class TestProbabilityCalibration(unittest.TestCase):
    def test_probability_engine_shrinks_extremes_and_tracks_metadata(self) -> None:
        import os

        os.environ["APP_CONFIG_PATH"] = "config/settings.example.yaml"
        config = load_config()
        engine = ProbabilityRevisionEngine(config.settings)
        snapshot = MarketSnapshot(
            market_id="test-market",
            question="Test question",
            market_type="crypto",
            implied_probability=0.51,
            liquidity=100000.0,
            timestamp=datetime.now(timezone.utc),
            evidence=[
                Evidence("trend_up_strong", 0.9),
                Evidence("volume_confirmation", 0.8),
                Evidence("breakout_confirmation", 0.8),
            ],
            metadata={
                "feature_vector": {
                    "regime": "trending",
                    "regime_quality": 0.82,
                    "normalized_return_5": 1.1,
                    "breakout_strength_20": 0.55,
                    "rsi_14": 64.0,
                    "ema_distance_long": 0.02,
                    "ema_slope_short_5": 0.015,
                    "trend_persistence_10": 0.85,
                    "wick_imbalance": 0.10,
                    "candle_body_ratio": 0.70,
                    "relative_volume_20": 1.45,
                    "rolling_volatility_10": 0.006,
                }
            },
        )

        signal = engine.evaluate(snapshot)
        self.assertGreater(signal.raw_probability, 0.5)
        self.assertGreater(signal.model_probability, 0.5)
        self.assertLess(abs(signal.model_probability - 0.5), abs(signal.raw_probability - 0.5))
        self.assertEqual(signal.regime, "trending")
        self.assertGreater(signal.signal_quality_score, 0.5)
        self.assertGreater(signal.probability_trust_score, 0.0)
        self.assertIn(signal.trust_tier, {"low", "medium", "high"})


if __name__ == "__main__":
    unittest.main()
