from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prediction_market_bot.config import load_config
from prediction_market_bot.services.historical_event_analyzer import HistoricalEventAnalyzer
from prediction_market_bot.services.latency_state import LatencySnapshot
from prediction_market_bot.services.macro_signal import MacroSignal
from prediction_market_bot.services.market_context import MarketContextEngine
from prediction_market_bot.services.market_regime import MarketRegimeAssessment


class TestMarketContext(unittest.TestCase):
    def setUp(self) -> None:
        import os

        os.environ["APP_CONFIG_PATH"] = "config/settings.example.yaml"
        self.config = load_config()

    def test_historical_event_analyzer_detects_events(self) -> None:
        analyzer = HistoricalEventAnalyzer(self.config.settings)
        now = datetime.now(timezone.utc)
        samples = []
        price = 100.0
        for offset in range(20):
            if offset in {5, 6, 7, 12, 13}:
                price *= 1.0015
            else:
                price *= 1.0001
            samples.append((now + timedelta(seconds=offset), price))
        stats = analyzer.analyze("BTC", samples)
        self.assertGreaterEqual(stats.event_count, 1)
        self.assertGreater(stats.avg_profit_potential, 0.0)

    def test_market_context_high_opportunity_for_breakout(self) -> None:
        engine = MarketContextEngine(self.config.settings)
        snapshot = LatencySnapshot(
            price=100.0,
            best_bid=99.9,
            best_ask=100.1,
            volatility=0.002,
            momentum=0.003,
            velocity_1s=0.0015,
            velocity_3s=0.0017,
            velocity_5s=0.0018,
            velocity_30s=0.0014,
            sample_size=30,
            last_update=datetime.now(timezone.utc),
            sample_rate_5s=5.0,
            sample_rate_30s=1.0,
        )
        regime = MarketRegimeAssessment(
            regime="BREAKOUT",
            volatility_1m=0.002,
            volume_spike=2.0,
            price_range=0.002,
            trend_strength=0.9,
            asset_score=0.9,
            sudden_volume_spike=True,
            sudden_volatility_increase=True,
            breakout_range_expansion=True,
        )
        context = engine.evaluate(
            "BTC",
            snapshot,
            regime,
            analyzer := HistoricalEventAnalyzer(self.config.settings).analyze(
                "BTC",
                [
                    (datetime.now(timezone.utc) + timedelta(seconds=i), 100.0 * (1 + i * 0.001))
                    for i in range(12)
                ],
            ),
            MacroSignal(asset="BTC", velocity=0.0018, direction="up", confidence=0.95, breakout=True, momentum_score=1.0),
            correlation_score=0.5,
        )
        self.assertEqual(context.state, "HIGH_OPPORTUNITY")
        self.assertGreater(context.context_score, 0.6)


if __name__ == "__main__":
    unittest.main()
