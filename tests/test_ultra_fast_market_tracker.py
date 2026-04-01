from __future__ import annotations

import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prediction_market_bot.models.core import MarketSnapshot
from prediction_market_bot.services.ultra_fast_market_tracker import UltraFastMarketTracker
from prediction_market_bot.services.ultra_fast_window_engine import UltraFastWindow


class TestUltraFastMarketTracker(unittest.TestCase):
    def test_match_window_to_market_scores_temporal_and_textual_match(self) -> None:
        tracker = UltraFastMarketTracker({}, provider=None, snapshot_builder=lambda _: None)
        window = UltraFastWindow(
            asset="BTC",
            horizon_minutes=5,
            start_time=datetime(2026, 4, 1, 10, 50, tzinfo=UTC),
            end_time=datetime(2026, 4, 1, 10, 55, tzinfo=UTC),
        )
        snapshot = MarketSnapshot(
            market_id="polymarket:1",
            question="Bitcoin Up or Down - 5 minutes",
            market_type="crypto",
            implied_probability=0.5,
            liquidity=1000.0,
            timestamp=datetime(2026, 4, 1, 10, 50, tzinfo=UTC),
            metadata={
                "market_slug": "bitcoin-up-or-down-5-minutes",
                "start_date": datetime(2026, 4, 1, 10, 50, tzinfo=UTC).isoformat(),
                "end_date": datetime(2026, 4, 1, 10, 55, tzinfo=UTC).isoformat(),
            },
        )
        score = tracker.match_window_to_market(window, snapshot)
        self.assertGreaterEqual(score, 0.8)


if __name__ == "__main__":
    unittest.main()
