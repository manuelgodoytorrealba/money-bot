from __future__ import annotations

import unittest
from datetime import datetime, timezone
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prediction_market_bot.models.core import MarketSnapshot
from prediction_market_bot.services.latency_signal import LatencySignalService
from prediction_market_bot.services.latency_state import LatencyState


class TestLatencySignal(unittest.TestCase):
    def test_parse_market_extracts_strike_and_horizon(self) -> None:
        service = LatencySignalService()
        snapshot = MarketSnapshot(
            market_id="pm-btc",
            question="Will BTC be above $112,000 in the next 15 minutes?",
            market_type="crypto",
            implied_probability=0.41,
            liquidity=10000.0,
            timestamp=datetime.now(timezone.utc),
            metadata={"market_slug": "btc-above-112k-next-15-minutes"},
        )
        parsed = service.parse_market(snapshot)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed.strike, 112000.0)
        self.assertEqual(parsed.horizon_minutes, 15)
        self.assertEqual(parsed.direction, "above")

    def test_parse_market_supports_mins_within_and_hit(self) -> None:
        service = LatencySignalService()
        for question in (
            "Will BTC hit $112,000 within 15 mins?",
            "Will BTC reach $112,000 in 15 min?",
            "Will BTC be above $112,000 in 15 mins?",
        ):
            snapshot = MarketSnapshot(
                market_id="pm-btc",
                question=question,
                market_type="crypto",
                implied_probability=0.41,
                liquidity=10000.0,
                timestamp=datetime.now(timezone.utc),
                metadata={"market_slug": "btc-hit-112k-within-15-mins"},
            )
            parsed, reason = service.parse_market_debug(snapshot)
            self.assertIsNotNone(parsed, msg=reason)
            assert parsed is not None
            self.assertEqual(parsed.strike, 112000.0)
            self.assertEqual(parsed.horizon_minutes, 15)
            self.assertEqual(parsed.direction, "above")

    def test_parse_market_supports_up_or_down_ultra_fast(self) -> None:
        service = LatencySignalService()
        snapshot = MarketSnapshot(
            market_id="pm-btc-updown",
            question="BTC Up or Down - 5 minutes",
            market_type="crypto",
            implied_probability=0.50,
            liquidity=10000.0,
            timestamp=datetime.now(timezone.utc),
            metadata={"market_slug": "btc-up-or-down-5-minutes-price-chainlink"},
        )
        parsed, reason = service.parse_market_debug(snapshot)
        self.assertIsNotNone(parsed, msg=reason)
        assert parsed is not None
        self.assertEqual(parsed.horizon_minutes, 5)
        self.assertEqual(parsed.direction, "up_down")

    def test_latency_state_computes_price_momentum_and_volatility(self) -> None:
        state = LatencyState(volatility_window_seconds=120, momentum_window_seconds=15)
        base = datetime.now(timezone.utc)
        for offset, price in enumerate((100000.0, 100050.0, 100100.0, 100120.0), start=1):
            state.update_trade(price, base.replace(second=(base.second + offset) % 60))
        self.assertGreater(state.get_price(), 0.0)
        self.assertGreaterEqual(state.get_momentum(), 0.0)
        self.assertGreaterEqual(state.get_volatility(), 0.0)

    def test_evaluate_returns_external_probability_and_edge(self) -> None:
        service = LatencySignalService()
        state = LatencyState()
        now = datetime.now(timezone.utc)
        for price in (111500.0, 111700.0, 111900.0, 112050.0):
            state.update_trade(price, now)
        state.update_book(112040.0, 112060.0, now)
        snapshot = MarketSnapshot(
            market_id="pm-btc",
            question="Will BTC be above $112,000 in the next 15 minutes?",
            market_type="crypto",
            implied_probability=0.41,
            liquidity=10000.0,
            timestamp=now,
            metadata={"market_slug": "btc-above-112k-next-15-minutes"},
        )
        signal = service.evaluate(snapshot, state.snapshot())
        self.assertIsNotNone(signal)
        assert signal is not None
        self.assertGreater(signal.p_ext, 0.0)
        self.assertLess(signal.p_ext, 1.0)


if __name__ == "__main__":
    unittest.main()
