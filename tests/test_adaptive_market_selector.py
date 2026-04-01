from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prediction_market_bot.models.core import MarketSnapshot
from prediction_market_bot.services.adaptive_market_selector import AdaptiveMarketSelector


class TestAdaptiveMarketSelector(unittest.TestCase):
    def test_selects_only_ultra_fast_up_or_down_crypto_candidates(self) -> None:
        selector = AdaptiveMarketSelector({})
        now = datetime.now(timezone.utc)
        btc = MarketSnapshot(
            market_id="pm-btc",
            question="BTC Up or Down - 5 minutes",
            market_type="crypto",
            implied_probability=0.44,
            liquidity=50000.0,
            timestamp=now,
            metadata={
                "market_slug": "btc-up-or-down-5-minutes-price-chainlink",
                "yes_token_id": "btc-yes",
                "no_token_id": "btc-no",
                "end_date": (now + timedelta(minutes=5)).isoformat(),
            },
        )
        eth = MarketSnapshot(
            market_id="pm-eth",
            question="ETH Up or Down - 15 minutes",
            market_type="crypto",
            implied_probability=0.35,
            liquidity=25000.0,
            timestamp=now,
            metadata={
                "market_slug": "eth-up-or-down-15-minutes-price-chainlink",
                "yes_token_id": "eth-yes",
                "no_token_id": "eth-no",
                "end_date": (now + timedelta(minutes=15)).isoformat(),
            },
        )
        long_term = MarketSnapshot(
            market_id="pm-btc-long",
            question="Will Bitcoin hit $150k within 120 minutes?",
            market_type="crypto",
            implied_probability=0.35,
            liquidity=25000.0,
            timestamp=now,
            metadata={
                "market_slug": "bitcoin-hit-150k-within-120-minutes",
                "yes_token_id": "btc-long-yes",
                "no_token_id": "btc-long-no",
                "end_date": (now + timedelta(minutes=120)).isoformat(),
            },
        )
        candidates, stats = selector.select([btc, eth, long_term], preferred_assets=["BTC", "ETH"])
        self.assertEqual(len(candidates), 2)
        self.assertEqual(candidates[0].asset_symbol, "BTC")
        self.assertEqual(candidates[0].universe_bucket, "ULTRA_FAST")
        self.assertEqual(candidates[1].asset_symbol, "ETH")
        self.assertEqual(candidates[1].universe_bucket, "ULTRA_FAST")
        self.assertEqual(stats["selected_candidates"], 2)
        self.assertGreaterEqual(stats["non_ultra_fast_rejected"], 1)

    def test_rejects_non_ultra_fast_gold_candidate(self) -> None:
        selector = AdaptiveMarketSelector({})
        now = datetime.now(timezone.utc)
        gold = MarketSnapshot(
            market_id="pm-gold",
            question="Will gold hit $3,500 within 120 minutes?",
            market_type="macro",
            implied_probability=0.31,
            liquidity=12000.0,
            timestamp=now,
            metadata={
                "market_slug": "gold-hit-3500-within-120-minutes",
                "yes_token_id": "gold-yes",
                "no_token_id": "gold-no",
                "end_date": (now + timedelta(minutes=120)).isoformat(),
            },
        )
        candidates, stats = selector.select([gold], preferred_assets=["GOLD"])
        self.assertEqual(len(candidates), 0)
        self.assertEqual(stats["selected_candidates"], 0)


if __name__ == "__main__":
    unittest.main()
