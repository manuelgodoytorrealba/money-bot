from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prediction_market_bot.config import load_config
from prediction_market_bot.models.core import MarketSnapshot
from prediction_market_bot.services.latency_scanner import LatencyMarketCandidate, LatencyScannerService
from prediction_market_bot.services.latency_signal import LatencySignal
from prediction_market_bot.adapters.polymarket_clob import PolymarketBookSnapshot


class TestLatencyScanner(unittest.TestCase):
    def setUp(self) -> None:
        import os

        os.environ["APP_CONFIG_PATH"] = "config/settings.example.yaml"
        self.config = load_config()
        self.scanner = LatencyScannerService(self.config.settings)

    def test_execution_feasibility_latency_prefers_tighter_spreads(self) -> None:
        tight = self.scanner.execution_feasibility_latency(0.01, 25000.0, 300.0, 0.0005)
        wide = self.scanner.execution_feasibility_latency(0.05, 25000.0, 300.0, 0.0005)
        self.assertGreater(tight, wide)

    def test_build_opportunity_computes_positive_long_yes_edge(self) -> None:
        now = datetime.now(timezone.utc)
        snapshot = MarketSnapshot(
            market_id="pm-btc",
            question="Will BTC be above $112,000 in the next 15 minutes?",
            market_type="crypto",
            implied_probability=0.41,
            liquidity=25000.0,
            timestamp=now,
            metadata={"yes_token_id": "yes", "no_token_id": "no"},
        )
        candidate = LatencyMarketCandidate(
            market_id="pm-btc",
            question=snapshot.question,
            strike=112000.0,
            horizon_minutes=15,
            time_to_resolution_seconds=300.0,
            yes_token_id="yes",
            no_token_id="no",
            liquidity=25000.0,
            market_probability=0.41,
            snapshot=snapshot,
        )
        signal = LatencySignal(
            market_id="pm-btc",
            question=snapshot.question,
            strike=112000.0,
            horizon_minutes=15,
            spot_price=112500.0,
            best_bid=112499.0,
            best_ask=112501.0,
            market_probability=0.41,
            p_ext=0.60,
            edge_latency=0.19,
            volatility=0.0005,
            momentum=0.0002,
            score=1.5,
        )
        book = PolymarketBookSnapshot(
            token_id="yes",
            best_bid=0.42,
            best_ask=0.43,
            last_trade_price=0.425,
            bid_size=100.0,
            ask_size=100.0,
        )
        opportunity = self.scanner._build_opportunity(candidate, signal, book)  # noqa: SLF001
        self.assertEqual(opportunity.trade_side, "LONG_YES")
        self.assertGreater(opportunity.edge_latency_net, 0.0)


if __name__ == "__main__":
    unittest.main()
