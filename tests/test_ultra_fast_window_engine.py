from __future__ import annotations

import unittest
from datetime import UTC, datetime
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prediction_market_bot.services.ultra_fast_window_engine import UltraFastWindowEngine


class TestUltraFastWindowEngine(unittest.TestCase):
    def test_generates_current_and_next_windows(self) -> None:
        engine = UltraFastWindowEngine(assets=["BTC"], horizons=[5, 15])
        now = datetime(2026, 4, 1, 10, 52, 30, tzinfo=UTC)
        windows = engine.generate(now)
        labels = {(window.asset, window.horizon_minutes, window.start_time.minute, window.end_time.minute) for window in windows}
        self.assertIn(("BTC", 5, 50, 55), labels)
        self.assertIn(("BTC", 5, 55, 0), labels)
        self.assertIn(("BTC", 15, 45, 0), labels)
        self.assertIn(("BTC", 15, 0, 15), labels)


if __name__ == "__main__":
    unittest.main()
