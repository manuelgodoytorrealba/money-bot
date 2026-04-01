from __future__ import annotations

import unittest

from prediction_market_bot.adapters.crypto_page_scraper import CryptoPageScraper


class CryptoPageScraperTests(unittest.TestCase):
    def test_ultra_fast_title_accepts_time_range_format(self) -> None:
        title = "Bitcoin Up or Down - April 2, 11:50AM-11:55AM ET"
        self.assertTrue(CryptoPageScraper._is_ultra_fast_title(title))

    def test_ultra_fast_title_rejects_hourly_format(self) -> None:
        title = "Bitcoin Up or Down - April 1, 10AM ET"
        self.assertFalse(CryptoPageScraper._is_ultra_fast_title(title))

    def test_parse_window_times_from_text(self) -> None:
        title = "Ethereum Up or Down - April 2, 11:45AM-12:00PM ET"
        start_time, end_time = CryptoPageScraper._parse_window_times_from_text(title)
        self.assertIsNotNone(start_time)
        self.assertIsNotNone(end_time)
        assert start_time is not None
        assert end_time is not None
        self.assertEqual((end_time - start_time).total_seconds(), 900.0)


if __name__ == "__main__":
    unittest.main()
