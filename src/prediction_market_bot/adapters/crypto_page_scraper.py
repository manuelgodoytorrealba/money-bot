from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from html.parser import HTMLParser
from zoneinfo import ZoneInfo
import re

import requests


US_EASTERN = ZoneInfo("America/New_York")


@dataclass(slots=True)
class ScrapedUltraFastMarket:
    slug: str
    question: str
    asset: str
    start_time: datetime | None
    end_time: datetime | None
    source_url: str


class _EventLinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._current_href = ""
        self._capture = False
        self._text_parts: list[str] = []
        self.links: list[tuple[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "a":
            return
        href = dict(attrs).get("href") or ""
        if "/event/" not in href:
            return
        self._current_href = href
        self._capture = True
        self._text_parts = []

    def handle_data(self, data: str) -> None:
        if self._capture:
            stripped = data.strip()
            if stripped:
                self._text_parts.append(stripped)

    def handle_endtag(self, tag: str) -> None:
        if tag != "a" or not self._capture:
            return
        text = " ".join(self._text_parts).strip()
        self.links.append((self._current_href, text))
        self._current_href = ""
        self._capture = False
        self._text_parts = []


class CryptoPageScraper:
    def __init__(
        self,
        base_url: str = "https://polymarket.com",
        logger=None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.logger = logger
        self.headers = {
            "User-Agent": "money-bot/0.1 (+https://polymarket.com)",
            "Accept": "text/html,application/json",
            "Referer": "https://polymarket.com/crypto",
        }

    def scrape(self) -> list[ScrapedUltraFastMarket]:
        response = requests.get(f"{self.base_url}/crypto", headers=self.headers, timeout=15)
        response.raise_for_status()
        parser = _EventLinkParser()
        parser.feed(response.text)
        candidates: list[ScrapedUltraFastMarket] = []
        seen_slugs: set[str] = set()
        for href, text in parser.links:
            slug = href.split("/event/", 1)[-1].strip().strip("/")
            if not slug or slug in seen_slugs:
                continue
            if not self._is_ultra_fast_title(text):
                continue
            seen_slugs.add(slug)
            asset = self._asset_from_text(text)
            if asset is None:
                continue
            start_time, end_time = self._parse_window_times_from_text(text)
            if start_time is None or end_time is None:
                inferred_start, inferred_end = self._infer_window_times_from_slug(slug)
                start_time = start_time or inferred_start
                end_time = end_time or inferred_end
            candidates.append(
                ScrapedUltraFastMarket(
                    slug=slug,
                    question=text.strip(),
                    asset=asset,
                    start_time=start_time,
                    end_time=end_time,
                    source_url=f"{self.base_url}/event/{slug}",
                )
            )
        return candidates

    def scrape_event_detail(self, slug: str) -> ScrapedUltraFastMarket | None:
        url = f"{self.base_url}/event/{slug}"
        response = requests.get(url, headers=self.headers, timeout=15)
        response.raise_for_status()
        body = response.text
        title_match = re.search(r"#\s+([A-Za-z0-9 ,.'/$-]+Up or Down[^\n<]*)", body)
        question = title_match.group(1).strip() if title_match else slug.replace("-", " ")
        asset = self._asset_from_text(question)
        if asset is None:
            return None
        start_time, end_time = self._parse_window_times(body)
        return ScrapedUltraFastMarket(
            slug=slug,
            question=question,
            asset=asset,
            start_time=start_time,
            end_time=end_time,
            source_url=url,
        )

    @staticmethod
    def _is_ultra_fast_title(text: str) -> bool:
        lowered = text.lower()
        if "up or down" not in lowered:
            return False
        if not any(token in lowered for token in ("btc", "bitcoin", "eth", "ethereum")):
            return False
        if "5 minute" in lowered or "15 minute" in lowered:
            return True
        start_time, end_time = CryptoPageScraper._parse_window_times_from_text(text)
        if start_time is None or end_time is None:
            return False
        duration_seconds = (end_time - start_time).total_seconds()
        return duration_seconds in (300.0, 900.0)

    @staticmethod
    def _asset_from_text(text: str) -> str | None:
        lowered = text.lower()
        if "btc" in lowered or "bitcoin" in lowered:
            return "BTC"
        if "eth" in lowered or "ethereum" in lowered:
            return "ETH"
        return None

    @staticmethod
    def _parse_window_times(body: str) -> tuple[datetime | None, datetime | None]:
        match = re.search(
            r"(Apr(?:il)?\s+\d{1,2}),\s+(\d{1,2}:\d{2})(AM|PM)?-(\d{1,2}:\d{2})(AM|PM)\s*ET",
            body,
            re.IGNORECASE,
        )
        if not match:
            return None, None
        date_label = match.group(1)
        start_clock = match.group(2)
        start_meridiem = match.group(3) or match.group(5)
        end_clock = match.group(4)
        end_meridiem = match.group(5)
        now = datetime.now(US_EASTERN)
        start_local = datetime.strptime(
            f"{date_label} {now.year} {start_clock}{start_meridiem.upper()}",
            "%b %d %Y %I:%M%p",
        ).replace(tzinfo=US_EASTERN)
        end_local = datetime.strptime(
            f"{date_label} {now.year} {end_clock}{end_meridiem.upper()}",
            "%b %d %Y %I:%M%p",
        ).replace(tzinfo=US_EASTERN)
        return start_local.astimezone(UTC), end_local.astimezone(UTC)

    @staticmethod
    def _parse_window_times_from_text(text: str) -> tuple[datetime | None, datetime | None]:
        match = re.search(
            (
                r"((?:"
                r"Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
                r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|"
                r"Nov(?:ember)?|Dec(?:ember)?"
                r")\s+\d{1,2}),\s+(\d{1,2}(?::\d{2})?)(AM|PM)?-(\d{1,2}(?::\d{2})?)(AM|PM)\s*ET"
            ),
            text,
            re.IGNORECASE,
        )
        if not match:
            return None, None
        month_day = match.group(1)
        start_clock = match.group(2)
        start_meridiem = match.group(3) or match.group(5)
        end_clock = match.group(4)
        end_meridiem = match.group(5)
        if ":" not in start_clock:
            start_clock = f"{start_clock}:00"
        if ":" not in end_clock:
            end_clock = f"{end_clock}:00"
        now = datetime.now(US_EASTERN)
        start_local = CryptoPageScraper._parse_eastern_timestamp(
            f"{month_day} {now.year} {start_clock}{start_meridiem.upper()}"
        )
        end_local = CryptoPageScraper._parse_eastern_timestamp(
            f"{month_day} {now.year} {end_clock}{end_meridiem.upper()}"
        )
        return start_local.astimezone(UTC), end_local.astimezone(UTC)

    @staticmethod
    def _parse_eastern_timestamp(value: str) -> datetime:
        for fmt in ("%b %d %Y %I:%M%p", "%B %d %Y %I:%M%p"):
            try:
                return datetime.strptime(value, fmt).replace(tzinfo=US_EASTERN)
            except ValueError:
                continue
        raise ValueError(f"unsupported eastern timestamp format: {value}")

    @staticmethod
    def _infer_window_times_from_slug(slug: str) -> tuple[datetime | None, datetime | None]:
        match = re.search(r"-(5|15)m-(\d{10})$", slug)
        if not match:
            return None, None
        horizon_minutes = int(match.group(1))
        start_time = datetime.fromtimestamp(int(match.group(2)), UTC)
        end_time = start_time + timedelta(minutes=horizon_minutes)
        return start_time, end_time
