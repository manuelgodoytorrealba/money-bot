from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from prediction_market_bot.adapters.crypto_page_scraper import CryptoPageScraper
from prediction_market_bot.models.core import Evidence, MarketFeatures, MarketSnapshot
from prediction_market_bot.services.ultra_fast_window_engine import UltraFastWindow


def _safe_json_loads(value: Any, fallback: Any) -> Any:
    if value is None:
        return fallback
    if isinstance(value, (list, dict)):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return fallback
        if stripped.startswith("[") or stripped.startswith("{"):
            try:
                return json.loads(stripped)
            except json.JSONDecodeError:
                return fallback
    return fallback


class PolymarketProviderError(RuntimeError):
    pass


@dataclass(slots=True)
class PolymarketFetchDiagnostics:
    data_source: str
    raw_markets_loaded: int = 0
    markets_fetched: int = 0
    markets_filtered_out: int = 0
    filtered_reasons: dict[str, int] = field(default_factory=dict)
    candidate_by_slice: dict[str, int] = field(default_factory=dict)
    surviving_by_slice: dict[str, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def add_filtered(self, reason: str) -> None:
        self.markets_filtered_out += 1
        self.filtered_reasons[reason] = self.filtered_reasons.get(reason, 0) + 1

    def add_candidate(self, strategy_slice: str) -> None:
        self.candidate_by_slice[strategy_slice] = self.candidate_by_slice.get(strategy_slice, 0) + 1

    def add_surviving(self, strategy_slice: str) -> None:
        self.surviving_by_slice[strategy_slice] = self.surviving_by_slice.get(strategy_slice, 0) + 1


class PolymarketPaperMarketDataProvider:
    def __init__(
        self,
        settings: dict,
        snapshot_file: str | None = None,
        use_sample: bool = False,
    ) -> None:
        provider = settings.get("polymarket", {})
        self.gamma_api_url = str(provider.get("gamma_api_url", "https://gamma-api.polymarket.com")).rstrip("/")
        self.clob_api_url = str(provider.get("clob_api_url", "https://clob.polymarket.com")).rstrip("/")
        self.fetch_limit = int(provider.get("fetch_limit", 20))
        self.min_liquidity = float(provider.get("min_liquidity", 1000))
        self.min_volume = float(provider.get("min_volume", 0))
        self.active_only = bool(provider.get("active_only", True))
        self.closed = bool(provider.get("closed", False))
        self.use_midpoint_prices = bool(provider.get("use_midpoint_prices", True))
        self.live_fetch_multiplier = max(1, int(provider.get("live_fetch_multiplier", 8)))
        self.live_max_fetch_limit = max(self.fetch_limit, int(provider.get("live_max_fetch_limit", 240)))
        self.min_price = float(provider.get("min_price", 0.0))
        self.max_price = float(provider.get("max_price", 1.0))
        self.max_spread = float(provider.get("max_spread", 1.0))
        self.min_hours_to_resolution = float(provider.get("min_hours_to_resolution", 0.0))
        self.max_hours_to_resolution = float(provider.get("max_hours_to_resolution", 24.0 * 3650.0))
        self.allowed_categories = {str(value).lower() for value in provider.get("allowed_categories", [])}
        self.blocked_categories = {str(value).lower() for value in provider.get("blocked_categories", [])}
        self.blocked_question_keywords = [str(value).lower() for value in provider.get("blocked_question_keywords", [])]
        self.request_headers = {
            "User-Agent": str(provider.get("user_agent", "money-bot/0.1 (+https://polymarket.com)")),
            "Accept": "application/json",
            "Origin": "https://polymarket.com",
            "Referer": "https://polymarket.com/",
        }
        self.snapshot_file = Path(snapshot_file) if snapshot_file else None
        if use_sample and not self.snapshot_file:
            configured = str(provider.get("snapshot_file", "")).strip()
            self.snapshot_file = Path(configured) if configured else None
        self.use_sample = use_sample or self.snapshot_file is not None
        repricing = settings.get("repricing", {})
        self.weather_keywords = [str(value).lower() for value in repricing.get("weather", {}).get("keywords", [])]
        self.btc_fast_keywords = [str(value).lower() for value in repricing.get("btc_fast", {}).get("keywords", [])]
        self.btc_fast_horizon_keywords = [
            str(value).lower() for value in repricing.get("btc_fast", {}).get("horizon_keywords", [])
        ]
        self.weather_max_time_to_resolution_hours = float(
            repricing.get("weather", {}).get("max_time_to_resolution_hours", self.max_hours_to_resolution)
        )
        self.btc_fast_max_time_to_resolution_hours = float(
            repricing.get("btc_fast", {}).get("max_time_to_resolution_hours", self.max_hours_to_resolution)
        )
        self.last_diagnostics = PolymarketFetchDiagnostics(
            data_source="sample_file" if self.use_sample else "live_polymarket_api"
        )
        self.crypto_page_scraper = CryptoPageScraper(logger=None)

    def fetch_ultra_fast_raw_markets(
        self,
        now: datetime | None = None,
        preload_seconds: float = 30.0,
        page_size: int = 200,
        max_pages: int = 6,
        windows: list[UltraFastWindow] | None = None,
    ) -> tuple[list[dict], dict]:
        current_time = now or datetime.now(UTC)
        debug: dict[str, Any] = {
            "scraped_markets": 0,
            "events_raw": 0,
            "event_markets_flattened": 0,
            "markets_raw": 0,
            "crypto_page_candidates": 0,
            "window_candidates": 0,
            "slug_hits": 0,
            "search_hits": 0,
            "search_result_samples": [],
            "scraped_market_samples": [],
            "source_steps": [],
        }
        if self.snapshot_file:
            raw_markets, diagnostics = self.fetch_all_raw_markets(page_size=page_size, max_pages=max_pages)
            debug["events_raw"] = diagnostics.raw_markets_loaded
            return raw_markets, debug

        window_start = (current_time - timedelta(minutes=5)).isoformat().replace("+00:00", "Z")
        window_end = (current_time + timedelta(seconds=max(preload_seconds, 30.0) + 900.0)).isoformat().replace("+00:00", "Z")
        collected: list[dict] = []
        seen_ids: set[str] = set()

        scraped_markets = self._scrape_crypto_ultra_fast_markets()
        debug["scraped_markets"] = len(scraped_markets)
        for scraped in scraped_markets[:10]:
            debug["scraped_market_samples"].append(
                {
                    "slug": scraped.slug,
                    "question": scraped.question,
                    "asset": scraped.asset,
                    "start_time": scraped.start_time.isoformat() if scraped.start_time else "",
                    "end_time": scraped.end_time.isoformat() if scraped.end_time else "",
                }
            )
        for scraped in scraped_markets:
            payload = self._safe_market_by_slug(scraped.slug)
            if not payload:
                continue
            if scraped.start_time is not None:
                payload["startDate"] = scraped.start_time.isoformat().replace("+00:00", "Z")
            if scraped.end_time is not None:
                payload["endDate"] = scraped.end_time.isoformat().replace("+00:00", "Z")
            market_id = str(payload.get("id") or "")
            if not market_id or market_id in seen_ids:
                continue
            seen_ids.add(market_id)
            collected.append(payload)
            debug["slug_hits"] += 1
            debug["source_steps"].append({"step": "crypto_scrape_slug", "slug": scraped.slug, "market_id": market_id})

        if windows:
            for window in windows:
                debug["window_candidates"] += 1
                for slug in window.slug_candidates():
                    payload = self._safe_market_by_slug(slug)
                    if not payload:
                        continue
                    market_id = str(payload.get("id") or "")
                    if not market_id or market_id in seen_ids:
                        continue
                    seen_ids.add(market_id)
                    collected.append(payload)
                    debug["slug_hits"] += 1
                    debug["source_steps"].append({"step": "slug", "slug": slug, "market_id": market_id})
                    break
                if collected:
                    continue
                for query in window.search_queries():
                    results = self._search_markets(query)
                    if not results:
                        continue
                    matched = 0
                    for item in results:
                        market_id = str(item.get("id") or "")
                        if not market_id or market_id in seen_ids:
                            continue
                        seen_ids.add(market_id)
                        collected.append(item)
                        if len(debug["search_result_samples"]) < 10:
                            debug["search_result_samples"].append(
                                {
                                    "market_id": market_id,
                                    "slug": str(item.get("slug") or ""),
                                    "question": str(item.get("question") or item.get("title") or ""),
                                    "startDate": str(item.get("startDate") or ""),
                                    "endDate": str(item.get("endDate") or ""),
                                    "tokens": str(item.get("clobTokenIds") or ""),
                                    "liquidity": float(item.get("liquidity") or 0.0),
                                }
                            )
                        matched += 1
                    if matched:
                        debug["search_hits"] += matched
                        debug["source_steps"].append({"step": "search", "query": query, "count": matched})
                        break

        for page in range(max(1, int(max_pages))):
            params = {
                "active": "true",
                "closed": "false",
                "limit": max(20, int(page_size)),
                "offset": page * max(20, int(page_size)),
                "order": "startDate",
                "ascending": "true",
                "tag_slug": "crypto",
                "start_date_min": window_start,
                "start_date_max": window_end,
                "end_date_max": window_end,
            }
            target = f"{self.gamma_api_url}/events?{urlencode(params)}"
            payload = self._http_get_json(target=target, step="gamma_events_ultra_fast")
            if not isinstance(payload, list) or not payload:
                break
            debug["events_raw"] += len(payload)
            debug["source_steps"].append({"step": "events", "count": len(payload), "url": target})
            page_added = 0
            for event in payload:
                flattened = self._extract_event_markets(event)
                debug["event_markets_flattened"] += len(flattened)
                for item in flattened:
                    market_id = str(item.get("id") or "")
                    if not market_id or market_id in seen_ids:
                        continue
                    seen_ids.add(market_id)
                    collected.append(item)
                    page_added += 1
            if len(payload) < int(page_size) or page_added == 0:
                break

        if not collected:
            raw_markets, diagnostics = self.fetch_all_raw_markets(page_size=page_size, max_pages=max_pages)
            debug["markets_raw"] = diagnostics.raw_markets_loaded
            debug["source_steps"].append({"step": "markets_full_scan", "count": diagnostics.raw_markets_loaded})
            for item in raw_markets:
                market_id = str(item.get("id") or "")
                if not market_id or market_id in seen_ids:
                    continue
                seen_ids.add(market_id)
                collected.append(item)

        if not collected:
            scraped = self._fetch_crypto_page_market_candidates()
            debug["crypto_page_candidates"] = len(scraped)
            debug["source_steps"].append({"step": "crypto_page", "count": len(scraped)})
            for item in scraped:
                market_id = str(item.get("id") or "")
                if not market_id or market_id in seen_ids:
                    continue
                seen_ids.add(market_id)
                collected.append(item)

        return collected, debug

    def _safe_market_by_slug(self, slug: str) -> dict | None:
        try:
            payload = self._http_get_json(
                target=f"{self.gamma_api_url}/markets/slug/{slug}",
                step="gamma_market_by_slug",
            )
        except PolymarketProviderError:
            return None
        return payload if isinstance(payload, dict) else None

    def _search_markets(self, query: str, limit: int = 25) -> list[dict]:
        target = f"{self.gamma_api_url}/markets?{urlencode({'limit': limit, 'active': 'true', 'closed': 'false', 'search': query})}"
        try:
            payload = self._http_get_json(target=target, step="gamma_markets_search")
        except PolymarketProviderError:
            return []
        if not isinstance(payload, list):
            return []
        lowered = query.lower()
        results: list[dict] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            haystack = f"{item.get('question', '')} {item.get('slug', '')}".lower()
            if any(token in haystack for token in lowered.split()):
                results.append(item)
        return results

    def fetch(self, limit: int | None = None) -> list[MarketSnapshot]:
        diagnostics = PolymarketFetchDiagnostics(
            data_source="sample_file" if self.use_sample else "live_polymarket_api"
        )
        requested_limit = limit or self.fetch_limit
        raw_markets = self._load_markets(
            limit=self._load_limit(requested_limit),
            diagnostics=diagnostics,
        )
        diagnostics.raw_markets_loaded = len(raw_markets)
        if not raw_markets:
            raise PolymarketProviderError(
                "sample file returned no markets" if self.use_sample else "live fetch failed: endpoint returned no markets"
            )
        snapshots: list[MarketSnapshot] = []
        for item in raw_markets:
            strategy_slice = self._strategy_slice_for_item(item)
            if strategy_slice != "IGNORE":
                diagnostics.add_candidate(strategy_slice)
            snapshot = self._to_snapshot(item, diagnostics)
            if snapshot:
                snapshots.append(snapshot)
                if strategy_slice != "IGNORE":
                    diagnostics.add_surviving(strategy_slice)
        diagnostics.markets_fetched = len(snapshots)
        self.last_diagnostics = diagnostics
        return snapshots

    def fetch_raw_markets(self, limit: int | None = None) -> tuple[list[dict], PolymarketFetchDiagnostics]:
        diagnostics = PolymarketFetchDiagnostics(
            data_source="sample_file" if self.use_sample else "live_polymarket_api"
        )
        requested_limit = limit or self.fetch_limit
        raw_markets = self._load_markets(
            limit=self._load_limit(requested_limit),
            diagnostics=diagnostics,
        )
        diagnostics.raw_markets_loaded = len(raw_markets)
        self.last_diagnostics = diagnostics
        return raw_markets, diagnostics

    def fetch_all_raw_markets(self, page_size: int = 200, max_pages: int = 12) -> tuple[list[dict], PolymarketFetchDiagnostics]:
        diagnostics = PolymarketFetchDiagnostics(
            data_source="sample_file" if self.use_sample else "live_polymarket_api"
        )
        if self.snapshot_file:
            if not self.snapshot_file.exists():
                raise PolymarketProviderError(f"sample file not found: {self.snapshot_file}")
            try:
                payload = json.loads(self.snapshot_file.read_text())
            except json.JSONDecodeError as exc:
                raise PolymarketProviderError(f"sample file parse error: {exc}") from exc
            markets = payload if isinstance(payload, list) else list(payload.get("markets", []))
            diagnostics.raw_markets_loaded = len(markets)
            self.last_diagnostics = diagnostics
            return markets, diagnostics

        all_markets: list[dict] = []
        seen_ids: set[str] = set()
        limit = max(20, int(page_size))
        for page in range(max(1, int(max_pages))):
            params = {
                "active": str(self.active_only).lower(),
                "closed": str(self.closed).lower(),
                "limit": limit,
                "offset": page * limit,
            }
            target = f"{self.gamma_api_url}/markets?{urlencode(params)}"
            payload = self._http_get_json(target=target, step="gamma_markets_full_scan")
            if not isinstance(payload, list) or not payload:
                break
            page_added = 0
            for item in payload:
                market_id = str(item.get("id") or "")
                dedupe_key = market_id or json.dumps(item, sort_keys=True)
                if dedupe_key in seen_ids:
                    continue
                seen_ids.add(dedupe_key)
                all_markets.append(item)
                page_added += 1
            if len(payload) < limit or page_added == 0:
                break
        diagnostics.raw_markets_loaded = len(all_markets)
        self.last_diagnostics = diagnostics
        return all_markets, diagnostics

    def _load_limit(self, requested_limit: int) -> int:
        if self.use_sample:
            return requested_limit
        buffered_limit = max(requested_limit, requested_limit * self.live_fetch_multiplier)
        return min(self.live_max_fetch_limit, buffered_limit)

    def _load_markets(self, limit: int, diagnostics: PolymarketFetchDiagnostics) -> list[dict]:
        if self.snapshot_file:
            if not self.snapshot_file.exists():
                raise PolymarketProviderError(f"sample file not found: {self.snapshot_file}")
            try:
                payload = json.loads(self.snapshot_file.read_text())
            except json.JSONDecodeError as exc:
                raise PolymarketProviderError(f"sample file parse error: {exc}") from exc
            markets = payload[:limit] if isinstance(payload, list) else list(payload.get("markets", []))[:limit]
            if not markets:
                raise PolymarketProviderError("sample file returned no markets")
            return markets

        params = {
            "active": str(self.active_only).lower(),
            "closed": str(self.closed).lower(),
            "limit": limit,
        }
        target = f"{self.gamma_api_url}/markets?{urlencode(params)}"
        payload = self._http_get_json(target=target, step="gamma_markets")
        if not isinstance(payload, list):
            raise PolymarketProviderError(
                f"live fetch failed: step=gamma_markets url={target} endpoint did not return a market list"
            )
        if not payload:
            raise PolymarketProviderError(
                f"live fetch failed: step=gamma_markets url={target} endpoint returned no markets"
            )
        return payload

    def _to_snapshot(self, item: dict, diagnostics: PolymarketFetchDiagnostics) -> MarketSnapshot | None:
        try:
            outcomes = _safe_json_loads(item.get("outcomes"), [])
            outcome_prices = _safe_json_loads(item.get("outcomePrices"), [])
            token_ids = _safe_json_loads(item.get("clobTokenIds"), [])
            if len(outcomes) < 2:
                diagnostics.add_filtered("filtered_invalid_outcomes")
                return None
            if len(outcome_prices) < 2:
                diagnostics.add_filtered("filtered_missing_prices")
                return None

            yes_index = self._yes_index(outcomes)
            no_index = 1 - yes_index if len(outcomes) == 2 else min(len(outcomes) - 1, yes_index + 1)
            yes_probability = self._parse_probability(outcome_prices[yes_index])
            yes_token_id = str(token_ids[yes_index]) if len(token_ids) > yes_index else ""
            no_token_id = str(token_ids[no_index]) if len(token_ids) > no_index else ""
            midpoint_probability = (
                self._fetch_midpoint(yes_token_id) if self.use_midpoint_prices and yes_token_id else None
            )
            implied_probability = midpoint_probability if midpoint_probability is not None else yes_probability
            liquidity = float(item.get("liquidity") or 0.0)
            volume = float(item.get("volume") or 0.0)
            if liquidity < self.min_liquidity:
                diagnostics.add_filtered("filtered_low_liquidity")
                return None
            if volume < self.min_volume:
                diagnostics.add_filtered("filtered_low_volume")
                return None

            spread = self._market_spread(item, yes_probability)
            question = str(item.get("question") or item.get("title") or item.get("slug") or "polymarket_market")
            timestamp = self._parse_timestamp(item.get("updatedAt") or item.get("createdAt"))
            end_date = self._parse_optional_timestamp(item.get("endDate"))
            market_type = self._market_type(item)
            market_features = self._market_features(
                item=item,
                implied_probability=implied_probability,
                last_trade_probability=yes_probability,
                liquidity=liquidity,
                volume=volume,
                end_date=end_date,
            )
            filter_reason = self._filter_reason(
                market_type=market_type,
                question=question,
                slug=str(item.get("slug") or item.get("id") or ""),
                implied_probability=implied_probability,
                spread=spread,
                market_features=market_features,
            )
            if filter_reason:
                diagnostics.add_filtered(filter_reason)
                return None
            feature_vector = self._feature_vector(
                item=item,
                spread=spread,
                liquidity=liquidity,
                volume=volume,
                market_features=market_features,
                market_probability=implied_probability,
            )
            evidence = self._evidence(item, spread, liquidity, volume, market_features)
            return MarketSnapshot(
                market_id=f"polymarket:{item.get('id')}",
                question=question,
                market_type=market_type,
                implied_probability=implied_probability,
                liquidity=max(liquidity, volume, 1.0),
                timestamp=timestamp,
                related_market_ids=[],
                evidence=evidence,
                metadata={
                    "asset": str(item.get("slug") or item.get("id")),
                    "timeframe": "event",
                    "source": "polymarket",
                    "dataset_origin": "paper_live_market",
                    "data_source": diagnostics.data_source,
                    "probability_source": "polymarket_midpoint_or_outcome_price",
                    "market_slug": item.get("slug", ""),
                    "category": market_type,
                    "yes_token_id": yes_token_id,
                    "no_token_id": no_token_id,
                    "venue_status": "closed" if item.get("closed") else "active",
                    "end_date": end_date.isoformat() if end_date else "",
                    "last_trade_probability": yes_probability,
                    "spread_estimate": spread,
                    "market_features": asdict(market_features),
                    "feature_vector": feature_vector,
                    "raw_payload": item,
                },
            )
        except (TypeError, ValueError, KeyError) as exc:
            diagnostics.add_filtered("filtered_parse_error")
            diagnostics.errors.append(f"market_id={item.get('id', 'unknown')} parse_error={exc}")
            return None

    def _fetch_midpoint(self, token_id: str) -> float | None:
        target = f"{self.clob_api_url}/midpoint?token_id={token_id}"
        try:
            payload = self._http_get_json(target=target, step="clob_midpoint")
        except PolymarketProviderError as exc:
            self.last_diagnostics.errors.append(str(exc))
            return None
        midpoint = payload.get("mid") or payload.get("midpoint") or payload.get("mid_price")
        if midpoint is None:
            self.last_diagnostics.errors.append(
                f"step=clob_midpoint url={target} missing_midpoint_field"
            )
            return None
        try:
            return self._parse_probability(midpoint)
        except (TypeError, ValueError):
            self.last_diagnostics.errors.append(
                f"step=clob_midpoint url={target} invalid_midpoint_value={midpoint}"
            )
            return None

    def _http_get_json(self, target: str, step: str) -> Any:
        request = Request(target, headers=self.request_headers, method="GET")
        try:
            with urlopen(request, timeout=15) as response:
                body = response.read().decode("utf-8")
                if not body.strip():
                    raise PolymarketProviderError(
                        f"live fetch failed: step={step} url={target} status_code={getattr(response, 'status', 'unknown')} empty_body"
                    )
                try:
                    return json.loads(body)
                except json.JSONDecodeError as exc:
                    snippet = body[:240].replace("\n", " ")
                    raise PolymarketProviderError(
                        f"live fetch failed: step={step} url={target} parse_error={exc} body_excerpt={snippet}"
                    ) from exc
        except HTTPError as exc:
            try:
                body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                body = ""
            snippet = body[:240].replace("\n", " ") if body else ""
            raise PolymarketProviderError(
                f"live fetch failed: step={step} url={target} status_code={exc.code} body_excerpt={snippet or '<empty>'}"
            ) from exc
        except URLError as exc:
            raise PolymarketProviderError(
                f"live fetch failed: step={step} url={target} network_error={exc.reason}"
            ) from exc
        except PolymarketProviderError:
            raise
        except Exception as exc:
            raise PolymarketProviderError(
                f"live fetch failed: step={step} url={target} unexpected_error={exc}"
            ) from exc

    def _http_get_text(self, target: str, step: str) -> str:
        request = Request(target, headers=self.request_headers, method="GET")
        try:
            with urlopen(request, timeout=15) as response:
                body = response.read().decode("utf-8", errors="replace")
                if not body.strip():
                    raise PolymarketProviderError(
                        f"live fetch failed: step={step} url={target} status_code={getattr(response, 'status', 'unknown')} empty_body"
                    )
                return body
        except HTTPError as exc:
            try:
                body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                body = ""
            snippet = body[:240].replace("\n", " ") if body else ""
            raise PolymarketProviderError(
                f"live fetch failed: step={step} url={target} status_code={exc.code} body_excerpt={snippet or '<empty>'}"
            ) from exc
        except URLError as exc:
            raise PolymarketProviderError(
                f"live fetch failed: step={step} url={target} network_error={exc.reason}"
            ) from exc

    @staticmethod
    def _extract_event_markets(event: dict) -> list[dict]:
        markets = event.get("markets") or event.get("series") or []
        if isinstance(markets, list):
            return [item for item in markets if isinstance(item, dict)]
        return []

    def _fetch_crypto_page_market_candidates(self) -> list[dict]:
        try:
            body = self._http_get_text("https://polymarket.com/crypto", step="crypto_page_html")
        except PolymarketProviderError:
            return []
        ids = set(re.findall(r'"id":"?([0-9]+)"?', body))
        candidates: list[dict] = []
        for market_id in ids:
            try:
                payload = self._http_get_json(
                    target=f"{self.gamma_api_url}/markets/{market_id}",
                    step="gamma_market_by_id",
                )
            except PolymarketProviderError:
                continue
            if isinstance(payload, dict):
                candidates.append(payload)
        return candidates

    def _scrape_crypto_ultra_fast_markets(self):
        try:
            return self.crypto_page_scraper.scrape()
        except Exception:
            return []

    @staticmethod
    def _yes_index(outcomes: list[Any]) -> int:
        lowered = [str(value).strip().lower() for value in outcomes]
        if "yes" in lowered:
            return lowered.index("yes")
        return 0

    @staticmethod
    def _parse_probability(value: Any) -> float:
        parsed = float(value)
        return max(0.01, min(0.99, parsed))

    @staticmethod
    def _parse_timestamp(value: Any) -> datetime:
        if not value:
            return datetime.now(UTC)
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC)

    @classmethod
    def _parse_optional_timestamp(cls, value: Any) -> datetime | None:
        if not value:
            return None
        return cls._parse_timestamp(value)

    @staticmethod
    def _market_type(item: dict) -> str:
        category = str(item.get("category") or item.get("subcategory") or "").lower()
        if "weather" in category or "temperature" in category or "forecast" in category:
            return "weather"
        if "election" in category or "politic" in category:
            return "election"
        if "policy" in category or "law" in category or "court" in category:
            return "policy"
        if "crypto" in category or "bitcoin" in category or "ethereum" in category:
            return "crypto"
        return "macro"

    @staticmethod
    def _market_spread(item: dict, price_probability: float) -> float:
        best_bid = item.get("bestBid")
        best_ask = item.get("bestAsk")
        if best_bid is None or best_ask is None:
            return abs(0.5 - price_probability) * 0.1
        return max(0.0, float(best_ask) - float(best_bid))

    @staticmethod
    def _market_features(
        item: dict,
        implied_probability: float,
        last_trade_probability: float,
        liquidity: float,
        volume: float,
        end_date: datetime | None,
    ) -> MarketFeatures:
        now = datetime.now(UTC)
        if end_date:
            time_to_resolution = max(0.0, (end_date - now).total_seconds() / 3600.0)
        else:
            time_to_resolution = 24.0 * 30.0
        return MarketFeatures(
            liquidity=liquidity,
            volume=volume,
            time_to_resolution=time_to_resolution,
            category=PolymarketPaperMarketDataProvider._market_type(item),
            price_deviation=implied_probability - last_trade_probability,
        )

    @staticmethod
    def _feature_vector(
        item: dict,
        spread: float,
        liquidity: float,
        volume: float,
        market_features: MarketFeatures,
        market_probability: float,
    ) -> dict:
        regime_quality = 0.40
        if liquidity > 5000:
            regime_quality += 0.12
        if volume > 10000:
            regime_quality += 0.10
        if spread < 0.04:
            regime_quality += 0.08
        else:
            regime_quality -= min(0.12, spread)
        regime_quality = max(0.10, min(0.90, regime_quality))
        liquidity_score = max(0.05, min(0.95, min(1.0, liquidity / 20000.0)))
        volatility_score = max(0.05, min(0.95, 1.0 - min(1.0, spread / 0.20)))
        time_decay = max(0.0, min(1.0, market_features.time_to_resolution / (24.0 * 30.0)))
        return {
            "regime": "neutral",
            "regime_quality": regime_quality,
            "normalized_return_5": 0.0,
            "breakout_strength_20": 0.0,
            "rsi_14": 50.0,
            "ema_distance_long": 0.0,
            "ema_slope_short_5": 0.0,
            "trend_persistence_10": 0.0,
            "wick_imbalance": 0.0,
            "candle_body_ratio": 0.5,
            "relative_volume_20": max(0.5, min(3.0, volume / max(liquidity, 1.0))),
            "rolling_volatility_10": spread,
            "local_drawdown_20": 0.0,
            "liquidity": liquidity,
            "volume": volume,
            "time_to_resolution_hours": market_features.time_to_resolution,
            "category": market_features.category,
            "price_deviation": market_features.price_deviation,
            "market_probability": market_probability,
            "liquidity_score": liquidity_score,
            "volatility_score": volatility_score,
            "time_decay_factor": time_decay,
        }

    @staticmethod
    def _evidence(
        item: dict,
        spread: float,
        liquidity: float,
        volume: float,
        market_features: MarketFeatures,
    ) -> list[Evidence]:
        evidence: list[Evidence] = []
        if item.get("resolutionSource"):
            evidence.append(Evidence("trustworthy_source", 0.65))
        else:
            evidence.append(Evidence("weak_source", 0.55))
        if liquidity > 5000 or volume > 10000:
            evidence.append(Evidence("volume_confirmation", 0.60))
        if spread > 0.08:
            evidence.append(Evidence("contradictory_signal", 0.65))
        if market_features.price_deviation > 0.015:
            evidence.append(Evidence("trend_up_strong", min(0.85, market_features.price_deviation * 20)))
        elif market_features.price_deviation < -0.015:
            evidence.append(Evidence("trend_down_strong", min(0.85, abs(market_features.price_deviation) * 20)))
        return evidence

    def _filter_reason(
        self,
        market_type: str,
        question: str,
        slug: str,
        implied_probability: float,
        spread: float,
        market_features: MarketFeatures,
    ) -> str | None:
        if implied_probability < self.min_price:
            return "filtered_price_too_low"
        if implied_probability > self.max_price:
            return "filtered_price_too_high"
        if spread > self.max_spread:
            return "filtered_bad_spread"
        if not self._within_time_window(question, slug, market_features.time_to_resolution):
            return "filtered_too_close_to_resolution"
        if market_features.time_to_resolution > self._max_hours_for_market(question, slug):
            return "filtered_too_far_from_resolution"
        normalized_type = market_type.lower()
        if self.allowed_categories and normalized_type not in self.allowed_categories:
            return "filtered_category_not_allowed"
        if normalized_type in self.blocked_categories:
            return "filtered_blocked_category"
        lowered_question = question.lower()
        if any(keyword in lowered_question for keyword in self.blocked_question_keywords):
            return "filtered_blocked_keyword"
        return None

    def _strategy_slice_for_item(self, item: dict) -> str:
        question = str(item.get("question") or item.get("title") or item.get("slug") or "")
        slug = str(item.get("slug") or item.get("id") or "")
        end_date = self._parse_optional_timestamp(item.get("endDate"))
        time_to_resolution_hours = self.max_hours_to_resolution if end_date is None else max(
            0.0,
            (end_date - datetime.now(UTC)).total_seconds() / 3600.0,
        )
        haystack = f"{question} {slug}"
        if self._matches_keywords(haystack, self.weather_keywords):
            if time_to_resolution_hours <= self.weather_max_time_to_resolution_hours:
                return "WEATHER"
        if self._matches_keywords(haystack, self.btc_fast_keywords) and self._matches_keywords(haystack, self.btc_fast_horizon_keywords):
            if time_to_resolution_hours <= self.btc_fast_max_time_to_resolution_hours:
                return "BTC_FAST"
        return "IGNORE"

    def _within_time_window(self, question: str, slug: str, time_to_resolution_hours: float) -> bool:
        min_hours = self.min_hours_to_resolution
        haystack = f"{question} {slug}".lower()
        if self._matches_keywords(haystack, self.btc_fast_keywords) and self._matches_keywords(haystack, self.btc_fast_horizon_keywords):
            min_hours = 0.0
        return time_to_resolution_hours >= min_hours

    def _max_hours_for_market(self, question: str, slug: str) -> float:
        haystack = f"{question} {slug}".lower()
        if self._matches_keywords(haystack, self.btc_fast_keywords) and self._matches_keywords(haystack, self.btc_fast_horizon_keywords):
            return self.btc_fast_max_time_to_resolution_hours
        if self._matches_keywords(haystack, self.weather_keywords):
            return self.weather_max_time_to_resolution_hours
        return self.max_hours_to_resolution

    @staticmethod
    def _matches_keywords(haystack: str, keywords: list[str]) -> bool:
        haystack_tokens = re.findall(r"[a-z0-9]+", haystack.lower())
        if not haystack_tokens:
            return False
        for keyword in keywords:
            keyword_tokens = re.findall(r"[a-z0-9]+", keyword.lower())
            if not keyword_tokens:
                continue
            width = len(keyword_tokens)
            for index in range(len(haystack_tokens) - width + 1):
                if haystack_tokens[index:index + width] == keyword_tokens:
                    return True
        return False
