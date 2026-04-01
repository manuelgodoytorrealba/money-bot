from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from prediction_market_bot.models.core import MarketSnapshot
from prediction_market_bot.services.latency_signal import LatencySignalService, ParsedLatencyMarket


@dataclass(slots=True)
class AdaptiveMarketCandidate:
    market_id: str
    question: str
    asset_symbol: str
    universe_bucket: str
    parsed: ParsedLatencyMarket
    seconds_to_start: float
    time_to_resolution_seconds: float
    yes_token_id: str
    no_token_id: str
    liquidity: float
    external_reference_available: bool
    time_sensitivity_score: float
    price_reactivity_score: float
    latency_exploitability_score: float
    selection_score: float
    selection_reason: str
    snapshot: MarketSnapshot


class AdaptiveMarketSelector:
    def __init__(self, settings: dict) -> None:
        self.settings = settings
        self.parser = LatencySignalService()
        cfg = settings.get("latency_hft", {})
        self.ultra_fast_only = bool(cfg.get("ultra_fast_only", True))

    def select(self, snapshots: list[MarketSnapshot], preferred_assets: list[str] | None = None) -> tuple[list[AdaptiveMarketCandidate], dict]:
        preferred = preferred_assets or ["BTC", "ETH"]
        stats = {
            "parseable_markets": 0,
            "ultra_fast": 0,
            "short_term": 0,
            "mid_term": 0,
            "event_driven": 0,
            "external_reference_available": 0,
            "selected_candidates": 0,
            "ultra_fast_candidates": 0,
            "non_ultra_fast_rejected": 0,
            "non_price_binary_rejected": 0,
        }
        candidates: list[AdaptiveMarketCandidate] = []
        for snapshot in snapshots:
            parsed, _ = self.parser.parse_market_debug(snapshot)
            if parsed is None:
                continue
            stats["parseable_markets"] += 1
            asset_symbol = self._asset_from_text(f"{snapshot.question} {snapshot.metadata.get('market_slug', '')}")
            if asset_symbol is None:
                continue
            end_date_raw = str(snapshot.metadata.get("end_date", "")).strip()
            start_date_raw = str(snapshot.metadata.get("start_date", "")).strip()
            if not end_date_raw:
                continue
            end_date = datetime.fromisoformat(end_date_raw.replace("Z", "+00:00")).astimezone(UTC)
            start_date = (
                datetime.fromisoformat(start_date_raw.replace("Z", "+00:00")).astimezone(UTC)
                if start_date_raw
                else snapshot.timestamp.astimezone(UTC)
            )
            seconds_to_start = (start_date - datetime.now(UTC)).total_seconds()
            time_to_resolution_seconds = max(0.0, (end_date - datetime.now(UTC)).total_seconds())
            universe_bucket = self._bucket(time_to_resolution_seconds)
            stats[universe_bucket.lower()] += 1
            external_reference_available = asset_symbol in {"BTC", "ETH"}
            if external_reference_available:
                stats["external_reference_available"] += 1
            if self.ultra_fast_only:
                if not self.is_ultra_fast_market(snapshot, parsed, asset_symbol, seconds_to_start, time_to_resolution_seconds):
                    if universe_bucket != "ULTRA_FAST":
                        stats["non_ultra_fast_rejected"] += 1
                    else:
                        stats["non_price_binary_rejected"] += 1
                    continue
                stats["ultra_fast_candidates"] += 1
            time_sensitivity_score = self._time_sensitivity_score(time_to_resolution_seconds)
            price_reactivity_score = self._price_reactivity_score(asset_symbol, parsed.horizon_minutes)
            latency_exploitability_score = (
                (0.45 * time_sensitivity_score)
                + (0.35 * price_reactivity_score)
                + (0.20 * (1.0 if external_reference_available else 0.0))
            )
            liquidity = float(snapshot.liquidity or 0.0)
            liquidity_score = max(0.0, min(1.0, liquidity / 50000.0))
            preferred_bonus = 0.15 if asset_symbol in preferred else 0.0
            selection_score = latency_exploitability_score + (0.10 * liquidity_score) + preferred_bonus
            if not external_reference_available:
                continue
            candidates.append(
                AdaptiveMarketCandidate(
                    market_id=snapshot.market_id,
                    question=snapshot.question,
                    asset_symbol=asset_symbol,
                    universe_bucket=universe_bucket,
                    parsed=parsed,
                    seconds_to_start=seconds_to_start,
                    time_to_resolution_seconds=time_to_resolution_seconds,
                    yes_token_id=str(snapshot.metadata.get("yes_token_id", "")).strip(),
                    no_token_id=str(snapshot.metadata.get("no_token_id", "")).strip(),
                    liquidity=liquidity,
                    external_reference_available=external_reference_available,
                    time_sensitivity_score=time_sensitivity_score,
                    price_reactivity_score=price_reactivity_score,
                    latency_exploitability_score=latency_exploitability_score,
                    selection_score=selection_score,
                    selection_reason=f"{asset_symbol}:{universe_bucket.lower()}",
                    snapshot=snapshot,
                )
            )
        candidates.sort(key=lambda item: item.selection_score, reverse=True)
        stats["selected_candidates"] = len(candidates)
        return candidates, stats

    @staticmethod
    def is_ultra_fast_market(
        snapshot: MarketSnapshot,
        parsed: ParsedLatencyMarket,
        asset_symbol: str,
        seconds_to_start: float,
        time_to_resolution_seconds: float,
    ) -> bool:
        if asset_symbol not in {"BTC", "ETH"}:
            return False
        if parsed.horizon_minutes not in {5, 15}:
            return False
        if time_to_resolution_seconds <= 0 or time_to_resolution_seconds > 900.0:
            return False
        if seconds_to_start > 30.0:
            return False
        question = str(snapshot.question or "").lower()
        slug = str(snapshot.metadata.get("market_slug", "")).lower()
        market_type = str(snapshot.market_type or "").lower()
        text = f"{question} {slug} {market_type}"
        has_up_down = "up or down" in text or ("up" in text and "down" in text)
        has_minutes = "minutes" in text or "minute" in text or "5m" in text or "15m" in text
        has_price_reference = asset_symbol.lower() in text and (
            "price" in text
            or "up or down" in text
            or "chainlink" in text
            or "above" in text
            or "below" in text
        )
        has_binary_tokens = bool(str(snapshot.metadata.get("yes_token_id", "")).strip()) and bool(str(snapshot.metadata.get("no_token_id", "")).strip())
        return has_up_down and has_minutes and has_price_reference and has_binary_tokens

    @staticmethod
    def _asset_from_text(haystack: str) -> str | None:
        lowered = haystack.lower()
        if "btc" in lowered or "bitcoin" in lowered:
            return "BTC"
        if "eth" in lowered or "ethereum" in lowered:
            return "ETH"
        if any(token in lowered for token in ("gold", "xau", "ounce of gold")):
            return "GOLD"
        if any(token in lowered for token in ("oil", "wti", "brent", "crude")):
            return "OIL"
        return None

    @staticmethod
    def _bucket(time_to_resolution_seconds: float) -> str:
        if time_to_resolution_seconds <= 900.0:
            return "ULTRA_FAST"
        if time_to_resolution_seconds <= 21600.0:
            return "SHORT_TERM"
        if time_to_resolution_seconds <= 259200.0:
            return "MID_TERM"
        return "EVENT_DRIVEN"

    @staticmethod
    def _time_sensitivity_score(time_to_resolution_seconds: float) -> float:
        if time_to_resolution_seconds <= 900.0:
            return 1.0
        if time_to_resolution_seconds <= 21600.0:
            return 0.75
        if time_to_resolution_seconds <= 259200.0:
            return 0.40
        return 0.15

    @staticmethod
    def _price_reactivity_score(asset_symbol: str, horizon_minutes: int) -> float:
        asset_base = {"BTC": 1.0, "ETH": 0.9}.get(asset_symbol, 0.35)
        horizon_bonus = 1.0 if horizon_minutes <= 15 else 0.7 if horizon_minutes <= 240 else 0.35
        return max(0.0, min(1.0, 0.65 * asset_base + 0.35 * horizon_bonus))
