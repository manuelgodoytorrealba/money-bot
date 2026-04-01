from __future__ import annotations

import math
import re
from dataclasses import dataclass

from prediction_market_bot.models.core import MarketSnapshot
from prediction_market_bot.services.latency_state import LatencySnapshot


def sigmoid(value: float) -> float:
    value = max(-60.0, min(60.0, value))
    return 1.0 / (1.0 + math.exp(-value))


@dataclass(slots=True)
class ParsedLatencyMarket:
    strike: float
    horizon_minutes: int
    direction: str


@dataclass(slots=True)
class LatencySignal:
    market_id: str
    question: str
    strike: float
    horizon_minutes: int
    spot_price: float
    best_bid: float
    best_ask: float
    market_probability: float
    p_ext: float
    edge_latency: float
    volatility: float
    momentum: float
    score: float


class LatencySignalService:
    STRIKE_PATTERN = re.compile(r"\b(?:above|over|below|under|reach|hit)\s*\$?\s*([\d,]+(?:\.\d+)?)", re.IGNORECASE)
    HORIZON_PATTERN = re.compile(r"\bnext\s+(\d+)\s*(minute|minutes|mins|min|m)\b", re.IGNORECASE)
    QUESTION_HORIZON_PATTERN = re.compile(r"\b(?:in|within)\s+(\d+)\s*(minute|minutes|mins|min|m)\b", re.IGNORECASE)
    BARE_HORIZON_PATTERN = re.compile(r"\b(\d+)\s*(minute|minutes|mins|min|m)\b", re.IGNORECASE)
    SLUG_HORIZON_PATTERN = re.compile(r"\b(\d+)[-_]?(minute|minutes|mins|min|m)\b", re.IGNORECASE)
    UP_DOWN_PATTERN = re.compile(r"\bup\s+or\s+down\b", re.IGNORECASE)

    def parse_market(self, snapshot: MarketSnapshot) -> ParsedLatencyMarket | None:
        parsed, _ = self.parse_market_debug(snapshot)
        return parsed

    def parse_market_debug(self, snapshot: MarketSnapshot) -> tuple[ParsedLatencyMarket | None, str]:
        text = snapshot.question
        strike_match = self.STRIKE_PATTERN.search(text)
        direction_match = re.search(r"\b(above|over|below|under|reach|hit)\b", text, re.IGNORECASE)
        horizon_match = (
            self.HORIZON_PATTERN.search(text)
            or self.QUESTION_HORIZON_PATTERN.search(text)
            or self.BARE_HORIZON_PATTERN.search(text)
            or self.SLUG_HORIZON_PATTERN.search(
            str(snapshot.metadata.get("market_slug", snapshot.metadata.get("asset", "")))
            )
        )
        if not horizon_match:
            return None, "regex_mismatch: missing horizon token (minutes/min/mins/within/next)"
        horizon_minutes = int(horizon_match.group(1))
        if strike_match and direction_match:
            direction_token = direction_match.group(1).lower()
            direction = "below" if direction_token in {"below", "under"} else "above"
            strike = float(strike_match.group(1).replace(",", ""))
            return ParsedLatencyMarket(strike=strike, horizon_minutes=horizon_minutes, direction=direction), "ok"
        if self.UP_DOWN_PATTERN.search(text):
            return ParsedLatencyMarket(strike=0.0, horizon_minutes=horizon_minutes, direction="up_down"), "ok"
        return None, "regex_mismatch: missing strike trigger (above/below/reach/hit) or up/down format"

    def evaluate(self, snapshot: MarketSnapshot, latency_snapshot: LatencySnapshot) -> LatencySignal | None:
        parsed = self.parse_market(snapshot)
        if parsed is None:
            return None
        if latency_snapshot.price <= 0:
            return None
        p_above, score = self.external_probability(
            spot_price=latency_snapshot.price,
            strike=parsed.strike,
            horizon_minutes=parsed.horizon_minutes,
            volatility=max(latency_snapshot.volatility, 0.0),
            momentum=latency_snapshot.momentum,
        )
        p_ext = p_above if parsed.direction == "above" else (1.0 - p_above)
        edge_latency = p_ext - snapshot.implied_probability
        return LatencySignal(
            market_id=snapshot.market_id,
            question=snapshot.question,
            strike=parsed.strike,
            horizon_minutes=parsed.horizon_minutes,
            spot_price=latency_snapshot.price,
            best_bid=latency_snapshot.best_bid,
            best_ask=latency_snapshot.best_ask,
            market_probability=snapshot.implied_probability,
            p_ext=p_ext,
            edge_latency=edge_latency,
            volatility=latency_snapshot.volatility,
            momentum=latency_snapshot.momentum,
            score=score,
        )

    @staticmethod
    def external_probability(
        spot_price: float,
        strike: float,
        horizon_minutes: int,
        volatility: float,
        momentum: float,
    ) -> tuple[float, float]:
        distance = (spot_price - strike) / max(spot_price, 1e-9) if strike > 0 else 0.0
        volatility_floor = 0.0005
        normalized_distance = distance / (max(volatility, volatility_floor) * max(math.sqrt(max(horizon_minutes, 1) / 5.0), 1.0))
        normalized_momentum = momentum / max(volatility, volatility_floor)
        score = (1.35 * normalized_distance) + (0.35 * normalized_momentum)
        return max(0.01, min(0.99, sigmoid(score))), score
