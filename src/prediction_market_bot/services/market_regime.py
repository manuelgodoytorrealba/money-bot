from __future__ import annotations

from dataclasses import dataclass

from prediction_market_bot.services.momentum_signal import MomentumSignal
from prediction_market_bot.services.latency_state import LatencySnapshot


@dataclass(slots=True)
class MarketRegimeAssessment:
    regime: str
    volatility_1m: float
    volume_spike: float
    price_range: float
    trend_strength: float
    asset_score: float
    sudden_volume_spike: bool
    sudden_volatility_increase: bool
    breakout_range_expansion: bool


class MarketRegimeService:
    def __init__(self, settings: dict) -> None:
        cfg = settings.get("momentum_scalping", {})
        self.low_volatility = float(cfg.get("regime_low_volatility", 0.00035))
        self.low_volume_spike = float(cfg.get("regime_low_volume_spike", 0.35))
        self.trending_velocity = float(cfg.get("regime_trending_velocity", 0.0003))
        self.breakout_volume_spike = float(cfg.get("regime_breakout_volume_spike", 1.2))
        self.breakout_price_range = float(cfg.get("regime_breakout_price_range", 0.0012))

    def evaluate(
        self,
        snapshot: LatencySnapshot,
        liquidity_size: float,
        momentum_signal: MomentumSignal,
    ) -> MarketRegimeAssessment:
        volatility_1m = max(0.0, snapshot.volatility)
        observed_activity = snapshot.sample_rate_5s / max(snapshot.sample_rate_30s / 6.0, 1e-6)
        liquidity_activity = liquidity_size / 250.0 if liquidity_size > 0 else 0.0
        volume_spike = min(3.0, max(observed_activity, liquidity_activity))
        price_range = max(abs(snapshot.velocity_5s), abs(snapshot.velocity_30s))
        trend_strength = momentum_signal.momentum_strength
        sudden_volume_spike = volume_spike >= self.breakout_volume_spike
        sudden_volatility_increase = volatility_1m >= (self.low_volatility * 2.0)
        breakout_range_expansion = price_range >= self.breakout_price_range
        asset_score = (0.4 * volatility_1m) + (0.3 * volume_spike) + (0.3 * trend_strength)

        if volatility_1m <= self.low_volatility and volume_spike <= self.low_volume_spike:
            regime = "LOW_ACTIVITY"
        elif sudden_volume_spike and breakout_range_expansion:
            regime = "BREAKOUT"
        elif max(momentum_signal.velocity_1s, momentum_signal.velocity_5s) >= self.trending_velocity and trend_strength >= 0.25:
            regime = "TRENDING"
        else:
            regime = "LOW_ACTIVITY"

        return MarketRegimeAssessment(
            regime=regime,
            volatility_1m=volatility_1m,
            volume_spike=volume_spike,
            price_range=price_range,
            trend_strength=trend_strength,
            asset_score=asset_score,
            sudden_volume_spike=sudden_volume_spike,
            sudden_volatility_increase=sudden_volatility_increase,
            breakout_range_expansion=breakout_range_expansion,
        )
