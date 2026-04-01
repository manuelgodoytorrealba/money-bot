from __future__ import annotations

from dataclasses import dataclass

from prediction_market_bot.services.historical_event_analyzer import HistoricalEventStats
from prediction_market_bot.services.latency_state import LatencySnapshot
from prediction_market_bot.services.macro_signal import MacroSignal
from prediction_market_bot.services.market_regime import MarketRegimeAssessment


@dataclass(slots=True)
class MarketContextAssessment:
    state: str
    context_score: float
    volatility_score: float
    volume_score: float
    correlation_score: float
    macro_score: float
    historical_score: float
    reason: str


class MarketContextEngine:
    def __init__(self, settings: dict) -> None:
        cfg = settings.get("momentum_scalping", {})
        self.active_threshold = float(cfg.get("context_active_threshold", 0.38))
        self.high_threshold = float(cfg.get("context_high_threshold", 0.70))
        self.high_opportunity_profit_potential = float(cfg.get("context_high_profit_potential", 0.0012))

    def evaluate(
        self,
        asset: str,
        snapshot: LatencySnapshot,
        regime: MarketRegimeAssessment,
        historical: HistoricalEventStats,
        macro_signal: MacroSignal,
        correlation_score: float,
    ) -> MarketContextAssessment:
        volatility_score = min(1.0, snapshot.volatility / 0.0015) if snapshot.volatility > 0 else 0.0
        volume_score = min(1.0, regime.volume_spike / 2.0)
        macro_score = min(1.0, macro_signal.confidence)
        historical_score = min(
            1.0,
            (0.35 * min(1.0, historical.event_frequency / 3.0))
            + (0.35 * historical.continuation_probability)
            + (0.30 * min(1.0, historical.avg_profit_potential / 0.003)),
        )
        trend_score = min(1.0, regime.trend_strength)
        context_score = (
            (0.20 * volatility_score)
            + (0.20 * volume_score)
            + (0.20 * trend_score)
            + (0.15 * macro_score)
            + (0.15 * historical_score)
            + (0.10 * min(1.0, correlation_score))
        )
        if regime.regime == "LOW_ACTIVITY" and context_score < self.active_threshold:
            return MarketContextAssessment(
                state="DEAD",
                context_score=context_score,
                volatility_score=volatility_score,
                volume_score=volume_score,
                correlation_score=correlation_score,
                macro_score=macro_score,
                historical_score=historical_score,
                reason=f"{asset}:low_activity",
            )
        if (
            context_score >= self.high_threshold
            and regime.regime in {"BREAKOUT", "TRENDING", "ACTIVATING"}
            and historical.avg_profit_potential >= self.high_opportunity_profit_potential
        ):
            state = "HIGH_OPPORTUNITY"
            reason = f"{asset}:breakout_context"
        elif context_score >= self.active_threshold:
            state = "ACTIVE"
            reason = f"{asset}:active_context"
        else:
            state = "DEAD"
            reason = f"{asset}:weak_context"
        return MarketContextAssessment(
            state=state,
            context_score=context_score,
            volatility_score=volatility_score,
            volume_score=volume_score,
            correlation_score=correlation_score,
            macro_score=macro_score,
            historical_score=historical_score,
            reason=reason,
        )
