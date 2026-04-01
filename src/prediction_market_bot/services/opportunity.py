from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from uuid import uuid4

from prediction_market_bot.models.core import MarketSnapshot, OpportunityAssessment, SignalEvaluation


@dataclass(slots=True)
class SliceOpportunityState:
    opportunity_id: str = ""
    streak_length: int = 0
    entries_count: int = 0
    cooldown_bars_remaining: int = 0
    last_regime: str = "neutral"
    last_direction: int = 0
    max_model_probability: float = 0.5
    trailing_stop_probability: float = 0.5
    recent_edges: deque[float] = field(default_factory=lambda: deque(maxlen=6))
    recent_confidences: deque[float] = field(default_factory=lambda: deque(maxlen=6))
    recent_signal_quality: deque[float] = field(default_factory=lambda: deque(maxlen=6))
    recent_pnls: deque[float] = field(default_factory=lambda: deque(maxlen=10))
    active: bool = False


class OpportunityManager:
    def __init__(self, settings: dict) -> None:
        training = settings.get("training", {})
        self.states: dict[str, SliceOpportunityState] = {}
        self.trailing_probability_buffer = float(training.get("trailing_probability_buffer", 0.05))
        self.reentry_cooldown_bars = int(training.get("reentry_cooldown_bars", 3))
        self.max_pyramid_levels = int(training.get("max_pyramid_levels", 3))

    def assess(self, snapshot: MarketSnapshot, signal: SignalEvaluation) -> OpportunityAssessment:
        asset = str(snapshot.metadata.get("asset", snapshot.market_id))
        timeframe = str(snapshot.metadata.get("timeframe", "unknown"))
        slice_key = f"{asset}:{timeframe}"
        state = self.states.setdefault(slice_key, SliceOpportunityState())
        direction = 1 if (signal.model_probability - snapshot.implied_probability) > 0 else -1
        same_direction = direction == state.last_direction
        same_regime = signal.regime == state.last_regime
        if same_direction and state.last_direction != 0:
            streak_length = state.streak_length + 1
        else:
            streak_length = 1
            state.entries_count = 0
            if direction != state.last_direction:
                state.opportunity_id = uuid4().hex[:10]
        if not state.opportunity_id:
            state.opportunity_id = uuid4().hex[:10]

        consistency = 0.35
        consistency += 0.20 if same_direction else 0.0
        consistency += 0.15 if same_regime else 0.0
        consistency += min(0.10, len(signal.signal_labels) * 0.02)
        consistency += min(0.15, signal.signal_quality_score * 0.15)
        consistency = max(0.05, min(0.95, consistency))
        persistence = max(0.10, min(1.0, streak_length / 5.0))
        average_edge = (
            sum(state.recent_edges) / len(state.recent_edges)
            if state.recent_edges else 0.0
        )
        edge_persistence = max(
            0.05,
            min(0.95, 0.40 + (0.80 * max(0.0, average_edge)) + (0.15 * persistence)),
        )
        regime_confidence = max(
            0.05,
            min(
                0.95,
                (0.70 * float(snapshot.metadata.get("feature_vector", {}).get("regime_quality", 0.45)))
                + (0.30 * consistency),
            ),
        )
        cluster_score = max(
            0.05,
            min(
                0.99,
                (0.30 * persistence)
                + (0.25 * consistency)
                + (0.20 * regime_confidence)
                + (0.15 * edge_persistence)
                + (0.10 * signal.confidence_score),
            ),
        )
        high_quality_zone = (
            cluster_score >= 0.72
            and persistence >= 0.40
            and consistency >= 0.58
            and signal.signal_quality_score >= 0.55
        )

        trailing_trigger = False
        rationale = "opportunity_normal"
        if state.active and signal.model_probability < (state.max_model_probability - self.trailing_probability_buffer):
            trailing_trigger = True
            rationale = "trailing_probability_break"
        if state.active and signal.confidence_score < max(0.30, state.trailing_stop_probability - 0.12):
            trailing_trigger = True
            rationale = "trailing_confidence_break"
        if state.active and same_direction and signal.regime == "high_volatility" and signal.signal_quality_score < 0.55:
            trailing_trigger = True
            rationale = "regime_degradation"

        if trailing_trigger:
            state.active = False
            state.cooldown_bars_remaining = self.reentry_cooldown_bars

        cooldown_active = state.cooldown_bars_remaining > 0
        reentry_allowed = (not cooldown_active) or high_quality_zone
        scale_factor = 1.0
        reduce_factor = 1.0
        if high_quality_zone and state.entries_count < self.max_pyramid_levels:
            scale_factor = 1.15 + min(0.60, cluster_score - 0.70)
            if streak_length >= 4:
                scale_factor += 0.15
            rationale = "scale_in_high_quality_cluster"
        if not reentry_allowed:
            reduce_factor = 0.0
            rationale = "cooldown_after_degradation"
        elif cluster_score < 0.50 or signal.signal_quality_score < 0.45:
            reduce_factor = 0.45
            rationale = "weak_cluster_reduce"
        elif signal.regime == "high_volatility":
            reduce_factor = 0.65
            rationale = "high_volatility_reduce"

        state.last_direction = direction
        state.last_regime = signal.regime
        state.streak_length = streak_length
        state.recent_edges.append(signal.model_probability - snapshot.implied_probability)
        state.recent_confidences.append(signal.confidence_score)
        state.recent_signal_quality.append(signal.signal_quality_score)
        if state.cooldown_bars_remaining > 0 and not high_quality_zone:
            state.cooldown_bars_remaining -= 1

        return OpportunityAssessment(
            opportunity_id=state.opportunity_id,
            slice_key=slice_key,
            direction=direction,
            persistence_score=persistence,
            signal_consistency_score=consistency,
            regime_confidence=regime_confidence,
            edge_persistence_score=edge_persistence,
            cluster_score=cluster_score,
            scale_factor=max(1.0, scale_factor),
            reduce_factor=max(0.0, min(1.0, reduce_factor)),
            high_quality_zone=high_quality_zone,
            reentry_allowed=reentry_allowed,
            trailing_exit_triggered=trailing_trigger,
            cooldown_active=cooldown_active,
            rationale=rationale,
        )

    def register_entry(self, slice_key: str, model_probability: float, confidence_score: float) -> None:
        state = self.states.setdefault(slice_key, SliceOpportunityState())
        state.active = True
        state.entries_count += 1
        state.max_model_probability = max(state.max_model_probability, model_probability)
        state.trailing_stop_probability = max(state.trailing_stop_probability, confidence_score)

    def register_trade_result(self, slice_key: str, pnl: float) -> None:
        state = self.states.setdefault(slice_key, SliceOpportunityState())
        state.recent_pnls.append(pnl)

    def slice_performance_score(self, slice_key: str) -> float:
        state = self.states.get(slice_key)
        if not state or not state.recent_pnls:
            return 0.55
        avg_pnl = sum(state.recent_pnls) / len(state.recent_pnls)
        wins = sum(1 for pnl in state.recent_pnls if pnl > 0) / len(state.recent_pnls)
        score = 0.45 + min(0.20, max(0.0, avg_pnl) / 10.0) + (0.20 * wins)
        return max(0.20, min(0.90, score))
