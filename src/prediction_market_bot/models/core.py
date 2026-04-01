from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from prediction_market_bot.models.enums import DecisionAction, OrderStatus


@dataclass(slots=True)
class Evidence:
    label: str
    strength: float = 1.0


@dataclass(slots=True)
class Candle:
    source: str
    asset: str
    timeframe: str
    open_time: datetime
    close_time: datetime
    open_price: float
    high_price: float
    low_price: float
    close_price: float
    volume: float
    quote_volume: float = 0.0
    trade_count: int = 0
    taker_buy_volume: float = 0.0
    is_synthetic: bool = False


@dataclass(slots=True)
class FeatureVector:
    source: str
    asset: str
    timeframe: str
    timestamp: datetime
    returns_1: float
    returns_3: float
    momentum_5: float
    rolling_volatility_10: float
    local_drawdown_20: float
    volume_zscore_20: float
    regime_score: float
    rsi_14: float = 50.0
    ema_short_8: float = 0.0
    ema_long_21: float = 0.0
    ema_distance_short: float = 0.0
    ema_distance_long: float = 0.0
    ema_slope_short_5: float = 0.0
    ema_slope_long_5: float = 0.0
    atr_14: float = 0.0
    breakout_strength_20: float = 0.0
    candle_body_ratio: float = 0.0
    wick_imbalance: float = 0.0
    trend_persistence_10: float = 0.0
    normalized_return_5: float = 0.0
    relative_volume_20: float = 1.0
    regime: str = "neutral"
    regime_quality: float = 0.0
    implied_probability_gap: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class MarketFeatures:
    liquidity: float
    volume: float
    time_to_resolution: float
    category: str
    price_deviation: float


@dataclass(slots=True)
class MarketSnapshot:
    market_id: str
    question: str
    market_type: str
    implied_probability: float
    liquidity: float
    timestamp: datetime
    related_market_ids: list[str] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SignalEvaluation:
    market_id: str
    prior_probability: float
    raw_probability: float
    model_probability: float
    confidence_score: float
    raw_signal_score: float
    calibrated_adjustment: float
    signal_quality_score: float
    regime: str
    signal_labels: list[str]
    probability_trust_score: float
    bucket_trust_score: float
    slice_trust_score: float
    regime_trust_score: float
    bucket_calibration_error: float
    slice_calibration_error: float
    regime_calibration_error: float
    bucket_sample_size: int
    trust_tier: str
    walkforward_trust_score: float
    bootstrap_trust_score: float
    liquidity_score: float
    volatility_score: float
    final_score: float
    evidence_trace: list[dict[str, float]]


@dataclass(slots=True)
class OpportunityAssessment:
    opportunity_id: str
    slice_key: str
    direction: int
    persistence_score: float
    signal_consistency_score: float
    regime_confidence: float
    edge_persistence_score: float
    cluster_score: float
    scale_factor: float
    reduce_factor: float
    high_quality_zone: bool
    reentry_allowed: bool
    trailing_exit_triggered: bool
    cooldown_active: bool
    rationale: str


@dataclass(slots=True)
class DecisionRecord:
    market_id: str
    action: DecisionAction
    rationale: str
    model_probability: float
    market_probability: float
    expected_value: float
    edge: float
    suggested_size_fraction: float
    allowed_size_fraction: float
    related_kl_divergence: float
    timestamp: datetime
    opportunity_id: str = ""
    persistence_score: float = 0.0
    signal_consistency_score: float = 0.0
    regime_confidence: float = 0.0
    edge_persistence_score: float = 0.0
    cluster_score: float = 0.0
    scale_factor: float = 1.0
    trailing_exit_triggered: bool = False
    probability_trust_score: float = 0.0
    trust_tier: str = "unknown"
    final_score: float = 0.0
    trade_direction: str = "long"
    strategy_slice: str = "IGNORE"
    expected_repricing_window_seconds: float = 0.0
    expected_repricing_magnitude: float = 0.0
    edge_half_life_estimate_seconds: float = 0.0
    execution_feasibility_score: float = 0.0
    marketability_score: float = 0.0
    opportunity_age_seconds: float = 0.0
    opportunity_freshness: float = 0.0
    entry_gate_reason: str = ""


@dataclass(slots=True)
class OrderRecord:
    market_id: str
    status: OrderStatus
    mode: str
    size_fraction: float
    notional: float
    price_probability: float
    timestamp: datetime
    trade_direction: str = "long"
    notes: str = ""


@dataclass(slots=True)
class Position:
    market_id: str
    size_fraction: float
    entry_probability: float
    notional: float
    opened_at: datetime


@dataclass(slots=True)
class ReplayTradeOutcome:
    market_id: str
    opportunity_id: str
    source: str
    asset: str
    timeframe: str
    opened_at: datetime
    resolved_at: datetime
    entry_probability: float
    model_probability: float
    size_fraction: float
    notional: float
    outcome: int
    pnl: float
    expected_value: float


@dataclass(slots=True)
class BacktestRunSummary:
    run_id: str
    run_label: str
    source: str
    started_at: datetime
    completed_at: datetime
    metrics: dict[str, Any]


@dataclass(slots=True)
class RepricingAssessment:
    strategy_slice: str
    target_slice: bool
    expected_repricing_window_seconds: float
    expected_repricing_magnitude: float
    edge_half_life_estimate_seconds: float
    execution_feasibility_score: float
    marketability_score: float
    opportunity_age_seconds: float
    opportunity_freshness: float
    entry_gate_reason: str
    tradable: bool


@dataclass(slots=True)
class ExitAssessment:
    should_exit: bool
    exit_reason: str
    edge_at_exit: float
    captured_fraction_of_expected_repricing: float
    time_to_exit_seconds: float
    time_to_repricing_seconds: float
