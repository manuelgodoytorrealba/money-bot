from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from statistics import mean, pstdev

from prediction_market_bot.adapters.polymarket_ws import PolymarketWsMarketSnapshot
from prediction_market_bot.services.latency_signal import sigmoid
from prediction_market_bot.services.market_regime import MarketRegimeAssessment
from prediction_market_bot.services.macro_signal import MacroSignal
from prediction_market_bot.services.momentum_signal import MomentumSignal
from prediction_market_bot.services.latency_state import LatencySnapshot


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


@dataclass(slots=True)
class HftMarketDefinition:
    market_id: str
    question: str
    asset_symbol: str
    universe_bucket: str
    strike: float
    direction: str
    horizon_minutes: int
    time_to_resolution_seconds: float
    yes_token_id: str
    no_token_id: str
    liquidity: float
    time_sensitivity_score: float = 0.0
    price_reactivity_score: float = 0.0
    latency_exploitability_score: float = 0.0


@dataclass(slots=True)
class LatencyHftSignal:
    market_id: str
    question: str
    direction: str
    trade_side: str
    strike: float
    horizon_minutes: int
    time_to_resolution_seconds: float
    asset_symbol: str
    universe_bucket: str
    spot_price: float
    market_probability: float
    p_ext: float
    reservation_price: float
    p_pm_exec: float
    p_pm_mid: float
    edge_latency: float
    micro_edge: float
    edge_latency_net: float
    spread: float
    execution_feasibility_latency: float
    latency_priority_score: float
    would_enter: bool
    volatility: float
    momentum: float
    price_velocity: float
    external_reference_available: bool
    time_sensitivity_score: float
    price_reactivity_score: float
    latency_exploitability_score: float
    selection_score: float
    no_trade_reason: str
    edge_mean: float
    edge_std: float
    edge_min: float
    edge_survival_time_ms: float
    book_age_ms: float
    binance_to_signal_latency_ms: float
    polymarket_to_signal_latency_ms: float
    signal_to_execution_latency_ms: float
    yes_token_id: str
    macro_confidence: float
    movement_required: bool
    velocity_1s: float
    micro_velocity: float
    velocity_5s: float
    price_acceleration: float
    tick_direction_changes: int
    momentum_strength: float
    momentum_decay_rate: float
    velocity_drop_after_peak: float
    reversal_signal: bool
    reversal_strength: float
    trade_quality_score: float
    trade_quality_level: str
    entry_type: str
    ranking_score: float
    is_momentum_trade: bool
    market_regime: str
    activation_signal: bool
    activation_time: str
    seconds_to_close: float
    probability_shift_speed: float
    price_vs_reference_delta: float


class LatencyHftSignalService:
    def __init__(self, settings: dict) -> None:
        latency_cfg = settings.get("latency", {})
        hft_cfg = settings.get("latency_hft", {})
        self.min_edge_latency_net = float(hft_cfg.get("min_edge_latency_net", latency_cfg.get("min_edge_latency_net", 0.02)))
        self.max_spread = float(hft_cfg.get("max_spread", latency_cfg.get("max_spread", 0.03)))
        self.base_cost_buffer = float(hft_cfg.get("base_cost_buffer", latency_cfg.get("base_cost_buffer", 0.005)))
        self.spread_buffer_fraction = float(hft_cfg.get("spread_buffer_fraction", latency_cfg.get("spread_buffer_fraction", 0.35)))
        self.inventory_skew = float(hft_cfg.get("inventory_skew", 0.015))
        self.min_execution_feasibility = float(hft_cfg.get("min_execution_feasibility", 0.55))
        self.min_liquidity_size = float(hft_cfg.get("min_liquidity_size", 50.0))
        self.velocity_weight = float(hft_cfg.get("velocity_weight", 12.0))
        self.freshness_half_life_ms = float(hft_cfg.get("freshness_half_life_ms", 1200.0))
        self.event_min_price_velocity = float(hft_cfg.get("event_min_price_velocity", 0.00015))
        self.event_min_macro_confidence = float(hft_cfg.get("event_min_macro_confidence", 0.60))
        self.momentum_min_velocity_1s = float(hft_cfg.get("momentum_min_velocity_1s", 0.00015))
        self.momentum_min_velocity_5s = float(hft_cfg.get("momentum_min_velocity_5s", 0.00030))
        self.momentum_min_strength = float(hft_cfg.get("momentum_min_strength", 0.25))
        self.micro_velocity_threshold = float(hft_cfg.get("micro_velocity_threshold", 0.00008))
        self.early_min_strength = float(hft_cfg.get("early_entry_min_strength", 0.12))
        self.early_max_spread = float(hft_cfg.get("early_entry_max_spread", 0.02))
        self.max_tick_direction_changes = int(hft_cfg.get("early_entry_max_tick_direction_changes", 1))
        self.reversal_min_prior_velocity_1s = float(hft_cfg.get("reversal_min_prior_velocity_1s", 0.00025))
        self.reversal_min_decay_rate = float(hft_cfg.get("reversal_min_decay_rate", 0.30))
        self.reversal_min_strength = float(hft_cfg.get("reversal_min_strength", 0.30))
        self.reversal_max_spread = float(hft_cfg.get("reversal_max_spread", 0.02))
        self.trade_quality_threshold = float(hft_cfg.get("trade_quality_threshold", 0.45))

    def external_probability_fast(
        self,
        spot_price: float,
        strike: float,
        time_to_resolution_seconds: float,
        volatility: float,
        momentum: float,
    ) -> tuple[float, float]:
        volatility_floor = 0.0005
        tau_scale = max(math.sqrt(max(time_to_resolution_seconds, 1.0) / 300.0), 1.0)
        distance = (spot_price - strike) / max(spot_price, 1e-9) if strike > 0 else 0.0
        normalized_distance = distance / (max(volatility, volatility_floor) * tau_scale)
        normalized_momentum = momentum / max(volatility, volatility_floor)
        score = (1.5 * normalized_distance) + (0.40 * normalized_momentum)
        return clamp(sigmoid(score), 0.01, 0.99), score

    def evaluate(
        self,
        market: HftMarketDefinition,
        latency_snapshot: LatencySnapshot,
        orderbook: PolymarketWsMarketSnapshot,
        inventory: int = 0,
        now: datetime | None = None,
        cross_market_boost: float = 0.0,
        edge_history: list[float] | None = None,
        edge_survival_time_ms: float = 0.0,
        macro_signal: MacroSignal | None = None,
        momentum_signal: MomentumSignal | None = None,
        market_regime: MarketRegimeAssessment | None = None,
    ) -> LatencyHftSignal | None:
        if latency_snapshot.price <= 0:
            return None
        p_above, _ = self.external_probability_fast(
            spot_price=latency_snapshot.price,
            strike=market.strike,
            time_to_resolution_seconds=market.time_to_resolution_seconds,
            volatility=max(latency_snapshot.volatility, 0.0),
            momentum=latency_snapshot.momentum,
        )
        p_ext = p_above if market.direction != "below" else (1.0 - p_above)
        best_bid = max(0.0, orderbook.best_bid_yes)
        best_ask = max(0.0, orderbook.best_ask_yes)
        midpoint_yes = ((best_bid + best_ask) / 2.0) if best_bid > 0 and best_ask > 0 else clamp(orderbook.last_trade_price, 0.01, 0.99)
        spread = max(0.0, best_ask - best_bid) if best_bid > 0 and best_ask > 0 else 1.0
        if p_ext >= midpoint_yes:
            trade_side = "LONG_YES"
            market_probability = midpoint_yes
            p_pm_mid = midpoint_yes
            p_pm_exec = best_ask if best_ask > 0 else midpoint_yes
            reservation_price = clamp(p_ext - (self.inventory_skew * max(0, inventory)), 0.01, 0.99)
            gross_edge = p_ext - p_pm_exec
        else:
            trade_side = "LONG_NO"
            market_probability = 1.0 - midpoint_yes
            p_pm_mid = 1.0 - midpoint_yes
            p_pm_exec = 1.0 - best_bid if best_bid > 0 else 1.0 - midpoint_yes
            reservation_price = clamp((1.0 - p_ext) - (self.inventory_skew * max(0, -inventory)), 0.01, 0.99)
            gross_edge = (1.0 - p_ext) - p_pm_exec
        edge_latency_net = gross_edge - (self.spread_buffer_fraction * spread) - self.base_cost_buffer
        edge_latency = p_ext - midpoint_yes
        now_ts = now or datetime.now(orderbook.last_update.tzinfo)
        book_age_ms = max(0.0, ((now_ts - orderbook.last_update).total_seconds() * 1000.0))
        source_latency_ms = max(0.0, ((now_ts - latency_snapshot.last_update).total_seconds() * 1000.0))
        price_velocity = max(
            abs(latency_snapshot.velocity_1s),
            abs(latency_snapshot.velocity_3s),
            abs(latency_snapshot.velocity_5s),
            abs(latency_snapshot.velocity_30s),
        )
        freshness_weight = math.exp(-(book_age_ms + source_latency_ms) / max(self.freshness_half_life_ms, 1.0))
        velocity_weight = 1.0 + (self.velocity_weight * price_velocity)
        micro_edge = edge_latency_net * velocity_weight * freshness_weight * (1.0 + cross_market_boost)
        execution_feasibility_latency = self.execution_feasibility_latency(
            spread=spread,
            liquidity_size=max(orderbook.bid_size, orderbook.ask_size),
            time_to_resolution_seconds=market.time_to_resolution_seconds,
            volatility=latency_snapshot.volatility,
            book_age_ms=book_age_ms,
        )
        dynamic_threshold = self.min_edge_latency_net + (0.15 * spread) + (0.005 * abs(inventory))
        liquidity_score = max(0.0, min(1.0, max(orderbook.bid_size, orderbook.ask_size) / 250.0))
        time_to_resolution_penalty = min(0.03, max(0.0, 120.0 - market.time_to_resolution_seconds) / 4000.0)
        latency_priority_score = (
            micro_edge
            + (0.5 * price_velocity)
            + market.latency_exploitability_score
            + execution_feasibility_latency
            - spread
            - time_to_resolution_penalty
        )
        velocity_1s = abs(latency_snapshot.velocity_1s)
        micro_velocity = abs(latency_snapshot.velocity_500ms)
        velocity_5s = abs(latency_snapshot.velocity_5s)
        momentum_strength = momentum_signal.momentum_strength if momentum_signal is not None else min(1.0, abs(latency_snapshot.momentum) / max(latency_snapshot.volatility, 1e-6) / 5.0)
        price_acceleration = latency_snapshot.price_acceleration
        tick_direction_changes = latency_snapshot.tick_direction_changes
        momentum_decay_rate = max(0.0, (velocity_1s - micro_velocity) / max(velocity_1s, 1e-9))
        velocity_drop_after_peak = max(0.0, velocity_5s - velocity_1s)
        velocity_score = min(
            1.0,
            0.2 * (micro_velocity / max(self.micro_velocity_threshold, 1e-9))
            + 0.4 * (velocity_1s / max(self.momentum_min_velocity_1s, 1e-9))
            + 0.5 * (velocity_5s / max(self.momentum_min_velocity_5s, 1e-9)),
        )
        ranking_score = (0.3 * latency_priority_score) + (0.4 * velocity_score) + (0.3 * momentum_strength)
        seconds_to_close = max(0.0, market.time_to_resolution_seconds)
        probability_shift_speed = abs(edge_latency) / max(seconds_to_close, 1.0)
        price_vs_reference_delta = abs(p_ext - p_pm_exec)
        history = edge_history or [edge_latency_net]
        edge_mean = mean(history)
        edge_std = pstdev(history) if len(history) > 1 else 0.0
        edge_min = min(history)
        movement_ready = (
            velocity_1s >= self.momentum_min_velocity_1s
            and velocity_5s >= self.momentum_min_velocity_5s
            and momentum_strength >= self.momentum_min_strength
        )
        direction_consistent = (
            (latency_snapshot.momentum >= 0 and price_acceleration >= -0.00005)
            or (latency_snapshot.momentum < 0 and price_acceleration <= 0.00005)
        )
        early_ready = (
            micro_velocity >= self.micro_velocity_threshold
            and momentum_strength >= self.early_min_strength
            and spread <= (self.early_max_spread + 1e-9)
            and tick_direction_changes <= self.max_tick_direction_changes
            and direction_consistent
        )
        exhaustion = (
            velocity_1s >= self.reversal_min_prior_velocity_1s
            and momentum_decay_rate >= self.reversal_min_decay_rate
            and (
                (latency_snapshot.momentum >= 0 and price_acceleration < 0)
                or (latency_snapshot.momentum < 0 and price_acceleration > 0)
            )
        )
        reversal_ready = (
            exhaustion
            and momentum_strength >= self.reversal_min_strength
            and spread <= (self.reversal_max_spread + 1e-9)
            and execution_feasibility_latency >= self.min_execution_feasibility
            and tick_direction_changes <= self.max_tick_direction_changes
        )
        reversal_strength = min(1.0, (0.6 * momentum_decay_rate) + (0.4 * min(1.0, velocity_drop_after_peak * 1000.0)))
        if reversal_ready:
            reversal_alpha = min(0.12, (0.55 * momentum_decay_rate) + (0.25 * velocity_drop_after_peak * 1000.0))
            if latency_snapshot.momentum >= 0:
                trade_side = "LONG_NO"
                market_probability = 1.0 - midpoint_yes
                p_pm_mid = 1.0 - midpoint_yes
                p_pm_exec = 1.0 - best_bid if best_bid > 0 else 1.0 - midpoint_yes
                p_ext = clamp((1.0 - midpoint_yes) + reversal_alpha, 0.01, 0.99)
                reservation_price = clamp(p_ext - (self.inventory_skew * max(0, -inventory)), 0.01, 0.99)
                gross_edge = p_ext - p_pm_exec
            else:
                trade_side = "LONG_YES"
                market_probability = midpoint_yes
                p_pm_mid = midpoint_yes
                p_pm_exec = best_ask if best_ask > 0 else midpoint_yes
                p_ext = clamp(midpoint_yes + reversal_alpha, 0.01, 0.99)
                reservation_price = clamp(p_ext - (self.inventory_skew * max(0, inventory)), 0.01, 0.99)
                gross_edge = p_ext - p_pm_exec
            edge_latency_net = gross_edge - (self.spread_buffer_fraction * spread) - self.base_cost_buffer
            edge_latency = p_ext - midpoint_yes
            micro_edge = edge_latency_net * velocity_weight * freshness_weight * (1.0 + cross_market_boost)
            latency_priority_score = (
                micro_edge
                + (0.5 * price_velocity)
                + market.latency_exploitability_score
                + execution_feasibility_latency
                - spread
                - time_to_resolution_penalty
            )
        entry_type = "NONE"
        if reversal_ready:
            entry_type = "REVERSAL"
        elif seconds_to_close < 60.0 and movement_ready:
            entry_type = "LATE"
        elif movement_ready:
            entry_type = "CONFIRMED"
        elif early_ready:
            entry_type = "EARLY"
        would_enter = (
            edge_latency_net >= dynamic_threshold
            and spread <= self.max_spread
            and execution_feasibility_latency >= self.min_execution_feasibility
            and max(orderbook.bid_size, orderbook.ask_size) >= self.min_liquidity_size
            and p_pm_exec <= reservation_price
            and (movement_ready or early_ready or reversal_ready)
        )
        spread_quality = max(0.0, 1.0 - min(1.0, spread / max(self.max_spread, 1e-9)))
        trade_quality_score = (
            (micro_velocity * 0.25)
            + (abs(price_acceleration) * 0.2)
            + (reversal_strength * 0.25)
            + (spread_quality * 0.15)
            + (execution_feasibility_latency * 0.15)
        )
        trade_quality_score = min(1.0, max(0.0, trade_quality_score * 1000.0))
        if trade_quality_score >= 0.70:
            trade_quality_level = "HIGH"
        elif trade_quality_score >= self.trade_quality_threshold:
            trade_quality_level = "MEDIUM"
        else:
            trade_quality_level = "LOW"
        movement_required = market.universe_bucket in {"EVENT_DRIVEN", "MID_TERM"}
        macro_confidence = macro_signal.confidence if macro_signal is not None else 0.0
        if movement_required and (
            price_velocity < self.event_min_price_velocity
            or macro_signal is None
            or macro_confidence < self.event_min_macro_confidence
        ):
            would_enter = False
        if market_regime is not None and market_regime.regime == "LOW_ACTIVITY":
            would_enter = False
        no_trade_reason = "entry_valid" if would_enter else self._no_trade_reason(
            edge_latency_net=edge_latency_net,
            dynamic_threshold=dynamic_threshold,
            spread=spread,
            execution_feasibility_latency=execution_feasibility_latency,
            liquidity_size=max(orderbook.bid_size, orderbook.ask_size),
            reservation_price=reservation_price,
            p_pm_exec=p_pm_exec,
            event_driven=(market.universe_bucket == "EVENT_DRIVEN"),
            price_velocity=price_velocity,
            event_min_price_velocity=self.event_min_price_velocity,
            movement_required=movement_required,
            macro_confidence=macro_confidence,
            event_min_macro_confidence=self.event_min_macro_confidence,
            velocity_1s=velocity_1s,
            micro_velocity=micro_velocity,
            velocity_5s=velocity_5s,
            momentum_strength=momentum_strength,
            tick_direction_changes=tick_direction_changes,
            momentum_min_velocity_1s=self.momentum_min_velocity_1s,
            momentum_min_velocity_5s=self.momentum_min_velocity_5s,
            momentum_min_strength=self.momentum_min_strength,
            micro_velocity_threshold=self.micro_velocity_threshold,
            early_min_strength=self.early_min_strength,
            max_tick_direction_changes=self.max_tick_direction_changes,
            market_regime=market_regime.regime if market_regime is not None else "",
        )
        return LatencyHftSignal(
            market_id=market.market_id,
            question=market.question,
            direction=market.direction,
            trade_side=trade_side,
            strike=market.strike,
            horizon_minutes=market.horizon_minutes,
            time_to_resolution_seconds=market.time_to_resolution_seconds,
            asset_symbol=market.asset_symbol,
            universe_bucket=market.universe_bucket,
            spot_price=latency_snapshot.price,
            market_probability=market_probability,
            p_ext=p_ext,
            reservation_price=reservation_price,
            p_pm_exec=p_pm_exec,
            p_pm_mid=p_pm_mid,
            edge_latency=edge_latency,
            micro_edge=micro_edge,
            edge_latency_net=edge_latency_net,
            spread=spread,
            execution_feasibility_latency=execution_feasibility_latency,
            latency_priority_score=latency_priority_score,
            would_enter=would_enter,
            volatility=latency_snapshot.volatility,
            momentum=latency_snapshot.momentum,
            price_velocity=price_velocity,
            external_reference_available=True,
            time_sensitivity_score=market.time_sensitivity_score,
            price_reactivity_score=market.price_reactivity_score,
            latency_exploitability_score=market.latency_exploitability_score,
            selection_score=market.latency_exploitability_score,
            no_trade_reason=no_trade_reason,
            edge_mean=edge_mean,
            edge_std=edge_std,
            edge_min=edge_min,
            edge_survival_time_ms=edge_survival_time_ms,
            book_age_ms=book_age_ms,
            binance_to_signal_latency_ms=source_latency_ms,
            polymarket_to_signal_latency_ms=book_age_ms,
            signal_to_execution_latency_ms=0.0,
            yes_token_id=market.yes_token_id,
            macro_confidence=macro_confidence,
            movement_required=movement_required,
            velocity_1s=velocity_1s,
            micro_velocity=micro_velocity,
            velocity_5s=velocity_5s,
            price_acceleration=price_acceleration,
            tick_direction_changes=tick_direction_changes,
            momentum_strength=momentum_strength,
            momentum_decay_rate=momentum_decay_rate,
            velocity_drop_after_peak=velocity_drop_after_peak,
            reversal_signal=reversal_ready,
            reversal_strength=reversal_strength,
            trade_quality_score=trade_quality_score,
            trade_quality_level=trade_quality_level,
            entry_type=entry_type,
            ranking_score=ranking_score,
            is_momentum_trade=(movement_ready or early_ready or reversal_ready),
            market_regime=market_regime.regime if market_regime is not None else "UNKNOWN",
            activation_signal=(market_regime.regime == "ACTIVATING") if market_regime is not None else False,
            activation_time="",
            seconds_to_close=seconds_to_close,
            probability_shift_speed=probability_shift_speed,
            price_vs_reference_delta=price_vs_reference_delta,
        )

    @staticmethod
    def execution_feasibility_latency(
        spread: float,
        liquidity_size: float,
        time_to_resolution_seconds: float,
        volatility: float,
        book_age_ms: float,
    ) -> float:
        spread_score = max(0.0, 1.0 - min(1.0, spread / 0.05))
        size_score = max(0.0, min(1.0, liquidity_size / 250.0))
        time_score = max(0.0, min(1.0, (time_to_resolution_seconds - 30.0) / 870.0))
        volatility_penalty = min(0.25, volatility / 0.015)
        staleness_penalty = min(0.25, book_age_ms / 2500.0)
        score = (0.45 * spread_score) + (0.35 * size_score) + (0.25 * time_score) - volatility_penalty - staleness_penalty
        return clamp(score, 0.0, 1.0)

    @staticmethod
    def _no_trade_reason(
        edge_latency_net: float,
        dynamic_threshold: float,
        spread: float,
        execution_feasibility_latency: float,
        liquidity_size: float,
        reservation_price: float,
        p_pm_exec: float,
        event_driven: bool,
        price_velocity: float,
        event_min_price_velocity: float,
        movement_required: bool,
        macro_confidence: float,
        event_min_macro_confidence: float,
        velocity_1s: float,
        micro_velocity: float,
        velocity_5s: float,
        tick_direction_changes: int,
        momentum_strength: float,
        momentum_min_velocity_1s: float,
        momentum_min_velocity_5s: float,
        momentum_min_strength: float,
        micro_velocity_threshold: float,
        early_min_strength: float,
        max_tick_direction_changes: int,
        market_regime: str,
    ) -> str:
        if market_regime == "LOW_ACTIVITY":
            return "market_dead"
        if tick_direction_changes > max_tick_direction_changes:
            return "micro_momentum_erratic"
        if (velocity_1s < momentum_min_velocity_1s or velocity_5s < momentum_min_velocity_5s) and micro_velocity < micro_velocity_threshold:
            return "momentum_velocity_too_low"
        if micro_velocity < micro_velocity_threshold:
            return "micro_momentum_too_low"
        if momentum_strength < early_min_strength:
            return "micro_strength_too_low"
        if velocity_1s < momentum_min_velocity_1s or velocity_5s < momentum_min_velocity_5s:
            return "momentum_velocity_too_low"
        if momentum_strength < momentum_min_strength:
            return "momentum_strength_too_low"
        if movement_required and price_velocity < event_min_price_velocity:
            return "event_driven_no_external_impulse"
        if movement_required and macro_confidence < event_min_macro_confidence:
            return "macro_signal_too_weak"
        if edge_latency_net < dynamic_threshold:
            return "edge_below_threshold"
        if spread > 0.03:
            return "spread_too_wide"
        if execution_feasibility_latency < 0.55:
            return "execution_feasibility_too_low"
        if liquidity_size < 50.0:
            return "liquidity_too_low"
        if p_pm_exec > reservation_price:
            return "reservation_price_not_met"
        return "unknown_constraint"
