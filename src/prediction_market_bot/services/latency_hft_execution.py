from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from prediction_market_bot.services.latency_hft_signal import LatencyHftSignal


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(slots=True)
class LatencyHftPosition:
    market_id: str
    asset_symbol: str
    strategy_mode: str
    direction: str
    entry_price: float
    entry_mid_price: float
    entry_edge: float
    reservation_price: float
    opened_at: datetime
    size_fraction: float
    notional: float
    entry_slippage_cost: float
    fees_cost: float
    expected_pnl: float
    signal_to_execution_latency_ms: float
    is_event_driven: bool
    edge_survival_time_ms: float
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
    is_momentum_trade: bool
    market_regime: str
    activation_time: str
    entry_time_in_window_seconds: float
    seconds_to_close_at_entry: float
    late_entry_mode: bool
    mfe: float = 0.0
    mae: float = 0.0


@dataclass(slots=True)
class LatencyHftExit:
    market_id: str
    asset_symbol: str
    strategy_mode: str
    direction: str
    entry_price: float
    exit_price: float
    reason: str
    captured_fraction: float
    edge_at_entry: float
    edge_at_exit: float
    mfe: float
    mae: float
    time_in_trade_seconds: float
    slippage_cost: float
    fees_cost: float
    net_pnl: float
    expected_pnl: float
    edge_capture_ratio: float
    latency_advantage_score: float
    is_event_driven: bool
    edge_survival_time_ms: float
    movement_capture: float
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
    is_momentum_trade: bool
    market_regime: str
    activation_time: str
    entry_time_in_window_seconds: float
    seconds_to_close_at_entry: float
    late_entry_mode: bool
    profit_per_second: float
    entry_latency_ms: float
    exit_latency_ms: float
    opened_at: datetime
    closed_at: datetime


class LatencyHftExecutionEngine:
    def __init__(self, settings: dict, mode: str = "latency_hft") -> None:
        cfg = settings.get("latency_hft", {})
        momentum_cfg = settings.get("momentum_scalping", {})
        risk_cfg = settings.get("risk", {})
        self.mode = mode
        self.entry_edge_threshold = float(cfg.get("min_edge_latency_net", 0.02))
        self.close_threshold = float(cfg.get("close_threshold", 0.008))
        self.edge_decay_fraction = float(cfg.get("edge_decay_fraction", 0.35))
        self.adverse_move_threshold = float(cfg.get("adverse_move_threshold", 0.015))
        self.fixed_size_fraction = float(cfg.get("fixed_size_fraction", 0.002))
        self.max_consecutive_losses = int(cfg.get("max_consecutive_losses", 3))
        self.max_drawdown_capture = float(cfg.get("max_drawdown_capture", -0.75))
        self.starting_bankroll = float(risk_cfg.get("starting_bankroll", 50.0))
        self.fee_bps = float(cfg.get("fee_bps", settings.get("strategy", {}).get("fee_bps", 80.0)))
        self.slippage_bps = float(cfg.get("slippage_bps", 8.0))
        self.momentum_profit_target = float(momentum_cfg.get("profit_target_probability", 0.003))
        self.momentum_max_trade_duration = float(momentum_cfg.get("max_trade_duration_seconds", 30.0))
        self.momentum_breakdown_velocity = float(momentum_cfg.get("min_velocity_1s", 0.00015))
        self.momentum_breakdown_strength = float(momentum_cfg.get("min_strength", 0.25))
        self.late_entry_seconds_to_close = float(momentum_cfg.get("late_entry_seconds_to_close", 60.0))
        self.late_entry_velocity_1s = float(momentum_cfg.get("late_entry_min_velocity_1s", self.momentum_breakdown_velocity * 1.5))
        self.late_entry_velocity_5s = float(momentum_cfg.get("late_entry_min_velocity_5s", self.momentum_breakdown_velocity * 2.0))
        self.late_entry_strength = float(momentum_cfg.get("late_entry_min_strength", self.momentum_breakdown_strength + 0.15))
        self.late_entry_max_spread = float(momentum_cfg.get("late_entry_max_spread", 0.02))
        self.late_entry_max_trade_duration = float(momentum_cfg.get("late_entry_max_trade_duration_seconds", 12.0))
        self.open_position: LatencyHftPosition | None = None
        self.closed_trades: list[LatencyHftExit] = []
        self.consecutive_losses = 0
        self.capture_equity = 0.0

    def inventory(self) -> int:
        if self.open_position is None:
            return 0
        return 1 if self.open_position.direction == "LONG_YES" else -1

    def can_trade(self) -> bool:
        return self.consecutive_losses < self.max_consecutive_losses and self.capture_equity > self.max_drawdown_capture

    def evaluate_entry(self, signals: list[LatencyHftSignal], now: datetime | None = None) -> LatencyHftPosition | None:
        if self.open_position is not None or not self.can_trade():
            return None
        for signal in signals:
            if not signal.would_enter or signal.edge_latency_net < self.entry_edge_threshold:
                continue
            if self.mode == "momentum_scalping" and not signal.is_momentum_trade:
                continue
            notional = self.starting_bankroll * self.fixed_size_fraction
            slippage_cost = self._slippage_cost(signal, notional)
            fee_cost = notional * (self.fee_bps / 10000.0)
            position = LatencyHftPosition(
                market_id=signal.market_id,
                asset_symbol=signal.asset_symbol,
                strategy_mode=self.mode,
                direction=signal.trade_side,
                entry_price=self._entry_price_with_slippage(signal),
                entry_mid_price=signal.p_pm_mid,
                entry_edge=signal.edge_latency_net,
                reservation_price=signal.reservation_price,
                opened_at=now or _utc_now(),
                size_fraction=self.fixed_size_fraction,
                notional=notional,
                entry_slippage_cost=slippage_cost,
                fees_cost=fee_cost,
                expected_pnl=max(0.0, signal.edge_latency_net * notional),
                signal_to_execution_latency_ms=signal.signal_to_execution_latency_ms,
                is_event_driven=signal.universe_bucket == "EVENT_DRIVEN",
                edge_survival_time_ms=getattr(signal, "edge_survival_time_ms", 0.0),
                velocity_1s=signal.velocity_1s,
                micro_velocity=signal.micro_velocity,
                velocity_5s=signal.velocity_5s,
                price_acceleration=signal.price_acceleration,
                tick_direction_changes=signal.tick_direction_changes,
                momentum_strength=signal.momentum_strength,
                momentum_decay_rate=signal.momentum_decay_rate,
                velocity_drop_after_peak=signal.velocity_drop_after_peak,
                reversal_signal=signal.reversal_signal,
                reversal_strength=signal.reversal_strength,
                trade_quality_score=signal.trade_quality_score,
                trade_quality_level=signal.trade_quality_level,
                entry_type=signal.entry_type,
                is_momentum_trade=signal.is_momentum_trade,
                market_regime=signal.market_regime,
                activation_time=getattr(signal, "activation_time", ""),
                entry_time_in_window_seconds=max(0.0, (signal.horizon_minutes * 60.0) - signal.seconds_to_close),
                seconds_to_close_at_entry=signal.seconds_to_close,
                late_entry_mode=signal.seconds_to_close < self.late_entry_seconds_to_close,
            )
            self.open_position = position
            return position
        return None

    def evaluate_exit(self, signal: LatencyHftSignal | None, now: datetime | None = None) -> LatencyHftExit | None:
        if self.open_position is None:
            return None
        position = self.open_position
        if signal is None or signal.market_id != position.market_id:
            return self._close("market_missing", position.entry_mid_price, 0.0, now or _utc_now(), signal)
        favorable_move = self._favorable_move(position, signal.p_pm_mid)
        position.mfe = max(position.mfe, favorable_move)
        position.mae = min(position.mae, favorable_move)
        held_seconds = max(0.0, ((now or _utc_now()) - position.opened_at).total_seconds())
        if self.mode == "momentum_scalping":
            dynamic_profit_target = self._dynamic_profit_target(position)
            if favorable_move >= dynamic_profit_target:
                return self._close("profit_target_exit", self._exit_price_with_slippage(signal), current_edge_abs := abs(self._current_edge(position, signal)), now or _utc_now(), signal)
            if abs(signal.velocity_1s) < self.momentum_breakdown_velocity or signal.momentum_strength < self.momentum_breakdown_strength:
                return self._close("momentum_breakdown_exit", self._exit_price_with_slippage(signal), current_edge_abs := abs(self._current_edge(position, signal)), now or _utc_now(), signal)
            if (
                (position.direction == "LONG_YES" and signal.momentum < 0)
                or (position.direction == "LONG_NO" and signal.momentum > 0)
            ):
                return self._close("momentum_reversal_exit", self._exit_price_with_slippage(signal), current_edge_abs := abs(self._current_edge(position, signal)), now or _utc_now(), signal)
            max_duration = self.late_entry_max_trade_duration if position.late_entry_mode else self.momentum_max_trade_duration
            if held_seconds >= max_duration:
                return self._close("timeout_exit", self._exit_price_with_slippage(signal), current_edge_abs := abs(self._current_edge(position, signal)), now or _utc_now(), signal)
        timeout_seconds = min(max(10.0, 0.25 * signal.time_to_resolution_seconds), 90.0)
        current_edge_abs = abs(self._current_edge(position, signal))
        initial_edge_abs = max(abs(position.entry_edge), 1e-9)
        if current_edge_abs < self.close_threshold:
            return self._close("convergence_exit", self._exit_price_with_slippage(signal), current_edge_abs, now or _utc_now(), signal)
        if current_edge_abs < (initial_edge_abs * self.edge_decay_fraction):
            return self._close("edge_decay_exit", self._exit_price_with_slippage(signal), current_edge_abs, now or _utc_now(), signal)
        if favorable_move <= -self.adverse_move_threshold:
            return self._close("adverse_move_exit", self._exit_price_with_slippage(signal), current_edge_abs, now or _utc_now(), signal)
        if held_seconds >= timeout_seconds:
            return self._close("timeout_exit", self._exit_price_with_slippage(signal), current_edge_abs, now or _utc_now(), signal)
        return None

    def _close(self, reason: str, exit_price: float, edge_at_exit: float, now: datetime, signal: LatencyHftSignal | None = None) -> LatencyHftExit:
        assert self.open_position is not None
        position = self.open_position
        initial_edge_abs = max(abs(position.entry_edge), 1e-9)
        captured_fraction = max(-1.0, min(1.5, (initial_edge_abs - abs(edge_at_exit)) / initial_edge_abs))
        gross_pnl = self._gross_pnl(position, exit_price)
        exit_fee_cost = position.notional * (self.fee_bps / 10000.0)
        total_fees = position.fees_cost + exit_fee_cost
        total_slippage = position.entry_slippage_cost + max(0.0, abs(exit_price - position.entry_mid_price) * position.notional)
        net_pnl = gross_pnl - total_fees - total_slippage
        time_in_trade_seconds = max(0.0, (now - position.opened_at).total_seconds())
        latency_advantage_score = captured_fraction - ((total_fees + total_slippage) / max(position.notional, 1e-9))
        trade = LatencyHftExit(
            market_id=position.market_id,
            asset_symbol=position.asset_symbol,
            strategy_mode=position.strategy_mode,
            direction=position.direction,
            entry_price=position.entry_price,
            exit_price=exit_price,
            reason=reason,
            captured_fraction=captured_fraction,
            edge_at_entry=position.entry_edge,
            edge_at_exit=edge_at_exit,
            mfe=position.mfe,
            mae=position.mae,
            time_in_trade_seconds=time_in_trade_seconds,
            slippage_cost=total_slippage,
            fees_cost=total_fees,
            net_pnl=net_pnl,
            expected_pnl=position.expected_pnl,
            edge_capture_ratio=captured_fraction / max(abs(position.entry_edge), 1e-9),
            latency_advantage_score=latency_advantage_score,
            is_event_driven=position.is_event_driven,
            edge_survival_time_ms=position.edge_survival_time_ms,
            movement_capture=max(0.0, position.mfe),
            velocity_1s=position.velocity_1s,
            micro_velocity=position.micro_velocity,
            velocity_5s=position.velocity_5s,
            price_acceleration=position.price_acceleration,
            tick_direction_changes=position.tick_direction_changes,
            momentum_strength=position.momentum_strength,
            momentum_decay_rate=position.momentum_decay_rate,
            velocity_drop_after_peak=position.velocity_drop_after_peak,
            reversal_signal=position.reversal_signal,
            reversal_strength=position.reversal_strength,
            trade_quality_score=position.trade_quality_score,
            trade_quality_level=position.trade_quality_level,
            entry_type=position.entry_type,
            is_momentum_trade=position.is_momentum_trade,
            market_regime=position.market_regime,
            activation_time=position.activation_time,
            entry_time_in_window_seconds=position.entry_time_in_window_seconds,
            seconds_to_close_at_entry=position.seconds_to_close_at_entry,
            late_entry_mode=position.late_entry_mode,
            profit_per_second=(net_pnl / time_in_trade_seconds) if time_in_trade_seconds > 0 else 0.0,
            entry_latency_ms=position.signal_to_execution_latency_ms,
            exit_latency_ms=(
                (signal.binance_to_signal_latency_ms + signal.polymarket_to_signal_latency_ms)
                if signal is not None
                else 0.0
            ),
            opened_at=position.opened_at,
            closed_at=now,
        )
        self.closed_trades.append(trade)
        self.capture_equity += net_pnl / max(self.starting_bankroll, 1e-9)
        self.consecutive_losses = 0 if net_pnl > 0 else (self.consecutive_losses + 1)
        self.open_position = None
        return trade

    def _dynamic_profit_target(self, position: LatencyHftPosition) -> float:
        base_target = self.momentum_profit_target
        edge_based_target = min(0.01, max(base_target, abs(position.entry_edge) * 0.30))
        if position.late_entry_mode:
            return min(edge_based_target, 0.0045)
        return edge_based_target

    def _entry_price_with_slippage(self, signal: LatencyHftSignal) -> float:
        slippage_probability = self._slippage_probability(signal)
        if signal.trade_side == "LONG_YES":
            return min(0.99, signal.p_pm_exec + slippage_probability)
        return min(0.99, signal.p_pm_exec + slippage_probability)

    def _exit_price_with_slippage(self, signal: LatencyHftSignal) -> float:
        slippage_probability = self._slippage_probability(signal)
        return max(0.01, signal.p_pm_mid - slippage_probability)

    def _slippage_probability(self, signal: LatencyHftSignal) -> float:
        liquidity_penalty = max(0.0, 1.0 - min(1.0, signal.execution_feasibility_latency))
        return (self.slippage_bps / 10000.0) + (0.20 * signal.spread) + (0.01 * liquidity_penalty)

    def _slippage_cost(self, signal: LatencyHftSignal, notional: float) -> float:
        return self._slippage_probability(signal) * notional

    @staticmethod
    def _gross_pnl(position: LatencyHftPosition, exit_price: float) -> float:
        if position.entry_price <= 0:
            return 0.0
        shares = position.notional / position.entry_price
        return shares * (exit_price - position.entry_price)

    @staticmethod
    def _current_edge(position: LatencyHftPosition, signal: LatencyHftSignal) -> float:
        if position.direction == "LONG_YES":
            return signal.p_ext - signal.p_pm_mid
        return (1.0 - signal.p_ext) - signal.p_pm_mid

    @staticmethod
    def _favorable_move(position: LatencyHftPosition, current_mid_price: float) -> float:
        if position.direction == "LONG_YES":
            return current_mid_price - position.entry_price
        return position.entry_price - current_mid_price
