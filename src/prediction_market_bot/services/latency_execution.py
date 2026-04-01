from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from prediction_market_bot.services.latency_scanner import LatencyOpportunity


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(slots=True)
class LatencyPaperPosition:
    market_id: str
    question: str
    direction: str
    entry_price: float
    entry_mid_price: float
    p_ext_at_entry: float
    edge_at_entry: float
    size_fraction: float
    opened_at: datetime
    strike: float
    horizon_minutes: int
    yes_token_id: str
    mfe: float = 0.0
    mae: float = 0.0


@dataclass(slots=True)
class LatencyClosedTrade:
    market_id: str
    question: str
    direction: str
    entry_price: float
    exit_price: float
    entry_edge: float
    edge_at_exit: float
    size_fraction: float
    p_ext_at_entry: float
    p_ext_at_exit: float
    opened_at: datetime
    closed_at: datetime
    exit_reason: str
    captured_fraction: float
    time_in_trade_seconds: float
    mfe: float
    mae: float


@dataclass(slots=True)
class LatencyRuntimeSnapshot:
    open_position: LatencyPaperPosition | None
    closed_trades: list[LatencyClosedTrade] = field(default_factory=list)


class LatencyExecutionEngine:
    def __init__(self, settings: dict) -> None:
        latency_cfg = settings.get("latency", {})
        self.entry_edge_threshold = float(latency_cfg.get("entry_edge_threshold", 0.025))
        self.max_spread = float(latency_cfg.get("max_spread", 0.03))
        self.min_execution_feasibility = float(latency_cfg.get("min_execution_feasibility", 0.60))
        self.min_time_to_resolution_seconds = float(latency_cfg.get("min_time_to_resolution_seconds", 60))
        self.max_time_to_resolution_seconds = float(latency_cfg.get("max_time_to_resolution_seconds", 900))
        self.close_threshold = float(latency_cfg.get("close_threshold", 0.01))
        self.edge_decay_fraction = float(latency_cfg.get("edge_decay_fraction", 0.35))
        self.adverse_move_threshold = float(latency_cfg.get("adverse_move_threshold", 0.02))
        self.fixed_size_fraction = float(latency_cfg.get("fixed_size_fraction", 0.002))
        self.open_position: LatencyPaperPosition | None = None
        self.closed_trades: list[LatencyClosedTrade] = []

    def evaluate_entry(self, opportunities: list[LatencyOpportunity], now: datetime | None = None) -> LatencyPaperPosition | None:
        if self.open_position is not None:
            return None
        for opportunity in opportunities:
            if not self.should_enter(opportunity):
                continue
            position = LatencyPaperPosition(
                market_id=opportunity.market_id,
                question=opportunity.question,
                direction=opportunity.trade_side,
                entry_price=opportunity.p_pm_exec,
                entry_mid_price=opportunity.p_pm_mid,
                p_ext_at_entry=opportunity.p_ext,
                edge_at_entry=opportunity.edge_latency_net,
                size_fraction=self.fixed_size_fraction,
                opened_at=now or _utc_now(),
                strike=opportunity.strike,
                horizon_minutes=opportunity.horizon_minutes,
                yes_token_id=opportunity.yes_token_id,
            )
            self.open_position = position
            return position
        return None

    def evaluate_exit(self, opportunities: list[LatencyOpportunity], now: datetime | None = None) -> LatencyClosedTrade | None:
        if self.open_position is None:
            return None
        position = self.open_position
        matching = next((item for item in opportunities if item.market_id == position.market_id), None)
        if matching is None:
            return self._close_position(
                position=position,
                exit_price=position.entry_mid_price,
                edge_at_exit=0.0,
                p_ext_at_exit=position.p_ext_at_entry,
                reason="market_missing",
                now=now or _utc_now(),
            )

        favorable_move = self._favorable_move(position, matching.p_pm_mid)
        position.mfe = max(position.mfe, favorable_move)
        position.mae = min(position.mae, favorable_move)
        current_edge_abs = abs(self._current_edge(position, matching))
        initial_edge_abs = max(abs(position.edge_at_entry), 1e-9)
        held_seconds = max(0.0, ((now or _utc_now()) - position.opened_at).total_seconds())
        timeout_seconds = min(max(15.0, 0.35 * matching.time_to_resolution_seconds), 120.0)

        if current_edge_abs < self.close_threshold:
            return self._close_position(position, matching.p_pm_mid, current_edge_abs, matching.p_ext, "convergence_exit", now or _utc_now())
        if current_edge_abs < (initial_edge_abs * self.edge_decay_fraction):
            return self._close_position(position, matching.p_pm_mid, current_edge_abs, matching.p_ext, "edge_decay_exit", now or _utc_now())
        if held_seconds >= timeout_seconds:
            return self._close_position(position, matching.p_pm_mid, current_edge_abs, matching.p_ext, "timeout_exit", now or _utc_now())
        if favorable_move <= -self.adverse_move_threshold:
            return self._close_position(position, matching.p_pm_mid, current_edge_abs, matching.p_ext, "adverse_move_exit", now or _utc_now())
        return None

    def should_enter(self, opportunity: LatencyOpportunity) -> bool:
        return (
            opportunity.would_enter
            and opportunity.edge_latency_net >= self.entry_edge_threshold
            and opportunity.spread <= self.max_spread
            and opportunity.execution_feasibility_latency >= self.min_execution_feasibility
            and self.min_time_to_resolution_seconds <= opportunity.time_to_resolution_seconds <= self.max_time_to_resolution_seconds
        )

    def snapshot(self) -> LatencyRuntimeSnapshot:
        return LatencyRuntimeSnapshot(
            open_position=self.open_position,
            closed_trades=list(self.closed_trades),
        )

    def _close_position(
        self,
        position: LatencyPaperPosition,
        exit_price: float,
        edge_at_exit: float,
        p_ext_at_exit: float,
        reason: str,
        now: datetime,
    ) -> LatencyClosedTrade:
        initial_edge_abs = max(abs(position.edge_at_entry), 1e-9)
        current_edge_abs = max(0.0, abs(edge_at_exit))
        captured_fraction = max(-1.0, min(1.5, (initial_edge_abs - current_edge_abs) / initial_edge_abs))
        trade = LatencyClosedTrade(
            market_id=position.market_id,
            question=position.question,
            direction=position.direction,
            entry_price=position.entry_price,
            exit_price=exit_price,
            entry_edge=position.edge_at_entry,
            edge_at_exit=edge_at_exit,
            size_fraction=position.size_fraction,
            p_ext_at_entry=position.p_ext_at_entry,
            p_ext_at_exit=p_ext_at_exit,
            opened_at=position.opened_at,
            closed_at=now,
            exit_reason=reason,
            captured_fraction=captured_fraction,
            time_in_trade_seconds=max(0.0, (now - position.opened_at).total_seconds()),
            mfe=position.mfe,
            mae=position.mae,
        )
        self.closed_trades.append(trade)
        self.open_position = None
        return trade

    @staticmethod
    def _current_edge(position: LatencyPaperPosition, opportunity: LatencyOpportunity) -> float:
        if position.direction == "LONG_YES":
            return opportunity.p_ext - opportunity.p_pm_mid
        return (1.0 - opportunity.p_ext) - opportunity.p_pm_mid

    @staticmethod
    def _favorable_move(position: LatencyPaperPosition, current_mid_price: float) -> float:
        if position.direction == "LONG_YES":
            return current_mid_price - position.entry_price
        return position.entry_price - current_mid_price
