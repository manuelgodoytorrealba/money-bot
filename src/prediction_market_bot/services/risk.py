from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from prediction_market_bot.db import Database
from prediction_market_bot.models.enums import DecisionAction, SystemStatus


@dataclass(slots=True)
class RiskDecision:
    action: DecisionAction
    allowed_size_fraction: float
    rationale: str


class RiskGuardrails:
    def __init__(self, settings: dict, db: Database) -> None:
        self.settings = settings
        self.risk = settings["risk"]
        self.strategy = settings["strategy"]
        self.db = db
        self.status = SystemStatus.RUNNING

    def set_status(self, status: SystemStatus) -> None:
        self.status = status

    def evaluate(
        self,
        market_type: str,
        suggested_size_fraction: float,
        max_related_kl: float,
        reference_time: datetime | None = None,
    ) -> RiskDecision:
        if self.status == SystemStatus.KILLED:
            return RiskDecision(DecisionAction.PAUSE, 0.0, "kill_switch_active")
        if self.status == SystemStatus.PAUSED:
            return RiskDecision(DecisionAction.PAUSE, 0.0, "system_paused")
        if market_type in self.settings["strategy"]["blocked_market_types"]:
            return RiskDecision(DecisionAction.REJECT, 0.0, "blocked_market_type")
        if market_type not in self.settings["strategy"]["enabled_market_types"]:
            return RiskDecision(DecisionAction.REJECT, 0.0, "market_type_not_enabled")
        if max_related_kl > self.strategy["related_market_kl_threshold"]:
            return RiskDecision(DecisionAction.REDUCE, suggested_size_fraction * 0.5, "high_kl_divergence")
        exposure = self.current_exposure_fraction()
        if exposure >= self.risk["max_total_exposure_fraction"]:
            return RiskDecision(DecisionAction.REJECT, 0.0, "max_total_exposure_reached")
        if self.today_trade_count(reference_time) >= self.risk["max_trades_per_day"]:
            return RiskDecision(DecisionAction.REJECT, 0.0, "max_trades_per_day_reached")
        if self.current_daily_drawdown_fraction(reference_time) <= -self.risk["max_daily_drawdown_fraction"]:
            return RiskDecision(DecisionAction.PAUSE, 0.0, "daily_drawdown_limit_hit")
        if self.current_weekly_drawdown_fraction(reference_time) <= -self.risk["max_weekly_drawdown_fraction"]:
            return RiskDecision(DecisionAction.PAUSE, 0.0, "weekly_drawdown_limit_hit")
        return RiskDecision(DecisionAction.ENTER, suggested_size_fraction, "risk_checks_passed")

    def current_exposure_fraction(self) -> float:
        row = self.db.fetchone("SELECT COALESCE(SUM(ABS(size_fraction)), 0.0) AS exposure FROM positions")
        return float(row["exposure"]) if row else 0.0

    def today_trade_count(self, reference_time: datetime | None = None) -> int:
        day = (reference_time or datetime.now(timezone.utc)).date().isoformat()
        row = self.db.fetchone(
            "SELECT COUNT(*) AS count FROM orders WHERE substr(created_at, 1, 10) = ?",
            (day,),
        )
        return int(row["count"]) if row else 0

    def current_daily_drawdown_fraction(self, reference_time: datetime | None = None) -> float:
        day = (reference_time or datetime.now(timezone.utc)).date().isoformat()
        row = self.db.fetchone(
            "SELECT COALESCE(SUM(pnl), 0.0) AS pnl FROM fills WHERE substr(created_at, 1, 10) = ?",
            (day,),
        )
        pnl = float(row["pnl"]) if row else 0.0
        bankroll = float(self.risk["starting_bankroll"])
        return pnl / bankroll

    def current_weekly_drawdown_fraction(self, reference_time: datetime | None = None) -> float:
        anchor = reference_time or datetime.now(timezone.utc)
        week_floor = anchor.date().toordinal() - 7
        rows = self.db.fetchall(
            "SELECT pnl, created_at FROM fills ORDER BY created_at DESC LIMIT 1000"
        )
        pnl = 0.0
        for row in rows:
            created_at = datetime.fromisoformat(str(row["created_at"]))
            if created_at.date().toordinal() >= week_floor:
                pnl += float(row["pnl"])
        bankroll = float(self.risk["starting_bankroll"])
        return pnl / bankroll
