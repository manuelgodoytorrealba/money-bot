from __future__ import annotations

from datetime import datetime, timezone

from prediction_market_bot.db import Database
from prediction_market_bot.models.core import DecisionRecord, OrderRecord
from prediction_market_bot.models.enums import AppMode, OrderStatus


class ExecutionRouter:
    def __init__(self, mode: AppMode, settings: dict, db: Database) -> None:
        self.mode = mode
        self.settings = settings
        self.db = db
        self.bankroll = float(settings["risk"]["starting_bankroll"])
        self.reentry = settings.get("reentry_experiment", {})

    def route(
        self,
        decision: DecisionRecord,
        execution_timestamp: datetime | None = None,
    ) -> OrderRecord | None:
        if abs(decision.allowed_size_fraction) <= 0.0:
            return None
        existing = self.db.fetchone(
            "SELECT * FROM positions WHERE market_id = ?",
            (decision.market_id,),
        )
        if existing is not None:
            existing_size = float(existing["size_fraction"])
            if decision.action == decision.action.ENTER:
                if not self._reentry_allowed(existing, decision, execution_timestamp):
                    return None
            if decision.action == decision.action.SCALE_IN and decision.allowed_size_fraction <= existing_size + 0.001:
                return None
            if decision.action == decision.action.REDUCE and decision.allowed_size_fraction >= existing_size:
                return None

        status = OrderStatus.SIMULATED
        notes = "paper_simulation"
        if self.mode == AppMode.SHADOW:
            notes = "shadow_no_execution"
        elif self.mode == AppMode.LIVE:
            status = OrderStatus.PENDING
            notes = "live_adapter_not_implemented"

        order = OrderRecord(
            market_id=decision.market_id,
            status=status,
            mode=self.mode.value,
            size_fraction=decision.allowed_size_fraction,
            notional=decision.allowed_size_fraction * self.bankroll,
            price_probability=decision.market_probability,
            timestamp=execution_timestamp or datetime.now(timezone.utc),
            trade_direction=decision.trade_direction,
            notes=notes,
        )
        self.db.execute(
            """
            INSERT INTO orders (market_id, status, mode, size_fraction, notional, price_probability, notes, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                order.market_id,
                order.status.value,
                order.mode,
                order.size_fraction,
                order.notional,
                order.price_probability,
                order.notes,
                order.timestamp.isoformat(),
            ),
        )
        if existing is not None and self.reentry.get("enabled", False) and decision.action == decision.action.ENTER:
            cumulative_notional = float(existing["notional"]) + order.notional
            cumulative_size = float(existing["size_fraction"]) + order.size_fraction
            weighted_entry_probability = (
                (
                    (abs(float(existing["notional"])) * float(existing["entry_probability"]))
                    + (abs(order.notional) * order.price_probability)
                )
                / max(abs(float(existing["notional"])) + abs(order.notional), 1e-9)
            )
            opened_at = str(existing["opened_at"])
            self.db.execute(
                """
                INSERT OR REPLACE INTO positions (market_id, size_fraction, entry_probability, notional, opened_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    order.market_id,
                    cumulative_size,
                    weighted_entry_probability,
                    cumulative_notional,
                    opened_at,
                ),
            )
        else:
            self.db.execute(
                """
                INSERT OR REPLACE INTO positions (market_id, size_fraction, entry_probability, notional, opened_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    order.market_id,
                    order.size_fraction,
                    order.price_probability,
                    order.notional,
                    order.timestamp.isoformat(),
                ),
            )
        return order

    def settle_position(
        self,
        market_id: str,
        pnl: float,
        resolved_probability: float,
        resolved_at: datetime,
    ) -> None:
        self.db.execute(
            """
            INSERT INTO fills (market_id, pnl, resolved_probability, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (market_id, pnl, resolved_probability, resolved_at.isoformat()),
        )
        self.db.execute("DELETE FROM positions WHERE market_id = ?", (market_id,))

    def _reentry_allowed(
        self,
        existing: object,
        decision: DecisionRecord,
        execution_timestamp: datetime | None,
    ) -> bool:
        existing_size = float(existing["size_fraction"])
        if existing_size == 0.0:
            return True
        if abs(existing_size - decision.allowed_size_fraction) < 0.0025:
            return False
        same_direction = (existing_size > 0 and decision.allowed_size_fraction > 0) or (existing_size < 0 and decision.allowed_size_fraction < 0)
        if not same_direction:
            return False
        if not self.reentry.get("enabled", False):
            return False
        now = execution_timestamp or datetime.now(timezone.utc)
        min_seconds = int(self.reentry.get("min_seconds_since_last_entry", 900))
        min_probability_move = float(self.reentry.get("min_probability_move_from_last_entry", 0.03))
        opened_at = datetime.fromisoformat(str(existing["opened_at"]))
        if (now - opened_at).total_seconds() < min_seconds:
            return False
        if abs(decision.market_probability - float(existing["entry_probability"])) < min_probability_move:
            return False
        return True
