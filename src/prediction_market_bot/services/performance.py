from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

from prediction_market_bot.db import Database
from prediction_market_bot.models.core import DecisionRecord, MarketSnapshot, ReplayTradeOutcome, SignalEvaluation


class PerformanceTracker:
    def __init__(self, db: Database, settings: dict | None = None) -> None:
        self.db = db
        self.settings = settings or {}
        self.starting_bankroll = float(self.settings.get("risk", {}).get("starting_bankroll", 0.0))
        self.trades_log_path = Path("data/trades_log.json")
        self.trades_log_path.parent.mkdir(parents=True, exist_ok=True)

    def record_signal(self, snapshot: MarketSnapshot, signal: SignalEvaluation) -> None:
        self.db.execute(
            """
            INSERT INTO signals (market_id, prior_probability, model_probability, confidence_score, evidence_trace_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                signal.market_id,
                signal.prior_probability,
                signal.model_probability,
                signal.confidence_score,
                json.dumps(
                    {
                        "evidence_trace": signal.evidence_trace,
                        "probability_trust_score": signal.probability_trust_score,
                        "bucket_trust_score": signal.bucket_trust_score,
                        "slice_trust_score": signal.slice_trust_score,
                        "regime_trust_score": signal.regime_trust_score,
                        "trust_tier": signal.trust_tier,
                    }
                ),
                snapshot.timestamp.isoformat(),
            ),
        )

    def record_decision(self, decision: DecisionRecord) -> None:
        self.db.execute(
            """
            INSERT INTO decisions (
                market_id, action, rationale, model_probability, market_probability, expected_value, edge,
                suggested_size_fraction, allowed_size_fraction, related_kl_divergence, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                decision.market_id,
                decision.action.value,
                decision.rationale,
                decision.model_probability,
                decision.market_probability,
                decision.expected_value,
                decision.edge,
                decision.suggested_size_fraction,
                decision.allowed_size_fraction,
                decision.related_kl_divergence,
                decision.timestamp.isoformat(),
            ),
        )
        self._append_trade_log(
            {
                "market_id": decision.market_id,
                "model_probability": decision.model_probability,
                "market_probability": decision.market_probability,
                "edge": decision.edge,
                "decision": decision.action.value,
                "timestamp": decision.timestamp.isoformat(),
                "pnl": 0.0,
                "final_score": decision.final_score,
            }
        )
        self.db.execute(
            """
            INSERT INTO repricing_decision_metrics (
                market_id, created_at, strategy_slice, expected_repricing_window_seconds,
                expected_repricing_magnitude, edge_half_life_estimate_seconds, execution_feasibility_score,
                marketability_score, opportunity_age_seconds, opportunity_freshness, entry_gate_reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                decision.market_id,
                decision.timestamp.isoformat(),
                decision.strategy_slice,
                decision.expected_repricing_window_seconds,
                decision.expected_repricing_magnitude,
                decision.edge_half_life_estimate_seconds,
                decision.execution_feasibility_score,
                decision.marketability_score,
                decision.opportunity_age_seconds,
                decision.opportunity_freshness,
                decision.entry_gate_reason,
            ),
        )

    def record_system_event(self, event_type: str, message: str, payload: dict) -> None:
        self.db.execute(
            """
            INSERT INTO system_events (event_type, message, payload_json, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (event_type, message, json.dumps(payload), datetime.now(timezone.utc).isoformat()),
        )

    def record_error(self, component: str, severity: str, message: str, payload: dict) -> None:
        self.db.execute(
            """
            INSERT INTO error_events (component, severity, message, payload_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (component, severity, message, json.dumps(payload), datetime.now(timezone.utc).isoformat()),
        )

    def record_runtime_cycle(
        self,
        started_at: datetime,
        completed_at: datetime,
        status: str,
        markets_fetched: int,
        markets_reviewed: int,
        entered_count: int,
        rejected_count: int,
        provider_errors: list[str],
        summary: dict,
    ) -> None:
        self.db.execute(
            """
            INSERT INTO runtime_cycles (
                cycle_started_at, cycle_completed_at, status, markets_fetched, markets_reviewed,
                entered_count, rejected_count, provider_errors_json, summary_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                started_at.isoformat(),
                completed_at.isoformat(),
                status,
                markets_fetched,
                markets_reviewed,
                entered_count,
                rejected_count,
                json.dumps(provider_errors),
                json.dumps(summary),
            ),
        )

    def record_alert(self, alert_key: str, market_id: str, alert_type: str, payload: dict) -> None:
        self.db.execute(
            """
            INSERT INTO alert_history (alert_key, market_id, alert_type, payload_json, sent_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                alert_key,
                market_id,
                alert_type,
                json.dumps(payload),
                datetime.now(timezone.utc).isoformat(),
            ),
        )

    def update_market_memory(
        self,
        market_id: str,
        question: str,
        market_type: str,
        decision: str,
        rationale: str,
        model_probability: float,
        market_probability: float,
        edge: float,
        final_score: float,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        existing = self.db.fetchone(
            "SELECT * FROM market_memory WHERE market_id = ?",
            (market_id,),
        )
        if existing is None:
            self.db.execute(
                """
                INSERT INTO market_memory (
                    market_id, question, market_type, first_seen_at, last_seen_at, seen_count,
                    last_decision, last_rationale, last_model_probability, last_market_probability,
                    last_edge, last_final_score, enter_count, reject_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    market_id,
                    question,
                    market_type,
                    now,
                    now,
                    1,
                    decision,
                    rationale,
                    model_probability,
                    market_probability,
                    edge,
                    final_score,
                    1 if decision in {"enter", "scale_in"} else 0,
                    1 if decision == "reject" else 0,
                ),
            )
            return
        self.db.execute(
            """
            UPDATE market_memory
            SET question = ?,
                market_type = ?,
                last_seen_at = ?,
                seen_count = seen_count + 1,
                last_decision = ?,
                last_rationale = ?,
                last_model_probability = ?,
                last_market_probability = ?,
                last_edge = ?,
                last_final_score = ?,
                enter_count = enter_count + ?,
                reject_count = reject_count + ?
            WHERE market_id = ?
            """,
            (
                question,
                market_type,
                now,
                decision,
                rationale,
                model_probability,
                market_probability,
                edge,
                final_score,
                1 if decision in {"enter", "scale_in"} else 0,
                1 if decision == "reject" else 0,
                market_id,
            ),
        )

    def mark_market_alerted(self, market_id: str) -> None:
        self.db.execute(
            "UPDATE market_memory SET last_alert_at = ? WHERE market_id = ?",
            (datetime.now(timezone.utc).isoformat(), market_id),
        )

    def record_backtest_trade(self, run_id: str, outcome: ReplayTradeOutcome) -> None:
        self.db.execute(
            """
            INSERT INTO backtest_trades (
                run_id, market_id, source, asset, timeframe, opened_at, resolved_at, entry_probability,
                model_probability, size_fraction, notional, outcome, pnl, expected_value
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                outcome.market_id,
                outcome.source,
                outcome.asset,
                outcome.timeframe,
                outcome.opened_at.isoformat(),
                outcome.resolved_at.isoformat(),
                outcome.entry_probability,
                outcome.model_probability,
                outcome.size_fraction,
                outcome.notional,
                outcome.outcome,
                outcome.pnl,
                outcome.expected_value,
            ),
        )

    def summarize_status(self) -> dict:
        positions = self.db.fetchall("SELECT * FROM positions ORDER BY opened_at DESC")
        decisions = self.db.fetchall("SELECT * FROM decisions ORDER BY created_at DESC LIMIT 5")
        orders = self.db.fetchall("SELECT * FROM orders ORDER BY created_at DESC LIMIT 5")
        cycle = self.db.fetchone("SELECT * FROM runtime_cycles ORDER BY id DESC LIMIT 1")
        alerts = self.db.fetchall("SELECT * FROM alert_history ORDER BY id DESC LIMIT 5")
        learned = self.db.fetchall("SELECT * FROM learned_metrics ORDER BY id DESC LIMIT 5")
        exits = self.db.fetchall("SELECT * FROM paper_position_exits ORDER BY id DESC LIMIT 5")
        validation_slices = self.validation_summary_by_slice()
        return {
            "open_positions": [dict(row) for row in positions],
            "validation_open_positions": self.active_validation_positions(),
            "last_decisions": [dict(row) for row in decisions],
            "last_orders": [dict(row) for row in orders],
            "last_cycle": dict(cycle) if cycle else None,
            "last_alerts": [dict(row) for row in alerts],
            "latest_learned_metrics": [dict(row) for row in learned],
            "last_position_exits": [dict(row) for row in exits],
            "validation_summary_by_slice": validation_slices,
            "paper_equity": self.paper_equity_snapshot(),
        }

    def last_signals(self, limit: int = 5) -> list[dict]:
        rows = self.db.fetchall("SELECT * FROM signals ORDER BY created_at DESC LIMIT ?", (limit,))
        return [dict(row) for row in rows]

    def _append_trade_log(self, record: dict) -> None:
        payload: list[dict]
        if self.trades_log_path.exists():
            try:
                payload = json.loads(self.trades_log_path.read_text())
                if not isinstance(payload, list):
                    payload = []
            except json.JSONDecodeError:
                payload = []
        else:
            payload = []
        payload.append(record)
        self.trades_log_path.write_text(json.dumps(payload[-5000:], indent=2))

    def validation_summary_by_slice(self) -> dict:
        rows = self.db.fetchall(
            """
            SELECT
                strategy_slice,
                COUNT(DISTINCT market_id) AS positions_count,
                SUM(CASE WHEN edge_at_entry >= 0 THEN 1 ELSE 0 END) AS long_count,
                SUM(CASE WHEN edge_at_entry < 0 THEN 1 ELSE 0 END) AS short_count,
                AVG(edge_at_entry) AS avg_edge_at_entry,
                AVG(execution_feasibility_score_at_entry) AS avg_execution_feasibility,
                AVG(captured_fraction_of_initial_edge) AS avg_captured_fraction,
                AVG(mfe_probability_move) AS avg_mfe_probability_move,
                AVG(mae_probability_move) AS avg_mae_probability_move
            FROM paper_position_validation_metrics
            WHERE strategy_slice IN ('WEATHER', 'BTC_FAST')
            GROUP BY strategy_slice
            """
        )
        summary: dict[str, dict] = {}
        total_reviewed_by_slice = {
            str(row["strategy_slice"]): int(row["reviewed_count"])
            for row in self.db.fetchall(
                """
                SELECT strategy_slice, COUNT(DISTINCT market_id) AS reviewed_count
                FROM repricing_decision_metrics
                WHERE strategy_slice IN ('WEATHER', 'BTC_FAST')
                GROUP BY strategy_slice
                """
            )
        }
        exit_reason_counts: dict[str, dict[str, int]] = {"WEATHER": {}, "BTC_FAST": {}}
        for row in self.db.fetchall(
            """
            SELECT strategy_slice, exit_reason, COUNT(*) AS exit_count
            FROM paper_position_validation_metrics
            WHERE strategy_slice IN ('WEATHER', 'BTC_FAST') AND exit_reason != ''
            GROUP BY strategy_slice, exit_reason
            """
        ):
            exit_reason_counts.setdefault(str(row["strategy_slice"]), {})[str(row["exit_reason"])] = int(row["exit_count"])
        first_favorable_samples = {
            str(row["strategy_slice"]): []
            for row in rows
        }
        for row in self.db.fetchall(
            """
            SELECT strategy_slice, time_to_first_favorable_move_seconds
            FROM paper_position_validation_metrics
            WHERE strategy_slice IN ('WEATHER', 'BTC_FAST')
              AND time_to_first_favorable_move_seconds IS NOT NULL
            ORDER BY time_to_first_favorable_move_seconds
            """
        ):
            first_favorable_samples.setdefault(str(row["strategy_slice"]), []).append(float(row["time_to_first_favorable_move_seconds"]))
        for row in rows:
            strategy_slice = str(row["strategy_slice"])
            entered = int(row["positions_count"])
            reviewed = total_reviewed_by_slice.get(strategy_slice, 0)
            samples = first_favorable_samples.get(strategy_slice, [])
            median_first_favorable = median(samples) if samples else None
            summary[strategy_slice] = {
                "reviewed_count": reviewed,
                "entered_count": entered,
                "enter_rate": (entered / reviewed) if reviewed else 0.0,
                "long_count": int(row["long_count"] or 0),
                "short_count": int(row["short_count"] or 0),
                "avg_edge_at_entry": float(row["avg_edge_at_entry"] or 0.0),
                "avg_execution_feasibility": float(row["avg_execution_feasibility"] or 0.0),
                "avg_captured_fraction": float(row["avg_captured_fraction"] or 0.0),
                "avg_mfe_probability_move": float(row["avg_mfe_probability_move"] or 0.0),
                "avg_mae_probability_move": float(row["avg_mae_probability_move"] or 0.0),
                "median_time_to_first_favorable_move_seconds": median_first_favorable,
                "exits_by_reason": exit_reason_counts.get(strategy_slice, {}),
            }
        for strategy_slice in ("WEATHER", "BTC_FAST"):
            summary.setdefault(
                strategy_slice,
                {
                    "reviewed_count": total_reviewed_by_slice.get(strategy_slice, 0),
                    "entered_count": 0,
                    "enter_rate": 0.0,
                    "long_count": 0,
                    "short_count": 0,
                    "avg_edge_at_entry": 0.0,
                    "avg_execution_feasibility": 0.0,
                    "avg_captured_fraction": 0.0,
                    "avg_mfe_probability_move": 0.0,
                    "avg_mae_probability_move": 0.0,
                    "median_time_to_first_favorable_move_seconds": None,
                    "exits_by_reason": exit_reason_counts.get(strategy_slice, {}),
                },
            )
        return summary

    def active_validation_positions(self) -> list[dict]:
        now = datetime.now(timezone.utc)
        rows = self.db.fetchall(
            """
            SELECT
                p.market_id,
                pvc.strategy_slice,
                pvc.edge_at_entry,
                pvc.model_probability AS model_probability_at_entry,
                pvc.entry_probability AS market_probability_at_entry,
                pvc.expected_repricing_window_seconds,
                pvc.edge_half_life_estimate_seconds,
                pvc.execution_feasibility_score_at_entry,
                p.opened_at,
                p.notional,
                p.size_fraction,
                p.entry_probability,
                pvs.mfe_probability_move,
                pvs.mae_probability_move,
                pvs.captured_fraction_of_initial_edge,
                pvs.time_to_first_favorable_move_seconds
            FROM positions p
            JOIN paper_position_context pvc ON pvc.market_id = p.market_id
            LEFT JOIN paper_position_validation_metrics pvs ON pvs.market_id = p.market_id
            ORDER BY p.opened_at DESC
            """
        )
        latest_state_by_market = {
            str(row["market_id"]): dict(row)
            for row in self.db.fetchall(
                """
                SELECT pms.market_id, pms.implied_probability
                FROM paper_market_state pms
                JOIN (
                    SELECT market_id, MAX(id) AS max_id
                    FROM paper_market_state
                    GROUP BY market_id
                ) latest ON latest.market_id = pms.market_id AND latest.max_id = pms.id
                """
            )
        }
        payload: list[dict] = []
        for row in rows:
            market_id = str(row["market_id"])
            current_mark_probability = float(latest_state_by_market.get(market_id, {}).get("implied_probability", row["entry_probability"]))
            market_probability_at_entry = float(row["market_probability_at_entry"])
            trade_direction = "long" if float(row["edge_at_entry"]) >= 0 else "short"
            payload.append(
                {
                    "market_id": market_id,
                    "strategy_slice": str(row["strategy_slice"]),
                    "trade_direction": trade_direction,
                    "edge_at_entry": float(row["edge_at_entry"]),
                    "model_probability_at_entry": float(row["model_probability_at_entry"]),
                    "market_probability_at_entry": market_probability_at_entry,
                    "current_mark_probability": current_mark_probability,
                    "current_move_vs_entry": current_mark_probability - market_probability_at_entry,
                    "mfe_probability_move": float(row["mfe_probability_move"] or 0.0),
                    "mae_probability_move": float(row["mae_probability_move"] or 0.0),
                    "captured_fraction_of_initial_edge_so_far": float(row["captured_fraction_of_initial_edge"] or 0.0),
                    "time_to_first_favorable_move_seconds": row["time_to_first_favorable_move_seconds"],
                    "holding_time_seconds": max(0.0, (now - datetime.fromisoformat(str(row["opened_at"]))).total_seconds()),
                    "expected_repricing_window_seconds": float(row["expected_repricing_window_seconds"]),
                    "edge_half_life_estimate_seconds": float(row["edge_half_life_estimate_seconds"]),
                    "execution_feasibility_score_at_entry": float(row["execution_feasibility_score_at_entry"]),
                }
            )
        return payload

    def paper_equity_snapshot(self) -> dict:
        realized_row = self.db.fetchone("SELECT COALESCE(SUM(pnl), 0.0) AS pnl FROM fills")
        realized_pnl = float(realized_row["pnl"]) if realized_row else 0.0
        unrealized_pnl = 0.0
        for row in self.active_validation_positions():
            direction = 1.0 if row["trade_direction"] == "long" else -1.0
            notional_row = self.db.fetchone("SELECT notional FROM positions WHERE market_id = ?", (row["market_id"],))
            if notional_row is None:
                continue
            unrealized_pnl += float(notional_row["notional"]) * (row["current_mark_probability"] - row["market_probability_at_entry"])
        return {
            "starting_bankroll": self.starting_bankroll,
            "realized_pnl": realized_pnl,
            "unrealized_pnl": unrealized_pnl,
            "equity": self.starting_bankroll + realized_pnl + unrealized_pnl,
        }
