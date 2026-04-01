from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median

from prediction_market_bot.db import Database
from prediction_market_bot.models.core import DecisionRecord, MarketSnapshot, ReplayTradeOutcome, SignalEvaluation
from prediction_market_bot.services.latency_execution import LatencyClosedTrade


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

    def record_latency_trade(self, trade: LatencyClosedTrade) -> int:
        self.db.execute(
            """
            INSERT INTO latency_trades (
                market_id, direction, entry_price, exit_price, edge_at_entry, edge_at_exit,
                captured_fraction, mfe, mae, time_in_trade_seconds, exit_reason, created_at,
                slippage_cost, fees_cost, net_pnl, expected_pnl, edge_capture_ratio, latency_advantage_score,
                is_event_driven, edge_survival_time_ms, asset_symbol, movement_capture,
                velocity_1s, micro_velocity, velocity_5s, price_acceleration, tick_direction_changes, momentum_strength, momentum_decay_rate, velocity_drop_after_peak, reversal_signal, reversal_strength, trade_quality_score, trade_quality_level, entry_type, is_momentum_trade,
                profit_per_second, entry_latency_ms, exit_latency_ms, strategy_mode, market_regime, activation_time,
                entry_time_in_window_seconds, seconds_to_close_at_entry, late_entry_mode
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                trade.market_id,
                getattr(trade, "direction", ""),
                getattr(trade, "entry_price", 0.0),
                getattr(trade, "exit_price", 0.0),
                getattr(trade, "edge_at_entry", getattr(trade, "entry_edge", 0.0)),
                trade.edge_at_exit,
                trade.captured_fraction,
                trade.mfe,
                trade.mae,
                trade.time_in_trade_seconds,
                getattr(trade, "exit_reason", getattr(trade, "reason", "")),
                getattr(trade, "closed_at", datetime.now(timezone.utc)).isoformat(),
                getattr(trade, "slippage_cost", 0.0),
                getattr(trade, "fees_cost", 0.0),
                getattr(trade, "net_pnl", 0.0),
                getattr(trade, "expected_pnl", 0.0),
                getattr(trade, "edge_capture_ratio", 0.0),
                getattr(trade, "latency_advantage_score", 0.0),
                1 if getattr(trade, "is_event_driven", False) else 0,
                getattr(trade, "edge_survival_time_ms", 0.0),
                getattr(trade, "asset_symbol", ""),
                getattr(trade, "movement_capture", 0.0),
                getattr(trade, "velocity_1s", 0.0),
                getattr(trade, "micro_velocity", 0.0),
                getattr(trade, "velocity_5s", 0.0),
                getattr(trade, "price_acceleration", 0.0),
                getattr(trade, "tick_direction_changes", 0),
                getattr(trade, "momentum_strength", 0.0),
                getattr(trade, "momentum_decay_rate", 0.0),
                getattr(trade, "velocity_drop_after_peak", 0.0),
                1 if getattr(trade, "reversal_signal", False) else 0,
                getattr(trade, "reversal_strength", 0.0),
                getattr(trade, "trade_quality_score", 0.0),
                getattr(trade, "trade_quality_level", ""),
                getattr(trade, "entry_type", ""),
                1 if getattr(trade, "is_momentum_trade", False) else 0,
                getattr(trade, "profit_per_second", 0.0),
                getattr(trade, "entry_latency_ms", 0.0),
                getattr(trade, "exit_latency_ms", 0.0),
                getattr(trade, "strategy_mode", "latency_hft"),
                getattr(trade, "market_regime", ""),
                getattr(trade, "activation_time", ""),
                getattr(trade, "entry_time_in_window_seconds", 0.0),
                getattr(trade, "seconds_to_close_at_entry", 0.0),
                1 if getattr(trade, "late_entry_mode", False) else 0,
            ),
        )
        row = self.db.fetchone("SELECT COUNT(*) AS n FROM latency_trades")
        return int(row["n"]) if row is not None else 0

    def compute_latency_metrics(self, strategy_mode: str | None = None) -> dict:
        if strategy_mode:
            rows = [dict(row) for row in self.db.fetchall("SELECT * FROM latency_trades WHERE strategy_mode = ? ORDER BY created_at DESC", (strategy_mode,))]
        else:
            rows = [dict(row) for row in self.db.fetchall("SELECT * FROM latency_trades ORDER BY created_at DESC")]
        total_trades = len(rows)

        def _effective_entry_edge(row: dict) -> float:
            stored = float(row.get("edge_at_entry") or 0.0)
            if abs(stored) > 1e-12:
                return stored
            capture_ratio = float(row.get("edge_capture_ratio") or 0.0)
            captured_fraction = float(row.get("captured_fraction") or 0.0)
            if abs(capture_ratio) > 1e-12:
                return abs(captured_fraction / capture_ratio)
            return 0.0

        if total_trades == 0:
            return {
                "total_trades": 0,
                "win_rate": 0.0,
                "avg_captured_fraction": 0.0,
                "median_captured_fraction": 0.0,
                "avg_time_in_trade": 0.0,
                "timeout_rate": 0.0,
                "convergence_rate": 0.0,
                "edge_decay_rate": 0.0,
                "adverse_exit_rate": 0.0,
                "avg_edge_at_entry": 0.0,
                "avg_edge_capture_ratio": 0.0,
                "avg_net_pnl": 0.0,
                "win_rate_real": 0.0,
                "avg_slippage": 0.0,
                "latency_advantage_score": 0.0,
                "event_trades": 0,
                "event_avg_pnl": 0.0,
                "event_capture_ratio": 0.0,
                "event_timeout_rate": 0.0,
                "avg_edge_survival_time_ms": 0.0,
                "avg_movement_capture": 0.0,
                "avg_profit_per_second": 0.0,
                "avg_entry_latency_ms": 0.0,
                "avg_exit_latency_ms": 0.0,
                "avg_trade_duration": 0.0,
                "momentum_win_rate": 0.0,
                "avg_velocity_entry": 0.0,
                "trades_by_regime": {},
                "pnl_by_regime": {},
                "win_rate_by_regime": {},
                "trades_by_asset": {},
                "pnl_by_asset": {},
                "win_rate_by_asset": {},
                "last_activation_time": "",
                "trades_after_activation": 0,
                "pnl_after_activation": 0.0,
                "momentum_performance": {},
                "market_type_performance": {},
                "by_market": {},
                "recent_trades": [],
                "pnl_by_entry_timing": {},
                "win_rate_by_entry_timing": {},
                "pnl_by_entry_type": {},
                "win_rate_by_entry_type": {},
                "pnl_by_reversal": 0.0,
                "win_rate_reversal": 0.0,
                "reversal_success_rate": 0.0,
                "pnl_by_quality": {},
                "win_rate_by_quality": {},
                }
        captured = [float(row["captured_fraction"]) for row in rows]
        times = [float(row["time_in_trade_seconds"]) for row in rows]
        edges = [_effective_entry_edge(row) for row in rows]
        capture_ratios = [float(row["edge_capture_ratio"] or 0.0) for row in rows]
        net_pnls = [float(row["net_pnl"] or 0.0) for row in rows]
        slippages = [float(row["slippage_cost"] or 0.0) for row in rows]
        latency_scores = [float(row["latency_advantage_score"] or 0.0) for row in rows]
        survival_times = [float(row["edge_survival_time_ms"] or 0.0) for row in rows]
        movement_captures = [float(row["movement_capture"] or 0.0) for row in rows]
        profit_per_seconds = [float(row["profit_per_second"] or 0.0) for row in rows]
        entry_latencies = [float(row["entry_latency_ms"] or 0.0) for row in rows]
        exit_latencies = [float(row["exit_latency_ms"] or 0.0) for row in rows]
        event_rows = [row for row in rows if int(row.get("is_event_driven") or 0) == 1]
        momentum_rows = [row for row in rows if int(row.get("is_momentum_trade") or 0) == 1]
        reversal_rows = [row for row in rows if str(row.get("entry_type") or "") == "REVERSAL"]
        activation_rows = [row for row in rows if str(row.get("activation_time") or "").strip()]
        reason_counts = {
            "timeout_exit": 0,
            "convergence_exit": 0,
            "edge_decay_exit": 0,
            "adverse_move_exit": 0,
        }
        for row in rows:
            reason = str(row["exit_reason"])
            if reason in reason_counts:
                reason_counts[reason] += 1
        return {
            "total_trades": total_trades,
            "win_rate": sum(1 for value in captured if value > 0.0) / total_trades,
            "avg_captured_fraction": mean(captured),
            "median_captured_fraction": median(captured),
            "avg_time_in_trade": mean(times),
            "timeout_rate": reason_counts["timeout_exit"] / total_trades,
            "convergence_rate": reason_counts["convergence_exit"] / total_trades,
            "edge_decay_rate": reason_counts["edge_decay_exit"] / total_trades,
            "adverse_exit_rate": reason_counts["adverse_move_exit"] / total_trades,
            "avg_edge_at_entry": mean(edges),
            "avg_edge_capture_ratio": mean(capture_ratios),
            "avg_net_pnl": mean(net_pnls),
            "win_rate_real": sum(1 for value in net_pnls if value > 0.0) / total_trades,
            "avg_slippage": mean(slippages),
            "latency_advantage_score": mean(latency_scores),
            "event_trades": len(event_rows),
            "event_avg_pnl": mean([float(row["net_pnl"] or 0.0) for row in event_rows]) if event_rows else 0.0,
            "event_capture_ratio": mean([float(row["edge_capture_ratio"] or 0.0) for row in event_rows]) if event_rows else 0.0,
            "event_timeout_rate": (
                sum(1 for row in event_rows if str(row["exit_reason"]) == "timeout_exit") / len(event_rows)
                if event_rows
                else 0.0
            ),
            "avg_edge_survival_time_ms": mean(survival_times),
            "avg_movement_capture": mean(movement_captures),
            "avg_profit_per_second": mean(profit_per_seconds),
            "avg_entry_latency_ms": mean(entry_latencies),
            "avg_exit_latency_ms": mean(exit_latencies),
            "avg_trade_duration": mean(times),
            "momentum_win_rate": (
                sum(1 for row in momentum_rows if float(row.get("net_pnl") or 0.0) > 0.0) / len(momentum_rows)
                if momentum_rows
                else 0.0
            ),
            "avg_velocity_entry": (
                mean(max(float(row.get("velocity_1s") or 0.0), float(row.get("velocity_5s") or 0.0)) for row in momentum_rows)
                if momentum_rows
                else 0.0
            ),
            "trades_by_regime": self._trades_by_regime(rows),
            "pnl_by_regime": self._pnl_by_regime(rows),
            "win_rate_by_regime": self._win_rate_by_regime(rows),
            "trades_by_asset": self._trades_by_asset(rows),
            "pnl_by_asset": self._pnl_by_asset(rows),
            "win_rate_by_asset": self._win_rate_by_asset(rows),
            "last_activation_time": str(activation_rows[0].get("activation_time") or "") if activation_rows else "",
            "trades_after_activation": len(activation_rows),
            "pnl_after_activation": mean(float(row.get("net_pnl") or 0.0) for row in activation_rows) if activation_rows else 0.0,
            "momentum_performance": self.compute_momentum_performance(rows=rows),
            "market_type_performance": self.compute_latency_market_type_performance(rows=rows),
            "by_market": self.compute_latency_metrics_by_market(rows=rows),
            "recent_trades": rows[:5],
            "pnl_by_entry_timing": self._pnl_by_entry_timing(rows),
            "win_rate_by_entry_timing": self._win_rate_by_entry_timing(rows),
            "pnl_by_entry_type": self._pnl_by_entry_type(rows),
            "win_rate_by_entry_type": self._win_rate_by_entry_type(rows),
            "pnl_by_reversal": mean(float(row.get("net_pnl") or 0.0) for row in reversal_rows) if reversal_rows else 0.0,
            "win_rate_reversal": (
                sum(1 for row in reversal_rows if float(row.get("net_pnl") or 0.0) > 0.0) / len(reversal_rows)
                if reversal_rows
                else 0.0
            ),
            "reversal_success_rate": (
                sum(1 for row in reversal_rows if float(row.get("movement_capture") or 0.0) > 0.0) / len(reversal_rows)
                if reversal_rows
                else 0.0
            ),
            "pnl_by_quality": self._pnl_by_quality(rows),
            "win_rate_by_quality": self._win_rate_by_quality(rows),
        }

    @staticmethod
    def _trades_by_regime(rows: list[dict]) -> dict[str, int]:
        out: dict[str, int] = {}
        for row in rows:
            regime = str(row.get("market_regime") or "UNKNOWN")
            out[regime] = out.get(regime, 0) + 1
        return out

    @staticmethod
    def _pnl_by_regime(rows: list[dict]) -> dict[str, float]:
        grouped: dict[str, list[float]] = {}
        for row in rows:
            regime = str(row.get("market_regime") or "UNKNOWN")
            grouped.setdefault(regime, []).append(float(row.get("net_pnl") or 0.0))
        return {regime: mean(values) for regime, values in grouped.items()}

    @staticmethod
    def _win_rate_by_regime(rows: list[dict]) -> dict[str, float]:
        grouped: dict[str, list[float]] = {}
        for row in rows:
            regime = str(row.get("market_regime") or "UNKNOWN")
            grouped.setdefault(regime, []).append(float(row.get("net_pnl") or 0.0))
        return {
            regime: (sum(1 for value in values if value > 0.0) / len(values))
            for regime, values in grouped.items()
        }

    @staticmethod
    def _trades_by_asset(rows: list[dict]) -> dict[str, int]:
        out: dict[str, int] = {}
        for row in rows:
            asset = str(row.get("asset_symbol") or "UNKNOWN")
            out[asset] = out.get(asset, 0) + 1
        return out

    @staticmethod
    def _pnl_by_asset(rows: list[dict]) -> dict[str, float]:
        grouped: dict[str, list[float]] = {}
        for row in rows:
            asset = str(row.get("asset_symbol") or "UNKNOWN")
            grouped.setdefault(asset, []).append(float(row.get("net_pnl") or 0.0))
        return {asset: mean(values) for asset, values in grouped.items()}

    @staticmethod
    def _win_rate_by_asset(rows: list[dict]) -> dict[str, float]:
        grouped: dict[str, list[float]] = {}
        for row in rows:
            asset = str(row.get("asset_symbol") or "UNKNOWN")
            grouped.setdefault(asset, []).append(float(row.get("net_pnl") or 0.0))
        return {
            asset: (sum(1 for value in values if value > 0.0) / len(values))
            for asset, values in grouped.items()
        }

    @staticmethod
    def _entry_timing_label(row: dict) -> str:
        return "late" if int(row.get("late_entry_mode") or 0) == 1 or float(row.get("seconds_to_close_at_entry") or 0.0) < 60.0 else "early"

    @staticmethod
    def _entry_type_label(row: dict) -> str:
        return str(row.get("entry_type") or "UNKNOWN")

    @staticmethod
    def _quality_label(row: dict) -> str:
        return str(row.get("trade_quality_level") or "UNKNOWN")

    @classmethod
    def _pnl_by_entry_timing(cls, rows: list[dict]) -> dict[str, float]:
        grouped: dict[str, list[float]] = {}
        for row in rows:
            label = cls._entry_timing_label(row)
            grouped.setdefault(label, []).append(float(row.get("net_pnl") or 0.0))
        return {label: mean(values) for label, values in grouped.items()}

    @classmethod
    def _win_rate_by_entry_timing(cls, rows: list[dict]) -> dict[str, float]:
        grouped: dict[str, list[float]] = {}
        for row in rows:
            label = cls._entry_timing_label(row)
            grouped.setdefault(label, []).append(float(row.get("net_pnl") or 0.0))
        return {
            label: (sum(1 for value in values if value > 0.0) / len(values))
            for label, values in grouped.items()
        }

    @classmethod
    def _pnl_by_entry_type(cls, rows: list[dict]) -> dict[str, float]:
        grouped: dict[str, list[float]] = {}
        for row in rows:
            label = cls._entry_type_label(row)
            grouped.setdefault(label, []).append(float(row.get("net_pnl") or 0.0))
        return {label: mean(values) for label, values in grouped.items()}

    @classmethod
    def _win_rate_by_entry_type(cls, rows: list[dict]) -> dict[str, float]:
        grouped: dict[str, list[float]] = {}
        for row in rows:
            label = cls._entry_type_label(row)
            grouped.setdefault(label, []).append(float(row.get("net_pnl") or 0.0))
        return {
            label: (sum(1 for value in values if value > 0.0) / len(values))
            for label, values in grouped.items()
        }

    @classmethod
    def _pnl_by_quality(cls, rows: list[dict]) -> dict[str, float]:
        grouped: dict[str, list[float]] = {}
        for row in rows:
            label = cls._quality_label(row)
            grouped.setdefault(label, []).append(float(row.get("net_pnl") or 0.0))
        return {label: mean(values) for label, values in grouped.items()}

    @classmethod
    def _win_rate_by_quality(cls, rows: list[dict]) -> dict[str, float]:
        grouped: dict[str, list[float]] = {}
        for row in rows:
            label = cls._quality_label(row)
            grouped.setdefault(label, []).append(float(row.get("net_pnl") or 0.0))
        return {
            label: (sum(1 for value in values if value > 0.0) / len(values))
            for label, values in grouped.items()
        }

    def compute_momentum_performance(self, rows: list[dict] | None = None) -> dict[str, dict]:
        market_rows = rows or [dict(row) for row in self.db.fetchall("SELECT * FROM latency_trades ORDER BY created_at DESC")]
        momentum_rows = [row for row in market_rows if int(row.get("is_momentum_trade") or 0) == 1]
        if not momentum_rows:
            return {}
        grouped: dict[str, list[dict]] = {}
        for row in momentum_rows:
            asset_symbol = str(row.get("asset_symbol") or "UNKNOWN")
            grouped.setdefault(asset_symbol, []).append(row)
        summary: dict[str, dict] = {}
        for asset_symbol, rows_for_asset in grouped.items():
            net_pnls = [float(row.get("net_pnl") or 0.0) for row in rows_for_asset]
            velocities = [
                max(float(row.get("micro_velocity") or 0.0), float(row.get("velocity_1s") or 0.0), float(row.get("velocity_5s") or 0.0))
                for row in rows_for_asset
            ]
            summary[asset_symbol] = {
                "trades": len(rows_for_asset),
                "avg_velocity": mean(velocities),
                "win_rate": sum(1 for value in net_pnls if value > 0.0) / len(rows_for_asset),
                "avg_net_pnl": mean(net_pnls),
                "avg_movement_capture": mean(float(row.get("movement_capture") or 0.0) for row in rows_for_asset),
            }
        return summary

    def compute_latency_market_type_performance(self, rows: list[dict] | None = None) -> dict[str, dict]:
        market_rows = rows or [dict(row) for row in self.db.fetchall("SELECT * FROM latency_trades ORDER BY created_at DESC")]
        grouped: dict[str, list[dict]] = {}
        for row in market_rows:
            asset_symbol = str(row.get("asset_symbol") or "UNKNOWN")
            grouped.setdefault(asset_symbol, []).append(row)
        summary: dict[str, dict] = {}
        for asset_symbol, rows_for_asset in grouped.items():
            summary[asset_symbol] = {
                "trades": len(rows_for_asset),
                "avg_net_pnl": mean(float(row.get("net_pnl") or 0.0) for row in rows_for_asset),
                "avg_movement_capture": mean(float(row.get("movement_capture") or 0.0) for row in rows_for_asset),
            }
        return summary

    def compute_latency_metrics_by_market(self, rows: list[dict] | None = None) -> dict[str, dict]:
        market_rows = rows or [dict(row) for row in self.db.fetchall("SELECT * FROM latency_trades ORDER BY created_at DESC")]

        def _effective_entry_edge(row: dict) -> float:
            stored = float(row.get("edge_at_entry") or 0.0)
            if abs(stored) > 1e-12:
                return stored
            capture_ratio = float(row.get("edge_capture_ratio") or 0.0)
            captured_fraction = float(row.get("captured_fraction") or 0.0)
            if abs(capture_ratio) > 1e-12:
                return abs(captured_fraction / capture_ratio)
            return 0.0

        grouped: dict[str, list[dict]] = {}
        for row in market_rows:
            market_id = str(row.get("market_id") or "")
            if not market_id:
                continue
            grouped.setdefault(market_id, []).append(row)

        summary: dict[str, dict] = {}
        for market_id, rows_for_market in grouped.items():
            trade_count = len(rows_for_market)
            if trade_count == 0:
                continue
            timeout_count = sum(1 for row in rows_for_market if str(row.get("exit_reason") or "") == "timeout_exit")
            capture_ratios = [float(row.get("edge_capture_ratio") or 0.0) for row in rows_for_market]
            net_pnls = [float(row.get("net_pnl") or 0.0) for row in rows_for_market]
            summary[market_id] = {
                "trades_count": trade_count,
                "avg_net_pnl": mean(net_pnls),
                "timeout_rate": timeout_count / trade_count,
                "capture_ratio": mean(capture_ratios),
                "avg_edge_at_entry": mean(_effective_entry_edge(row) for row in rows_for_market),
                "last_trade_at": str(rows_for_market[0].get("created_at") or ""),
            }
        return summary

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
