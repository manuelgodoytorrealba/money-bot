from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import json

from prediction_market_bot.db import Database
from prediction_market_bot.services.review import probability_bucket


class RecalibrationService:
    def __init__(self, settings: dict, db: Database) -> None:
        self.settings = settings
        self.db = db
        self.learning = settings["learning"]
        self.risk = settings["risk"]
        self.reports_dir = Path("reports")
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def generate_suggestions(self) -> list[dict]:
        rows = self.db.fetchall(
            """
            SELECT d.market_id, d.expected_value, d.model_probability, d.market_probability, d.allowed_size_fraction,
                   s.prior_probability
            FROM decisions d
            JOIN signals s ON s.market_id = d.market_id
            ORDER BY d.created_at DESC
            """
        )
        suggestions: list[dict] = []
        if len(rows) < self.learning["recalibration_min_samples"]:
            return suggestions

        ev_values = [float(row["expected_value"]) for row in rows]
        avg_ev = sum(ev_values) / len(ev_values)
        current_threshold = float(self.risk["min_ev_threshold"])
        step = float(self.learning["safe_adjustment_step"])
        lower, upper = self.risk["safe_ev_threshold_bounds"]
        if avg_ev < current_threshold:
            suggested = min(upper, current_threshold + step)
            suggestions.append(
                self._build_suggestion(
                    "min_ev_threshold",
                    current_threshold,
                    suggested,
                    "average_realized_decision_ev_below_current_threshold",
                    suggested <= upper,
                )
            )

        average_size = sum(float(row["allowed_size_fraction"]) for row in rows) / len(rows)
        current_kelly = float(self.risk["kelly_fraction"])
        k_lower, k_upper = self.risk["safe_kelly_fraction_bounds"]
        if average_size > float(self.risk["max_trade_fraction"]) * 0.85:
            suggested = max(k_lower, current_kelly - step)
            suggestions.append(
                self._build_suggestion(
                    "kelly_fraction",
                    current_kelly,
                    suggested,
                    "average_position_size_close_to_trade_cap",
                    suggested >= k_lower,
                )
            )

        priors: dict[str, list[float]] = defaultdict(list)
        signal_rows = self.db.fetchall(
            """
            SELECT ms.market_type, s.model_probability
            FROM signals s
            JOIN market_snapshots ms ON ms.market_id = s.market_id
            """
        )
        for row in signal_rows:
            priors[str(row["market_type"])].append(float(row["model_probability"]))
        report = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "base_rate_recommendations": {
                market_type: sum(values) / len(values) for market_type, values in priors.items() if values
            },
            "suggestions": suggestions,
        }
        filename = self.reports_dir / f"recalibration_{datetime.now(timezone.utc).date().isoformat()}.json"
        filename.write_text(json.dumps(report, indent=2))

        for suggestion in suggestions:
            self.db.execute(
                """
                INSERT INTO recalibration_suggestions (
                    suggestion_type, current_value, suggested_value, reason, safe_to_auto_apply, created_at, applied_at
                ) VALUES (?, ?, ?, ?, ?, ?, NULL)
                """,
                (
                    suggestion["suggestion_type"],
                    suggestion["current_value"],
                    suggestion["suggested_value"],
                    suggestion["reason"],
                    1 if suggestion["safe_to_auto_apply"] else 0,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
        return suggestions

    def generate_backtest_suggestions(self, run_id: str | None = None) -> list[dict]:
        params: tuple = ()
        where_clause = ""
        if run_id:
            where_clause = "WHERE run_id = ?"
            params = (run_id,)
        rows = self.db.fetchall(
            f"""
            SELECT asset, timeframe, trades_count, realized_pnl, win_rate, average_edge, max_drawdown_fraction,
                   calibration_error, profit_factor
            FROM backtest_metrics
            {where_clause}
            ORDER BY created_at DESC
            """,
            params,
        )
        suggestions: list[dict] = []
        for row in rows:
            asset = str(row["asset"])
            timeframe = str(row["timeframe"])
            if asset == "ALL":
                continue
            if (
                float(row["realized_pnl"]) < 0
                and float(row["profit_factor"]) < 1.0
                and float(row["calibration_error"]) > 0.49
                and int(row["trades_count"]) >= 10
            ):
                suggestions.append(
                    self._build_suggestion(
                        "block_market_slice",
                        None,
                        None,
                        f"consider_blocking_{asset}_{timeframe}_negative_pnl_bad_calibration",
                        False,
                    )
                )
            if float(row["max_drawdown_fraction"]) < -0.05:
                current = float(self.risk["kelly_fraction"])
                lower_bound = float(self.risk["safe_kelly_fraction_bounds"][0])
                suggested = max(lower_bound, current - float(self.learning["safe_adjustment_step"]))
                suggestions.append(
                    self._build_suggestion(
                        "kelly_fraction",
                        current,
                        suggested,
                        f"high_drawdown_detected_on_{asset}_{timeframe}",
                        True,
                    )
                )
            if float(row["calibration_error"]) > 0.49 and int(row["trades_count"]) >= 20:
                current_threshold = float(self.risk["min_confidence_score"])
                suggestions.append(
                    self._build_suggestion(
                        "min_confidence_score",
                        current_threshold,
                        min(0.90, current_threshold + float(self.learning["safe_adjustment_step"]) * 4),
                        f"raise_confidence_threshold_{asset}_{timeframe}_bad_calibration",
                        True,
                    )
                )
            if float(row["realized_pnl"]) > 0 and float(row["profit_factor"]) > 1.05 and float(row["calibration_error"]) < 0.47:
                suggestions.append(
                    self._build_suggestion(
                        "promising_market_slice",
                        None,
                        None,
                        f"promising_{asset}_{timeframe}_consider_priority_monitoring",
                        False,
                    )
                )
        return suggestions

    def detect_degradation(self, run_id: str) -> list[str]:
        rows = self.db.fetchall(
            """
            SELECT pnl, outcome, model_probability FROM backtest_trades
            WHERE run_id = ?
            ORDER BY opened_at DESC
            """,
            (run_id,),
        )
        if len(rows) < 20:
            return []
        recent = rows[:20]
        baseline = rows
        recent_hit = sum(1 for row in recent if float(row["pnl"]) > 0) / len(recent)
        baseline_hit = sum(1 for row in baseline if float(row["pnl"]) > 0) / len(baseline)
        alerts: list[str] = []
        if recent_hit + 0.10 < baseline_hit:
            alerts.append(
                f"recent_win_rate_degraded recent={recent_hit:.4f} baseline={baseline_hit:.4f}"
            )
        recent_calibration = sum(abs(float(row["model_probability"]) - int(row["outcome"])) for row in recent) / len(recent)
        baseline_calibration = sum(abs(float(row["model_probability"]) - int(row["outcome"])) for row in baseline) / len(baseline)
        if recent_calibration > baseline_calibration + 0.05:
            alerts.append(
                "recent_calibration_error_worse_than_baseline"
            )
        return alerts

    def refresh_runtime_metrics(self) -> dict:
        decisions = self.db.fetchall("SELECT * FROM decisions ORDER BY created_at DESC")
        positions = self.db.fetchall("SELECT * FROM positions ORDER BY opened_at DESC")
        exits = self.db.fetchall("SELECT * FROM paper_position_exits ORDER BY exited_at DESC")
        latest_marks = self.db.fetchall(
            """
            SELECT ppm.market_id, ppm.mark_probability, ppm.unrealized_pnl, ppm.created_at
            FROM paper_position_marks ppm
            JOIN (
                SELECT market_id, MAX(id) AS max_id
                FROM paper_position_marks
                GROUP BY market_id
            ) latest ON latest.market_id = ppm.market_id AND latest.max_id = ppm.id
            """
        )
        by_bucket: dict[str, dict[str, float]] = defaultdict(lambda: {"count": 0, "avg_edge": 0.0, "avg_ev": 0.0})
        by_action: dict[str, int] = defaultdict(int)
        by_market_type: dict[str, dict[str, float]] = defaultdict(lambda: {"count": 0, "entered": 0, "avg_edge": 0.0})
        by_exit_reason: dict[str, int] = defaultdict(int)

        snapshot_types = {
            str(row["market_id"]): str(row["market_type"])
            for row in self.db.fetchall(
                """
                SELECT pms.market_id, pms.market_type
                FROM paper_market_state pms
                JOIN (
                    SELECT market_id, MAX(id) AS max_id
                    FROM paper_market_state
                    GROUP BY market_id
                ) latest ON latest.market_id = pms.market_id AND latest.max_id = pms.id
                """
            )
        }

        for row in decisions:
            bucket = probability_bucket(float(row["model_probability"]))
            bucket_stats = by_bucket[bucket]
            bucket_stats["count"] += 1
            bucket_stats["avg_edge"] += float(row["edge"])
            bucket_stats["avg_ev"] += float(row["expected_value"])
            action = str(row["action"])
            by_action[action] += 1
            market_type = snapshot_types.get(str(row["market_id"]), "unknown")
            type_stats = by_market_type[market_type]
            type_stats["count"] += 1
            type_stats["avg_edge"] += float(row["edge"])
            if action in {"enter", "scale_in"}:
                type_stats["entered"] += 1

        for stats in by_bucket.values():
            if stats["count"]:
                stats["avg_edge"] /= stats["count"]
                stats["avg_ev"] /= stats["count"]
        for stats in by_market_type.values():
            if stats["count"]:
                stats["avg_edge"] /= stats["count"]
                stats["enter_rate"] = stats["entered"] / stats["count"]
        for row in exits:
            by_exit_reason[str(row["exit_reason"])] += 1

        unrealized_total = sum(float(row["unrealized_pnl"]) for row in latest_marks)
        runtime_metrics = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "decisions_count": len(decisions),
            "open_positions": len(positions),
            "exits_count": len(exits),
            "latest_unrealized_pnl": unrealized_total,
            "actions": dict(by_action),
            "exit_reasons": dict(by_exit_reason),
            "probability_buckets": dict(by_bucket),
            "market_types": dict(by_market_type),
        }
        refreshed_at = datetime.now(timezone.utc).isoformat()
        for scope, metrics in (
            ("runtime_overall", runtime_metrics),
            ("runtime_actions", dict(by_action)),
            ("runtime_probability_buckets", dict(by_bucket)),
            ("runtime_market_types", dict(by_market_type)),
        ):
            self.db.execute(
                """
                INSERT INTO learned_metrics (metric_scope, metric_key, sample_count, metric_json, refreshed_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    scope,
                    "current",
                    len(decisions),
                    json.dumps(metrics),
                    refreshed_at,
                ),
            )
        filename = self.reports_dir / f"runtime_metrics_{datetime.now(timezone.utc).date().isoformat()}.json"
        filename.write_text(json.dumps(runtime_metrics, indent=2))
        return runtime_metrics

    @staticmethod
    def _build_suggestion(
        suggestion_type: str,
        current_value: float,
        suggested_value: float,
        reason: str,
        safe_to_auto_apply: bool,
    ) -> dict:
        return {
            "suggestion_type": suggestion_type,
            "current_value": current_value,
            "suggested_value": suggested_value,
            "reason": reason,
            "safe_to_auto_apply": safe_to_auto_apply,
        }
