from __future__ import annotations

import hashlib
import json
import tempfile
from datetime import datetime, timezone
from collections import defaultdict
from statistics import mean
from pathlib import Path
from uuid import uuid4

from prediction_market_bot.adapters.historical_data import HistoricalDatasetStorage
from prediction_market_bot.db import Database
from prediction_market_bot.logging_setup import JsonlAuditLogger
from prediction_market_bot.models.core import BacktestRunSummary, ReplayTradeOutcome
from prediction_market_bot.models.enums import AppMode
from prediction_market_bot.services.correlation import CorrelatedMarketScanner
from prediction_market_bot.services.datasets import HistoricalDatasetService
from prediction_market_bot.services.decision_engine import DecisionEngine
from prediction_market_bot.services.ev import ExpectedValueGate
from prediction_market_bot.services.execution import ExecutionRouter
from prediction_market_bot.services.features import FeatureEngineeringService
from prediction_market_bot.services.opportunity import OpportunityManager
from prediction_market_bot.services.performance import PerformanceTracker
from prediction_market_bot.services.probability import ProbabilityRevisionEngine
from prediction_market_bot.services.recalibration import RecalibrationService
from prediction_market_bot.services.replay import BacktestReportWriter, ReplaySnapshotFactory, metrics_from_outcomes
from prediction_market_bot.services.review import ManualReviewService
from prediction_market_bot.services.risk import RiskGuardrails
from prediction_market_bot.services.sizing import PositionSizingController
from prediction_market_bot.services.walkforward_trust import WalkForwardTrustState


class BacktestingService:
    def __init__(self, settings: dict, db: Database) -> None:
        self.settings = settings
        self.db = db
        self.storage = HistoricalDatasetStorage()
        self.datasets = HistoricalDatasetService(db, self.storage)
        self.features = FeatureEngineeringService(settings)
        self.snapshot_factory = ReplaySnapshotFactory(
            prediction_horizon_bars=int(settings["training"]["prediction_horizon_bars"])
        )
        self.performance = PerformanceTracker(db)
        self.report_writer = BacktestReportWriter()
        self.recalibration = RecalibrationService(settings, db)
        self.starting_bankroll = float(settings["risk"]["starting_bankroll"])

    def run(
        self,
        source: str,
        assets: list[str],
        timeframes: list[str],
        run_label: str = "backtest",
        settings_override: dict | None = None,
    ) -> BacktestRunSummary:
        effective_settings = settings_override or self.settings
        started_at = datetime.now(timezone.utc)
        run_id = uuid4().hex[:12]
        config_hash = self._config_hash(effective_settings)
        self.db.execute(
            """
            INSERT INTO backtest_runs (
                run_id, run_label, source, assets_json, timeframes_json, config_hash, started_at, completed_at, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, '')
            """,
            (
                run_id,
                run_label,
                source,
                json.dumps(assets),
                json.dumps(timeframes),
                config_hash,
                started_at.isoformat(),
            ),
        )

        trust_state = WalkForwardTrustState(effective_settings, db=self.db)
        probability = ProbabilityRevisionEngine(effective_settings, db=self.db, trust_state=trust_state)
        ev_gate = ExpectedValueGate(effective_settings)
        sizing = PositionSizingController(effective_settings)
        correlation = CorrelatedMarketScanner(effective_settings)
        risk = RiskGuardrails(effective_settings, self.db)
        execution = ExecutionRouter(AppMode.PAPER, effective_settings, self.db)
        opportunity_manager = OpportunityManager(effective_settings)
        decision_engine = DecisionEngine(
            probability=probability,
            ev_gate=ev_gate,
            sizing=sizing,
            correlation=correlation,
            risk=risk,
            execution=execution,
            performance=self.performance,
            opportunity_manager=opportunity_manager,
            audit=JsonlAuditLogger("logs/backtest_events.jsonl"),
        )

        grouped = self._load_featured_datasets(source, assets, timeframes)
        outcomes: list[ReplayTradeOutcome] = []
        evaluation_records: list[dict] = []
        opportunities_count = 0
        for batch in self._iterate_batches(grouped):
            for item in batch:
                snapshot = item["snapshot"]
                related = [
                    candidate["snapshot"]
                    for candidate in batch
                    if candidate["snapshot"].market_id != snapshot.market_id
                ]
                opportunities_count += 1
                decision, order, signal = decision_engine.evaluate_snapshot(
                    snapshot,
                    related,
                    reference_time=snapshot.timestamp,
                )
                outcome = item["outcome"]
                realized_pnl = 0.0
                if order and outcome >= 0:
                    pnl = self._prediction_market_pnl(order.notional, decision.market_probability, outcome)
                    realized_pnl = pnl
                    replay_outcome = ReplayTradeOutcome(
                        market_id=decision.market_id,
                        opportunity_id=decision.opportunity_id,
                        source=item["candle"].source,
                        asset=item["candle"].asset,
                        timeframe=item["candle"].timeframe,
                        opened_at=snapshot.timestamp,
                        resolved_at=item["resolved_at"],
                        entry_probability=decision.market_probability,
                        model_probability=decision.model_probability,
                        size_fraction=decision.allowed_size_fraction,
                        notional=order.notional,
                        outcome=outcome,
                        pnl=pnl,
                        expected_value=decision.expected_value,
                    )
                    execution.settle_position(
                        market_id=decision.market_id,
                        pnl=pnl,
                        resolved_probability=float(outcome),
                        resolved_at=item["resolved_at"],
                    )
                    opportunity_manager.register_trade_result(
                        f"{item['candle'].asset}:{item['candle'].timeframe}",
                        pnl,
                    )
                    trust_state.update(
                        probability=decision.model_probability,
                        asset=item["candle"].asset,
                        timeframe=item["candle"].timeframe,
                        regime=signal.regime,
                        outcome=outcome,
                        pnl=pnl,
                    )
                    self.performance.record_backtest_trade(run_id, replay_outcome)
                    outcomes.append(replay_outcome)
                evaluation_records.append(
                    {
                        "asset": item["candle"].asset,
                        "timeframe": item["candle"].timeframe,
                        "regime": signal.regime,
                        "signal_labels": signal.signal_labels,
                        "decision_action": decision.action.value,
                        "model_probability": decision.model_probability,
                        "market_probability": decision.market_probability,
                        "edge": decision.edge,
                        "expected_value": decision.expected_value,
                        "confidence_score": signal.confidence_score,
                        "signal_quality_score": signal.signal_quality_score,
                        "opportunity_id": decision.opportunity_id,
                        "persistence_score": decision.persistence_score,
                        "signal_consistency_score": decision.signal_consistency_score,
                        "regime_confidence": decision.regime_confidence,
                        "edge_persistence_score": decision.edge_persistence_score,
                        "cluster_score": decision.cluster_score,
                        "scale_factor": decision.scale_factor,
                        "trailing_exit_triggered": decision.trailing_exit_triggered,
                        "probability_trust_score": signal.probability_trust_score,
                        "bucket_trust_score": signal.bucket_trust_score,
                        "slice_trust_score": signal.slice_trust_score,
                        "regime_trust_score": signal.regime_trust_score,
                        "bucket_calibration_error": signal.bucket_calibration_error,
                        "slice_calibration_error": signal.slice_calibration_error,
                        "regime_calibration_error": signal.regime_calibration_error,
                        "bucket_sample_size": signal.bucket_sample_size,
                        "trust_tier": signal.trust_tier,
                        "walkforward_trust_score": signal.walkforward_trust_score,
                        "bootstrap_trust_score": signal.bootstrap_trust_score,
                        "outcome": outcome,
                        "realized_pnl": realized_pnl,
                        "entered": order is not None,
                    }
                )

        metrics = self._persist_metrics(
            run_id,
            outcomes,
            opportunities_count,
            run_label,
            opportunity_counts_by_slice={key: len(value) for key, value in grouped.items()},
            evaluation_records=evaluation_records,
        )
        suggestions = self.recalibration.generate_backtest_suggestions(run_id)
        degradation = self.recalibration.detect_degradation(run_id)
        metrics["suggestions"] = [item["reason"] for item in suggestions] + degradation
        completed_at = datetime.now(timezone.utc)
        self.db.execute(
            "UPDATE backtest_runs SET completed_at = ? WHERE run_id = ?",
            (completed_at.isoformat(), run_id),
        )
        summary = BacktestRunSummary(
            run_id=run_id,
            run_label=run_label,
            source=source,
            started_at=started_at,
            completed_at=completed_at,
            metrics=metrics,
        )
        self.report_writer.write(summary)
        return summary

    def compare_configs(
        self,
        source: str,
        assets: list[str],
        timeframes: list[str],
        candidate_settings: dict,
    ) -> dict:
        baseline = self.run(source, assets, timeframes, run_label="baseline")
        candidate = self.run(source, assets, timeframes, run_label="candidate", settings_override=candidate_settings)
        comparison = {
            "baseline_run_id": baseline.run_id,
            "candidate_run_id": candidate.run_id,
            "baseline_overall": baseline.metrics["overall"],
            "candidate_overall": candidate.metrics["overall"],
            "pnl_delta": candidate.metrics["overall"]["realized_pnl"] - baseline.metrics["overall"]["realized_pnl"],
            "win_rate_delta": candidate.metrics["overall"]["win_rate"] - baseline.metrics["overall"]["win_rate"],
            "drawdown_delta": candidate.metrics["overall"]["max_drawdown_fraction"] - baseline.metrics["overall"]["max_drawdown_fraction"],
            "profit_factor_delta": candidate.metrics["overall"]["profit_factor"] - baseline.metrics["overall"]["profit_factor"],
            "calibration_error_delta": candidate.metrics["overall"]["calibration_error"] - baseline.metrics["overall"]["calibration_error"],
            "trades_count_delta": candidate.metrics["overall"]["trades_count"] - baseline.metrics["overall"]["trades_count"],
            "stability_score_delta": candidate.metrics["overall"]["stability_score"] - baseline.metrics["overall"]["stability_score"],
            "robustness_score_delta": candidate.metrics["overall"]["robustness_score"] - baseline.metrics["overall"]["robustness_score"],
            "walkforward_trust_delta": candidate.metrics["overall"]["avg_walkforward_trust_score"] - baseline.metrics["overall"]["avg_walkforward_trust_score"],
            "bootstrap_trust_delta": candidate.metrics["overall"]["avg_bootstrap_trust_score"] - baseline.metrics["overall"]["avg_bootstrap_trust_score"],
        }
        winner, rationale = self._pick_better_configuration(
            baseline_metrics=baseline.metrics["overall"],
            candidate_metrics=candidate.metrics["overall"],
        )
        comparison["winner"] = winner
        comparison["winner_rationale"] = rationale
        target = self.report_writer.reports_root / f"compare_{baseline.run_id}_{candidate.run_id}.json"
        target.write_text(json.dumps(comparison, indent=2))
        return comparison

    def inspect(
        self,
        source: str,
        assets: list[str],
        timeframes: list[str],
        limit: int = 10,
        entered_only: bool = False,
    ) -> dict:
        grouped = self._load_featured_datasets(source, assets, timeframes)
        ordered: list[dict] = []
        for batch in self._iterate_batches(grouped):
            ordered.extend(batch)
        snapshots = [item["snapshot"] for item in ordered[:limit]]
        temp_db = Database(Path(tempfile.gettempdir()) / "money_bot_inspect.db")
        temp_db.initialize()
        review = ManualReviewService(self.settings, trust_db=self.db)
        result = review.review_snapshots(snapshots, entered_only=entered_only, paper_db=temp_db)
        temp_db.close()
        return result

    def _load_featured_datasets(self, source: str, assets: list[str], timeframes: list[str]) -> dict[str, list[dict]]:
        grouped: dict[str, list[dict]] = {}
        for asset in assets:
            for timeframe in timeframes:
                candles = self.datasets.load(source, asset, timeframe)
                vectors = self.features.build_feature_vectors(candles)
                rows: list[dict] = []
                base_index = len(candles) - len(vectors)
                for index, feature in enumerate(vectors, start=1):
                    candle_index = base_index + index - 1
                    candle = candles[candle_index]
                    implied_probability = self.features.synthetic_implied_probability(feature)
                    evidence, enriched_feature = self.features.evidence_from_feature(feature, implied_probability)
                    slice_quality_score, recent_calibration_error = self._historical_slice_quality(asset, timeframe)
                    related_market_ids: list[str] = []
                    snapshot = self.snapshot_factory.build_snapshot(
                        candle=candle,
                        feature=enriched_feature,
                        implied_probability=implied_probability,
                        related_market_ids=related_market_ids,
                        evidence=evidence,
                    )
                    outcome = self.snapshot_factory.resolve_outcome(candles, candle_index)
                    if outcome < 0:
                        continue
                    snapshot.metadata["slice_quality_score"] = slice_quality_score
                    snapshot.metadata["recent_calibration_error"] = recent_calibration_error
                    rows.append(
                        {
                            "candle": candle,
                            "snapshot": snapshot,
                            "outcome": outcome,
                            "resolved_at": candles[candle_index + self.snapshot_factory.prediction_horizon_bars].close_time,
                        }
                    )
                grouped[f"{asset}:{timeframe}"] = rows
        return grouped

    def _iterate_batches(self, grouped: dict[str, list[dict]]) -> list[list[dict]]:
        by_timestamp: dict[str, list[dict]] = defaultdict(list)
        for rows in grouped.values():
            for row in rows:
                by_timestamp[row["snapshot"].timestamp.isoformat()].append(row)
        return [by_timestamp[key] for key in sorted(by_timestamp)]

    def _persist_metrics(
        self,
        run_id: str,
        outcomes: list[ReplayTradeOutcome],
        opportunities_count: int,
        strategy_key: str,
        opportunity_counts_by_slice: dict[str, int],
        evaluation_records: list[dict],
    ) -> dict:
        overall = metrics_from_outcomes(outcomes, opportunities_count, bankroll=self.starting_bankroll)
        by_asset_timeframe: dict[str, dict] = {}
        by_timeframe: dict[str, dict] = {}
        by_regime: dict[str, dict] = {}
        by_signal_type: dict[str, dict] = {}
        buckets: dict[str, list[ReplayTradeOutcome]] = {}
        for outcome in outcomes:
            key = f"{outcome.asset}:{outcome.timeframe}"
            buckets.setdefault(key, []).append(outcome)
        all_keys = set(opportunity_counts_by_slice) | set(buckets)
        for key in sorted(all_keys):
            bucket = buckets.get(key, [])
            metrics = metrics_from_outcomes(
                bucket,
                opportunities_count=opportunity_counts_by_slice.get(key, 0),
                bankroll=self.starting_bankroll,
            )
            by_asset_timeframe[key] = metrics
            asset, timeframe = key.split(":")
            self._insert_metric_row(run_id, "asset_timeframe", asset, timeframe, strategy_key, metrics)
        timeframe_groups = self._group_records(evaluation_records, key_name="timeframe")
        for timeframe, records in sorted(timeframe_groups.items()):
            by_timeframe[timeframe] = self._metrics_from_records(records)
        regime_groups = self._group_records(evaluation_records, key_name="regime")
        for regime, records in sorted(regime_groups.items()):
            by_regime[regime] = self._metrics_from_records(records)
            self._insert_metric_row(run_id, "regime", regime, "ALL", strategy_key, by_regime[regime])
        signal_groups = self._group_signal_records(evaluation_records)
        for signal_label, records in sorted(signal_groups.items()):
            by_signal_type[signal_label] = self._metrics_from_records(records)
            self._insert_metric_row(run_id, "signal_type", signal_label, "ALL", strategy_key, by_signal_type[signal_label])
        calibration_by_bucket = self._calibration_by_bucket(evaluation_records)
        pnl_by_bucket = self._pnl_by_bucket(evaluation_records)
        pnl_by_trust = self._pnl_by_trust(evaluation_records)
        pnl_by_calibration_quality = self._pnl_by_calibration_quality(evaluation_records)
        regime_calibration_cross = self._regime_calibration_cross(evaluation_records)
        walkforward_trust_performance = self._walkforward_trust_performance(evaluation_records)
        top_failure_slices = self._rank_slices(by_asset_timeframe, reverse=False)
        top_promising_slices = self._rank_slices(by_asset_timeframe, reverse=True)
        overall["stability_score"] = self._stability_score(overall)
        overall["robustness_score"] = self._robustness_score(overall)
        overall["avg_walkforward_trust_score"] = walkforward_trust_performance["overall"]["avg_walkforward_trust_score"]
        overall["avg_bootstrap_trust_score"] = walkforward_trust_performance["overall"]["avg_bootstrap_trust_score"]
        overall["trust_quality_score"] = walkforward_trust_performance["overall"]["trust_quality_score"]
        self._insert_metric_row(run_id, "overall", "ALL", "ALL", strategy_key, overall)
        return {
            "overall": overall,
            "by_asset_timeframe": by_asset_timeframe,
            "by_timeframe": by_timeframe,
            "by_regime": by_regime,
            "by_signal_type": by_signal_type,
            "calibration_by_bucket": calibration_by_bucket,
            "pnl_by_bucket": pnl_by_bucket,
            "pnl_by_trust": pnl_by_trust,
            "pnl_by_calibration_quality": pnl_by_calibration_quality,
            "regime_calibration_cross": regime_calibration_cross,
            "walkforward_trust_performance": walkforward_trust_performance,
            "top_failure_slices": top_failure_slices,
            "top_promising_slices": top_promising_slices,
            "edge_vs_realized": self._edge_realization_summary(evaluation_records),
            "opportunity_clusters": self._opportunity_cluster_metrics(evaluation_records),
        }

    def _insert_metric_row(
        self,
        run_id: str,
        metric_scope: str,
        asset: str,
        timeframe: str,
        strategy_key: str,
        metrics: dict,
    ) -> None:
        self.db.execute(
            """
            INSERT INTO backtest_metrics (
                run_id, metric_scope, asset, timeframe, strategy_key, trades_count, opportunities_count,
                realized_pnl, expected_value_sum, win_rate, profit_factor, max_drawdown_fraction,
                brier_score, calibration_error, average_edge, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                metric_scope,
                asset,
                timeframe,
                strategy_key,
                metrics["trades_count"],
                metrics["opportunities_count"],
                metrics["realized_pnl"],
                metrics["expected_value_sum"],
                metrics["win_rate"],
                metrics["profit_factor"],
                metrics["max_drawdown_fraction"],
                metrics["brier_score"],
                metrics["calibration_error"],
                metrics["average_edge"],
                datetime.now(timezone.utc).isoformat(),
            ),
        )

    @staticmethod
    def _prediction_market_pnl(notional: float, entry_probability: float, outcome: int) -> float:
        if outcome == 1:
            return notional * (1.0 - entry_probability)
        return -notional * entry_probability

    def _historical_slice_quality(self, asset: str, timeframe: str) -> tuple[float, float]:
        row = self.db.fetchone(
            """
            SELECT profit_factor, calibration_error, max_drawdown_fraction
            FROM backtest_metrics
            WHERE metric_scope = 'asset_timeframe' AND asset = ? AND timeframe = ?
            ORDER BY created_at DESC
            LIMIT 1
            """,
            (asset, timeframe),
        )
        if not row:
            return 0.55, 0.0
        profit_factor = float(row["profit_factor"])
        calibration_error = float(row["calibration_error"])
        drawdown = abs(float(row["max_drawdown_fraction"]))
        quality = 0.50
        quality += min(0.20, max(0.0, profit_factor - 1.0) * 0.25)
        quality += max(0.0, 0.15 - calibration_error * 0.20)
        quality -= min(0.20, drawdown)
        return max(0.20, min(0.90, quality)), calibration_error

    @staticmethod
    def _group_records(evaluation_records: list[dict], key_name: str) -> dict[str, list[dict]]:
        grouped: dict[str, list[dict]] = defaultdict(list)
        for record in evaluation_records:
            grouped[str(record[key_name])].append(record)
        return grouped

    @staticmethod
    def _group_signal_records(evaluation_records: list[dict]) -> dict[str, list[dict]]:
        grouped: dict[str, list[dict]] = defaultdict(list)
        for record in evaluation_records:
            labels = record["signal_labels"] or ["no_signal"]
            for label in labels:
                grouped[str(label)].append(record)
        return grouped

    def _metrics_from_records(self, records: list[dict]) -> dict:
        entered = [record for record in records if record["entered"]]
        if not records:
            return {
                "trades_count": 0,
                "opportunities_count": 0,
                "realized_pnl": 0.0,
                "expected_value_sum": 0.0,
                "win_rate": 0.0,
                "profit_factor": 0.0,
                "max_drawdown_fraction": 0.0,
                "brier_score": 0.0,
                "calibration_error": 0.0,
                "average_edge": 0.0,
            }
        pnl_values = [record["realized_pnl"] for record in entered]
        gross_profit = sum(value for value in pnl_values if value > 0)
        gross_loss = abs(sum(value for value in pnl_values if value < 0))
        running = 0.0
        peak = 0.0
        max_drawdown = 0.0
        for value in pnl_values:
            running += value
            peak = max(peak, running)
            max_drawdown = min(max_drawdown, running - peak)
        return {
            "trades_count": len(entered),
            "opportunities_count": len(records),
            "realized_pnl": sum(pnl_values),
            "expected_value_sum": sum(record["expected_value"] for record in entered),
            "win_rate": (sum(1 for record in entered if record["realized_pnl"] > 0) / len(entered)) if entered else 0.0,
            "profit_factor": (gross_profit / gross_loss) if gross_loss > 0 else (float("inf") if gross_profit > 0 else 0.0),
            "max_drawdown_fraction": max_drawdown / self.starting_bankroll,
            "brier_score": mean((record["model_probability"] - record["outcome"]) ** 2 for record in records),
            "calibration_error": mean(abs(record["model_probability"] - record["outcome"]) for record in records),
            "average_edge": mean(record["edge"] for record in records),
        }

    @staticmethod
    def _calibration_by_bucket(evaluation_records: list[dict]) -> list[dict]:
        buckets: list[dict] = []
        for bucket_index in range(10):
            lower = bucket_index / 10
            upper = lower + 0.1
            bucket = [
                record for record in evaluation_records
                if lower <= record["model_probability"] < upper
            ]
            if not bucket:
                continue
            buckets.append(
                {
                    "bucket": f"{lower:.1f}-{upper:.1f}",
                    "count": len(bucket),
                    "avg_model_probability": mean(record["model_probability"] for record in bucket),
                    "empirical_win_rate": mean(record["outcome"] for record in bucket),
                }
            )
        return buckets

    @staticmethod
    def _pnl_by_bucket(evaluation_records: list[dict]) -> list[dict]:
        rows: list[dict] = []
        for bucket_index in range(10):
            lower = bucket_index / 10
            upper = lower + 0.1
            bucket = [
                record for record in evaluation_records
                if lower <= record["model_probability"] < upper and record["entered"]
            ]
            if not bucket:
                continue
            rows.append(
                {
                    "bucket": f"{lower:.1f}-{upper:.1f}",
                    "trades": len(bucket),
                    "realized_pnl": sum(record["realized_pnl"] for record in bucket),
                    "expected_probability": mean(record["model_probability"] for record in bucket),
                    "realized_win_rate": mean(record["outcome"] for record in bucket),
                }
            )
        return rows

    @staticmethod
    def _pnl_by_trust(evaluation_records: list[dict]) -> dict:
        result: dict[str, dict] = {}
        for trust_tier in {"high", "medium", "low"}:
            bucket = [record for record in evaluation_records if record["entered"] and record["trust_tier"] == trust_tier]
            result[trust_tier] = {
                "trades": len(bucket),
                "realized_pnl": sum(record["realized_pnl"] for record in bucket),
                "win_rate": mean(record["outcome"] for record in bucket) if bucket else 0.0,
                "avg_trust": mean(record["probability_trust_score"] for record in bucket) if bucket else 0.0,
            }
        return result

    @staticmethod
    def _pnl_by_calibration_quality(evaluation_records: list[dict]) -> dict:
        good = [record for record in evaluation_records if record["entered"] and record["bucket_calibration_error"] < 0.08]
        bad = [record for record in evaluation_records if record["entered"] and record["bucket_calibration_error"] >= 0.08]
        return {
            "high_quality": {
                "trades": len(good),
                "realized_pnl": sum(record["realized_pnl"] for record in good),
                "win_rate": mean(record["outcome"] for record in good) if good else 0.0,
            },
            "low_quality": {
                "trades": len(bad),
                "realized_pnl": sum(record["realized_pnl"] for record in bad),
                "win_rate": mean(record["outcome"] for record in bad) if bad else 0.0,
            },
        }

    @staticmethod
    def _regime_calibration_cross(evaluation_records: list[dict]) -> dict[str, dict]:
        grouped: dict[str, list[dict]] = defaultdict(list)
        for record in evaluation_records:
            grouped[str(record["regime"])].append(record)
        return {
            regime: {
                "trades": sum(1 for record in records if record["entered"]),
                "avg_regime_trust_score": mean(record["regime_trust_score"] for record in records),
                "avg_regime_calibration_error": mean(record["regime_calibration_error"] for record in records),
                "realized_pnl": sum(record["realized_pnl"] for record in records if record["entered"]),
            }
            for regime, records in grouped.items()
        }

    @staticmethod
    def _walkforward_trust_performance(evaluation_records: list[dict]) -> dict:
        entered = [record for record in evaluation_records if record["entered"]]
        if not entered:
            return {
                "overall": {
                    "avg_walkforward_trust_score": 0.0,
                    "avg_bootstrap_trust_score": 0.0,
                    "trust_quality_score": 0.0,
                },
                "by_bucket": [],
                "by_slice": {},
            }
        by_bucket = []
        for bucket_index in range(10):
            lower = bucket_index / 10
            upper = lower + 0.1
            bucket = [record for record in entered if lower <= record["model_probability"] < upper]
            if not bucket:
                continue
            by_bucket.append(
                {
                    "bucket": f"{lower:.1f}-{upper:.1f}",
                    "trades": len(bucket),
                    "avg_walkforward_trust_score": mean(record["walkforward_trust_score"] for record in bucket),
                    "avg_bootstrap_trust_score": mean(record["bootstrap_trust_score"] for record in bucket),
                    "realized_pnl": sum(record["realized_pnl"] for record in bucket),
                    "calibration_error": mean(abs(record["model_probability"] - record["outcome"]) for record in bucket),
                }
            )
        by_slice: dict[str, dict] = {}
        grouped: dict[str, list[dict]] = defaultdict(list)
        for record in entered:
            grouped[f"{record['asset']}:{record['timeframe']}"].append(record)
        for key, records in grouped.items():
            by_slice[key] = {
                "trades": len(records),
                "avg_walkforward_trust_score": mean(record["walkforward_trust_score"] for record in records),
                "avg_bootstrap_trust_score": mean(record["bootstrap_trust_score"] for record in records),
                "realized_pnl": sum(record["realized_pnl"] for record in records),
                "calibration_error": mean(abs(record["model_probability"] - record["outcome"]) for record in records),
            }
        avg_walkforward = mean(record["walkforward_trust_score"] for record in entered)
        avg_bootstrap = mean(record["bootstrap_trust_score"] for record in entered)
        trust_quality = avg_walkforward - mean(abs(record["model_probability"] - record["outcome"]) for record in entered)
        return {
            "overall": {
                "avg_walkforward_trust_score": avg_walkforward,
                "avg_bootstrap_trust_score": avg_bootstrap,
                "trust_quality_score": trust_quality,
            },
            "by_bucket": by_bucket,
            "by_slice": by_slice,
        }

    @staticmethod
    def _rank_slices(metrics: dict[str, dict], reverse: bool) -> list[str]:
        scored = []
        for key, value in metrics.items():
            if reverse:
                if value["realized_pnl"] <= 0 or value["profit_factor"] <= 1.0:
                    continue
                score = (
                    value["realized_pnl"]
                    + (8.0 * min(value["profit_factor"], 5.0))
                    - (40.0 * abs(value["max_drawdown_fraction"]))
                    - (8.0 * value["calibration_error"])
                )
            else:
                if value["realized_pnl"] > 0 and value["profit_factor"] > 1.0:
                    continue
                score = (
                    max(0.0, -value["realized_pnl"])
                    + (8.0 * max(0.0, 1.0 - value["profit_factor"]))
                    + (40.0 * abs(value["max_drawdown_fraction"]))
                    + (10.0 * value["calibration_error"])
                )
            scored.append((score, key, value))
        ranked = sorted(scored, reverse=reverse)[:3]
        return [
            f"{key} pnl={value['realized_pnl']:.2f} pf={value['profit_factor']:.3f} cal={value['calibration_error']:.3f} dd={value['max_drawdown_fraction']:.3f}"
            for _, key, value in ranked
        ]

    @staticmethod
    def _edge_realization_summary(evaluation_records: list[dict]) -> dict:
        entered = [record for record in evaluation_records if record["entered"]]
        if not entered:
            return {"count": 0, "avg_expected_edge": 0.0, "avg_realized_pnl": 0.0}
        return {
            "count": len(entered),
            "avg_expected_edge": mean(record["edge"] for record in entered),
            "avg_expected_value": mean(record["expected_value"] for record in entered),
            "avg_realized_pnl": mean(record["realized_pnl"] for record in entered),
        }

    @staticmethod
    def _opportunity_cluster_metrics(evaluation_records: list[dict]) -> dict:
        entered = [record for record in evaluation_records if record["entered"] and record["opportunity_id"]]
        if not entered:
            return {
                "cluster_count": 0,
                "avg_cluster_duration_trades": 0.0,
                "avg_cluster_pnl": 0.0,
                "profit_from_multi_trade_clusters": 0.0,
                "avg_persistence_score": 0.0,
            }
        clusters: dict[str, list[dict]] = defaultdict(list)
        for record in entered:
            clusters[str(record["opportunity_id"])].append(record)
        cluster_pnls = [sum(item["realized_pnl"] for item in cluster) for cluster in clusters.values()]
        multi_trade_profit = sum(
            sum(item["realized_pnl"] for item in cluster)
            for cluster in clusters.values()
            if len(cluster) > 1
        )
        return {
            "cluster_count": len(clusters),
            "avg_cluster_duration_trades": mean(len(cluster) for cluster in clusters.values()),
            "avg_cluster_pnl": mean(cluster_pnls),
            "profit_from_multi_trade_clusters": multi_trade_profit,
            "avg_persistence_score": mean(record["persistence_score"] for record in entered),
            "avg_cluster_score": mean(record["cluster_score"] for record in entered),
        }

    @staticmethod
    def _stability_score(metrics: dict) -> float:
        return max(
            0.0,
            min(
                1.0,
                (1.0 - min(metrics["calibration_error"], 1.0))
                * max(0.0, 1.0 + metrics["max_drawdown_fraction"])
                * min(metrics["profit_factor"], 2.0) / 2.0,
            ),
        )

    @staticmethod
    def _robustness_score(metrics: dict) -> float:
        return max(
            0.0,
            min(
                1.0,
                (0.35 * max(0.0, 1.0 + metrics["max_drawdown_fraction"]))
                + (0.25 * (1.0 - min(metrics["calibration_error"], 1.0)))
                + (0.20 * min(metrics["profit_factor"], 2.0) / 2.0)
                + (0.20 * min(metrics["win_rate"], 1.0)),
            ),
        )

    @staticmethod
    def _config_hash(settings: dict) -> str:
        payload = json.dumps({"risk": settings["risk"], "strategy": settings["strategy"]}, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def _pick_better_configuration(self, baseline_metrics: dict, candidate_metrics: dict) -> tuple[str, str]:
        baseline_return = baseline_metrics["realized_pnl"] / self.starting_bankroll
        candidate_return = candidate_metrics["realized_pnl"] / self.starting_bankroll
        baseline_score = (
            baseline_metrics["robustness_score"]
            + baseline_metrics["stability_score"]
            + (baseline_metrics["profit_factor"] * 0.20)
            + (baseline_return * 0.30)
            + (baseline_metrics.get("trust_quality_score", 0.0) * 0.20)
            - abs(baseline_metrics["max_drawdown_fraction"])
            - baseline_metrics["calibration_error"]
        )
        candidate_score = (
            candidate_metrics["robustness_score"]
            + candidate_metrics["stability_score"]
            + (candidate_metrics["profit_factor"] * 0.20)
            + (candidate_return * 0.30)
            + (candidate_metrics.get("trust_quality_score", 0.0) * 0.20)
            - abs(candidate_metrics["max_drawdown_fraction"])
            - candidate_metrics["calibration_error"]
        )
        if candidate_return < (baseline_return * 0.5) and (
            candidate_metrics["robustness_score"] - baseline_metrics["robustness_score"]
        ) < 0.10:
            return "baseline", "candidate_improves_risk_but_sacrifices_too_much_return"
        if candidate_score > baseline_score:
            return "candidate", "candidate_has_better_risk_adjusted_composite_score"
        return "baseline", "baseline_has_better_balanced_return_and_robustness"
