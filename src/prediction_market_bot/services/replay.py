from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import mean
from uuid import uuid4

from prediction_market_bot.adapters.historical_data import HistoricalDatasetStorage
from prediction_market_bot.db import Database
from prediction_market_bot.models.core import BacktestRunSummary, Candle, FeatureVector, MarketSnapshot, ReplayTradeOutcome
from prediction_market_bot.models.enums import AppMode
from prediction_market_bot.services.datasets import HistoricalDatasetService
from prediction_market_bot.services.features import FeatureEngineeringService


class ReplaySnapshotFactory:
    def __init__(self, prediction_horizon_bars: int = 1) -> None:
        self.prediction_horizon_bars = prediction_horizon_bars

    def build_snapshot(
        self,
        candle: Candle,
        feature: FeatureVector,
        implied_probability: float,
        related_market_ids: list[str],
        evidence: list,
    ) -> MarketSnapshot:
        return MarketSnapshot(
            market_id=f"{candle.source}:{candle.asset}:{candle.timeframe}:{int(candle.open_time.timestamp())}",
            question=f"{candle.asset} closes higher in next {self.prediction_horizon_bars} bars?",
            market_type="crypto",
            implied_probability=implied_probability,
            liquidity=max(candle.quote_volume, candle.volume, 1.0),
            timestamp=candle.close_time,
            related_market_ids=related_market_ids,
            evidence=evidence,
            metadata={
                "asset": candle.asset,
                "timeframe": candle.timeframe,
                "source": candle.source,
                "dataset_origin": "historical",
                "probability_source": "synthetic_proxy_from_ohlcv",
                "feature_vector": asdict(feature),
            },
        )

    def resolve_outcome(self, candles: list[Candle], index: int) -> int:
        future_index = index + self.prediction_horizon_bars
        if future_index >= len(candles):
            return -1
        return 1 if candles[future_index].close_price > candles[index].close_price else 0


class ReplayDatasetLoader:
    def __init__(self, db: Database, storage: HistoricalDatasetStorage | None = None) -> None:
        self.db = db
        self.storage = storage or HistoricalDatasetStorage()
        self.datasets = HistoricalDatasetService(db, self.storage)
        self.features = None

    def load(self, source: str, asset: str, timeframe: str) -> list[Candle]:
        return self.datasets.load(source, asset, timeframe)


class BacktestReportWriter:
    def __init__(self, reports_root: str = "reports/backtests") -> None:
        self.reports_root = Path(reports_root)
        self.reports_root.mkdir(parents=True, exist_ok=True)

    def write(self, summary: BacktestRunSummary) -> dict[str, Path]:
        json_path = self.reports_root / f"{summary.run_id}.json"
        md_path = self.reports_root / f"{summary.run_id}.md"
        payload = {
            "run_id": summary.run_id,
            "run_label": summary.run_label,
            "source": summary.source,
            "started_at": summary.started_at.isoformat(),
            "completed_at": summary.completed_at.isoformat(),
            "metrics": summary.metrics,
        }
        json_path.write_text(json.dumps(payload, indent=2))
        md_path.write_text(self._to_markdown(payload))
        return {"json": json_path, "markdown": md_path}

    @staticmethod
    def _to_markdown(payload: dict) -> str:
        overall = payload["metrics"]["overall"]
        lines = [
            f"# Backtest {payload['run_id']}",
            "",
            f"- label: {payload['run_label']}",
            f"- source: {payload['source']}",
            f"- trades: {overall['trades_count']}",
            f"- opportunities: {overall['opportunities_count']}",
            f"- realized_pnl: {overall['realized_pnl']:.4f}",
            f"- win_rate: {overall['win_rate']:.4f}",
            f"- profit_factor: {overall['profit_factor']:.4f}",
            f"- max_drawdown_fraction: {overall['max_drawdown_fraction']:.4f}",
            "",
            "## By Asset/Timeframe",
            "",
        ]
        for key, metrics in sorted(payload["metrics"]["by_asset_timeframe"].items()):
            lines.extend(
                [
                    f"### {key}",
                    f"- trades: {metrics['trades_count']}",
                    f"- pnl: {metrics['realized_pnl']:.4f}",
                    f"- win_rate: {metrics['win_rate']:.4f}",
                    f"- average_edge: {metrics['average_edge']:.4f}",
                    "",
                ]
            )
        if payload["metrics"].get("by_regime"):
            lines.extend(["## By Regime", ""])
            for key, metrics in sorted(payload["metrics"]["by_regime"].items()):
                lines.extend(
                    [
                        f"### {key}",
                        f"- trades: {metrics['trades_count']}",
                        f"- pnl: {metrics['realized_pnl']:.4f}",
                        f"- calibration_error: {metrics['calibration_error']:.4f}",
                        "",
                    ]
                )
        if payload["metrics"].get("calibration_by_bucket"):
            lines.extend(["## Calibration Buckets", ""])
            for bucket in payload["metrics"]["calibration_by_bucket"]:
                lines.append(
                    f"- {bucket['bucket']}: avg_model={bucket['avg_model_probability']:.4f} empirical={bucket['empirical_win_rate']:.4f} count={bucket['count']}"
                )
            lines.append("")
        if payload["metrics"].get("pnl_by_bucket"):
            lines.extend(["## PnL By Bucket", ""])
            for bucket in payload["metrics"]["pnl_by_bucket"]:
                lines.append(
                    f"- {bucket['bucket']}: pnl={bucket['realized_pnl']:.4f} trades={bucket['trades']} realized_win_rate={bucket['realized_win_rate']:.4f}"
                )
            lines.append("")
        if payload["metrics"].get("pnl_by_trust"):
            lines.extend(["## PnL By Trust", ""])
            for tier, stats in payload["metrics"]["pnl_by_trust"].items():
                lines.append(
                    f"- {tier}: pnl={stats['realized_pnl']:.4f} trades={stats['trades']} win_rate={stats['win_rate']:.4f}"
                )
            lines.append("")
        if payload["metrics"].get("walkforward_trust_performance"):
            trust = payload["metrics"]["walkforward_trust_performance"]["overall"]
            lines.extend(
                [
                    "## Walk-Forward Trust",
                    "",
                    f"- avg_walkforward_trust_score: {trust['avg_walkforward_trust_score']:.4f}",
                    f"- avg_bootstrap_trust_score: {trust['avg_bootstrap_trust_score']:.4f}",
                    f"- trust_quality_score: {trust['trust_quality_score']:.4f}",
                    "",
                ]
            )
        if payload["metrics"].get("top_failure_slices"):
            lines.extend(["## Top Failure Slices", ""])
            for item in payload["metrics"]["top_failure_slices"]:
                lines.append(f"- {item}")
            lines.append("")
        if payload["metrics"].get("top_promising_slices"):
            lines.extend(["## Top Promising Slices", ""])
            for item in payload["metrics"]["top_promising_slices"]:
                lines.append(f"- {item}")
            lines.append("")
        if payload["metrics"].get("opportunity_clusters"):
            clusters = payload["metrics"]["opportunity_clusters"]
            lines.extend(
                [
                    "## Opportunity Clusters",
                    "",
                    f"- cluster_count: {clusters['cluster_count']}",
                    f"- avg_cluster_duration_trades: {clusters['avg_cluster_duration_trades']:.2f}",
                    f"- avg_cluster_pnl: {clusters['avg_cluster_pnl']:.4f}",
                    f"- profit_from_multi_trade_clusters: {clusters['profit_from_multi_trade_clusters']:.4f}",
                    f"- avg_persistence_score: {clusters['avg_persistence_score']:.4f}",
                    "",
                ]
            )
        if payload["metrics"].get("suggestions"):
            lines.extend(["## Suggestions", ""])
            for suggestion in payload["metrics"]["suggestions"]:
                lines.append(f"- {suggestion}")
        return "\n".join(lines) + "\n"


def metrics_from_outcomes(
    outcomes: list[ReplayTradeOutcome],
    opportunities_count: int,
    bankroll: float,
) -> dict:
    if not outcomes:
        return {
            "trades_count": 0,
            "opportunities_count": opportunities_count,
            "realized_pnl": 0.0,
            "expected_value_sum": 0.0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "max_drawdown_fraction": 0.0,
            "brier_score": 0.0,
            "calibration_error": 0.0,
            "average_edge": 0.0,
        }

    pnl_values = [item.pnl for item in outcomes]
    realized_pnl = sum(pnl_values)
    expected_value_sum = sum(item.expected_value for item in outcomes)
    wins = [item for item in outcomes if item.pnl > 0]
    losses = [item for item in outcomes if item.pnl < 0]
    gross_profit = sum(item.pnl for item in wins)
    gross_loss = abs(sum(item.pnl for item in losses))
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")
    running = 0.0
    peak = 0.0
    max_drawdown = 0.0
    brier_components: list[float] = []
    calibration_components: list[float] = []
    for item in outcomes:
        running += item.pnl
        peak = max(peak, running)
        max_drawdown = min(max_drawdown, running - peak)
        brier_components.append((item.model_probability - item.outcome) ** 2)
        calibration_components.append(abs(item.model_probability - item.outcome))
    return {
        "trades_count": len(outcomes),
        "opportunities_count": opportunities_count,
        "realized_pnl": realized_pnl,
        "expected_value_sum": expected_value_sum,
        "win_rate": len(wins) / len(outcomes),
        "profit_factor": profit_factor,
        "max_drawdown_fraction": max_drawdown / bankroll,
        "brier_score": mean(brier_components),
        "calibration_error": mean(calibration_components),
        "average_edge": mean(item.model_probability - item.entry_probability for item in outcomes),
    }
