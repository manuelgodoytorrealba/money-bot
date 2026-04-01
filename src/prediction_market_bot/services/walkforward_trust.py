from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math

from prediction_market_bot.db import Database


@dataclass(slots=True)
class RunningCalibrationStats:
    count: int = 0
    sum_probability: float = 0.0
    sum_outcomes: float = 0.0
    sum_abs_error: float = 0.0
    realized_pnl: float = 0.0
    wins: int = 0

    def update(self, probability: float, outcome: int, pnl: float) -> None:
        self.count += 1
        self.sum_probability += probability
        self.sum_outcomes += outcome
        self.sum_abs_error += abs(probability - outcome)
        self.realized_pnl += pnl
        self.wins += int(pnl > 0)

    @property
    def empirical_probability(self) -> float | None:
        if self.count == 0:
            return None
        return self.sum_outcomes / self.count

    @property
    def calibration_error(self) -> float:
        if self.count == 0:
            return 0.0
        return self.sum_abs_error / self.count

    @property
    def average_probability(self) -> float:
        if self.count == 0:
            return 0.5
        return self.sum_probability / self.count

    @property
    def win_rate(self) -> float:
        if self.count == 0:
            return 0.0
        return self.wins / self.count


class WalkForwardTrustState:
    def __init__(self, settings: dict, db: Database | None = None) -> None:
        training = settings.get("training", {})
        self.db = db
        self.calibration_min_samples = int(training.get("calibration_min_samples", 50))
        self.bootstrap_enabled = bool(training.get("walkforward_bootstrap_enabled", True))
        self.bootstrap_weight = float(training.get("walkforward_bootstrap_weight", 0.35))
        self.bucket_stats: dict[str, RunningCalibrationStats] = defaultdict(RunningCalibrationStats)
        self.slice_stats: dict[str, RunningCalibrationStats] = defaultdict(RunningCalibrationStats)
        self.regime_stats: dict[str, RunningCalibrationStats] = defaultdict(RunningCalibrationStats)
        self._bootstrap_cache: dict[str, dict] = {}

    def assess(self, probability: float, asset: str, timeframe: str, regime: str) -> dict:
        bucket_key = self._bucket_key(probability)
        slice_key = f"{asset}:{timeframe}"
        online_bucket = self._stats_to_assessment(self.bucket_stats[bucket_key], self.calibration_min_samples)
        online_slice = self._stats_to_assessment(self.slice_stats[slice_key], self.calibration_min_samples)
        online_regime = self._stats_to_assessment(self.regime_stats[regime], self.calibration_min_samples)

        bootstrap_bucket = self._bootstrap_bucket(probability, asset, timeframe)
        bootstrap_slice = self._bootstrap_slice(asset, timeframe)
        bootstrap_regime = self._bootstrap_regime(regime)

        bucket = self._blend(online_bucket, bootstrap_bucket)
        slice_stats = self._blend(online_slice, bootstrap_slice)
        regime_stats = self._blend(online_regime, bootstrap_regime)
        bucket_sample_factor = min(1.0, online_bucket["sample_size"] / max(self.calibration_min_samples, 1))
        bucket_weight = 0.50 if bucket_sample_factor < 0.35 else 0.62
        slice_weight = 0.30 if bucket_sample_factor < 0.35 else 0.23
        regime_weight = 0.20 if bucket_sample_factor < 0.35 else 0.15
        walkforward_score = (
            (bucket_weight * online_bucket["trust_score"])
            + (slice_weight * online_slice["trust_score"])
            + (regime_weight * online_regime["trust_score"])
        )
        bootstrap_score = (
            (0.45 * bootstrap_bucket["trust_score"])
            + (0.35 * bootstrap_slice["trust_score"])
            + (0.20 * bootstrap_regime["trust_score"])
        )
        final_score = (
            (0.65 * bucket["trust_score"])
            + (0.20 * slice_stats["trust_score"])
            + (0.15 * regime_stats["trust_score"])
        )
        return {
            "probability_trust_score": max(0.05, min(0.95, final_score)),
            "bucket_trust_score": bucket["trust_score"],
            "slice_trust_score": slice_stats["trust_score"],
            "regime_trust_score": regime_stats["trust_score"],
            "bucket_calibration_error": bucket["calibration_error"],
            "slice_calibration_error": slice_stats["calibration_error"],
            "regime_calibration_error": regime_stats["calibration_error"],
            "bucket_sample_size": bucket["sample_size"],
            "bucket_empirical_probability": bucket["empirical_probability"],
            "walkforward_trust_score": max(0.05, min(0.95, walkforward_score)),
            "bootstrap_trust_score": max(0.05, min(0.95, bootstrap_score)),
        }

    def update(
        self,
        probability: float,
        asset: str,
        timeframe: str,
        regime: str,
        outcome: int,
        pnl: float,
    ) -> None:
        bucket_key = self._bucket_key(probability)
        self.bucket_stats[bucket_key].update(probability, outcome, pnl)
        self.slice_stats[f"{asset}:{timeframe}"].update(probability, outcome, pnl)
        self.regime_stats[regime].update(probability, outcome, pnl)

    def _bootstrap_bucket(self, probability: float, asset: str, timeframe: str) -> dict:
        cache_key = f"bucket:{self._bucket_key(probability)}:{asset}:{timeframe}"
        if cache_key in self._bootstrap_cache:
            return self._bootstrap_cache[cache_key]
        if not self.db or not self.bootstrap_enabled:
            result = self._empty_assessment()
        else:
            lower = math.floor(probability * 10) / 10
            upper = lower + 0.1
            rows = self.db.fetchall(
                """
                SELECT model_probability, outcome, pnl
                FROM backtest_trades
                WHERE asset = ? AND timeframe = ?
                ORDER BY opened_at DESC
                LIMIT 3000
                """,
                (asset, timeframe),
            )
            filtered = [
                row for row in rows
                if lower <= float(row["model_probability"]) < upper
            ]
            result = self._rows_to_assessment(filtered)
        self._bootstrap_cache[cache_key] = result
        return result

    def _bootstrap_slice(self, asset: str, timeframe: str) -> dict:
        cache_key = f"slice:{asset}:{timeframe}"
        if cache_key in self._bootstrap_cache:
            return self._bootstrap_cache[cache_key]
        if not self.db or not self.bootstrap_enabled:
            result = self._empty_assessment()
        else:
            row = self.db.fetchone(
                """
                SELECT calibration_error, trades_count, realized_pnl
                FROM backtest_metrics
                WHERE metric_scope = 'asset_timeframe' AND asset = ? AND timeframe = ?
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (asset, timeframe),
            )
            result = self._metric_row_to_assessment(row)
        self._bootstrap_cache[cache_key] = result
        return result

    def _bootstrap_regime(self, regime: str) -> dict:
        cache_key = f"regime:{regime}"
        if cache_key in self._bootstrap_cache:
            return self._bootstrap_cache[cache_key]
        if not self.db or not self.bootstrap_enabled:
            result = self._empty_assessment()
        else:
            row = self.db.fetchone(
                """
                SELECT calibration_error, trades_count, realized_pnl
                FROM backtest_metrics
                WHERE metric_scope = 'regime' AND asset = ? AND timeframe = 'ALL'
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (regime,),
            )
            result = self._metric_row_to_assessment(row)
        self._bootstrap_cache[cache_key] = result
        return result

    def _stats_to_assessment(self, stats: RunningCalibrationStats, minimum_samples: int) -> dict:
        if stats.count == 0:
            return self._empty_assessment()
        sample_factor = min(1.0, stats.count / max(minimum_samples, 1))
        trust_score = max(0.05, 1.0 - (stats.calibration_error * 1.8))
        trust_score = (0.60 * trust_score) + (0.40 * sample_factor)
        return {
            "empirical_probability": stats.empirical_probability,
            "sample_size": stats.count,
            "calibration_error": stats.calibration_error,
            "trust_score": max(0.05, min(0.95, trust_score)),
        }

    def _rows_to_assessment(self, rows: list) -> dict:
        if not rows:
            return self._empty_assessment()
        probabilities = [float(row["model_probability"]) for row in rows]
        outcomes = [int(row["outcome"]) for row in rows]
        avg_probability = sum(probabilities) / len(probabilities)
        calibration_error = sum(abs(prob - out) for prob, out in zip(probabilities, outcomes, strict=True)) / len(rows)
        sample_factor = min(1.0, len(rows) / max(self.calibration_min_samples, 1))
        trust_score = max(0.05, 1.0 - (calibration_error * 1.8))
        trust_score = (0.60 * trust_score) + (0.40 * sample_factor)
        return {
            "empirical_probability": sum(outcomes) / len(rows),
            "sample_size": len(rows),
            "calibration_error": calibration_error,
            "trust_score": max(0.05, min(0.95, trust_score)),
            "average_probability": avg_probability,
        }

    def _metric_row_to_assessment(self, row) -> dict:
        if not row:
            return self._empty_assessment()
        calibration_error = float(row["calibration_error"])
        trades_count = int(row["trades_count"])
        sample_factor = min(1.0, trades_count / max(self.calibration_min_samples, 1))
        trust_score = max(0.05, 1.0 - (calibration_error * 1.8))
        trust_score = (0.65 * trust_score) + (0.35 * sample_factor)
        return {
            "empirical_probability": None,
            "sample_size": trades_count,
            "calibration_error": calibration_error,
            "trust_score": max(0.05, min(0.95, trust_score)),
        }

    def _blend(self, online: dict, bootstrap: dict) -> dict:
        if online["sample_size"] == 0:
            return bootstrap
        if bootstrap["sample_size"] == 0:
            return online
        sample_factor = min(1.0, online["sample_size"] / max(self.calibration_min_samples, 1))
        online_weight = 0.15 + ((1.0 - self.bootstrap_weight) * sample_factor)
        online_weight = max(0.15, min(0.85, online_weight))
        bootstrap_weight = 1.0 - online_weight
        return {
            "empirical_probability": online["empirical_probability"] if online["empirical_probability"] is not None else bootstrap["empirical_probability"],
            "sample_size": online["sample_size"],
            "calibration_error": (online_weight * online["calibration_error"]) + (bootstrap_weight * bootstrap["calibration_error"]),
            "trust_score": (online_weight * online["trust_score"]) + (bootstrap_weight * bootstrap["trust_score"]),
        }

    @staticmethod
    def _bucket_key(probability: float) -> str:
        lower = math.floor(probability * 10) / 10
        upper = lower + 0.1
        return f"{lower:.1f}-{upper:.1f}"

    @staticmethod
    def _empty_assessment() -> dict:
        return {
            "empirical_probability": None,
            "sample_size": 0,
            "calibration_error": 0.0,
            "trust_score": 0.55,
        }
