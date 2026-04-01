from __future__ import annotations

import math

from prediction_market_bot.db import Database
from prediction_market_bot.models.core import MarketSnapshot, SignalEvaluation
from prediction_market_bot.services.walkforward_trust import WalkForwardTrustState


def clamp_probability(value: float, lower: float = 0.01, upper: float = 0.99) -> float:
    return max(lower, min(upper, value))


def sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


def logit(probability: float) -> float:
    probability = clamp_probability(probability)
    return math.log(probability / (1.0 - probability))


class ProbabilityRevisionEngine:
    def __init__(
        self,
        settings: dict,
        db: Database | None = None,
        trust_state: WalkForwardTrustState | None = None,
    ) -> None:
        self.strategy = settings["strategy"]
        self.training = settings.get("training", {})
        self.priors = self.strategy["archetype_priors"]
        self.evidence_defaults = self.strategy["evidence_defaults"]
        self.db = db
        self.calibration_enabled = bool(self.training.get("calibration_enabled", True))
        self.calibration_min_samples = int(self.training.get("calibration_min_samples", 50))
        self.base_shrinkage = float(self.training.get("calibration_base_shrinkage", 0.65))
        self.bucket_block_threshold = float(self.training.get("bucket_block_calibration_gap", 0.12))
        self.low_trust_threshold = float(self.training.get("low_trust_threshold", 0.45))
        self.high_trust_threshold = float(self.training.get("high_trust_threshold", 0.68))
        self.trust_state = trust_state

    def evaluate(self, snapshot: MarketSnapshot) -> SignalEvaluation:
        prior = float(self.priors.get(snapshot.market_type, self.priors["default"]))
        current = clamp_probability(prior)
        evidence_trace: list[dict[str, float]] = []
        llr_sum = 0.0

        for evidence in snapshot.evidence:
            defaults = self.evidence_defaults.get(evidence.label)
            if not defaults:
                continue
            p_e_given_h = defaults["p_e_given_h"]
            p_e_given_not_h = defaults["p_e_given_not_h"]
            strength = max(0.0, min(1.0, evidence.strength))
            adjusted_h = clamp_probability((p_e_given_h * strength) + (0.5 * (1.0 - strength)))
            adjusted_not_h = clamp_probability((p_e_given_not_h * strength) + (0.5 * (1.0 - strength)))
            llr = math.log(adjusted_h / adjusted_not_h)
            llr_sum += llr
            updated = clamp_probability(sigmoid(logit(current) + llr))
            evidence_trace.append(
                {
                    "previous_probability": current,
                    "updated_probability": updated,
                    "strength": strength,
                    "p_e_given_h": adjusted_h,
                    "p_e_given_not_h": adjusted_not_h,
                    "log_likelihood_ratio": llr,
                    "evidence_label": evidence.label,
                }
            )
            current = updated

        feature_data = snapshot.metadata.get("feature_vector", {})
        regime = str(feature_data.get("regime", "neutral"))
        asset = str(snapshot.metadata.get("asset", "unknown"))
        timeframe = str(snapshot.metadata.get("timeframe", "unknown"))
        signal_labels = [evidence.label for evidence in snapshot.evidence]
        feature_score = self.raw_signal_score(feature_data, signal_labels)
        if str(snapshot.metadata.get("source", "")) == "polymarket":
            raw_probability = self.market_adjusted_probability(
                market_probability=snapshot.implied_probability,
                feature_data=feature_data,
                signal_labels=signal_labels,
            )
        else:
            raw_probability = clamp_probability(sigmoid(logit(prior) + llr_sum + feature_score))
        trust = (
            self.trust_state.assess(raw_probability, asset, timeframe, regime)
            if self.trust_state
            else self.probability_trust_assessment(
                raw_probability=raw_probability,
                asset=asset,
                timeframe=timeframe,
                regime=regime,
            )
        )
        calibrated_probability, calibrated_adjustment = self.calibration_layer(
            raw_probability=raw_probability,
            regime=regime,
            signal_quality_score=self.signal_quality_score(feature_data, signal_labels),
            probability_trust_score=trust["probability_trust_score"],
            bucket_empirical_probability=trust["bucket_empirical_probability"],
        )
        confidence = self.confidence_score(
            feature_data=feature_data,
            signal_labels=signal_labels,
            model_probability=calibrated_probability,
            market_probability=snapshot.implied_probability,
            probability_trust_score=trust["probability_trust_score"],
        )
        trust_tier = self._trust_tier(trust["probability_trust_score"])
        liquidity_score = self.liquidity_score(feature_data)
        volatility_score = self.volatility_score(feature_data)
        final_score = self.final_score(
            edge=calibrated_probability - snapshot.implied_probability,
            liquidity_score=liquidity_score,
            trust_score=trust["probability_trust_score"],
            volatility_score=volatility_score,
        )
        return SignalEvaluation(
            market_id=snapshot.market_id,
            prior_probability=prior,
            raw_probability=raw_probability,
            model_probability=calibrated_probability,
            confidence_score=confidence,
            raw_signal_score=feature_score,
            calibrated_adjustment=calibrated_adjustment,
            signal_quality_score=self.signal_quality_score(feature_data, signal_labels),
            regime=regime,
            signal_labels=signal_labels,
            probability_trust_score=trust["probability_trust_score"],
            bucket_trust_score=trust["bucket_trust_score"],
            slice_trust_score=trust["slice_trust_score"],
            regime_trust_score=trust["regime_trust_score"],
            bucket_calibration_error=trust["bucket_calibration_error"],
            slice_calibration_error=trust["slice_calibration_error"],
            regime_calibration_error=trust["regime_calibration_error"],
            bucket_sample_size=trust["bucket_sample_size"],
            trust_tier=trust_tier,
            walkforward_trust_score=trust["walkforward_trust_score"],
            bootstrap_trust_score=trust["bootstrap_trust_score"],
            liquidity_score=liquidity_score,
            volatility_score=volatility_score,
            final_score=final_score,
            evidence_trace=evidence_trace,
        )

    def raw_signal_score(self, feature_data: dict, signal_labels: list[str]) -> float:
        regime = str(feature_data.get("regime", "neutral"))
        score = 0.0
        normalized_return = float(feature_data.get("normalized_return_5", 0.0))
        breakout_strength = float(feature_data.get("breakout_strength_20", 0.0))
        rsi = float(feature_data.get("rsi_14", 50.0))
        ema_distance_long = float(feature_data.get("ema_distance_long", 0.0))
        ema_slope_short = float(feature_data.get("ema_slope_short_5", 0.0))
        trend_persistence = float(feature_data.get("trend_persistence_10", 0.0))
        wick_imbalance = float(feature_data.get("wick_imbalance", 0.0))
        candle_body_ratio = float(feature_data.get("candle_body_ratio", 0.0))
        relative_volume = float(feature_data.get("relative_volume_20", 1.0))
        volatility = float(feature_data.get("rolling_volatility_10", 0.0))
        local_drawdown = float(feature_data.get("local_drawdown_20", 0.0))

        if regime == "trending":
            score += 0.85 * normalized_return
            score += 0.60 * breakout_strength
            score += 0.45 * ema_distance_long
            score += 0.35 * ema_slope_short
            score += 0.20 * trend_persistence
        elif regime == "mean_reverting":
            score += -0.45 * normalized_return
            score += -0.20 * breakout_strength
            score += 0.40 * abs(min(local_drawdown, 0.0))
            if rsi < 35:
                score += 0.30
            if rsi > 65:
                score -= 0.30
        elif regime == "high_volatility":
            score += 0.25 * normalized_return
            score += 0.15 * breakout_strength
            score -= 0.20 * volatility * 100
        elif regime == "low_volatility":
            score += 0.10 * normalized_return
            score -= 0.10 * abs(breakout_strength)
        else:
            score += 0.30 * normalized_return
            score += 0.15 * breakout_strength

        if relative_volume > 1.2:
            score += 0.08
        if candle_body_ratio < 0.20:
            score -= 0.12
        score += 0.10 * wick_imbalance
        score += 0.02 * len(signal_labels)
        if "liquidity" in feature_data:
            score += self.polymarket_feature_score(feature_data)
        return max(-2.0, min(2.0, score))

    def market_adjusted_probability(
        self,
        market_probability: float,
        feature_data: dict,
        signal_labels: list[str],
    ) -> float:
        adjustment = self.polymarket_probability_adjustment(feature_data, signal_labels)
        return clamp_probability(market_probability + adjustment)

    def polymarket_probability_adjustment(self, feature_data: dict, signal_labels: list[str]) -> float:
        liquidity_score = self.liquidity_score(feature_data)
        volatility_score = self.volatility_score(feature_data)
        price_deviation = float(feature_data.get("price_deviation", 0.0))
        market_probability = float(feature_data.get("market_probability", 0.5))
        time_hours = float(feature_data.get("time_to_resolution_hours", 24.0 * 30.0))
        category = str(feature_data.get("category", "macro"))
        category_bias = {
            "weather": 0.008,
            "election": 0.010,
            "policy": 0.006,
            "macro": 0.004,
            "crypto": -0.004,
        }.get(category, 0.0)
        liquidity_uncertainty = 0.5 - liquidity_score
        time_factor = max(0.10, min(1.0, time_hours / (24.0 * 30.0)))
        mean_reversion_component = (0.5 - market_probability) * max(0.0, liquidity_uncertainty) * 0.30
        deviation_component = price_deviation * 1.6
        label_component = 0.008 * len(signal_labels)
        volatility_penalty = (1.0 - volatility_score) * 0.04
        adjustment = (
            deviation_component
            + mean_reversion_component
            + (category_bias * time_factor)
            + label_component
            - volatility_penalty
        )
        return max(-0.18, min(0.18, adjustment))

    def polymarket_feature_score(self, feature_data: dict) -> float:
        liquidity_score = self.liquidity_score(feature_data)
        volatility_score = self.volatility_score(feature_data)
        price_deviation = float(feature_data.get("price_deviation", 0.0))
        time_hours = float(feature_data.get("time_to_resolution_hours", 24.0 * 30.0))
        category = str(feature_data.get("category", "macro"))
        time_score = max(0.0, min(1.0, time_hours / (24.0 * 30.0)))
        category_score = {
            "weather": 0.10,
            "election": 0.12,
            "policy": 0.08,
            "macro": 0.05,
            "crypto": -0.03,
        }.get(category, 0.0)
        score = (
            (0.25 * (liquidity_score - 0.5))
            + (0.20 * (volatility_score - 0.5))
            + (0.40 * price_deviation * 4.0)
            + (0.10 * (time_score - 0.5))
            + category_score
        )
        return max(-0.50, min(0.50, score))

    def signal_quality_score(self, feature_data: dict, signal_labels: list[str]) -> float:
        regime_quality = float(feature_data.get("regime_quality", 0.45))
        persistence = float(feature_data.get("trend_persistence_10", 0.0))
        body_ratio = float(feature_data.get("candle_body_ratio", 0.0))
        relative_volume = float(feature_data.get("relative_volume_20", 1.0))
        volatility = float(feature_data.get("rolling_volatility_10", 0.0))
        quality = regime_quality
        quality += min(0.12, persistence * 0.12)
        quality += min(0.08, body_ratio * 0.08)
        if relative_volume > 1.1:
            quality += 0.04
        if volatility > 0.02:
            quality -= 0.08
        quality += min(0.08, len(signal_labels) * 0.02)
        if "liquidity_score" in feature_data:
            quality += 0.06 * (self.liquidity_score(feature_data) - 0.5)
            quality += 0.05 * (self.volatility_score(feature_data) - 0.5)
        return max(0.05, min(0.95, quality))

    def calibration_layer(
        self,
        raw_probability: float,
        regime: str,
        signal_quality_score: float,
        probability_trust_score: float,
        bucket_empirical_probability: float | None,
    ) -> tuple[float, float]:
        if not self.calibration_enabled:
            return raw_probability, 0.0
        regime_factor = {
            "trending": 0.95,
            "mean_reverting": 0.85,
            "high_volatility": 0.65,
            "low_volatility": 0.75,
            "neutral": 0.80,
        }.get(regime, 0.80)
        trust_factor = 0.45 + (0.70 * probability_trust_score)
        shrinkage = self.base_shrinkage * regime_factor * (0.65 + (0.35 * signal_quality_score)) * trust_factor
        corrected = 0.5 + ((raw_probability - 0.5) * shrinkage)
        if bucket_empirical_probability is not None:
            correction_weight = 0.35 + (0.25 * (1.0 - probability_trust_score))
            corrected = ((1.0 - correction_weight) * corrected) + (correction_weight * bucket_empirical_probability)
        corrected = clamp_probability(corrected)
        return corrected, corrected - raw_probability

    def probability_trust_assessment(
        self,
        raw_probability: float,
        asset: str,
        timeframe: str,
        regime: str,
    ) -> dict:
        bucket_stats = self.bucket_calibration_stats(raw_probability, asset, timeframe)
        slice_stats = self.slice_calibration_stats(asset, timeframe)
        regime_stats = self.regime_calibration_stats(regime)
        probability_trust_score = (
            (0.45 * bucket_stats["trust_score"])
            + (0.35 * slice_stats["trust_score"])
            + (0.20 * regime_stats["trust_score"])
        )
        return {
            "probability_trust_score": max(0.05, min(0.95, probability_trust_score)),
            "bucket_trust_score": bucket_stats["trust_score"],
            "slice_trust_score": slice_stats["trust_score"],
            "regime_trust_score": regime_stats["trust_score"],
            "bucket_calibration_error": bucket_stats["calibration_error"],
            "slice_calibration_error": slice_stats["calibration_error"],
            "regime_calibration_error": regime_stats["calibration_error"],
            "bucket_sample_size": bucket_stats["sample_size"],
            "bucket_empirical_probability": bucket_stats["empirical_probability"],
            "walkforward_trust_score": max(0.05, min(0.95, probability_trust_score)),
            "bootstrap_trust_score": max(0.05, min(0.95, probability_trust_score)),
        }

    def bucket_calibration_stats(self, raw_probability: float, asset: str, timeframe: str) -> dict:
        if not self.db:
            return self._default_trust_stats(None, 0, 0.0, 0.60)
        lower = math.floor(raw_probability * 10) / 10
        upper = lower + 0.1
        rows = self.db.fetchall(
            """
            SELECT model_probability, outcome
            FROM backtest_trades
            WHERE asset = ? AND timeframe = ?
            ORDER BY opened_at DESC
            LIMIT 3000
            """,
            (asset, timeframe),
        )
        bucket = [
            int(row["outcome"])
            for row in rows
            if lower <= float(row["model_probability"]) < upper
        ]
        if len(bucket) < max(8, self.calibration_min_samples // 8):
            return self._default_trust_stats(None, len(bucket), 0.0, 0.55)
        empirical_probability = sum(bucket) / len(bucket)
        midpoint = (lower + upper) / 2
        calibration_error = abs(midpoint - empirical_probability)
        sample_factor = min(1.0, len(bucket) / max(self.calibration_min_samples, 1))
        trust_score = max(0.05, 1.0 - (calibration_error * 2.2))
        trust_score = (0.65 * trust_score) + (0.35 * sample_factor)
        return self._default_trust_stats(empirical_probability, len(bucket), calibration_error, trust_score)

    def slice_calibration_stats(self, asset: str, timeframe: str) -> dict:
        if not self.db:
            return self._default_trust_stats(None, 0, 0.0, 0.60)
        row = self.db.fetchone(
            """
            SELECT calibration_error, trades_count, profit_factor, max_drawdown_fraction
            FROM backtest_metrics
            WHERE metric_scope = 'asset_timeframe' AND asset = ? AND timeframe = ?
            ORDER BY created_at DESC
            LIMIT 1
            """,
            (asset, timeframe),
        )
        if not row:
            return self._default_trust_stats(None, 0, 0.0, 0.58)
        calibration_error = float(row["calibration_error"])
        trades_count = int(row["trades_count"])
        profit_factor = float(row["profit_factor"])
        drawdown = abs(float(row["max_drawdown_fraction"]))
        sample_factor = min(1.0, trades_count / max(self.calibration_min_samples, 1))
        trust_score = 0.70
        trust_score -= min(0.45, calibration_error * 0.75)
        trust_score += min(0.12, max(0.0, profit_factor - 1.0) * 0.08)
        trust_score -= min(0.12, drawdown * 2.5)
        trust_score = (0.70 * trust_score) + (0.30 * sample_factor)
        return self._default_trust_stats(None, trades_count, calibration_error, trust_score)

    def regime_calibration_stats(self, regime: str) -> dict:
        if not self.db:
            return self._default_trust_stats(None, 0, 0.0, 0.60)
        row = self.db.fetchone(
            """
            SELECT calibration_error, trades_count, profit_factor
            FROM backtest_metrics
            WHERE metric_scope = 'regime' AND asset = ? AND timeframe = 'ALL'
            ORDER BY created_at DESC
            LIMIT 1
            """,
            (regime,),
        )
        if not row:
            return self._default_trust_stats(None, 0, 0.0, 0.58)
        calibration_error = float(row["calibration_error"])
        trades_count = int(row["trades_count"])
        profit_factor = float(row["profit_factor"])
        sample_factor = min(1.0, trades_count / max(self.calibration_min_samples, 1))
        trust_score = 0.68 - min(0.42, calibration_error * 0.72) + min(0.10, max(0.0, profit_factor - 1.0) * 0.06)
        trust_score = (0.65 * trust_score) + (0.35 * sample_factor)
        return self._default_trust_stats(None, trades_count, calibration_error, trust_score)

    def confidence_score(
        self,
        feature_data: dict,
        signal_labels: list[str],
        model_probability: float,
        market_probability: float,
        probability_trust_score: float,
    ) -> float:
        distance = abs(model_probability - market_probability)
        regime_quality = float(feature_data.get("regime_quality", 0.45))
        persistence = float(feature_data.get("trend_persistence_10", 0.0))
        volatility = float(feature_data.get("rolling_volatility_10", 0.0))
        confidence = 0.35 + (0.25 * regime_quality) + (0.15 * persistence) + (0.20 * distance)
        confidence += min(0.10, len(signal_labels) * 0.02)
        if volatility > 0.02:
            confidence -= 0.10
        if "liquidity_score" in feature_data:
            confidence += 0.10 * (self.liquidity_score(feature_data) - 0.5)
            confidence += 0.08 * (self.volatility_score(feature_data) - 0.5)
        confidence = (0.80 * confidence) + (0.20 * probability_trust_score)
        return clamp_probability(confidence, 0.0, 1.0)

    @staticmethod
    def liquidity_score(feature_data: dict) -> float:
        explicit = feature_data.get("liquidity_score")
        if explicit is not None:
            return clamp_probability(float(explicit), 0.05, 0.95)
        liquidity = float(feature_data.get("liquidity", 0.0))
        volume = float(feature_data.get("volume", 0.0))
        blended = min(1.0, (0.65 * min(liquidity / 20000.0, 1.0)) + (0.35 * min(volume / 40000.0, 1.0)))
        return clamp_probability(blended, 0.05, 0.95)

    @staticmethod
    def volatility_score(feature_data: dict) -> float:
        explicit = feature_data.get("volatility_score")
        if explicit is not None:
            return clamp_probability(float(explicit), 0.05, 0.95)
        spread = abs(float(feature_data.get("rolling_volatility_10", 0.0)))
        return clamp_probability(1.0 - min(1.0, spread / 0.20), 0.05, 0.95)

    @staticmethod
    def final_score(
        edge: float,
        liquidity_score: float,
        trust_score: float,
        volatility_score: float,
    ) -> float:
        normalized_edge = max(0.0, min(1.0, (edge + 0.10) / 0.20))
        score = (
            (normalized_edge * 0.40)
            + (liquidity_score * 0.20)
            + (trust_score * 0.20)
            + (volatility_score * 0.20)
        )
        return clamp_probability(score, 0.0, 1.0)

    def bucket_is_untrusted(self, signal: SignalEvaluation) -> bool:
        return (
            signal.bucket_sample_size >= max(8, self.calibration_min_samples // 8)
            and signal.bucket_calibration_error >= self.bucket_block_threshold
            and signal.bucket_trust_score < 0.52
        )

    def _trust_tier(self, score: float) -> str:
        if score >= self.high_trust_threshold:
            return "high"
        if score <= self.low_trust_threshold:
            return "low"
        return "medium"

    @staticmethod
    def _default_trust_stats(
        empirical_probability: float | None,
        sample_size: int,
        calibration_error: float,
        trust_score: float,
    ) -> dict:
        return {
            "empirical_probability": empirical_probability,
            "sample_size": sample_size,
            "calibration_error": calibration_error,
            "trust_score": max(0.05, min(0.95, trust_score)),
        }

    @staticmethod
    def brier_component(predicted_probability: float, outcome: int) -> float:
        return math.pow(predicted_probability - outcome, 2)
