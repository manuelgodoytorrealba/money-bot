from __future__ import annotations

from collections import deque
from statistics import mean, pstdev

from prediction_market_bot.models.core import Candle, Evidence, FeatureVector


def clamp_probability(value: float) -> float:
    return max(0.01, min(0.99, value))


class FeatureEngineeringService:
    def __init__(self, settings: dict) -> None:
        self.settings = settings

    def build_feature_vectors(self, candles: list[Candle]) -> list[FeatureVector]:
        vectors: list[FeatureVector] = []
        closes: list[float] = []
        highs: list[float] = []
        lows: list[float] = []
        opens: list[float] = []
        volumes: list[float] = []
        returns_window: deque[float] = deque(maxlen=10)
        tr_window: deque[float] = deque(maxlen=14)
        ema_short: float | None = None
        ema_long: float | None = None
        ema_short_history: list[float] = []
        ema_long_history: list[float] = []
        gains_window: deque[float] = deque(maxlen=14)
        losses_window: deque[float] = deque(maxlen=14)
        direction_window: deque[int] = deque(maxlen=10)

        for index, candle in enumerate(candles):
            closes.append(candle.close_price)
            highs.append(candle.high_price)
            lows.append(candle.low_price)
            opens.append(candle.open_price)
            volumes.append(candle.volume)
            if index == 0:
                continue

            returns_1 = self._safe_return(closes[index], closes[index - 1])
            returns_window.append(returns_1)
            direction_window.append(1 if returns_1 > 0 else -1 if returns_1 < 0 else 0)
            returns_3 = self._safe_return(closes[index], closes[max(index - 3, 0)])
            momentum_5 = self._safe_return(closes[index], closes[max(index - 5, 0)])
            rolling_volatility_10 = pstdev(returns_window) if len(returns_window) >= 2 else 0.0
            recent_peak = max(closes[max(0, index - 20): index + 1])
            local_drawdown_20 = (closes[index] / recent_peak) - 1.0 if recent_peak else 0.0
            recent_volumes = volumes[max(0, index - 20): index + 1]
            volume_mean = mean(recent_volumes)
            volume_std = pstdev(recent_volumes) if len(recent_volumes) >= 2 else 0.0
            volume_zscore_20 = (
                (candle.volume - volume_mean) / volume_std if volume_std > 0 else 0.0
            )
            relative_volume_20 = candle.volume / volume_mean if volume_mean > 0 else 1.0
            regime_score = momentum_5 / (rolling_volatility_10 + 1e-9)

            ema_short = self._ema(ema_short, candle.close_price, 8)
            ema_long = self._ema(ema_long, candle.close_price, 21)
            ema_short_history.append(ema_short)
            ema_long_history.append(ema_long)
            ema_distance_short = self._safe_return(candle.close_price, ema_short)
            ema_distance_long = self._safe_return(candle.close_price, ema_long)
            ema_slope_short_5 = self._safe_return(ema_short, ema_short_history[max(len(ema_short_history) - 6, 0)])
            ema_slope_long_5 = self._safe_return(ema_long, ema_long_history[max(len(ema_long_history) - 6, 0)])

            gain = max(candle.close_price - closes[index - 1], 0.0)
            loss = max(closes[index - 1] - candle.close_price, 0.0)
            gains_window.append(gain)
            losses_window.append(loss)
            average_gain = mean(gains_window) if gains_window else 0.0
            average_loss = mean(losses_window) if losses_window else 0.0
            rs = average_gain / average_loss if average_loss > 0 else 100.0
            rsi_14 = 100.0 - (100.0 / (1.0 + rs))

            true_range = max(
                highs[index] - lows[index],
                abs(highs[index] - closes[index - 1]),
                abs(lows[index] - closes[index - 1]),
            )
            tr_window.append(true_range)
            atr_14 = mean(tr_window) if tr_window else 0.0

            recent_high = max(highs[max(0, index - 20): index + 1])
            recent_low = min(lows[max(0, index - 20): index + 1])
            high_range = max(recent_high - recent_low, 1e-9)
            breakout_strength_20 = ((candle.close_price - recent_low) / high_range) - 0.5
            candle_range = max(candle.high_price - candle.low_price, 1e-9)
            candle_body_ratio = abs(candle.close_price - candle.open_price) / candle_range
            upper_wick = candle.high_price - max(candle.open_price, candle.close_price)
            lower_wick = min(candle.open_price, candle.close_price) - candle.low_price
            wick_imbalance = (lower_wick - upper_wick) / candle_range
            trend_persistence_10 = abs(sum(direction_window)) / max(len(direction_window), 1)
            normalized_return_5 = momentum_5 / (rolling_volatility_10 + 1e-9)
            regime = self._classify_regime(
                rolling_volatility_10=rolling_volatility_10,
                trend_persistence_10=trend_persistence_10,
                normalized_return_5=normalized_return_5,
            )
            regime_quality = self._regime_quality(
                regime=regime,
                trend_persistence_10=trend_persistence_10,
                normalized_return_5=normalized_return_5,
                relative_volume_20=relative_volume_20,
                candle_body_ratio=candle_body_ratio,
            )
            vectors.append(
                FeatureVector(
                    source=candle.source,
                    asset=candle.asset,
                    timeframe=candle.timeframe,
                    timestamp=candle.close_time,
                    returns_1=returns_1,
                    returns_3=returns_3,
                    momentum_5=momentum_5,
                    rolling_volatility_10=rolling_volatility_10,
                    local_drawdown_20=local_drawdown_20,
                    volume_zscore_20=volume_zscore_20,
                    regime_score=regime_score,
                    rsi_14=rsi_14,
                    ema_short_8=ema_short,
                    ema_long_21=ema_long,
                    ema_distance_short=ema_distance_short,
                    ema_distance_long=ema_distance_long,
                    ema_slope_short_5=ema_slope_short_5,
                    ema_slope_long_5=ema_slope_long_5,
                    atr_14=atr_14,
                    breakout_strength_20=breakout_strength_20,
                    candle_body_ratio=candle_body_ratio,
                    wick_imbalance=wick_imbalance,
                    trend_persistence_10=trend_persistence_10,
                    normalized_return_5=normalized_return_5,
                    relative_volume_20=relative_volume_20,
                    regime=regime,
                    regime_quality=regime_quality,
                    metadata={
                        "close_price": candle.close_price,
                        "open_price": candle.open_price,
                        "high_price": candle.high_price,
                        "low_price": candle.low_price,
                    },
                )
            )
        return vectors

    def synthetic_implied_probability(self, feature: FeatureVector) -> float:
        trend_component = 0.25 * feature.ema_slope_short_5
        momentum_component = 0.35 * feature.normalized_return_5
        breakout_component = 0.18 * feature.breakout_strength_20
        rsi_component = (feature.rsi_14 - 50.0) / 200.0
        volatility_penalty = 0.20 * min(feature.atr_14 / max(feature.metadata["close_price"], 1e-9), 0.05)
        revert_penalty = 0.10 if feature.regime == "mean_reverting" and abs(feature.breakout_strength_20) > 0.30 else 0.0
        raw = 0.5 + trend_component + momentum_component + breakout_component + rsi_component - volatility_penalty - revert_penalty
        raw = 0.5 + ((raw - 0.5) * 0.55)
        return clamp_probability(raw)

    def evidence_from_feature(self, feature: FeatureVector, implied_probability: float) -> tuple[list[Evidence], FeatureVector]:
        evidence: list[Evidence] = []
        if feature.ema_short_8 > feature.ema_long_21 and feature.ema_slope_short_5 > 0:
            evidence.append(Evidence(label="trend_up_strong", strength=min(1.0, abs(feature.normalized_return_5) / 2)))
        if feature.ema_short_8 < feature.ema_long_21 and feature.ema_slope_short_5 < 0:
            evidence.append(Evidence(label="trend_down_strong", strength=min(1.0, abs(feature.normalized_return_5) / 2)))
        if feature.relative_volume_20 > 1.3 and feature.candle_body_ratio > 0.55:
            evidence.append(Evidence(label="volume_confirmation", strength=min(1.0, feature.relative_volume_20 / 2)))
        if feature.breakout_strength_20 > 0.35 and feature.regime == "trending":
            evidence.append(Evidence(label="breakout_confirmation", strength=min(1.0, abs(feature.breakout_strength_20) * 1.4)))
        if feature.local_drawdown_20 < -0.02 and feature.rsi_14 < 40 and feature.returns_1 > 0:
            evidence.append(Evidence(label="mean_reversion_rebound", strength=min(1.0, abs(feature.local_drawdown_20) * 10)))
        if feature.rolling_volatility_10 > 0.01 or feature.regime == "high_volatility":
            evidence.append(Evidence(label="volatility_expansion", strength=min(1.0, feature.rolling_volatility_10 * 40)))
        if feature.rsi_14 > 60 and feature.ema_short_8 > feature.ema_long_21:
            evidence.append(Evidence(label="rsi_bullish", strength=min(1.0, (feature.rsi_14 - 50.0) / 25.0)))
        if feature.rsi_14 < 40 and feature.ema_short_8 < feature.ema_long_21:
            evidence.append(Evidence(label="rsi_bearish", strength=min(1.0, (50.0 - feature.rsi_14) / 25.0)))
        if feature.regime == "low_volatility" and feature.trend_persistence_10 < 0.45:
            evidence.append(Evidence(label="low_quality_noise", strength=min(1.0, 1.0 - feature.trend_persistence_10)))

        feature.implied_probability_gap = 0.5 - implied_probability
        return evidence, feature

    @staticmethod
    def _safe_return(current: float, previous: float) -> float:
        if previous == 0:
            return 0.0
        return (current / previous) - 1.0

    @staticmethod
    def _ema(previous_ema: float | None, price: float, period: int) -> float:
        if previous_ema is None:
            return price
        alpha = 2 / (period + 1)
        return (price * alpha) + (previous_ema * (1 - alpha))

    @staticmethod
    def _classify_regime(
        rolling_volatility_10: float,
        trend_persistence_10: float,
        normalized_return_5: float,
    ) -> str:
        if rolling_volatility_10 > 0.015:
            return "high_volatility"
        if trend_persistence_10 > 0.70 and abs(normalized_return_5) > 0.20:
            return "trending"
        if trend_persistence_10 < 0.45 and abs(normalized_return_5) < 0.20:
            return "mean_reverting"
        if rolling_volatility_10 < 0.004:
            return "low_volatility"
        return "neutral"

    @staticmethod
    def _regime_quality(
        regime: str,
        trend_persistence_10: float,
        normalized_return_5: float,
        relative_volume_20: float,
        candle_body_ratio: float,
    ) -> float:
        base = 0.45
        if regime == "trending":
            base += 0.20
        elif regime == "mean_reverting":
            base += 0.10
        elif regime == "high_volatility":
            base -= 0.10
        elif regime == "low_volatility":
            base -= 0.05
        base += min(0.15, trend_persistence_10 * 0.15)
        base += min(0.10, abs(normalized_return_5) * 0.05)
        if relative_volume_20 > 1.1:
            base += 0.05
        if candle_body_ratio < 0.25:
            base -= 0.08
        return max(0.05, min(0.95, base))
