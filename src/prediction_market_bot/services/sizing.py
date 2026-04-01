from __future__ import annotations


class PositionSizingController:
    def __init__(self, settings: dict) -> None:
        self.settings = settings
        self.kelly_fraction = float(settings["risk"]["kelly_fraction"])
        self.max_trade_fraction = float(settings["risk"]["max_trade_fraction"])

    def compute_fraction(
        self,
        model_probability: float,
        market_probability: float,
        confidence_score: float = 0.5,
        regime: str = "neutral",
        signal_quality_score: float = 0.5,
        slice_quality_score: float = 0.5,
        recent_calibration_error: float = 0.0,
        active_drawdown_fraction: float = 0.0,
        probability_trust_score: float = 0.6,
    ) -> float:
        b = (1.0 - market_probability) / max(market_probability, 1e-9)
        p = model_probability
        q = 1.0 - p
        raw_kelly = ((p * b) - q) / max(b, 1e-9)
        regime_factor = {
            "trending": 1.00,
            "mean_reverting": 0.85,
            "high_volatility": 0.55,
            "low_volatility": 0.75,
            "neutral": 0.80,
        }.get(regime, 0.75)
        confidence_factor = 0.40 + (0.90 * confidence_score)
        signal_factor = 0.45 + (0.90 * signal_quality_score)
        slice_factor = 0.50 + (0.80 * slice_quality_score)
        calibration_factor = max(0.30, 1.0 - recent_calibration_error)
        trust_factor = 0.35 + (0.95 * probability_trust_score)
        drawdown_factor = max(0.35, 1.0 + min(active_drawdown_fraction, 0.0) * 6.0)
        sized = (
            max(0.0, raw_kelly)
            * self.kelly_fraction
            * regime_factor
            * confidence_factor
            * signal_factor
            * slice_factor
            * calibration_factor
            * trust_factor
            * drawdown_factor
        )
        return min(sized, self.max_trade_fraction)
