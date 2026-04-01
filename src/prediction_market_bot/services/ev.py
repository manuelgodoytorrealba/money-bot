from __future__ import annotations


class ExpectedValueGate:
    def __init__(self, settings: dict) -> None:
        self.settings = settings
        self.fee_bps = float(settings["strategy"]["fee_bps"])
        self.slippage_bps = float(settings["strategy"]["slippage_bps"])
        self.min_ev_threshold = float(settings["risk"]["min_ev_threshold"])

    def compute(
        self,
        model_probability: float,
        market_probability: float,
        liquidity: float = 0.0,
        spread_estimate: float = 0.0,
    ) -> tuple[float, float, float]:
        edge = model_probability - market_probability
        ev_gross = abs(edge)
        cost_fraction = (self.fee_bps + self.slippage_bps) / 10000.0
        spread_penalty = max(0.0, spread_estimate) * 0.25
        liquidity_penalty = 0.0
        if liquidity > 0:
            liquidity_penalty = min(0.010, 50.0 / max(liquidity, 1.0))
        ev_net = ev_gross - cost_fraction - spread_penalty - liquidity_penalty
        return ev_gross, ev_net, edge

    def passes(
        self,
        ev_net: float,
        confidence_score: float,
        min_confidence_score: float,
        regime: str = "neutral",
        signal_quality_score: float = 0.5,
        slice_quality_score: float = 0.5,
        liquidity: float = 0.0,
    ) -> bool:
        dynamic_ev_threshold = self.dynamic_ev_threshold(
            regime=regime,
            signal_quality_score=signal_quality_score,
            slice_quality_score=slice_quality_score,
            liquidity=liquidity,
        )
        dynamic_confidence_threshold = self.dynamic_confidence_threshold(
            min_confidence_score=min_confidence_score,
            regime=regime,
            signal_quality_score=signal_quality_score,
            slice_quality_score=slice_quality_score,
        )
        return ev_net >= dynamic_ev_threshold and confidence_score >= dynamic_confidence_threshold

    def dynamic_ev_threshold(
        self,
        regime: str,
        signal_quality_score: float,
        slice_quality_score: float,
        liquidity: float,
    ) -> float:
        threshold = self.min_ev_threshold
        if regime == "high_volatility":
            threshold += 0.008
        elif regime == "trending":
            threshold -= 0.002
        if signal_quality_score > 0.70:
            threshold -= 0.003
        if signal_quality_score < 0.45:
            threshold += 0.004
        if slice_quality_score < 0.45:
            threshold += 0.003
        if liquidity < 10_000:
            threshold += 0.002
        return max(0.002, threshold)

    @staticmethod
    def dynamic_confidence_threshold(
        min_confidence_score: float,
        regime: str,
        signal_quality_score: float,
        slice_quality_score: float,
    ) -> float:
        threshold = min_confidence_score
        if regime == "high_volatility":
            threshold += 0.08
        if signal_quality_score > 0.75:
            threshold -= 0.04
        if slice_quality_score < 0.45:
            threshold += 0.03
        return max(0.10, min(0.95, threshold))
