from __future__ import annotations

from dataclasses import dataclass

from prediction_market_bot.services.latency_state import LatencySnapshot


@dataclass(slots=True)
class MacroSignal:
    asset: str
    velocity: float
    direction: str
    confidence: float
    breakout: bool
    momentum_score: float


class MacroSignalService:
    def __init__(self, settings: dict) -> None:
        cfg = settings.get("latency_hft", {})
        self.min_velocity = float(cfg.get("macro_min_velocity", 0.0008))
        self.min_confidence = float(cfg.get("macro_min_confidence", 0.55))

    def evaluate(self, asset: str, snapshot: LatencySnapshot) -> MacroSignal:
        velocity = max(abs(snapshot.velocity_1s), abs(snapshot.velocity_5s), abs(snapshot.velocity_30s))
        direction = "up" if snapshot.momentum >= 0 else "down"
        breakout = abs(snapshot.velocity_1s) >= abs(snapshot.velocity_30s) and abs(snapshot.velocity_5s) >= (0.5 * abs(snapshot.velocity_30s))
        momentum_score = min(1.0, abs(snapshot.momentum) / max(snapshot.volatility, 1e-6))
        confidence = min(
            1.0,
            (0.55 * min(1.0, velocity / max(self.min_velocity, 1e-9)))
            + (0.25 if breakout else 0.0)
            + (0.20 * min(1.0, momentum_score / 5.0)),
        )
        return MacroSignal(
            asset=asset,
            velocity=velocity,
            direction=direction,
            confidence=confidence,
            breakout=breakout,
            momentum_score=momentum_score,
        )
