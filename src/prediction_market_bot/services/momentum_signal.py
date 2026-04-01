from __future__ import annotations

from dataclasses import dataclass

from prediction_market_bot.services.latency_state import LatencySnapshot


@dataclass(slots=True)
class MomentumSignal:
    asset: str
    micro_velocity: float
    velocity_1s: float
    velocity_5s: float
    price_acceleration: float
    tick_direction_changes: int
    momentum_strength: float
    direction: str
    confidence: float


class MomentumSignalService:
    def __init__(self, settings: dict) -> None:
        cfg = settings.get("latency_hft", {})
        self.min_velocity_1s = float(cfg.get("momentum_min_velocity_1s", 0.00015))
        self.min_velocity_5s = float(cfg.get("momentum_min_velocity_5s", 0.00030))
        self.min_strength = float(cfg.get("momentum_min_strength", 0.25))
        self.micro_velocity_threshold = float(cfg.get("micro_velocity_threshold", 0.00008))

    def evaluate(self, asset: str, snapshot: LatencySnapshot) -> MomentumSignal:
        micro_velocity = abs(snapshot.velocity_500ms)
        velocity_1s = abs(snapshot.velocity_1s)
        velocity_5s = abs(snapshot.velocity_5s)
        raw_strength = abs(snapshot.momentum) / max(snapshot.volatility, 1e-6)
        momentum_strength = min(1.0, raw_strength / 5.0)
        direction = "up" if snapshot.momentum >= 0 else "down"
        micro_score = min(1.0, micro_velocity / max(self.micro_velocity_threshold, 1e-9))
        velocity_score_1s = min(1.0, velocity_1s / max(self.min_velocity_1s, 1e-9))
        velocity_score_5s = min(1.0, velocity_5s / max(self.min_velocity_5s, 1e-9))
        confidence = min(1.0, (0.20 * micro_score) + (0.30 * velocity_score_1s) + (0.25 * velocity_score_5s) + (0.25 * momentum_strength))
        return MomentumSignal(
            asset=asset,
            micro_velocity=micro_velocity,
            velocity_1s=velocity_1s,
            velocity_5s=velocity_5s,
            price_acceleration=snapshot.price_acceleration,
            tick_direction_changes=snapshot.tick_direction_changes,
            momentum_strength=momentum_strength,
            direction=direction,
            confidence=confidence,
        )
