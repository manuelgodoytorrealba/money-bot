from __future__ import annotations

import math

from prediction_market_bot.models.core import MarketSnapshot


class CorrelatedMarketScanner:
    def __init__(self, settings: dict) -> None:
        self.kl_threshold = float(settings["strategy"]["related_market_kl_threshold"])

    def scan(self, snapshot: MarketSnapshot, related_snapshots: list[MarketSnapshot]) -> float:
        if not related_snapshots:
            return 0.0
        values = []
        p = [snapshot.implied_probability, 1.0 - snapshot.implied_probability]
        for related in related_snapshots:
            q = [related.implied_probability, 1.0 - related.implied_probability]
            values.append(self.kl_divergence(p, q))
        return max(values)

    @staticmethod
    def kl_divergence(p: list[float], q: list[float]) -> float:
        total = 0.0
        for pi, qi in zip(p, q, strict=True):
            pi = max(pi, 1e-9)
            qi = max(qi, 1e-9)
            total += pi * math.log(pi / qi)
        return total
