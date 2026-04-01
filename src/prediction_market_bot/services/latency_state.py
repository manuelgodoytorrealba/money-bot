from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(slots=True)
class LatencySnapshot:
    price: float
    best_bid: float
    best_ask: float
    volatility: float
    momentum: float
    velocity_1s: float
    velocity_3s: float
    velocity_5s: float
    velocity_30s: float
    sample_size: int
    last_update: datetime
    velocity_500ms: float = 0.0
    price_acceleration: float = 0.0
    tick_direction_changes: int = 0
    sample_rate_5s: float = 0.0
    sample_rate_30s: float = 0.0


class LatencyState:
    def __init__(
        self,
        volatility_window_seconds: int = 120,
        momentum_window_seconds: int = 15,
        max_samples: int = 1024,
    ) -> None:
        self.volatility_window_seconds = max(15, int(volatility_window_seconds))
        self.momentum_window_seconds = max(5, int(momentum_window_seconds))
        self.samples: deque[tuple[datetime, float]] = deque(maxlen=max_samples)
        self.best_bid = 0.0
        self.best_ask = 0.0
        self.last_update = _utc_now()

    def update_trade(self, price: float, timestamp: datetime | None = None) -> None:
        ts = timestamp or _utc_now()
        self.samples.append((ts, price))
        self.last_update = ts
        self._prune(ts)

    def update_book(self, best_bid: float, best_ask: float, timestamp: datetime | None = None) -> None:
        self.best_bid = best_bid
        self.best_ask = best_ask
        self.last_update = timestamp or _utc_now()

    def get_price(self) -> float:
        return self.samples[-1][1] if self.samples else 0.0

    def get_volatility(self) -> float:
        if len(self.samples) < 3:
            return 0.0
        cutoff = self.last_update - timedelta(seconds=self.volatility_window_seconds)
        window = [price for ts, price in self.samples if ts >= cutoff]
        if len(window) < 3:
            return 0.0
        returns = []
        for previous, current in zip(window, window[1:], strict=False):
            if previous <= 0 or current <= 0:
                continue
            returns.append(math.log(current / previous))
        if len(returns) < 2:
            return 0.0
        mean_return = sum(returns) / len(returns)
        variance = sum((value - mean_return) ** 2 for value in returns) / max(len(returns) - 1, 1)
        return math.sqrt(max(variance, 0.0))

    def get_momentum(self) -> float:
        if len(self.samples) < 2:
            return 0.0
        latest_price = self.samples[-1][1]
        cutoff = self.last_update - timedelta(seconds=self.momentum_window_seconds)
        baseline = None
        for ts, price in self.samples:
            if ts >= cutoff:
                baseline = price
                break
        if baseline is None or baseline <= 0:
            baseline = self.samples[0][1]
        if baseline <= 0:
            return 0.0
        return (latest_price - baseline) / baseline

    def get_velocity(self, window_seconds: int) -> float:
        if len(self.samples) < 2:
            return 0.0
        latest_price = self.samples[-1][1]
        cutoff = self.last_update - timedelta(seconds=max(1, int(window_seconds)))
        baseline = None
        for ts, price in self.samples:
            if ts >= cutoff:
                baseline = price
                break
        if baseline is None:
            baseline = self.samples[0][1]
        if baseline <= 0:
            return 0.0
        return (latest_price - baseline) / baseline

    def get_velocity_float(self, window_seconds: float) -> float:
        if len(self.samples) < 2:
            return 0.0
        latest_price = self.samples[-1][1]
        cutoff = self.last_update - timedelta(seconds=max(0.1, float(window_seconds)))
        baseline = None
        for ts, price in self.samples:
            if ts >= cutoff:
                baseline = price
                break
        if baseline is None:
            baseline = self.samples[0][1]
        if baseline <= 0:
            return 0.0
        return (latest_price - baseline) / baseline

    def get_price_acceleration(self) -> float:
        return self.get_velocity_float(0.5) - self.get_velocity(1)

    def get_tick_direction_changes(self, window_seconds: float = 3.0) -> int:
        if len(self.samples) < 3:
            return 0
        cutoff = self.last_update - timedelta(seconds=max(0.5, float(window_seconds)))
        window = [(ts, price) for ts, price in self.samples if ts >= cutoff]
        if len(window) < 3:
            return 0
        changes = 0
        previous_sign = 0
        for (_, previous), (_, current) in zip(window, window[1:], strict=False):
            delta = current - previous
            sign = 1 if delta > 0 else -1 if delta < 0 else 0
            if sign == 0:
                continue
            if previous_sign != 0 and sign != previous_sign:
                changes += 1
            previous_sign = sign
        return changes

    def snapshot(self) -> LatencySnapshot:
        return LatencySnapshot(
            price=self.get_price(),
            best_bid=self.best_bid,
            best_ask=self.best_ask,
            volatility=self.get_volatility(),
            momentum=self.get_momentum(),
            velocity_1s=self.get_velocity(1),
            velocity_500ms=self.get_velocity_float(0.5),
            velocity_3s=self.get_velocity(3),
            velocity_5s=self.get_velocity(5),
            velocity_30s=self.get_velocity(30),
            price_acceleration=self.get_price_acceleration(),
            tick_direction_changes=self.get_tick_direction_changes(),
            sample_rate_5s=self.get_sample_rate(5),
            sample_rate_30s=self.get_sample_rate(30),
            sample_size=len(self.samples),
            last_update=self.last_update,
        )

    def get_sample_rate(self, window_seconds: int) -> float:
        if not self.samples:
            return 0.0
        cutoff = self.last_update - timedelta(seconds=max(1, int(window_seconds)))
        count = sum(1 for ts, _ in self.samples if ts >= cutoff)
        return count / max(float(window_seconds), 1.0)

    def _prune(self, now: datetime) -> None:
        cutoff = now - timedelta(seconds=max(self.volatility_window_seconds, self.momentum_window_seconds) * 2)
        while self.samples and self.samples[0][0] < cutoff:
            self.samples.popleft()
