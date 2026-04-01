from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from statistics import mean


@dataclass(slots=True)
class HistoricalEventStats:
    asset: str
    event_count: int
    event_frequency: float
    avg_duration_seconds: float
    avg_price_move_percent: float
    avg_max_move_percent: float
    avg_time_to_peak_seconds: float
    avg_reversal_speed: float
    continuation_probability: float
    avg_profit_potential: float


class HistoricalEventAnalyzer:
    def __init__(self, settings: dict) -> None:
        cfg = settings.get("momentum_scalping", {})
        self.lookback_seconds = int(cfg.get("historical_event_lookback_seconds", 600))
        self.min_event_move = float(cfg.get("historical_event_min_move", 0.0008))
        self.max_gap_seconds = float(cfg.get("historical_event_max_gap_seconds", 5.0))

    def analyze(self, asset: str, samples: list[tuple[datetime, float]]) -> HistoricalEventStats:
        if len(samples) < 6:
            return HistoricalEventStats(asset, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        latest_ts = samples[-1][0]
        cutoff = latest_ts.timestamp() - float(self.lookback_seconds)
        recent = [(ts, price) for ts, price in samples if ts.timestamp() >= cutoff and price > 0]
        if len(recent) < 6:
            return HistoricalEventStats(asset, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        events: list[dict[str, float]] = []
        active: dict[str, float | datetime] | None = None
        for index in range(1, len(recent)):
            prev_ts, prev_price = recent[index - 1]
            ts, price = recent[index]
            if prev_price <= 0:
                continue
            move = (price - prev_price) / prev_price
            gap_seconds = max(0.0, (ts - prev_ts).total_seconds())
            if active is None:
                if abs(move) >= self.min_event_move:
                    active = {
                        "start_ts": prev_ts,
                        "start_price": prev_price,
                        "last_ts": ts,
                        "last_price": price,
                        "peak_move": move,
                        "peak_ts": ts,
                        "direction": 1.0 if move >= 0 else -1.0,
                    }
                continue

            direction = float(active["direction"])
            cumulative_move = (price - float(active["start_price"])) / float(active["start_price"])
            same_direction = cumulative_move * direction >= 0
            if gap_seconds > self.max_gap_seconds or not same_direction:
                events.append(self._finalize_event(active))
                active = None
                if abs(move) >= self.min_event_move:
                    active = {
                        "start_ts": prev_ts,
                        "start_price": prev_price,
                        "last_ts": ts,
                        "last_price": price,
                        "peak_move": move,
                        "peak_ts": ts,
                        "direction": 1.0 if move >= 0 else -1.0,
                    }
                continue

            active["last_ts"] = ts
            active["last_price"] = price
            if abs(cumulative_move) > abs(float(active["peak_move"])):
                active["peak_move"] = cumulative_move
                active["peak_ts"] = ts

        if active is not None:
            events.append(self._finalize_event(active))

        if not events:
            return HistoricalEventStats(asset, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        return HistoricalEventStats(
            asset=asset,
            event_count=len(events),
            event_frequency=len(events) / max(self.lookback_seconds / 60.0, 1.0),
            avg_duration_seconds=mean(event["duration_seconds"] for event in events),
            avg_price_move_percent=mean(event["price_move_percent"] for event in events),
            avg_max_move_percent=mean(event["max_move_percent"] for event in events),
            avg_time_to_peak_seconds=mean(event["time_to_peak"] for event in events),
            avg_reversal_speed=mean(event["reversal_speed"] for event in events),
            continuation_probability=mean(event["continued"] for event in events),
            avg_profit_potential=mean(event["max_move_percent"] for event in events),
        )

    @staticmethod
    def _finalize_event(active: dict[str, float | datetime]) -> dict[str, float]:
        start_ts = active["start_ts"]
        last_ts = active["last_ts"]
        peak_ts = active["peak_ts"]
        start_price = float(active["start_price"])
        last_price = float(active["last_price"])
        peak_move = float(active["peak_move"])
        duration_seconds = max(0.0, (last_ts - start_ts).total_seconds())
        time_to_peak = max(0.0, (peak_ts - start_ts).total_seconds())
        final_move = (last_price - start_price) / max(start_price, 1e-9)
        continued = 1.0 if abs(final_move) >= (0.5 * abs(peak_move)) else 0.0
        reversal_component = max(0.0, abs(peak_move) - abs(final_move))
        reversal_speed = reversal_component / max(duration_seconds - time_to_peak, 1.0)
        return {
            "duration_seconds": duration_seconds,
            "price_move_percent": abs(final_move),
            "max_move_percent": abs(peak_move),
            "time_to_peak": time_to_peak,
            "reversal_speed": reversal_speed,
            "continued": continued,
        }
