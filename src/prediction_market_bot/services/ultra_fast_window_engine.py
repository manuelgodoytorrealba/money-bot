from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta


@dataclass(slots=True)
class UltraFastWindow:
    asset: str
    horizon_minutes: int
    start_time: datetime
    end_time: datetime

    @property
    def seconds_to_start(self) -> float:
        return (self.start_time - datetime.now(UTC)).total_seconds()

    @property
    def seconds_to_close(self) -> float:
        return (self.end_time - datetime.now(UTC)).total_seconds()

    def slug_candidates(self) -> list[str]:
        stamp = self.start_time.strftime("%Y-%m-%d-%H%M")
        short_asset = self.asset.lower()
        name_asset = "bitcoin" if self.asset == "BTC" else "ethereum" if self.asset == "ETH" else short_asset
        horizon = f"{self.horizon_minutes}-minutes"
        return [
            f"{short_asset}-up-or-down-{horizon}-{stamp}",
            f"{name_asset}-up-or-down-{horizon}-{stamp}",
            f"{short_asset}-up-down-{horizon}-{stamp}",
            f"{name_asset}-up-down-{horizon}-{stamp}",
            f"{short_asset}-up-or-down-{self.start_time.strftime('%b').lower()}-{self.start_time.day}-{self.start_time.strftime('%I%M%p').lower()}",
            f"{name_asset}-up-or-down-{self.start_time.strftime('%b').lower()}-{self.start_time.day}-{self.start_time.strftime('%I%M%p').lower()}",
        ]

    def search_queries(self) -> list[str]:
        time_label = f"{self.start_time.strftime('%-I:%M%p')}-{self.end_time.strftime('%-I:%M%p')}"
        return [
            f"{self.asset} Up or Down {self.horizon_minutes} minutes",
            f"{self.asset} Up or Down {time_label}",
            f"{self.asset} {self.horizon_minutes} minutes",
        ]


class UltraFastWindowEngine:
    def __init__(self, assets: list[str] | None = None, horizons: list[int] | None = None) -> None:
        self.assets = assets or ["BTC", "ETH"]
        self.horizons = horizons or [5, 15]

    def generate(self, now: datetime | None = None) -> list[UltraFastWindow]:
        current = (now or datetime.now(UTC)).astimezone(UTC)
        windows: list[UltraFastWindow] = []
        for asset in self.assets:
            for horizon in self.horizons:
                current_start = self._floor_window(current, horizon)
                windows.append(
                    UltraFastWindow(
                        asset=asset,
                        horizon_minutes=horizon,
                        start_time=current_start,
                        end_time=current_start + timedelta(minutes=horizon),
                    )
                )
                next_start = current_start + timedelta(minutes=horizon)
                windows.append(
                    UltraFastWindow(
                        asset=asset,
                        horizon_minutes=horizon,
                        start_time=next_start,
                        end_time=next_start + timedelta(minutes=horizon),
                    )
                )
        windows.sort(key=lambda item: (item.start_time, item.asset, item.horizon_minutes))
        return windows

    @staticmethod
    def _floor_window(now: datetime, horizon_minutes: int) -> datetime:
        minute_bucket = (now.minute // horizon_minutes) * horizon_minutes
        return now.replace(minute=minute_bucket, second=0, microsecond=0)
