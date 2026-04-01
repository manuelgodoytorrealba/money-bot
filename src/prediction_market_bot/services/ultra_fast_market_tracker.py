from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Callable

from prediction_market_bot.models.core import MarketSnapshot
from prediction_market_bot.services.adaptive_market_selector import AdaptiveMarketCandidate, AdaptiveMarketSelector
from prediction_market_bot.services.ultra_fast_window_engine import UltraFastWindow, UltraFastWindowEngine


@dataclass(slots=True)
class UltraFastTrackedMarket:
    market_id: str
    asset: str
    status: str
    start_time: str
    end_time: str
    seconds_to_start: float
    seconds_to_close: float
    yes_token_id: str
    no_token_id: str
    question: str


@dataclass(slots=True)
class UltraFastTrackerRefresh:
    active_markets: dict[str, UltraFastTrackedMarket]
    candidates: list[AdaptiveMarketCandidate]
    raw_markets_loaded: int
    source_debug: dict
    generated_windows: list[dict]
    match_debug: list[dict]
    detected_market_ids: list[str]
    expired_market_ids: list[str]
    switched: bool
    current_window: list[UltraFastTrackedMarket]
    next_window: list[UltraFastTrackedMarket]


class UltraFastMarketTracker:
    def __init__(
        self,
        settings: dict,
        provider,
        snapshot_builder: Callable[[dict], MarketSnapshot | None],
        logger: logging.Logger | None = None,
    ) -> None:
        self.settings = settings
        self.provider = provider
        self.snapshot_builder = snapshot_builder
        self.logger = logger or logging.getLogger(__name__)
        cfg = settings.get("latency_hft", {})
        self.page_size = int(cfg.get("ultra_fast_tracker_page_size", 200))
        self.max_pages = int(cfg.get("ultra_fast_tracker_max_pages", 12))
        self.preload_seconds = float(cfg.get("ultra_fast_preload_seconds", 30.0))
        self.log_path = Path(cfg.get("ultra_fast_tracker_log_path", "data/ultra_fast_market_log.jsonl"))
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.active_ultra_fast_markets: dict[str, UltraFastTrackedMarket] = {}
        self.selector = AdaptiveMarketSelector(settings)
        self.total_ultra_fast_detected = 0
        self.window_engine = UltraFastWindowEngine()

    def refresh(self, now: datetime | None = None) -> UltraFastTrackerRefresh:
        current_time = now or datetime.now(UTC)
        windows = self.window_engine.generate(current_time)
        fetch_ultra_fast = getattr(self.provider, "fetch_ultra_fast_raw_markets", None)
        if callable(fetch_ultra_fast):
            raw_markets, diagnostics = fetch_ultra_fast(
                now=current_time,
                preload_seconds=self.preload_seconds,
                page_size=self.page_size,
                max_pages=self.max_pages,
                windows=windows,
            )
            raw_markets_loaded = int(
                diagnostics.get("events_raw", 0)
                + diagnostics.get("markets_raw", 0)
                + diagnostics.get("crypto_page_candidates", 0)
            )
        else:
            raw_markets, diagnostics_obj = self.provider.fetch_all_raw_markets(page_size=self.page_size, max_pages=self.max_pages)
            diagnostics = {"events_raw": diagnostics_obj.raw_markets_loaded}
            raw_markets_loaded = diagnostics_obj.raw_markets_loaded
        snapshots = [snapshot for item in raw_markets if (snapshot := self.snapshot_builder(item)) is not None]
        matched_snapshots, match_debug = self._match_windows_to_markets(windows, snapshots, current_time)
        candidates, _ = self.selector.select(matched_snapshots, preferred_assets=["BTC", "ETH"])
        candidate_records: list[tuple[AdaptiveMarketCandidate, str]] = []
        for candidate in candidates:
            status = self._candidate_status(candidate)
            candidate_records.append((candidate, status))
        active_records = [item for item in candidate_records if item[1] == "ACTIVE"]
        if active_records:
            eligible_records = active_records
        else:
            eligible_records = [
                item for item in candidate_records if item[1] == "UPCOMING" and 0.0 < item[0].seconds_to_start < 10.0
            ]
        eligible_records.sort(
            key=lambda item: (
                0 if item[1] == "ACTIVE" else 1,
                item[0].time_to_resolution_seconds,
                -item[0].liquidity,
            )
        )
        new_active: dict[str, UltraFastTrackedMarket] = {}
        for candidate, status in eligible_records:
            end_time = str(candidate.snapshot.metadata.get("end_date") or "")
            start_time = str(candidate.snapshot.metadata.get("start_date") or candidate.snapshot.timestamp.isoformat())
            new_active[candidate.market_id] = UltraFastTrackedMarket(
                market_id=candidate.market_id,
                asset=candidate.asset_symbol,
                status=status,
                start_time=start_time,
                end_time=end_time,
                seconds_to_start=candidate.seconds_to_start,
                seconds_to_close=candidate.time_to_resolution_seconds,
                yes_token_id=candidate.yes_token_id,
                no_token_id=candidate.no_token_id,
                question=candidate.question,
            )
        ordered = sorted(
            new_active.values(),
            key=lambda market: (
                0 if market.status == "ACTIVE" else 1,
                market.seconds_to_close,
                -market.seconds_to_start,
            ),
        )
        current_window = [market for market in ordered if market.status == "ACTIVE"]
        next_window = [market for market in ordered if market.status == "UPCOMING"]
        previous_ids = set(self.active_ultra_fast_markets)
        current_ids = set(new_active)
        detected = sorted(current_ids - previous_ids)
        expired = sorted(previous_ids - current_ids)
        switched = current_ids != previous_ids
        if detected:
            self.total_ultra_fast_detected += len(detected)
            for market_id in detected:
                market = new_active.get(market_id)
                if market is not None:
                    self._append_market_appearance(current_time, market)
        self.active_ultra_fast_markets = new_active
        return UltraFastTrackerRefresh(
            active_markets=dict(self.active_ultra_fast_markets),
            candidates=candidates,
            raw_markets_loaded=raw_markets_loaded,
            source_debug=diagnostics,
            generated_windows=[
                {
                    "asset": window.asset,
                    "horizon_minutes": window.horizon_minutes,
                    "start_time": window.start_time.isoformat(),
                    "end_time": window.end_time.isoformat(),
                    "seconds_to_start": (window.start_time - current_time).total_seconds(),
                    "seconds_to_close": (window.end_time - current_time).total_seconds(),
                }
                for window in windows
            ],
            match_debug=match_debug,
            detected_market_ids=detected,
            expired_market_ids=expired,
            switched=switched,
            current_window=current_window,
            next_window=next_window,
        )

    def _append_market_appearance(self, timestamp: datetime, market: UltraFastTrackedMarket) -> None:
        record = {
            "timestamp": timestamp.isoformat(),
            "market_id": market.market_id,
            "asset": market.asset,
            "start_time": market.start_time,
            "end_time": market.end_time,
            "seconds_to_start": market.seconds_to_start,
            "seconds_to_close": market.seconds_to_close,
            "question": market.question,
        }
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")

    def load_market_appearance_log(self) -> list[dict]:
        if not self.log_path.exists():
            return []
        rows: list[dict] = []
        for line in self.log_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rows.append(json.loads(stripped))
            except json.JSONDecodeError:
                continue
        return rows

    def analyze_history(self) -> dict:
        rows = self.load_market_appearance_log()
        if not rows:
            return {
                "total_markets_logged": 0,
                "markets_per_hour": {},
                "avg_duration_seconds": 0.0,
                "avg_time_between_windows_seconds": 0.0,
                "best_trading_windows": [],
                "hours_with_activity": [],
                "dead_hours": list(range(24)),
            }
        durations: list[float] = []
        timestamps: list[datetime] = []
        per_hour: dict[int, int] = {}
        for row in rows:
            try:
                ts = datetime.fromisoformat(str(row.get("timestamp", "")).replace("Z", "+00:00")).astimezone(UTC)
                timestamps.append(ts)
                per_hour[ts.hour] = per_hour.get(ts.hour, 0) + 1
            except Exception:
                continue
            try:
                start = datetime.fromisoformat(str(row.get("start_time", "")).replace("Z", "+00:00")).astimezone(UTC)
                end = datetime.fromisoformat(str(row.get("end_time", "")).replace("Z", "+00:00")).astimezone(UTC)
                durations.append(max(0.0, (end - start).total_seconds()))
            except Exception:
                continue
        timestamps.sort()
        gaps: list[float] = []
        for previous, current in zip(timestamps, timestamps[1:], strict=False):
            gaps.append(max(0.0, (current - previous).total_seconds()))
        best_hours = sorted(per_hour.items(), key=lambda item: (-item[1], item[0]))[:3]
        active_hours = sorted(per_hour.keys())
        dead_hours = [hour for hour in range(24) if hour not in per_hour]
        return {
            "total_markets_logged": len(rows),
            "markets_per_hour": {str(hour): count for hour, count in sorted(per_hour.items())},
            "avg_duration_seconds": mean(durations) if durations else 0.0,
            "avg_time_between_windows_seconds": mean(gaps) if gaps else 0.0,
            "best_trading_windows": [hour for hour, _ in best_hours],
            "hours_with_activity": active_hours,
            "dead_hours": dead_hours,
        }

    def _match_windows_to_markets(
        self,
        windows: list[UltraFastWindow],
        snapshots: list[MarketSnapshot],
        current_time: datetime,
    ) -> tuple[list[MarketSnapshot], list[dict]]:
        matched: list[MarketSnapshot] = []
        debug: list[dict] = []
        seen_market_ids: set[str] = set()
        for window in windows:
            scored: list[tuple[float, MarketSnapshot]] = []
            for snapshot in snapshots:
                score = self.match_window_to_market(window, snapshot)
                if score > 0.0:
                    scored.append((score, snapshot))
            scored.sort(
                key=lambda item: (
                    -self._status_rank(self._snapshot_status(snapshot=item[1], now=current_time)),
                    -item[0],
                    self._snapshot_seconds_to_close(snapshot=item[1], now=current_time),
                    -float(item[1].liquidity or 0.0),
                )
            )
            top = scored[:5]
            if top:
                best_score, best_snapshot = top[0]
                best_status = self._snapshot_status(best_snapshot, current_time)
                best_seconds_to_start = self._snapshot_seconds_to_start(best_snapshot, current_time)
                is_eligible = best_status == "ACTIVE" or (best_status == "UPCOMING" and 0.0 < best_seconds_to_start < 10.0)
                if best_score >= 0.55 and is_eligible and best_snapshot.market_id not in seen_market_ids:
                    matched.append(best_snapshot)
                    seen_market_ids.add(best_snapshot.market_id)
            debug.append(
                {
                    "window_asset": window.asset,
                    "window_horizon_minutes": window.horizon_minutes,
                    "window_start": window.start_time.isoformat(),
                    "window_end": window.end_time.isoformat(),
                    "top_matches": [
                        {
                            "score": score,
                            "market_id": snapshot.market_id,
                            "question": snapshot.question,
                            "slug": str(snapshot.metadata.get("market_slug", "")),
                            "start_date": str(snapshot.metadata.get("start_date", "")),
                            "end_date": str(snapshot.metadata.get("end_date", "")),
                            "status": self._snapshot_status(snapshot, current_time),
                            "seconds_to_start": self._snapshot_seconds_to_start(snapshot, current_time),
                            "seconds_to_close": self._snapshot_seconds_to_close(snapshot, current_time),
                        }
                        for score, snapshot in top
                    ],
                    "selected_market_id": (
                        top[0][1].market_id
                        if top
                        and top[0][0] >= 0.55
                        and (
                            self._snapshot_status(top[0][1], current_time) == "ACTIVE"
                            or (
                                self._snapshot_status(top[0][1], current_time) == "UPCOMING"
                                and 0.0 < self._snapshot_seconds_to_start(top[0][1], current_time) < 10.0
                            )
                        )
                        else ""
                    ),
                    "selected_score": top[0][0] if top else 0.0,
                }
            )
        return matched, debug

    @staticmethod
    def _candidate_status(candidate: AdaptiveMarketCandidate) -> str:
        if candidate.seconds_to_start > 0.0:
            return "UPCOMING"
        if candidate.time_to_resolution_seconds > 0.0:
            return "ACTIVE"
        return "EXPIRED"

    @staticmethod
    def _status_rank(status: str) -> int:
        if status == "ACTIVE":
            return 2
        if status == "UPCOMING":
            return 1
        return 0

    @staticmethod
    def _snapshot_status(snapshot: MarketSnapshot, now: datetime) -> str:
        seconds_to_start = UltraFastMarketTracker._snapshot_seconds_to_start(snapshot, now)
        seconds_to_close = UltraFastMarketTracker._snapshot_seconds_to_close(snapshot, now)
        if seconds_to_start > 0.0:
            return "UPCOMING"
        if seconds_to_close >= 0.0:
            return "ACTIVE"
        return "EXPIRED"

    @staticmethod
    def _snapshot_seconds_to_start(snapshot: MarketSnapshot, now: datetime) -> float:
        raw = str(snapshot.metadata.get("start_date") or "").strip()
        if not raw:
            return 0.0
        start = datetime.fromisoformat(raw.replace("Z", "+00:00")).astimezone(UTC)
        return (start - now).total_seconds()

    @staticmethod
    def _snapshot_seconds_to_close(snapshot: MarketSnapshot, now: datetime) -> float:
        raw = str(snapshot.metadata.get("end_date") or "").strip()
        if not raw:
            return 0.0
        end = datetime.fromisoformat(raw.replace("Z", "+00:00")).astimezone(UTC)
        return (end - now).total_seconds()

    def match_window_to_market(self, window: UltraFastWindow, snapshot: MarketSnapshot) -> float:
        text = f"{snapshot.question} {snapshot.metadata.get('market_slug', '')}".lower()
        asset_score = 0.0
        if window.asset == "BTC" and any(token in text for token in ("btc", "bitcoin")):
            asset_score = 1.0
        elif window.asset == "ETH" and any(token in text for token in ("eth", "ethereum")):
            asset_score = 1.0
        if asset_score == 0.0:
            return 0.0
        time_text = f"{window.start_time.strftime('%-I:%M').lower()}-{window.end_time.strftime('%-I:%M').lower()}"
        minutes_text = f"{window.horizon_minutes} minute"
        updown_score = 1.0 if "up or down" in text or ("up" in text and "down" in text) else 0.0
        horizon_score = 1.0 if minutes_text in text or f"{window.horizon_minutes}m" in text else 0.0
        time_text_score = 1.0 if time_text in text.replace(" ", "") else 0.0
        temporal_score = self._temporal_overlap_score(window, snapshot)
        duration_score = 1.0 if self._duration_matches(window, snapshot) else 0.0
        return (
            (0.20 * asset_score)
            + (0.20 * updown_score)
            + (0.15 * horizon_score)
            + (0.15 * time_text_score)
            + (0.20 * temporal_score)
            + (0.10 * duration_score)
        )

    @staticmethod
    def _temporal_overlap_score(window: UltraFastWindow, snapshot: MarketSnapshot) -> float:
        start_raw = str(snapshot.metadata.get("start_date") or "")
        end_raw = str(snapshot.metadata.get("end_date") or "")
        if not start_raw or not end_raw:
            return 0.0
        try:
            start = datetime.fromisoformat(start_raw.replace("Z", "+00:00")).astimezone(UTC)
            end = datetime.fromisoformat(end_raw.replace("Z", "+00:00")).astimezone(UTC)
        except Exception:
            return 0.0
        start_diff = abs((start - window.start_time).total_seconds())
        end_diff = abs((end - window.end_time).total_seconds())
        if start_diff <= 60.0 and end_diff <= 60.0:
            return 1.0
        if start_diff <= 180.0 and end_diff <= 180.0:
            return 0.5
        return 0.0

    @staticmethod
    def _duration_matches(window: UltraFastWindow, snapshot: MarketSnapshot) -> bool:
        start_raw = str(snapshot.metadata.get("start_date") or "")
        end_raw = str(snapshot.metadata.get("end_date") or "")
        if not start_raw or not end_raw:
            return False
        try:
            start = datetime.fromisoformat(start_raw.replace("Z", "+00:00")).astimezone(UTC)
            end = datetime.fromisoformat(end_raw.replace("Z", "+00:00")).astimezone(UTC)
        except Exception:
            return False
        duration_seconds = abs((end - start).total_seconds())
        return abs(duration_seconds - (window.horizon_minutes * 60.0)) <= 60.0
