from __future__ import annotations

import logging
import queue
import time
import json
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from prediction_market_bot.adapters.binance import BinanceMarketDataAdapter, BinanceMarketSnapshot
from prediction_market_bot.adapters.commodities import CommodityMarketDataAdapter, CommodityMarketSnapshot
from prediction_market_bot.adapters.polymarket import PolymarketPaperMarketDataProvider
from prediction_market_bot.adapters.polymarket_ws import PolymarketWebSocketAdapter, PolymarketWsMarketSnapshot
from prediction_market_bot.db import Database
from prediction_market_bot.models.core import MarketSnapshot
from prediction_market_bot.services.adaptive_market_selector import AdaptiveMarketSelector
from prediction_market_bot.services.cross_market_signal import CrossMarketSignalService
from prediction_market_bot.services.historical_event_analyzer import HistoricalEventAnalyzer, HistoricalEventStats
from prediction_market_bot.services.latency_hft_execution import LatencyHftExecutionEngine
from prediction_market_bot.services.latency_hft_signal import HftMarketDefinition, LatencyHftSignal, LatencyHftSignalService
from prediction_market_bot.services.latency_signal import LatencySignalService
from prediction_market_bot.services.market_context import MarketContextAssessment, MarketContextEngine
from prediction_market_bot.services.market_regime import MarketRegimeService
from prediction_market_bot.services.macro_signal import MacroSignalService
from prediction_market_bot.services.momentum_signal import MomentumSignalService
from prediction_market_bot.services.latency_state import LatencyState
from prediction_market_bot.services.performance import PerformanceTracker
from prediction_market_bot.services.ultra_fast_market_tracker import UltraFastMarketTracker


@dataclass(slots=True)
class HftRuntimeEvent:
    source: str
    key: str
    timestamp: datetime


@dataclass(slots=True)
class AssetActivity:
    asset: str
    regime: str
    context_state: str
    asset_score: float
    context_score: float
    volatility_1m: float
    volume_spike: float
    trend_strength: float
    event_frequency: float
    avg_event_duration: float
    continuation_probability: float


class PolymarketLatencyHftRuntime:
    def __init__(
        self,
        settings: dict,
        logger: logging.Logger | None = None,
        symbol: str = "BTCUSDT",
        snapshot_file: str | None = None,
        use_sample: bool = False,
        debug_discovery: bool = False,
        db: Database | None = None,
        mode: str = "latency_hft",
    ) -> None:
        self.settings = settings
        self.logger = logger or logging.getLogger(__name__)
        self.mode = mode
        self.symbol = symbol.upper()
        self.target_asset = self._target_asset_from_symbol(self.symbol)
        self.binance_adapters = {
            "BTC": BinanceMarketDataAdapter(symbol="BTCUSDT", logger=self.logger),
            "ETH": BinanceMarketDataAdapter(symbol="ETHUSDT", logger=self.logger),
        }
        self.commodity_adapters = {
            "GOLD": CommodityMarketDataAdapter(symbol="GOLD", logger=self.logger),
            "OIL": CommodityMarketDataAdapter(symbol="OIL", logger=self.logger),
        }
        polymarket_cfg = settings.get("polymarket", {})
        self.polymarket_ws = PolymarketWebSocketAdapter(
            base_url=str(polymarket_cfg.get("clob_api_url", "https://clob.polymarket.com")),
            ws_url=str(polymarket_cfg.get("market_ws_url", "wss://ws-subscriptions-clob.polymarket.com/ws/market")),
            logger=self.logger,
        )
        self.provider = PolymarketPaperMarketDataProvider(settings, snapshot_file=snapshot_file, use_sample=use_sample)
        self.latency_states = {
            "BTC": LatencyState(),
            "ETH": LatencyState(),
            "GOLD": LatencyState(volatility_window_seconds=300, momentum_window_seconds=30),
            "OIL": LatencyState(volatility_window_seconds=300, momentum_window_seconds=30),
        }
        self.signal_parser = LatencySignalService()
        self.selector = AdaptiveMarketSelector(settings)
        self.cross_market = CrossMarketSignalService()
        self.signal_service = LatencyHftSignalService(settings)
        self.macro_signal_service = MacroSignalService(settings)
        self.momentum_signal_service = MomentumSignalService(settings)
        self.market_regime_service = MarketRegimeService(settings)
        self.historical_event_analyzer = HistoricalEventAnalyzer(settings)
        self.market_context_engine = MarketContextEngine(settings)
        self.execution = LatencyHftExecutionEngine(settings, mode=mode)
        self.market_definitions: dict[str, HftMarketDefinition] = {}
        self.token_to_market_id: dict[str, str] = {}
        self.latest_signals: dict[str, LatencyHftSignal] = {}
        self.events: queue.Queue[HftRuntimeEvent] = queue.Queue()
        self.debug_discovery = debug_discovery
        self.performance = PerformanceTracker(db, settings) if db is not None else None
        hft_cfg = settings.get("latency_hft", {})
        self.confirm_duration_ms = float(hft_cfg.get("confirm_duration_ms", 500.0))
        self.edge_history_size = int(hft_cfg.get("edge_history_size", 8))
        self.edge_stability_std_max = float(hft_cfg.get("edge_stability_std_max", 0.02))
        self.entry_recheck_drop_fraction = float(hft_cfg.get("entry_recheck_drop_fraction", 0.40))
        self.event_edge_threshold = float(hft_cfg.get("event_edge_threshold", 0.05))
        self.event_exec_threshold = float(hft_cfg.get("event_exec_threshold", 0.60))
        self.edge_history: dict[str, deque[tuple[datetime, float]]] = {}
        self.edge_positive_since: dict[str, datetime] = {}
        self.market_penalty_cooldown_seconds = float(hft_cfg.get("market_penalty_cooldown_seconds", 21600.0))
        self.market_penalty_min_trades = int(hft_cfg.get("market_penalty_min_trades", 3))
        self.market_penalty_max_avg_net_pnl = float(hft_cfg.get("market_penalty_max_avg_net_pnl", 0.0))
        self.market_penalty_min_timeout_rate = float(hft_cfg.get("market_penalty_min_timeout_rate", 0.80))
        self.market_penalty_max_capture_ratio = float(hft_cfg.get("market_penalty_max_capture_ratio", 0.0))
        self.market_penalties: dict[str, datetime] = {}
        self.market_penalty_stats: dict[str, dict] = {}
        self.last_market_regime: dict[str, str] = {}
        self.market_activation_times: dict[str, datetime] = {}
        self.asset_activity: dict[str, AssetActivity] = {}
        self.latest_commodity_snapshots: dict[str, CommodityMarketSnapshot] = {}
        self.asset_histories: dict[str, HistoricalEventStats] = {}
        self.asset_contexts: dict[str, MarketContextAssessment] = {}
        self.ultra_fast_tracker = UltraFastMarketTracker(
            settings,
            provider=self.provider,
            snapshot_builder=self._snapshot_for_discovery,
            logger=self.logger,
        )
        self.tracker_poll_interval_seconds = float(hft_cfg.get("ultra_fast_tracker_interval_seconds", 0.5))
        self.last_tracker_refresh_monotonic = 0.0
        self.current_window_market_ids: list[str] = []
        self.next_window_market_ids: list[str] = []

    def run(
        self,
        limit: int = 80,
        duration_seconds: float = 15.0,
        warmup_seconds: float = 1.0,
    ) -> dict:
        bootstrap = self._bootstrap_markets(limit=limit)
        self._refresh_market_penalties(datetime.now(UTC))
        if self.performance is not None:
            self.logger.info("latency_hft_runtime db_path=%s", self.performance.db.db_path)
        for adapter in self.binance_adapters.values():
            adapter.register_listener(self._on_binance_update)
        for adapter in self.commodity_adapters.values():
            adapter.register_listener(self._on_commodity_update)
        self.polymarket_ws.register_listener(self._on_polymarket_update)
        for asset, adapter in self.binance_adapters.items():
            if self.mode != "momentum_scalping" and bootstrap.get("selected_assets") and asset not in bootstrap["selected_assets"]:
                continue
            adapter.start()
        for asset, adapter in self.commodity_adapters.items():
            if self.mode != "momentum_scalping" and bootstrap.get("selected_assets") and asset not in bootstrap["selected_assets"]:
                continue
            adapter.start()
        self.polymarket_ws.start(list(self.token_to_market_id))
        try:
            deadline = time.monotonic() + max(1.0, float(duration_seconds))
            warmup_deadline = time.monotonic() + max(0.0, float(warmup_seconds))
            while time.monotonic() < warmup_deadline:
                self._maybe_refresh_ultra_fast_tracker(limit=limit)
                time.sleep(0.05)
            while time.monotonic() < deadline:
                self._maybe_refresh_ultra_fast_tracker(limit=limit)
                try:
                    event = self.events.get(timeout=0.50)
                except queue.Empty:
                    continue
                self._process_event(event)
            return self._render_summary(bootstrap)
        finally:
            for adapter in self.binance_adapters.values():
                adapter.stop()
            for adapter in self.commodity_adapters.values():
                adapter.stop()
            self.polymarket_ws.stop()

    def _bootstrap_markets(self, limit: int) -> dict:
        tracker_refresh = self.ultra_fast_tracker.refresh(now=datetime.now(UTC))
        raw_markets, diagnostics = self.provider.fetch_all_raw_markets(page_size=max(limit, 200))
        snapshots = [snapshot for item in raw_markets if (snapshot := self._snapshot_for_discovery(item)) is not None]
        adaptive_candidates = tracker_refresh.candidates
        adaptive_stats = self.selector.select([], preferred_assets=[self.target_asset, "ETH", "BTC"])[1]
        adaptive_stats["parseable_markets"] = len(adaptive_candidates)
        adaptive_stats["selected_candidates"] = len(adaptive_candidates)
        adaptive_stats["ultra_fast_candidates"] = len(adaptive_candidates)
        stats = {
            "markets_total": len(raw_markets),
            "btc_markets": 0,
            "eth_markets": 0,
            "minutes_markets": 0,
            "parseable_markets": 0,
            "crypto_fast_markets": 0,
            "missing_tokens": 0,
            "missing_end_date": 0,
            "outside_time_window": 0,
            "target_asset_candidates": 0,
            "fallback_crypto_fast_candidates": 0,
            "almost_parseable_markets": 0,
            "ultra_fast_only_selected": 0,
        }
        fallback_assets: set[str] = set()
        samples: dict[str, list[str]] = {
            "btc_markets": [],
            "minutes_markets": [],
            "above_below_markets": [],
        }
        parse_failures: list[dict[str, str]] = []
        for item in raw_markets:
            question = str(item.get("question") or item.get("title") or item.get("slug") or "").strip()
            slug = str(item.get("slug") or item.get("id") or "").strip()
            haystack = f"{question} {slug}".lower()
            asset = self._asset_from_text(haystack)
            if asset == "BTC":
                stats["btc_markets"] += 1
                if len(samples["btc_markets"]) < 10:
                    samples["btc_markets"].append(question)
            elif asset == "ETH":
                stats["eth_markets"] += 1
            if "minute" in haystack or " min" in haystack or "minutes" in haystack:
                stats["minutes_markets"] += 1
                if len(samples["minutes_markets"]) < 10:
                    samples["minutes_markets"].append(question)
            if any(token in haystack for token in ("above", "below", "under", "over", "reach", "hit")):
                if len(samples["above_below_markets"]) < 10:
                    samples["above_below_markets"].append(question)
            if asset is None:
                continue
            snapshot = self._snapshot_for_discovery(item)
            if snapshot is None:
                continue
            parsed, parse_reason = self.signal_parser.parse_market_debug(snapshot)
            if parsed is None:
                if asset == self.target_asset and ("minute" in haystack or " min" in haystack or "minutes" in haystack):
                    stats["almost_parseable_markets"] += 1
                    if len(parse_failures) < 10:
                        parse_failures.append({"question": question, "reason": parse_reason})
                continue
            stats["parseable_markets"] += 1
            if not (1 <= parsed.horizon_minutes <= 15):
                continue
            stats["crypto_fast_markets"] += 1
            yes_token_id = str(snapshot.metadata.get("yes_token_id", "")).strip()
            no_token_id = str(snapshot.metadata.get("no_token_id", "")).strip()
            end_date_raw = str(snapshot.metadata.get("end_date", "")).strip()
            if not yes_token_id or not no_token_id:
                stats["missing_tokens"] += 1
                continue
            if not end_date_raw:
                stats["missing_end_date"] += 1
                continue
        selected_assets: set[str] = set()
        for candidate in adaptive_candidates:
            definition = HftMarketDefinition(
                market_id=candidate.market_id,
                question=candidate.question,
                asset_symbol=candidate.asset_symbol,
                universe_bucket=candidate.universe_bucket,
                strike=candidate.parsed.strike,
                direction=candidate.parsed.direction,
                horizon_minutes=candidate.parsed.horizon_minutes,
                time_to_resolution_seconds=candidate.time_to_resolution_seconds,
                yes_token_id=candidate.yes_token_id,
                no_token_id=candidate.no_token_id,
                liquidity=candidate.liquidity,
                time_sensitivity_score=candidate.time_sensitivity_score,
                price_reactivity_score=candidate.price_reactivity_score,
                latency_exploitability_score=candidate.latency_exploitability_score,
            )
            if candidate.asset_symbol == self.target_asset:
                stats["target_asset_candidates"] += 1
            else:
                stats["fallback_crypto_fast_candidates"] += 1
                fallback_assets.add(candidate.asset_symbol)
            if candidate.universe_bucket == "ULTRA_FAST":
                stats["ultra_fast_only_selected"] += 1
            self.market_definitions[definition.market_id] = definition
            self.token_to_market_id[definition.yes_token_id] = definition.market_id
            selected_assets.add(candidate.asset_symbol)
        result = {
            "candidate_markets_fetched": tracker_refresh.raw_markets_loaded,
            "btc_fast_markets_bootstrapped": stats["target_asset_candidates"] if self.target_asset == "BTC" else 0,
            "subscribed_tokens": len(self.token_to_market_id),
            "discovery": stats,
            "discovery_samples": samples,
            "parse_failures": parse_failures,
            "adaptive_stats": adaptive_stats,
            "selected_assets": sorted(selected_assets),
        }
        if fallback_assets:
            result["fallback_assets_available"] = sorted(fallback_assets)
        if self.debug_discovery:
            self.logger.info("latency_hft_discovery %s", json.dumps(result, sort_keys=True))
        return result

    def _maybe_refresh_ultra_fast_tracker(self, limit: int) -> None:
        now_monotonic = time.monotonic()
        if (now_monotonic - self.last_tracker_refresh_monotonic) < self.tracker_poll_interval_seconds:
            return
        self.last_tracker_refresh_monotonic = now_monotonic
        refresh = self.ultra_fast_tracker.refresh(now=datetime.now(UTC))
        self._apply_ultra_fast_refresh(refresh)

    def _apply_ultra_fast_refresh(self, refresh) -> None:
        new_market_definitions: dict[str, HftMarketDefinition] = {}
        new_token_to_market_id: dict[str, str] = {}
        for candidate in refresh.candidates:
            definition = HftMarketDefinition(
                market_id=candidate.market_id,
                question=candidate.question,
                asset_symbol=candidate.asset_symbol,
                universe_bucket=candidate.universe_bucket,
                strike=candidate.parsed.strike,
                direction=candidate.parsed.direction,
                horizon_minutes=candidate.parsed.horizon_minutes,
                time_to_resolution_seconds=candidate.time_to_resolution_seconds,
                yes_token_id=candidate.yes_token_id,
                no_token_id=candidate.no_token_id,
                liquidity=candidate.liquidity,
                time_sensitivity_score=candidate.time_sensitivity_score,
                price_reactivity_score=candidate.price_reactivity_score,
                latency_exploitability_score=candidate.latency_exploitability_score,
            )
            new_market_definitions[definition.market_id] = definition
            new_token_to_market_id[definition.yes_token_id] = definition.market_id
        if refresh.detected_market_ids:
            for market_id in refresh.detected_market_ids:
                market = refresh.active_markets.get(market_id)
                if market is not None:
                    self.logger.info(
                        "ULTRA_FAST MARKET DETECTED market=%s asset=%s seconds_to_start=%.1f seconds_to_close=%.0f",
                        market.market_id,
                        market.asset,
                        market.seconds_to_start,
                        market.seconds_to_close,
                    )
        if refresh.expired_market_ids:
            for market_id in refresh.expired_market_ids:
                self.logger.info("ULTRA_FAST MARKET EXPIRED market=%s", market_id)
        current_window_market_ids = [market.market_id for market in refresh.current_window]
        next_window_market_ids = [market.market_id for market in refresh.next_window]
        if current_window_market_ids != self.current_window_market_ids or next_window_market_ids != self.next_window_market_ids:
            self.current_window_market_ids = current_window_market_ids
            self.next_window_market_ids = next_window_market_ids
            self.logger.info(
                "SWITCHING TO NEW WINDOW current=%s next=%s",
                self.current_window_market_ids,
                self.next_window_market_ids,
            )
        if refresh.switched:
            self.logger.info(
                "SWITCHING TO NEW WINDOW markets=%s tokens=%s",
                sorted(new_market_definitions.keys()),
                len(new_token_to_market_id),
            )
        if not new_market_definitions:
            self.logger.info("NO ULTRA_FAST ACTIVE")
        self.market_definitions = new_market_definitions
        self.token_to_market_id = new_token_to_market_id
        self.polymarket_ws.update_tokens(list(self.token_to_market_id))

    def _on_binance_update(self, snapshot: BinanceMarketSnapshot) -> None:
        self.events.put(HftRuntimeEvent(source="binance", key=snapshot.symbol.upper(), timestamp=snapshot.last_update))

    def _on_commodity_update(self, snapshot: CommodityMarketSnapshot) -> None:
        self.latest_commodity_snapshots[snapshot.symbol.upper()] = snapshot
        self.events.put(HftRuntimeEvent(source="commodity", key=snapshot.symbol.upper(), timestamp=snapshot.last_update))

    def _on_polymarket_update(self, snapshot: PolymarketWsMarketSnapshot) -> None:
        self.events.put(HftRuntimeEvent(source="polymarket", key=snapshot.token_id, timestamp=snapshot.last_update))

    def _process_event(self, event: HftRuntimeEvent) -> None:
        now = datetime.now(UTC)
        active_assets = self._active_assets()
        if event.source in {"binance", "commodity"}:
            asset = self._target_asset_from_symbol(event.key)
            if self.mode == "momentum_scalping" and active_assets and asset not in active_assets:
                return
            adapter = self.binance_adapters.get(asset)
            if adapter is None:
                adapter = self.commodity_adapters.get(asset)
            state = self.latency_states.get(asset)
            if adapter is None or state is None:
                return
            snapshot = adapter.get_snapshot()
            if snapshot is None:
                return
            state.update_trade(snapshot.last_price, snapshot.last_update)
            if snapshot.best_bid > 0 and snapshot.best_ask > 0:
                state.update_book(snapshot.best_bid, snapshot.best_ask, snapshot.last_update)
            market_ids = [market_id for market_id, definition in self.market_definitions.items() if definition.asset_symbol == asset]
        else:
            market_id = self.token_to_market_id.get(event.key)
            if not market_id:
                return
            market_ids = [market_id]
        if self.mode == "momentum_scalping" and active_assets:
            market_ids = [
                market_id
                for market_id in market_ids
                if self.market_definitions.get(market_id) is not None
                and self.market_definitions[market_id].asset_symbol in active_assets
            ]
            if not market_ids:
                return
        ranked = self._evaluate_markets(market_ids, now=now)
        ranked = [signal for signal in ranked if self._entry_ready(signal, now)]
        entry = self.execution.evaluate_entry(ranked, now=now)
        if entry is not None:
            signal = self.latest_signals.get(entry.market_id)
            self.logger.info(
                "ENTRY market=%s side=%s edge=%.4f velocity=%.6f latency_score=%.4f spread=%.4f slippage=%.4f",
                entry.market_id,
                entry.direction,
                entry.entry_edge,
                signal.price_velocity if signal else 0.0,
                signal.latency_priority_score if signal else 0.0,
                signal.spread if signal else 0.0,
                entry.entry_slippage_cost,
            )
            return
        open_signal = self.latest_signals.get(self.execution.open_position.market_id) if self.execution.open_position else None
        exit_trade = self.execution.evaluate_exit(open_signal, now=now)
        if exit_trade is not None:
            if self.performance is not None:
                persisted_count = self.performance.record_latency_trade(exit_trade)
                self._refresh_market_penalties(now)
                self.logger.info(
                    "latency_trade_persisted market=%s db_path=%s total_trades=%s",
                    exit_trade.market_id,
                    self.performance.db.db_path,
                    persisted_count,
                )
            self.logger.info(
                "EXIT market=%s reason=%s captured=%.4f net_pnl=%.4f mfe=%.4f mae=%.4f",
                exit_trade.market_id,
                exit_trade.reason,
                exit_trade.captured_fraction,
                exit_trade.net_pnl,
                exit_trade.mfe,
                exit_trade.mae,
            )

    def _evaluate_markets(self, market_ids: list[str], now: datetime) -> list[LatencyHftSignal]:
        ranked: list[LatencyHftSignal] = []
        cross_signals = self.cross_market.evaluate(
            {
                asset: state.snapshot()
                for asset, state in self.latency_states.items()
                if state.get_price() > 0
            }
        )
        cross_boost_by_asset = {
            signal.lag_asset: min(0.25, signal.divergence_score * 50.0)
            for signal in cross_signals
        }
        for market_id in market_ids:
            definition = self.market_definitions.get(market_id)
            if definition is None:
                continue
            state = self.latency_states.get(definition.asset_symbol)
            if state is None or state.get_price() <= 0:
                continue
            latency_snapshot = state.snapshot()
            orderbook = self.polymarket_ws.snapshot(definition.yes_token_id)
            if orderbook is None:
                continue
            signal = self.signal_service.evaluate(
                definition,
                latency_snapshot,
                orderbook,
                inventory=self.execution.inventory(),
                now=now,
                cross_market_boost=cross_boost_by_asset.get(definition.asset_symbol, 0.0),
                edge_history=self._edge_values(definition.market_id),
                edge_survival_time_ms=self._edge_survival_ms(definition.market_id, now),
                macro_signal=self.macro_signal_service.evaluate(definition.asset_symbol, latency_snapshot),
                momentum_signal=self.momentum_signal_service.evaluate(definition.asset_symbol, latency_snapshot),
                market_regime=self._regime_with_activation(
                    definition.market_id,
                    latency_snapshot,
                    max(orderbook.bid_size, orderbook.ask_size),
                    self.momentum_signal_service.evaluate(definition.asset_symbol, latency_snapshot),
                    now,
                ),
            )
            if signal is None:
                continue
            activation_time = self.market_activation_times.get(definition.market_id)
            setattr(signal, "activation_time", activation_time.isoformat() if activation_time is not None else "")
            self._record_edge(definition.market_id, signal.edge_latency_net, now)
            self.latest_signals[market_id] = signal
            ranked.append(signal)
        ranked.sort(key=lambda item: item.ranking_score, reverse=True)
        return ranked

    def _render_summary(self, bootstrap: dict) -> dict:
        top = sorted(self.latest_signals.values(), key=lambda item: item.ranking_score, reverse=True)[:5]
        lines = [
            "Momentum Scalping Paper" if self.mode == "momentum_scalping" else "Latency HFT Paper",
            f"candidate_markets_fetched={bootstrap.get('candidate_markets_fetched', 0)}",
            f"btc_fast_markets_bootstrapped={bootstrap.get('btc_fast_markets_bootstrapped', 0)}",
            f"subscribed_tokens={bootstrap.get('subscribed_tokens', 0)}",
            f"selected_assets={bootstrap.get('selected_assets', [])}",
            f"signals_seen={len(self.latest_signals)}",
            f"closed_trades={len(self.execution.closed_trades)}",
            f"kill_switch_active={'yes' if not self.execution.can_trade() else 'no'}",
            "",
        ]
        if self.asset_activity:
            lines.append("ACTIVE ASSETS")
            for asset in ("BTC", "ETH", "GOLD", "OIL"):
                activity = self.asset_activity.get(asset)
                if activity is None:
                    lines.append(f"- {asset} -> UNKNOWN")
                    continue
                lines.append(
                    f"- {asset} -> {activity.regime} context={activity.context_state} "
                    f"score={activity.asset_score:.4f}/{activity.context_score:.4f} "
                    f"vol={activity.volatility_1m:.6f} vol_spike={activity.volume_spike:.2f} trend={activity.trend_strength:.2f} "
                    f"events={activity.event_frequency:.2f} cont={activity.continuation_probability:.2f}"
                )
            lines.append("")
        if self.current_window_market_ids or self.next_window_market_ids:
            lines.append("ULTRA_FAST WINDOWS")
            for market_id in self.current_window_market_ids:
                definition = self.market_definitions.get(market_id)
                if definition is not None:
                    lines.append(f"- current {market_id} asset={definition.asset_symbol} seconds_to_close={definition.time_to_resolution_seconds:.0f}")
            for market_id in self.next_window_market_ids:
                tracked = self.ultra_fast_tracker.active_ultra_fast_markets.get(market_id)
                if tracked is not None:
                    lines.append(
                        f"- next {market_id} asset={tracked.asset} seconds_to_start={tracked.seconds_to_start:.1f} seconds_to_close={tracked.seconds_to_close:.0f}"
                    )
            lines.append("")
        discovery = bootstrap.get("discovery", {})
        if discovery:
            lines.extend(
                [
                    f"markets_total={discovery.get('markets_total', 0)}",
                    f"btc_markets={discovery.get('btc_markets', 0)}",
                    f"eth_markets={discovery.get('eth_markets', 0)}",
                    f"minutes_markets={discovery.get('minutes_markets', 0)}",
                    f"parseable_markets={discovery.get('parseable_markets', 0)}",
                    f"crypto_fast_markets={discovery.get('crypto_fast_markets', 0)}",
                    f"missing_tokens={discovery.get('missing_tokens', 0)}",
                    f"missing_end_date={discovery.get('missing_end_date', 0)}",
                    f"outside_time_window={discovery.get('outside_time_window', 0)}",
                    f"target_asset_candidates={discovery.get('target_asset_candidates', 0)}",
                    f"fallback_crypto_fast_candidates={discovery.get('fallback_crypto_fast_candidates', 0)}",
                    f"almost_parseable_markets={discovery.get('almost_parseable_markets', 0)}",
                    "",
                ]
            )
        if bootstrap.get("fallback_assets_available"):
            lines.append(f"fallback_assets_available={bootstrap['fallback_assets_available']}")
            lines.append("")
        adaptive = bootstrap.get("adaptive_stats", {})
        if adaptive:
            lines.extend(
                [
                    f"adaptive_parseable_markets={adaptive.get('parseable_markets', 0)}",
                    f"adaptive_selected_candidates={adaptive.get('selected_candidates', 0)}",
                    f"adaptive_ultra_fast_candidates={adaptive.get('ultra_fast_candidates', 0)}",
                    f"adaptive_non_ultra_fast_rejected={adaptive.get('non_ultra_fast_rejected', 0)}",
                    f"adaptive_non_price_binary_rejected={adaptive.get('non_price_binary_rejected', 0)}",
                    f"adaptive_ultra_fast={adaptive.get('ultra_fast', 0)}",
                    f"adaptive_short_term={adaptive.get('short_term', 0)}",
                    f"adaptive_mid_term={adaptive.get('mid_term', 0)}",
                    f"adaptive_event_driven={adaptive.get('event_driven', 0)}",
                    "",
                ]
            )
        if int(adaptive.get("ultra_fast_candidates", 0)) == 0:
            lines.append("No hay mercados ULTRA_FAST disponibles en esta ventana")
            lines.append("")
        samples = bootstrap.get("discovery_samples", {})
        for label, title in (
            ("btc_markets", "BTC MARKETS"),
            ("minutes_markets", "MINUTES MARKETS"),
            ("above_below_markets", "ABOVE/BELOW MARKETS"),
        ):
            entries = samples.get(label, [])
            if entries:
                lines.append(title)
                for question in entries[:10]:
                    lines.append(f"- {question}")
                lines.append("")
        parse_failures = bootstrap.get("parse_failures", [])
        if parse_failures:
            lines.append("PARSE FAILURES")
            for item in parse_failures[:10]:
                lines.append(f'question="{item["question"]}"')
                lines.append(f'reason="{item["reason"]}"')
            lines.append("")
        if self.execution.open_position is not None:
            lines.append(
                f"POSITION market={self.execution.open_position.market_id} direction={self.execution.open_position.direction} "
                f"edge={self.execution.open_position.entry_edge:.4f} size={self.execution.open_position.size_fraction:.4f}"
            )
            lines.append("")
        if top:
            lines.append("Top Signals")
            for index, signal in enumerate(top, start=1):
                context = self.asset_contexts.get(signal.asset_symbol)
                lines.append(
                    f"[{index}] market={signal.market_id} asset={signal.asset_symbol} bucket={signal.universe_bucket} side={signal.trade_side} enter={signal.would_enter} "
                    f"edge_net={signal.edge_latency_net:.4f} micro_edge={signal.micro_edge:.4f} velocity={signal.price_velocity:.6f} "
                    f"regime={signal.market_regime} context={context.state if context is not None else 'UNKNOWN'} "
                    f"macro_conf={signal.macro_confidence:.2f} momentum={signal.momentum_strength:.2f} score={signal.ranking_score:.4f} quality={signal.trade_quality_level} qscore={signal.trade_quality_score:.3f} spread={signal.spread:.4f} exec={signal.execution_feasibility_latency:.4f} "
                    f"seconds_to_close={signal.seconds_to_close:.0f} prob_shift_speed={signal.probability_shift_speed:.6f} ref_delta={signal.price_vs_reference_delta:.4f} "
                    f"latency_ms={signal.polymarket_to_signal_latency_ms:.0f}/{signal.binance_to_signal_latency_ms:.0f} "
                    f"stable={signal.edge_mean:.4f}/{signal.edge_std:.4f}/{signal.edge_min:.4f} "
                    f"survival_ms={signal.edge_survival_time_ms:.0f} no_trade={signal.no_trade_reason}"
                )
        if self.execution.closed_trades:
            lines.append("")
            lines.append("Recent Trades")
            for trade in self.execution.closed_trades[-5:]:
                lines.append(
                    f"market={trade.market_id} reason={trade.reason} cap={trade.captured_fraction:.4f} "
                    f"edge_entry={trade.edge_at_entry:.4f} edge_exit={trade.edge_at_exit:.4f} movement_capture={trade.movement_capture:.4f}"
                )
        return {
            "bootstrap": bootstrap,
            "signals": list(self.latest_signals.values()),
            "open_position": self.execution.open_position,
            "closed_trades": list(self.execution.closed_trades),
            "latency_metrics": self.performance.compute_latency_metrics() if self.performance is not None else {},
            "rendered": "\n".join(lines).strip() + "\n",
        }

    def _record_edge(self, market_id: str, edge: float, now: datetime) -> None:
        history = self.edge_history.setdefault(market_id, deque(maxlen=self.edge_history_size))
        history.append((now, edge))
        if edge > 0:
            self.edge_positive_since.setdefault(market_id, now)
        else:
            self.edge_positive_since.pop(market_id, None)

    def _edge_values(self, market_id: str) -> list[float]:
        return [edge for _, edge in self.edge_history.get(market_id, [])]

    def _edge_survival_ms(self, market_id: str, now: datetime) -> float:
        started = self.edge_positive_since.get(market_id)
        if started is None:
            return 0.0
        return max(0.0, (now - started).total_seconds() * 1000.0)

    def _entry_ready(self, signal: LatencyHftSignal, now: datetime) -> bool:
        if self.mode == "momentum_scalping" and signal.universe_bucket == "EVENT_DRIVEN":
            signal.would_enter = False
            signal.no_trade_reason = "disabled_event_driven"
            return False
        if signal.universe_bucket != "ULTRA_FAST":
            signal.would_enter = False
            signal.no_trade_reason = "not_ultra_fast_market"
            return False
        context = self.asset_contexts.get(signal.asset_symbol)
        if self.mode == "momentum_scalping" and context is not None and context.state == "DEAD":
            signal.would_enter = False
            signal.no_trade_reason = "context_dead"
            return False
        penalty_until = self.market_penalties.get(signal.market_id)
        if penalty_until is not None and now < penalty_until:
            signal.would_enter = False
            signal.no_trade_reason = "market_penalized_negative_edge"
            return False
        history = self._edge_values(signal.market_id)
        if not history:
            return False
        stable = (
            signal.edge_mean >= self.execution.entry_edge_threshold
            and signal.edge_min > 0.0
            and signal.edge_std <= self.edge_stability_std_max
        )
        survival_ready = signal.edge_survival_time_ms >= self.confirm_duration_ms
        if self.mode == "momentum_scalping" and signal.entry_type == "EARLY":
            stable = signal.edge_min > 0.0 and signal.edge_std <= max(self.edge_stability_std_max, 0.03)
            survival_ready = signal.edge_survival_time_ms >= min(self.confirm_duration_ms, 200.0)
        if signal.universe_bucket == "EVENT_DRIVEN":
            stable = stable and signal.edge_latency_net >= self.event_edge_threshold and signal.execution_feasibility_latency >= self.event_exec_threshold
        if self.mode == "momentum_scalping" and (signal.velocity_1s <= 0.0 or signal.velocity_5s <= 0.0):
            signal.would_enter = False
            signal.no_trade_reason = "no_momentum"
            return False
        if self.mode == "momentum_scalping" and signal.market_regime == "LOW_ACTIVITY":
            signal.would_enter = False
            signal.no_trade_reason = "market_dead"
            return False
        quality_threshold = float(self.settings.get("latency_hft", {}).get("trade_quality_threshold", 0.45))
        if signal.trade_quality_score < quality_threshold:
            signal.would_enter = False
            signal.no_trade_reason = "trade_quality_too_low"
            return False
        if self.mode == "momentum_scalping" and signal.seconds_to_close <= 0.0:
            signal.would_enter = False
            signal.no_trade_reason = "window_closed"
            return False
        if self.mode == "momentum_scalping" and signal.seconds_to_close < 60.0:
            late_velocity_1s = float(self.settings.get("momentum_scalping", {}).get("late_entry_min_velocity_1s", 0.000225))
            late_velocity_5s = float(self.settings.get("momentum_scalping", {}).get("late_entry_min_velocity_5s", 0.00045))
            late_strength = float(self.settings.get("momentum_scalping", {}).get("late_entry_min_strength", 0.40))
            late_max_spread = float(self.settings.get("momentum_scalping", {}).get("late_entry_max_spread", 0.02))
            if signal.velocity_1s < late_velocity_1s or signal.velocity_5s < late_velocity_5s:
                signal.would_enter = False
                signal.no_trade_reason = "late_entry_momentum_too_low"
                return False
            if signal.momentum_strength < late_strength:
                signal.would_enter = False
                signal.no_trade_reason = "late_entry_strength_too_low"
                return False
            if signal.spread > late_max_spread:
                signal.would_enter = False
                signal.no_trade_reason = "late_entry_spread_too_wide"
                return False
        if not signal.would_enter:
            return False
        if not stable or not survival_ready:
            signal.would_enter = False
            signal.no_trade_reason = "edge_not_stable" if not stable else "confirm_delay_not_met"
            return False
        refreshed = self.latest_signals.get(signal.market_id)
        if refreshed is not None:
            baseline = max(signal.edge_latency_net, 1e-9)
            if refreshed.edge_latency_net < (baseline * (1.0 - self.entry_recheck_drop_fraction)):
                signal.would_enter = False
                signal.no_trade_reason = "edge_recheck_failed"
                return False
        return True

    def _active_assets(self) -> list[str]:
        activities: list[AssetActivity] = []
        correlation_scores = self._asset_correlation_scores()
        for asset, state in self.latency_states.items():
            if state.get_price() <= 0:
                continue
            snapshot = state.snapshot()
            momentum_signal = self.momentum_signal_service.evaluate(asset, snapshot)
            commodity_snapshot = self.latest_commodity_snapshots.get(asset)
            liquidity_proxy = commodity_snapshot.volume if commodity_snapshot is not None else (snapshot.sample_rate_5s * 100.0)
            assessment = self.market_regime_service.evaluate(snapshot, liquidity_proxy, momentum_signal)
            macro_signal = self.macro_signal_service.evaluate(asset, snapshot)
            historical = self.historical_event_analyzer.analyze(asset, list(state.samples))
            context = self.market_context_engine.evaluate(
                asset,
                snapshot,
                assessment,
                historical,
                macro_signal,
                correlation_scores.get(asset, 0.0),
            )
            self.asset_histories[asset] = historical
            self.asset_contexts[asset] = context
            activity = AssetActivity(
                asset=asset,
                regime=assessment.regime,
                context_state=context.state,
                asset_score=assessment.asset_score,
                context_score=context.context_score,
                volatility_1m=assessment.volatility_1m,
                volume_spike=assessment.volume_spike,
                trend_strength=assessment.trend_strength,
                event_frequency=historical.event_frequency,
                avg_event_duration=historical.avg_duration_seconds,
                continuation_probability=historical.continuation_probability,
            )
            self.asset_activity[asset] = activity
            if context.state != "DEAD":
                activities.append(activity)
        activities.sort(key=lambda item: ((0.6 * item.context_score) + (0.4 * item.asset_score)), reverse=True)
        return [activity.asset for activity in activities[:2]]

    def _asset_correlation_scores(self) -> dict[str, float]:
        scores: dict[str, float] = {}
        returns_by_asset: dict[str, list[float]] = {}
        for asset, state in self.latency_states.items():
            samples = list(state.samples)
            if len(samples) < 6:
                continue
            returns: list[float] = []
            for (_, previous), (_, current) in zip(samples, samples[1:], strict=False):
                if previous <= 0 or current <= 0:
                    continue
                returns.append((current - previous) / previous)
            if len(returns) >= 5:
                returns_by_asset[asset] = returns[-30:]
        for asset, returns in returns_by_asset.items():
            comparisons: list[float] = []
            for other_asset, other_returns in returns_by_asset.items():
                if other_asset == asset:
                    continue
                size = min(len(returns), len(other_returns))
                if size < 5:
                    continue
                comparisons.append(abs(self._pearson(returns[-size:], other_returns[-size:])))
            scores[asset] = sum(comparisons) / len(comparisons) if comparisons else 0.0
        return scores

    @staticmethod
    def _pearson(left: list[float], right: list[float]) -> float:
        if len(left) != len(right) or len(left) < 2:
            return 0.0
        mean_left = sum(left) / len(left)
        mean_right = sum(right) / len(right)
        cov = sum((a - mean_left) * (b - mean_right) for a, b in zip(left, right, strict=False))
        var_left = sum((a - mean_left) ** 2 for a in left)
        var_right = sum((b - mean_right) ** 2 for b in right)
        if var_left <= 0 or var_right <= 0:
            return 0.0
        return cov / ((var_left * var_right) ** 0.5)

    def _regime_with_activation(
        self,
        market_id: str,
        latency_snapshot,
        liquidity_size: float,
        momentum_signal,
        now: datetime,
    ):
        assessment = self.market_regime_service.evaluate(latency_snapshot, liquidity_size, momentum_signal)
        previous = self.last_market_regime.get(market_id, "LOW_ACTIVITY")
        current = assessment.regime
        activated = previous == "LOW_ACTIVITY" and current in {"TRENDING", "BREAKOUT"}
        self.last_market_regime[market_id] = current
        if activated:
            self.market_activation_times[market_id] = now
            self.logger.info(
                "MARKET ACTIVATED market=%s regime=%s volatility=%.6f volume_spike=%.2f range=%.6f",
                market_id,
                current,
                assessment.volatility_1m,
                assessment.volume_spike,
                assessment.price_range,
            )
            assessment.regime = "ACTIVATING"
        return assessment

    def _refresh_market_penalties(self, now: datetime) -> None:
        if self.performance is None:
            return
        metrics_by_market = self.performance.compute_latency_metrics_by_market()
        active_penalties: dict[str, datetime] = {}
        active_stats: dict[str, dict] = {}
        for market_id, metrics in metrics_by_market.items():
            if not self._should_penalize_market(metrics):
                continue
            penalty_until = self.market_penalties.get(market_id)
            if penalty_until is None or penalty_until < now:
                penalty_until = now + timedelta(seconds=self.market_penalty_cooldown_seconds)
                self.logger.warning(
                    "MARKET_PENALIZED market=%s reason=negative_edge timeout_rate=%.2f avg_net_pnl=%.4f capture_ratio=%.4f trades=%s until=%s",
                    market_id,
                    float(metrics.get("timeout_rate") or 0.0),
                    float(metrics.get("avg_net_pnl") or 0.0),
                    float(metrics.get("capture_ratio") or 0.0),
                    int(metrics.get("trades_count") or 0),
                    penalty_until.isoformat(),
                )
            active_penalties[market_id] = penalty_until
            active_stats[market_id] = metrics
        self.market_penalties = active_penalties
        self.market_penalty_stats = active_stats

    def _should_penalize_market(self, metrics: dict) -> bool:
        return (
            int(metrics.get("trades_count") or 0) >= self.market_penalty_min_trades
            and float(metrics.get("avg_net_pnl") or 0.0) <= self.market_penalty_max_avg_net_pnl
            and float(metrics.get("timeout_rate") or 0.0) >= self.market_penalty_min_timeout_rate
            and float(metrics.get("capture_ratio") or 0.0) <= self.market_penalty_max_capture_ratio
        )

    @staticmethod
    def _snapshot_for_discovery(item: dict) -> MarketSnapshot | None:
        try:
            outcomes = PolymarketLatencyHftRuntime._safe_json_loads(item.get("outcomes"), [])
            outcome_prices = PolymarketLatencyHftRuntime._safe_json_loads(item.get("outcomePrices"), [])
            token_ids = PolymarketLatencyHftRuntime._safe_json_loads(item.get("clobTokenIds"), [])
            lowered = [str(value).strip().lower() for value in outcomes]
            yes_index = lowered.index("yes") if "yes" in lowered else 0
            no_index = 1 - yes_index if len(token_ids) >= 2 else 0
            implied_probability = 0.5
            if len(outcome_prices) > yes_index:
                try:
                    implied_probability = max(0.01, min(0.99, float(outcome_prices[yes_index])))
                except Exception:
                    implied_probability = 0.5
            timestamp_value = item.get("updatedAt") or item.get("createdAt")
            if timestamp_value:
                timestamp = datetime.fromisoformat(str(timestamp_value).replace("Z", "+00:00")).astimezone(UTC)
            else:
                timestamp = datetime.now(UTC)
            end_date_raw = str(item.get("endDate") or "").strip()
            start_date_raw = str(item.get("startDate") or "").strip()
            end_date = ""
            if end_date_raw:
                end_date = datetime.fromisoformat(end_date_raw.replace("Z", "+00:00")).astimezone(UTC).isoformat()
            start_date = ""
            if start_date_raw:
                start_date = datetime.fromisoformat(start_date_raw.replace("Z", "+00:00")).astimezone(UTC).isoformat()
            return MarketSnapshot(
                market_id=f"polymarket:{item.get('id')}",
                question=str(item.get("question") or item.get("title") or item.get("slug") or "polymarket_market"),
                market_type="crypto",
                implied_probability=implied_probability,
                liquidity=float(item.get("liquidity") or 0.0),
                timestamp=timestamp,
                metadata={
                    "market_slug": item.get("slug", ""),
                    "asset": str(item.get("slug") or item.get("id") or ""),
                    "yes_token_id": str(token_ids[yes_index]) if len(token_ids) > yes_index else "",
                    "no_token_id": str(token_ids[no_index]) if len(token_ids) > no_index else "",
                    "end_date": end_date,
                    "start_date": start_date,
                },
            )
        except Exception:
            return None

    @staticmethod
    def _safe_json_loads(value, fallback):
        if value is None:
            return fallback
        if isinstance(value, (list, dict)):
            return value
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return fallback
            try:
                return json.loads(stripped)
            except Exception:
                return fallback
        return fallback

    @staticmethod
    def _asset_from_text(haystack: str) -> str | None:
        lowered = haystack.lower()
        if "btc" in lowered or "bitcoin" in lowered:
            return "BTC"
        if "eth" in lowered or "ethereum" in lowered:
            return "ETH"
        if any(token in lowered for token in ("gold", "xau", "ounce of gold")):
            return "GOLD"
        if any(token in lowered for token in ("oil", "wti", "brent", "crude")):
            return "OIL"
        for keyword in ("sol", "solana", "doge", "xrp", "ada"):
            if keyword in lowered:
                return "CRYPTO_OTHER"
        return None

    @staticmethod
    def _target_asset_from_symbol(symbol: str) -> str:
        upper = symbol.upper()
        for asset in ("BTC", "ETH", "GOLD", "OIL", "SOL", "DOGE", "XRP", "ADA"):
            if upper.startswith(asset):
                return asset
        return "BTC"
