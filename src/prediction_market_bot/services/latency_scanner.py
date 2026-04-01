from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from prediction_market_bot.adapters.polymarket import PolymarketPaperMarketDataProvider
from prediction_market_bot.adapters.polymarket_clob import PolymarketBookSnapshot, PolymarketClobAdapter
from prediction_market_bot.models.core import MarketSnapshot
from prediction_market_bot.services.latency_signal import LatencySignal, LatencySignalService
from prediction_market_bot.services.latency_state import LatencySnapshot


@dataclass(slots=True)
class LatencyMarketCandidate:
    market_id: str
    question: str
    strike: float
    horizon_minutes: int
    time_to_resolution_seconds: float
    yes_token_id: str
    no_token_id: str
    liquidity: float
    market_probability: float
    snapshot: MarketSnapshot


@dataclass(slots=True)
class LatencyOpportunity:
    market_id: str
    question: str
    strike: float
    horizon_minutes: int
    time_to_resolution_seconds: float
    spot_price: float
    market_probability: float
    p_ext: float
    edge_latency: float
    p_pm_exec: float
    p_pm_mid: float
    edge_latency_net: float
    spread: float
    execution_feasibility_latency: float
    ranking_score: float
    trade_side: str
    would_enter: bool
    volatility: float
    momentum: float
    yes_token_id: str


class LatencyScannerService:
    def __init__(self, settings: dict) -> None:
        self.settings = settings
        self.provider = PolymarketPaperMarketDataProvider(settings)
        polymarket_cfg = settings.get("polymarket", {})
        self.clob = PolymarketClobAdapter(base_url=str(polymarket_cfg.get("clob_api_url", "https://clob.polymarket.com")))
        self.signal_service = LatencySignalService()
        latency_cfg = settings.get("latency", {})
        self.min_horizon_minutes = int(latency_cfg.get("min_horizon_minutes", 1))
        self.max_horizon_minutes = int(latency_cfg.get("max_horizon_minutes", 15))
        self.min_time_to_resolution_seconds = float(latency_cfg.get("min_time_to_resolution_seconds", 60))
        self.max_time_to_resolution_seconds = float(latency_cfg.get("max_time_to_resolution_seconds", 900))
        self.max_spread = float(latency_cfg.get("max_spread", 0.03))
        self.min_edge_latency_net = float(latency_cfg.get("min_edge_latency_net", 0.02))
        self.spread_buffer_fraction = float(latency_cfg.get("spread_buffer_fraction", 0.35))
        self.base_cost_buffer = float(latency_cfg.get("base_cost_buffer", 0.005))

    def fetch_candidates(self, limit: int = 20) -> tuple[list[LatencyMarketCandidate], dict]:
        raw_markets, diagnostics = self.provider.fetch_raw_markets(limit=limit)
        candidates: list[LatencyMarketCandidate] = []
        now = datetime.now(UTC)
        parseable_btc_fast = 0
        for item in raw_markets:
            snapshot = self.provider._to_snapshot(item, diagnostics)  # noqa: SLF001
            if snapshot is None:
                continue
            parsed = self.signal_service.parse_market(snapshot)
            if parsed is None:
                continue
            if snapshot.market_type != "crypto":
                continue
            parseable_btc_fast += 1
            if not (self.min_horizon_minutes <= parsed.horizon_minutes <= self.max_horizon_minutes):
                continue
            end_date_raw = str(snapshot.metadata.get("end_date", "")).strip()
            if not end_date_raw:
                continue
            end_date = datetime.fromisoformat(end_date_raw)
            time_to_resolution_seconds = max(0.0, (end_date - now).total_seconds())
            if not (self.min_time_to_resolution_seconds <= time_to_resolution_seconds <= self.max_time_to_resolution_seconds):
                continue
            yes_token_id = str(snapshot.metadata.get("yes_token_id", "")).strip()
            no_token_id = str(snapshot.metadata.get("no_token_id", "")).strip()
            if not yes_token_id or not no_token_id:
                continue
            candidates.append(
                LatencyMarketCandidate(
                    market_id=snapshot.market_id,
                    question=snapshot.question,
                    strike=parsed.strike,
                    horizon_minutes=parsed.horizon_minutes,
                    time_to_resolution_seconds=time_to_resolution_seconds,
                    yes_token_id=yes_token_id,
                    no_token_id=no_token_id,
                    liquidity=snapshot.liquidity,
                    market_probability=snapshot.implied_probability,
                    snapshot=snapshot,
                )
            )
        return candidates, {
            "data_source": diagnostics.data_source,
            "candidate_markets_fetched": diagnostics.raw_markets_loaded,
            "markets_filtered_out": diagnostics.markets_filtered_out,
            "filtered_before_review_by_reason": diagnostics.filtered_reasons,
            "candidate_by_slice": {"BTC_FAST_LATENCY": parseable_btc_fast},
            "slice_candidates_surviving_first_pass": {"BTC_FAST_LATENCY": len(candidates)},
            "btc_fast_candidates": len(candidates),
        }

    def scan(self, latency_snapshot: LatencySnapshot, limit: int = 20) -> tuple[list[LatencyOpportunity], dict]:
        candidates, diagnostics = self.fetch_candidates(limit=limit)
        books = self.clob.fetch_books([candidate.yes_token_id for candidate in candidates])
        opportunities: list[LatencyOpportunity] = []
        for candidate in candidates:
            book = books.get(candidate.yes_token_id)
            if book is None:
                continue
            signal = self.signal_service.evaluate(candidate.snapshot, latency_snapshot)
            if signal is None:
                continue
            opportunities.append(self._build_opportunity(candidate, signal, book))
        opportunities.sort(key=lambda item: item.ranking_score, reverse=True)
        diagnostics["scanner_markets_evaluated"] = len(opportunities)
        diagnostics["entry_valid_count"] = sum(1 for item in opportunities if item.would_enter)
        return opportunities, diagnostics

    def _build_opportunity(
        self,
        candidate: LatencyMarketCandidate,
        signal: LatencySignal,
        book: PolymarketBookSnapshot,
    ) -> LatencyOpportunity:
        best_bid = book.best_bid if book.best_bid > 0 else max(0.0, signal.market_probability - 0.01)
        best_ask = book.best_ask if book.best_ask > 0 else min(1.0, signal.market_probability + 0.01)
        midpoint = ((best_bid + best_ask) / 2.0) if best_bid > 0 and best_ask > 0 else signal.market_probability
        spread = max(0.0, best_ask - best_bid)
        if signal.p_ext >= midpoint:
            trade_side = "LONG_YES"
            p_pm_exec = best_ask if best_ask > 0 else midpoint
            p_pm_mid = midpoint
            gross_exec_edge = signal.p_ext - p_pm_exec
        else:
            trade_side = "LONG_NO"
            p_pm_exec = 1.0 - best_bid if best_bid > 0 else 1.0 - midpoint
            p_pm_mid = 1.0 - midpoint
            gross_exec_edge = (1.0 - signal.p_ext) - p_pm_exec
        edge_latency_net = gross_exec_edge - (self.spread_buffer_fraction * spread) - self.base_cost_buffer
        execution_feasibility_latency = self.execution_feasibility_latency(
            spread=spread,
            liquidity=candidate.liquidity,
            time_to_resolution_seconds=candidate.time_to_resolution_seconds,
            volatility=signal.volatility,
        )
        ranking_score = edge_latency_net * execution_feasibility_latency
        would_enter = (
            edge_latency_net > self.min_edge_latency_net
            and spread < self.max_spread
            and self.min_time_to_resolution_seconds <= candidate.time_to_resolution_seconds <= self.max_time_to_resolution_seconds
            and execution_feasibility_latency >= 0.50
        )
        return LatencyOpportunity(
            market_id=candidate.market_id,
            question=candidate.question,
            strike=candidate.strike,
            horizon_minutes=candidate.horizon_minutes,
            time_to_resolution_seconds=candidate.time_to_resolution_seconds,
            spot_price=signal.spot_price,
            market_probability=signal.market_probability,
            p_ext=signal.p_ext,
            edge_latency=signal.edge_latency,
            p_pm_exec=p_pm_exec,
            p_pm_mid=p_pm_mid,
            edge_latency_net=edge_latency_net,
            spread=spread,
            execution_feasibility_latency=execution_feasibility_latency,
            ranking_score=ranking_score,
            trade_side=trade_side,
            would_enter=would_enter,
            volatility=signal.volatility,
            momentum=signal.momentum,
            yes_token_id=candidate.yes_token_id,
        )

    @staticmethod
    def execution_feasibility_latency(
        spread: float,
        liquidity: float,
        time_to_resolution_seconds: float,
        volatility: float,
    ) -> float:
        spread_score = max(0.0, 1.0 - min(1.0, spread / 0.05))
        liquidity_score = max(0.0, min(1.0, liquidity / 50000.0))
        time_score = max(0.0, min(1.0, (time_to_resolution_seconds - 60.0) / 840.0))
        volatility_penalty = min(0.35, volatility / 0.01)
        score = (0.45 * spread_score) + (0.25 * liquidity_score) + (0.30 * time_score) - volatility_penalty
        return max(0.0, min(1.0, score))
