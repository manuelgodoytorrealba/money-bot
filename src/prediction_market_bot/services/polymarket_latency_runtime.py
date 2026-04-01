from __future__ import annotations

import logging
import time
from datetime import UTC, datetime

from prediction_market_bot.adapters.binance import BinanceMarketDataAdapter
from prediction_market_bot.adapters.polymarket import PolymarketPaperMarketDataProvider
from prediction_market_bot.db import Database
from prediction_market_bot.services.latency_execution import LatencyExecutionEngine
from prediction_market_bot.services.latency_scanner import LatencyScannerService
from prediction_market_bot.services.latency_state import LatencyState
from prediction_market_bot.services.performance import PerformanceTracker


class PolymarketLatencyRuntime:
    def __init__(
        self,
        settings: dict,
        logger: logging.Logger | None = None,
        symbol: str = "BTCUSDT",
        snapshot_file: str | None = None,
        use_sample: bool = False,
        db: Database | None = None,
    ) -> None:
        self.settings = settings
        self.logger = logger or logging.getLogger(__name__)
        self.binance = BinanceMarketDataAdapter(symbol=symbol, logger=self.logger)
        self.state = LatencyState()
        self.scanner = LatencyScannerService(settings)
        if snapshot_file or use_sample:
            self.scanner.provider = PolymarketPaperMarketDataProvider(
                settings,
                snapshot_file=snapshot_file,
                use_sample=use_sample,
            )
        self.execution = LatencyExecutionEngine(settings)
        self.performance = PerformanceTracker(db, settings) if db is not None else None

    def run(self, limit: int = 20, loop: bool = False, interval_seconds: float = 1.0, warmup_seconds: float = 1.0) -> dict:
        self.binance.start()
        try:
            while True:
                self._warmup(warmup_seconds)
                latency_snapshot = self.state.snapshot()
                opportunities, diagnostics = self.scanner.scan(latency_snapshot, limit=limit)
                entry = self.execution.evaluate_entry(opportunities, now=datetime.now(UTC))
                if entry is not None:
                    matching = next((item for item in opportunities if item.market_id == entry.market_id), None)
                    self.logger.info(
                        "ENTRY market=%s direction=%s entry_price=%.4f edge=%.4f spread=%.4f",
                        entry.market_id,
                        entry.direction,
                        entry.entry_price,
                        entry.edge_at_entry,
                        matching.spread if matching is not None else 0.0,
                    )
                exit_trade = None
                if entry is None:
                    exit_trade = self.execution.evaluate_exit(opportunities, now=datetime.now(UTC))
                if exit_trade is not None:
                    if self.performance is not None:
                        self.performance.record_latency_trade(exit_trade)
                    self.logger.info(
                        "EXIT market=%s reason=%s captured=%.4f mfe=%.4f mae=%.4f",
                        exit_trade.market_id,
                        exit_trade.exit_reason,
                        exit_trade.captured_fraction,
                        exit_trade.mfe,
                        exit_trade.mae,
                    )
                payload = self._render(opportunities, diagnostics, entry, exit_trade)
                if not loop:
                    return payload
                print(payload["rendered"])
                time.sleep(max(0.25, float(interval_seconds)))
        finally:
            self.binance.stop()

    def _warmup(self, warmup_seconds: float) -> None:
        deadline = datetime.now(UTC).timestamp() + max(0.0, warmup_seconds)
        while datetime.now(UTC).timestamp() < deadline:
            snapshot = self.binance.get_snapshot()
            if snapshot is not None:
                self.state.update_trade(snapshot.last_price, snapshot.last_update)
                if snapshot.best_bid > 0 and snapshot.best_ask > 0:
                    self.state.update_book(snapshot.best_bid, snapshot.best_ask, snapshot.last_update)
            if len(self.state.samples) >= 3:
                break
            time.sleep(0.2)

    def _render(self, opportunities, diagnostics, entry, exit_trade) -> dict:
        open_position = self.execution.open_position
        closed_trades = self.execution.closed_trades[-5:]
        lines = [
            "Latency Paper",
            f"candidate_markets_fetched={diagnostics.get('candidate_markets_fetched', 0)}",
            f"btc_fast_candidates={diagnostics.get('btc_fast_candidates', 0)}",
            f"scanner_markets_evaluated={diagnostics.get('scanner_markets_evaluated', 0)}",
            f"entry_valid_count={diagnostics.get('entry_valid_count', 0)}",
            f"open_position={'yes' if open_position else 'no'} closed_trades={len(self.execution.closed_trades)}",
            "",
        ]
        if entry is not None:
            lines.append(
                f"ENTRY market={entry.market_id} direction={entry.direction} entry_price={entry.entry_price:.4f} edge={entry.edge_at_entry:.4f}"
            )
        if exit_trade is not None:
            lines.append(
                (
                    f"EXIT market={exit_trade.market_id} reason={exit_trade.exit_reason} "
                    f"captured_fraction={exit_trade.captured_fraction:.4f} time_in_trade={exit_trade.time_in_trade_seconds:.1f}s"
                )
            )
        if open_position is not None:
            lines.extend(
                [
                    "",
                    f"POSITION market={open_position.market_id} direction={open_position.direction}",
                    (
                        f"entry_price={open_position.entry_price:.4f} entry_edge={open_position.edge_at_entry:.4f} "
                        f"size={open_position.size_fraction:.4f}"
                    ),
                    f"mfe={open_position.mfe:.4f} mae={open_position.mae:.4f}",
                ]
            )
        if opportunities:
            lines.append("")
            lines.append("Top Opportunities")
            for index, opportunity in enumerate(opportunities[:5], start=1):
                lines.append(
                    (
                        f"[{index}] market={opportunity.market_id} side={opportunity.trade_side} enter={opportunity.would_enter} "
                        f"edge_net={opportunity.edge_latency_net:.4f} exec={opportunity.execution_feasibility_latency:.4f} "
                        f"spread={opportunity.spread:.4f} ttr={opportunity.time_to_resolution_seconds:.0f}s"
                    )
                )
        if closed_trades:
            lines.append("")
            lines.append("Recent Trades")
            for trade in closed_trades:
                lines.append(
                    (
                        f"market={trade.market_id} reason={trade.exit_reason} entry_edge={trade.entry_edge:.4f} "
                        f"edge_exit={trade.edge_at_exit:.4f} size={trade.size_fraction:.4f} cap={trade.captured_fraction:.4f} "
                        f"mfe={trade.mfe:.4f} mae={trade.mae:.4f}"
                    )
                )
        return {
            "entry": entry,
            "exit": exit_trade,
            "open_position": open_position,
            "closed_trades": list(self.execution.closed_trades),
            "opportunities": opportunities,
            "diagnostics": diagnostics,
            "latency_metrics": self.performance.compute_latency_metrics() if self.performance is not None else {},
            "rendered": "\n".join(lines).strip() + "\n",
        }
