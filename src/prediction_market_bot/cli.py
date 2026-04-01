from __future__ import annotations

import argparse
import json
import tempfile
import time
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path

import yaml

from prediction_market_bot.app import run as run_runtime
from prediction_market_bot.config import load_config
from prediction_market_bot.db import Database
from prediction_market_bot.logging_setup import configure_logging
from prediction_market_bot.services.backtesting import BacktestingService
from prediction_market_bot.services.datasets import HistoricalDatasetService
from prediction_market_bot.services.polymarket_paper import PolymarketPaperTradingService
from prediction_market_bot.services.recalibration import RecalibrationService
from prediction_market_bot.services.review import ManualReviewService
from prediction_market_bot.adapters.market_data import MockMarketDataProvider
from prediction_market_bot.adapters.binance import BinanceMarketDataAdapter
from prediction_market_bot.adapters.polymarket import PolymarketPaperMarketDataProvider, PolymarketProviderError
from prediction_market_bot.services.review import render_source_diagnostics
from prediction_market_bot.services.latency_signal import LatencySignalService
from prediction_market_bot.services.latency_scanner import LatencyScannerService
from prediction_market_bot.services.latency_state import LatencyState
from prediction_market_bot.services.diagnostics import analyze_latency_performance
from prediction_market_bot.services.polymarket_latency_hft_runtime import PolymarketLatencyHftRuntime
from prediction_market_bot.services.polymarket_latency_runtime import PolymarketLatencyRuntime
from prediction_market_bot.services.performance import PerformanceTracker
from prediction_market_bot.services.repricing import RepricingCaptureEngine
from prediction_market_bot.services.ultra_fast_market_tracker import UltraFastMarketTracker


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prediction market bot CLI")
    subparsers = parser.add_subparsers(dest="command")

    run = subparsers.add_parser("run", help="Run continuous Polymarket paper runtime loop")
    run.add_argument("--limit", type=int, default=None)
    run.add_argument("--snapshot-file")
    run.add_argument("--use-sample", action="store_true")
    run.add_argument("--once", action="store_true")

    datasets = subparsers.add_parser("datasets", help="Historical dataset operations")
    datasets_sub = datasets.add_subparsers(dest="datasets_command")
    download = datasets_sub.add_parser("download", help="Download historical candles")
    download.add_argument("--source", choices=["binance", "coinbase"], required=True)
    download.add_argument("--assets", nargs="+", required=True)
    download.add_argument("--timeframes", nargs="+", required=True)
    download.add_argument("--start", required=True, help="UTC date or datetime, e.g. 2025-01-01 or 2025-01-01T00:00:00")
    download.add_argument("--end", required=True, help="UTC date or datetime")

    replay = subparsers.add_parser("replay", help="Replay a single asset/timeframe dataset")
    replay.add_argument("--source", choices=["binance", "coinbase"], required=True)
    replay.add_argument("--asset", required=True)
    replay.add_argument("--timeframe", required=True)

    backtest = subparsers.add_parser("backtest", help="Run historical backtest")
    backtest.add_argument("--source", choices=["binance", "coinbase"], required=True)
    backtest.add_argument("--assets", nargs="+", required=True)
    backtest.add_argument("--timeframes", nargs="+", required=True)
    backtest.add_argument("--label", default="backtest")

    compare = subparsers.add_parser("compare-configs", help="Compare baseline config vs candidate config on the same datasets")
    compare.add_argument("--source", choices=["binance", "coinbase"], required=True)
    compare.add_argument("--assets", nargs="+", required=True)
    compare.add_argument("--timeframes", nargs="+", required=True)
    compare.add_argument("--candidate-config", required=True)

    validate = subparsers.add_parser("validate-paper", help="Run a bounded paper-mode validation cycle")
    validate.add_argument("--cycles", type=int, default=1)

    inspect = subparsers.add_parser("inspect", help="Manual terminal review for historical, mock, or Polymarket snapshots")
    inspect.add_argument("--provider", choices=["historical", "mock", "polymarket"], default="historical")
    inspect.add_argument("--source", choices=["binance", "coinbase"], default="binance")
    inspect.add_argument("--assets", nargs="+")
    inspect.add_argument("--timeframes", nargs="+")
    inspect.add_argument("--limit", type=int, default=10)
    inspect.add_argument("--entered-only", action="store_true")
    inspect.add_argument("--snapshot-file")
    inspect.add_argument("--use-sample", action="store_true")

    polymarket = subparsers.add_parser("polymarket-paper", help="Run one Polymarket paper-review cycle with paper execution and MTM")
    polymarket.add_argument("--limit", type=int, default=10)
    polymarket.add_argument("--entered-only", action="store_true")
    polymarket.add_argument("--snapshot-file")
    polymarket.add_argument("--use-sample", action="store_true")

    latency = subparsers.add_parser("latency-inspect", help="Inspect BTC_FAST latency signals using Binance spot reference")
    latency.add_argument("--limit", type=int, default=20)
    latency.add_argument("--snapshot-file")
    latency.add_argument("--use-sample", action="store_true")
    latency.add_argument("--symbol", default="BTCUSDT")
    latency.add_argument("--warmup-seconds", type=float, default=2.0)
    latency.add_argument("--top", type=int, default=10)
    latency.add_argument("--loop", action="store_true")
    latency.add_argument("--interval", type=float, default=1.0)

    latency_paper = subparsers.add_parser("latency-paper", help="Run BTC_FAST latency scanner with paper entry/exit simulation")
    latency_paper.add_argument("--limit", type=int, default=20)
    latency_paper.add_argument("--snapshot-file")
    latency_paper.add_argument("--use-sample", action="store_true")
    latency_paper.add_argument("--symbol", default="BTCUSDT")
    latency_paper.add_argument("--warmup-seconds", type=float, default=1.0)
    latency_paper.add_argument("--loop", action="store_true")
    latency_paper.add_argument("--interval", type=float, default=1.0)
    latency_hft = subparsers.add_parser("latency-hft-paper", help="Run event-driven BTC_FAST latency HFT paper engine")
    latency_hft.add_argument("--limit", type=int, default=80)
    latency_hft.add_argument("--snapshot-file")
    latency_hft.add_argument("--use-sample", action="store_true")
    latency_hft.add_argument("--symbol", default="BTCUSDT")
    latency_hft.add_argument("--warmup-seconds", type=float, default=1.0)
    latency_hft.add_argument("--duration-seconds", type=float, default=15.0)
    latency_hft.add_argument("--debug-discovery", action="store_true")
    momentum = subparsers.add_parser("momentum-run", help="Run momentum scalping paper mode")
    momentum.add_argument("--limit", type=int, default=80)
    momentum.add_argument("--snapshot-file")
    momentum.add_argument("--use-sample", action="store_true")
    momentum.add_argument("--symbol", default="BTCUSDT")
    momentum.add_argument("--warmup-seconds", type=float, default=0.5)
    momentum.add_argument("--duration-seconds", type=float, default=30.0)
    momentum.add_argument("--debug-discovery", action="store_true")
    tracker_debug = subparsers.add_parser("tracker-debug", help="Observe ULTRA_FAST market appearance and windows over time")
    tracker_debug.add_argument("--duration-seconds", type=float, default=30.0)
    tracker_debug.add_argument("--interval", type=float, default=0.5)
    tracker_debug.add_argument("--snapshot-file")
    tracker_debug.add_argument("--use-sample", action="store_true")
    subparsers.add_parser("latency-status", help="Show aggregate BTC_FAST latency paper-trading metrics")
    subparsers.add_parser("momentum-status", help="Show momentum scalping paper-trading metrics")

    subparsers.add_parser("status", help="Show runtime DB status summary")
    subparsers.add_parser("refresh-metrics", help="Refresh runtime learning metrics from the operational DB")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        return

    if args.command == "run":
        result = run_runtime(
            limit=args.limit,
            snapshot_file=args.snapshot_file,
            use_sample=args.use_sample,
            once=args.once,
        )
        if args.once and result:
            print(result["rendered"])
        return

    config = load_config()
    logger = configure_logging(config.log_level, config.log_dir)
    db_path = config.backtest_db_path if args.command in {"datasets", "replay", "backtest", "compare-configs", "inspect"} else config.db_path
    if args.command in {"polymarket-paper", "status", "refresh-metrics", "latency-paper", "latency-status", "latency-hft-paper", "momentum-run", "momentum-status", "tracker-debug"}:
        db_path = config.polymarket_paper_db_path
    db = Database(db_path)
    db.initialize()

    if args.command == "datasets" and args.datasets_command == "download":
        service = HistoricalDatasetService(db)
        manifests = service.download(
            source=args.source,
            assets=args.assets,
            timeframes=args.timeframes,
            start=parse_datetime(args.start),
            end=parse_datetime(args.end),
        )
        print(json.dumps(manifests, indent=2))
        return

    if args.command == "replay":
        service = BacktestingService(config.settings, db)
        summary = service.run(
            source=args.source,
            assets=[args.asset],
            timeframes=[args.timeframe],
            run_label=f"replay_{args.asset}_{args.timeframe}",
        )
        print(json.dumps(summary.metrics, indent=2))
        return

    if args.command == "backtest":
        service = BacktestingService(config.settings, db)
        summary = service.run(
            source=args.source,
            assets=args.assets,
            timeframes=args.timeframes,
            run_label=args.label,
        )
        print(json.dumps(summary.metrics, indent=2))
        return

    if args.command == "compare-configs":
        service = BacktestingService(config.settings, db)
        candidate_settings = load_settings_file(Path(args.candidate_config))
        comparison = service.compare_configs(
            source=args.source,
            assets=args.assets,
            timeframes=args.timeframes,
            candidate_settings=candidate_settings,
        )
        print(json.dumps(comparison, indent=2))
        return

    if args.command == "inspect":
        if args.provider == "historical":
            if not args.assets or not args.timeframes:
                raise SystemExit("--assets and --timeframes are required for --provider historical")
            service = BacktestingService(config.settings, db)
            review = service.inspect(
                source=args.source,
                assets=args.assets,
                timeframes=args.timeframes,
                limit=args.limit,
                entered_only=args.entered_only,
            )
            print(review["rendered"])
            return
        review = ManualReviewService(config.settings, trust_db=Database(config.backtest_db_path))
        review.trust_db.initialize()
        if args.provider == "mock":
            snapshots = MockMarketDataProvider().fetch()[: args.limit]
            result = review.review_snapshots(snapshots, entered_only=args.entered_only)
            print(result["rendered"])
        else:
            provider = PolymarketPaperMarketDataProvider(
                config.settings,
                snapshot_file=args.snapshot_file,
                use_sample=args.use_sample,
            )
            try:
                snapshots = provider.fetch(limit=args.limit)
            except PolymarketProviderError as exc:
                review.trust_db.close()
                raise SystemExit(f"polymarket_provider_error: {exc}") from exc
            with tempfile.TemporaryDirectory() as tmp_dir:
                runtime_db = Database(config.polymarket_paper_db_path)
                runtime_db.initialize()
                review_db = Database(Path(tmp_dir) / "inspect_runtime_clone.db")
                review_db.initialize()
                runtime_db.backup_to(review_db)
                result = review.review_snapshots(
                    snapshots,
                    entered_only=args.entered_only,
                    persist_orders=False,
                    paper_db=review_db,
                )
                review_db.close()
                runtime_db.close()
            print(
                render_source_diagnostics(
                    data_source=provider.last_diagnostics.data_source,
                    raw_markets_loaded=provider.last_diagnostics.raw_markets_loaded,
                    markets_fetched=provider.last_diagnostics.markets_fetched,
                    markets_filtered_out=provider.last_diagnostics.markets_filtered_out,
                    filtered_reasons=provider.last_diagnostics.filtered_reasons,
                    candidate_by_slice=provider.last_diagnostics.candidate_by_slice,
                    surviving_by_slice=provider.last_diagnostics.surviving_by_slice,
                    errors=provider.last_diagnostics.errors,
                )
                + "\n"
                + result["rendered"]
            )
        review.trust_db.close()
        return

    if args.command == "polymarket-paper":
        trust_db = Database(config.backtest_db_path)
        trust_db.initialize()
        service = PolymarketPaperTradingService(config.settings, db, trust_db=trust_db)
        result = service.run_cycle(
            limit=args.limit,
            snapshot_file=args.snapshot_file,
            entered_only=args.entered_only,
            use_sample=args.use_sample,
        )
        print(result["rendered"])
        trust_db.close()
        return

    if args.command == "latency-inspect":
        binance = BinanceMarketDataAdapter(symbol=args.symbol, logger=logger)
        state = LatencyState()
        scanner = LatencyScannerService(config.settings)
        if args.snapshot_file or args.use_sample:
            scanner.provider = PolymarketPaperMarketDataProvider(
                config.settings,
                snapshot_file=args.snapshot_file,
                use_sample=args.use_sample,
            )
        try:
            binance.start()
            while True:
                warmup_deadline = datetime.now(UTC).timestamp() + max(0.0, float(args.warmup_seconds))
                while datetime.now(UTC).timestamp() < warmup_deadline:
                    snapshot = binance.get_snapshot()
                    if snapshot is not None:
                        state.update_trade(snapshot.last_price, snapshot.last_update)
                        if snapshot.best_bid > 0 and snapshot.best_ask > 0:
                            state.update_book(snapshot.best_bid, snapshot.best_ask, snapshot.last_update)
                    if len(state.samples) >= 3:
                        break
                    time.sleep(0.2)
                latency_snapshot = state.snapshot()
                opportunities, diagnostics = scanner.scan(latency_snapshot, limit=args.limit)
                lines = [
                    "Latency Inspect",
                    (
                        f"binance_symbol={args.symbol.upper()} spot={latency_snapshot.price:.2f} "
                        f"bid={latency_snapshot.best_bid:.2f} ask={latency_snapshot.best_ask:.2f}"
                    ),
                    (
                        f"volatility={latency_snapshot.volatility:.6f} momentum={latency_snapshot.momentum:.6f} "
                        f"samples={latency_snapshot.sample_size}"
                    ),
                    "",
                    f"candidate_markets_fetched={diagnostics['candidate_markets_fetched']}",
                    f"candidate_by_slice={diagnostics.get('candidate_by_slice', {})}",
                    f"slice_candidates_surviving_first_pass={diagnostics.get('slice_candidates_surviving_first_pass', {})}",
                    f"filtered_before_review_by_reason={diagnostics.get('filtered_before_review_by_reason', {})}",
                    f"btc_fast_candidates={diagnostics.get('btc_fast_candidates', 0)}",
                    f"scanner_markets_evaluated={diagnostics.get('scanner_markets_evaluated', 0)}",
                    f"entry_valid_count={diagnostics.get('entry_valid_count', 0)}",
                    "",
                ]
                top_opportunities = opportunities[: max(1, int(args.top))]
                if not top_opportunities:
                    lines.append("No BTC_FAST latency opportunities found.")
                for rank, opportunity in enumerate(top_opportunities, start=1):
                    logger.info(
                        (
                            "latency rank=%s market=%s side=%s spot=%.2f strike=%.2f "
                            "p_ext=%.4f p_pm_exec=%.4f edge=%.4f edge_net=%.4f exec=%.4f"
                        ),
                        rank,
                        opportunity.market_id,
                        opportunity.trade_side,
                        opportunity.spot_price,
                        opportunity.strike,
                        opportunity.p_ext,
                        opportunity.p_pm_exec,
                        opportunity.edge_latency,
                        opportunity.edge_latency_net,
                        opportunity.execution_feasibility_latency,
                    )
                    lines.extend(
                        [
                            f"[{rank}] market={opportunity.market_id} entry_valid={opportunity.would_enter}",
                            f"  question={opportunity.question}",
                            (
                                f"  strike={opportunity.strike:.2f} horizon_minutes={opportunity.horizon_minutes} "
                                f"time_to_resolution_seconds={opportunity.time_to_resolution_seconds:.0f}"
                            ),
                            (
                                f"  spot={opportunity.spot_price:.2f} market_probability={opportunity.market_probability:.4f} "
                                f"p_ext={opportunity.p_ext:.4f} p_pm_exec={opportunity.p_pm_exec:.4f}"
                            ),
                            (
                                f"  edge_latency={opportunity.edge_latency:.4f} edge_latency_net={opportunity.edge_latency_net:.4f} "
                                f"spread={opportunity.spread:.4f}"
                            ),
                            (
                                f"  execution_feasibility_latency={opportunity.execution_feasibility_latency:.4f} "
                                f"ranking_score={opportunity.ranking_score:.4f} trade_side={opportunity.trade_side}"
                            ),
                            (
                                f"  volatility={opportunity.volatility:.6f} momentum={opportunity.momentum:.6f} "
                                f"yes_token_id={opportunity.yes_token_id}"
                            ),
                            "",
                        ]
                    )
                print("\n".join(lines).strip() + "\n")
                if not args.loop:
                    break
                time.sleep(max(0.25, float(args.interval)))
        except PolymarketProviderError as exc:
            raise SystemExit(f"polymarket_provider_error: {exc}") from exc
        finally:
            binance.stop()
        return

    if args.command == "latency-paper":
        runtime = PolymarketLatencyRuntime(
            config.settings,
            logger=logger,
            symbol=args.symbol,
            snapshot_file=args.snapshot_file,
            use_sample=args.use_sample,
            db=db,
        )
        result = runtime.run(
            limit=args.limit,
            loop=args.loop,
            interval_seconds=args.interval,
            warmup_seconds=args.warmup_seconds,
        )
        if not args.loop:
            print(result["rendered"])
        return

    if args.command == "latency-hft-paper":
        logger.info("latency_hft_paper db_path=%s", db_path)
        runtime = PolymarketLatencyHftRuntime(
            config.settings,
            logger=logger,
            symbol=args.symbol,
            snapshot_file=args.snapshot_file,
            use_sample=args.use_sample,
            debug_discovery=args.debug_discovery,
            db=db,
            mode="latency_hft",
        )
        result = runtime.run(
            limit=args.limit,
            duration_seconds=args.duration_seconds,
            warmup_seconds=args.warmup_seconds,
        )
        print(result["rendered"])
        return

    if args.command == "momentum-run":
        logger.info("momentum_run db_path=%s", db_path)
        runtime = PolymarketLatencyHftRuntime(
            config.settings,
            logger=logger,
            symbol=args.symbol,
            snapshot_file=args.snapshot_file,
            use_sample=args.use_sample,
            debug_discovery=args.debug_discovery,
            db=db,
            mode="momentum_scalping",
        )
        result = runtime.run(
            limit=args.limit,
            duration_seconds=args.duration_seconds,
            warmup_seconds=args.warmup_seconds,
        )
        print(result["rendered"])
        return

    if args.command == "tracker-debug":
        provider = PolymarketPaperMarketDataProvider(
            config.settings,
            snapshot_file=args.snapshot_file,
            use_sample=args.use_sample,
        )
        tracker = UltraFastMarketTracker(
            config.settings,
            provider=provider,
            snapshot_builder=PolymarketLatencyHftRuntime._snapshot_for_discovery,
            logger=logger,
        )
        deadline = time.monotonic() + max(1.0, float(args.duration_seconds))
        cycle = 0
        last_refresh = None
        while time.monotonic() < deadline:
            cycle += 1
            last_refresh = tracker.refresh()
            lines = [
                "TRACKER DEBUG",
                f"cycle={cycle}",
                f"raw_markets_loaded={last_refresh.raw_markets_loaded}",
                f"current_window={len(last_refresh.current_window)}",
                f"next_window={len(last_refresh.next_window)}",
                f"total_ultra_fast_detected={tracker.total_ultra_fast_detected}",
                "",
            ]
            source_debug = last_refresh.source_debug or {}
            if source_debug:
                lines.extend(
                    [
                        "SOURCE DEBUG",
                        f"scraped_markets={int(source_debug.get('scraped_markets', 0))}",
                        f"events_raw={int(source_debug.get('events_raw', 0))}",
                        f"event_markets_flattened={int(source_debug.get('event_markets_flattened', 0))}",
                        f"markets_raw={int(source_debug.get('markets_raw', 0))}",
                        f"crypto_page_candidates={int(source_debug.get('crypto_page_candidates', 0))}",
                        f"window_candidates={int(source_debug.get('window_candidates', 0))}",
                        f"slug_hits={int(source_debug.get('slug_hits', 0))}",
                        f"search_hits={int(source_debug.get('search_hits', 0))}",
                        "",
                    ]
                )
                scraped_samples = source_debug.get("scraped_market_samples", [])
                if scraped_samples:
                    lines.append("SCRAPED MARKETS")
                    for item in scraped_samples[:10]:
                        lines.append(
                            f"- slug={item['slug']} asset={item['asset']} question={item['question']} start={item['start_time']} end={item['end_time']}"
                        )
                    lines.append("")
                search_samples = source_debug.get("search_result_samples", [])
                if search_samples:
                    lines.append("SEARCH HITS")
                    for item in search_samples[:10]:
                        lines.append(
                            f"- market_id={item['market_id']} slug={item['slug']} question={item['question']} start={item['startDate']} end={item['endDate']} liquidity={item['liquidity']:.1f}"
                        )
                    lines.append("")
            generated_windows = last_refresh.generated_windows or []
            if generated_windows:
                lines.append("GENERATED WINDOWS")
                for window in generated_windows[:8]:
                    lines.append(
                        f"- asset={window['asset']} horizon={window['horizon_minutes']}m seconds_to_start={window['seconds_to_start']:.1f} seconds_to_close={window['seconds_to_close']:.1f}"
                    )
                lines.append("")
            match_debug = last_refresh.match_debug or []
            if match_debug:
                lines.append("WINDOW MATCHES")
                for window in match_debug[:8]:
                    lines.append(
                        f"- window asset={window['window_asset']} horizon={window['window_horizon_minutes']} start={window['window_start']} selected={window['selected_market_id']} score={window['selected_score']:.2f}"
                    )
                    for match in window["top_matches"][:5]:
                        lines.append(
                            f"  candidate market={match['market_id']} status={match['status']} score={match['score']:.2f} start_in={match['seconds_to_start']:.1f}s close_in={match['seconds_to_close']:.1f}s slug={match['slug']} start={match['start_date']} end={match['end_date']}"
                        )
                lines.append("")
            if last_refresh.current_window:
                lines.append("CURRENT WINDOW")
                for market in last_refresh.current_window[:10]:
                    lines.append(
                        f"- market={market.market_id} asset={market.asset} status={market.status} seconds_to_start={market.seconds_to_start:.1f} seconds_to_close={market.seconds_to_close:.1f}"
                    )
                lines.append("")
            if last_refresh.next_window:
                lines.append("NEXT WINDOW")
                for market in last_refresh.next_window[:10]:
                    lines.append(
                        f"- market={market.market_id} asset={market.asset} status={market.status} seconds_to_start={market.seconds_to_start:.1f} seconds_to_close={market.seconds_to_close:.1f}"
                    )
                lines.append("")
            if not last_refresh.current_window and not last_refresh.next_window:
                lines.append("NO ULTRA_FAST ACTIVE")
                lines.append("")
            print("\n".join(lines).strip() + "\n")
            time.sleep(max(0.1, float(args.interval)))
        analysis = tracker.analyze_history()
        lines = [
            "ULTRA_FAST MARKET ANALYSIS",
            "",
            f"total markets logged: {analysis['total_markets_logged']}",
            f"avg duration: {analysis['avg_duration_seconds']:.1f}s",
            f"avg time between windows: {analysis['avg_time_between_windows_seconds']:.1f}s",
            f"best trading windows: {analysis['best_trading_windows']}",
            f"hours with activity: {analysis['hours_with_activity']}",
            f"dead hours: {analysis['dead_hours']}",
            "",
            "markets per hour:",
        ]
        markets_per_hour = analysis.get("markets_per_hour", {})
        if markets_per_hour:
            for hour, count in markets_per_hour.items():
                lines.append(f"- {hour}:00 -> {count}")
        else:
            lines.append("- sin apariciones registradas")
        print("\n".join(lines).strip() + "\n")
        return

    if args.command == "latency-status":
        logger.info("latency_status db_path=%s", db_path)
        tracker = PerformanceTracker(db, config.settings)
        metrics = tracker.compute_latency_metrics()
        lines = [
            "LATENCY PERFORMANCE",
            "",
            f"db path: {db_path}",
            f"trades: {metrics['total_trades']}",
            f"win rate: {metrics['win_rate'] * 100:.1f}%",
            f"avg captured: {metrics['avg_captured_fraction']:.4f}",
            f"median captured: {metrics['median_captured_fraction']:.4f}",
            f"avg time: {metrics['avg_time_in_trade']:.1f}s",
            f"avg net pnl: {metrics['avg_net_pnl']:.4f}",
            f"win rate real: {metrics['win_rate_real'] * 100:.1f}%",
            f"avg slippage: {metrics['avg_slippage']:.4f}",
            f"latency advantage score: {metrics['latency_advantage_score']:.4f}",
            f"avg edge survival: {metrics['avg_edge_survival_time_ms']:.1f}ms",
            f"avg movement capture: {metrics['avg_movement_capture']:.4f}",
            f"avg profit per second: {metrics['avg_profit_per_second']:.6f}",
            f"momentum win rate: {metrics['momentum_win_rate'] * 100:.1f}%",
            f"avg velocity entry: {metrics['avg_velocity_entry']:.6f}",
            f"avg trade duration: {metrics['avg_trade_duration']:.1f}s",
            f"avg entry latency: {metrics['avg_entry_latency_ms']:.1f}ms",
            f"avg exit latency: {metrics['avg_exit_latency_ms']:.1f}ms",
            "",
            "EXIT BREAKDOWN:",
            f"convergence: {metrics['convergence_rate'] * 100:.1f}%",
            f"timeout: {metrics['timeout_rate'] * 100:.1f}%",
            f"edge_decay: {metrics['edge_decay_rate'] * 100:.1f}%",
            f"adverse: {metrics['adverse_exit_rate'] * 100:.1f}%",
            "",
            "EVENT-DRIVEN:",
            f"event trades: {metrics['event_trades']}",
            f"event avg pnl: {metrics['event_avg_pnl']:.4f}",
            f"event capture ratio: {metrics['event_capture_ratio']:.4f}",
            f"event timeout rate: {metrics['event_timeout_rate'] * 100:.1f}%",
            "",
            "EDGE:",
            f"avg entry edge: {metrics['avg_edge_at_entry']:.4f}",
            f"avg capture ratio: {metrics['avg_edge_capture_ratio']:.4f}",
        ]
        by_market = metrics.get("by_market", {})
        if by_market:
            lines.extend(["", "BY MARKET:"])
            for market_id, market_metrics in sorted(
                by_market.items(),
                key=lambda item: (
                    -int(item[1].get("trades_count", 0)),
                    float(item[1].get("avg_net_pnl", 0.0)),
                ),
            )[:10]:
                lines.append(
                    f"{market_id} trades={int(market_metrics['trades_count'])} avg_net_pnl={float(market_metrics['avg_net_pnl']):.4f} "
                    f"timeout={float(market_metrics['timeout_rate']) * 100:.1f}% capture_ratio={float(market_metrics['capture_ratio']):.4f}"
                )
        market_type_performance = metrics.get("market_type_performance", {})
        if market_type_performance:
            lines.extend(["", "MARKET TYPE PERFORMANCE:"])
            for asset_symbol, asset_metrics in sorted(market_type_performance.items()):
                lines.append(
                    f"{asset_symbol} trades={int(asset_metrics['trades'])} avg_net_pnl={float(asset_metrics['avg_net_pnl']):.4f} "
                    f"movement_capture={float(asset_metrics['avg_movement_capture']):.4f}"
                )
        trades_by_asset = metrics.get("trades_by_asset", {})
        pnl_by_asset = metrics.get("pnl_by_asset", {})
        win_rate_by_asset = metrics.get("win_rate_by_asset", {})
        if trades_by_asset:
            lines.extend(["", "ASSET PERFORMANCE:"])
            for asset in sorted(trades_by_asset):
                lines.append(
                    f"{asset} trades={int(trades_by_asset.get(asset, 0))} "
                    f"pnl={float(pnl_by_asset.get(asset, 0.0)):.4f} "
                    f"win_rate={float(win_rate_by_asset.get(asset, 0.0)) * 100:.1f}%"
                )
        trades_by_regime = metrics.get("trades_by_regime", {})
        pnl_by_regime = metrics.get("pnl_by_regime", {})
        win_rate_by_regime = metrics.get("win_rate_by_regime", {})
        if trades_by_regime:
            lines.extend(["", "REGIME PERFORMANCE:"])
            for regime in sorted(trades_by_regime):
                lines.append(
                    f"{regime} trades={int(trades_by_regime.get(regime, 0))} "
                    f"pnl={float(pnl_by_regime.get(regime, 0.0)):.4f} "
                    f"win_rate={float(win_rate_by_regime.get(regime, 0.0)) * 100:.1f}%"
                )
        momentum_performance = metrics.get("momentum_performance", {})
        if momentum_performance:
            lines.extend(["", "MOMENTUM PERFORMANCE:"])
            for asset_symbol, asset_metrics in sorted(momentum_performance.items()):
                lines.append(
                    f"{asset_symbol} avg_velocity={float(asset_metrics['avg_velocity']):.6f} "
                    f"win_rate={float(asset_metrics['win_rate']) * 100:.1f}% pnl={float(asset_metrics['avg_net_pnl']):.4f} "
                    f"movement_capture={float(asset_metrics['avg_movement_capture']):.4f}"
                )
        pnl_by_entry_type = metrics.get("pnl_by_entry_type", {})
        win_rate_by_entry_type = metrics.get("win_rate_by_entry_type", {})
        if pnl_by_entry_type:
            lines.extend(["", "ENTRY TYPE PERFORMANCE:"])
            for label in ("EARLY", "CONFIRMED", "LATE", "UNKNOWN"):
                if label not in pnl_by_entry_type:
                    continue
                lines.append(
                    f"{label} pnl={float(pnl_by_entry_type.get(label, 0.0)):.4f} "
                    f"win_rate={float(win_rate_by_entry_type.get(label, 0.0)) * 100:.1f}%"
                )
        if "REVERSAL" in pnl_by_entry_type or float(metrics.get("pnl_by_reversal", 0.0)) != 0.0:
            lines.extend(
                [
                    "",
                    "REVERSAL PERFORMANCE:",
                    f"pnl={float(metrics.get('pnl_by_reversal', 0.0)):.4f}",
                    f"win_rate={float(metrics.get('win_rate_reversal', 0.0)) * 100:.1f}%",
                    f"success_rate={float(metrics.get('reversal_success_rate', 0.0)) * 100:.1f}%",
                ]
            )
        pnl_by_quality = metrics.get("pnl_by_quality", {})
        win_rate_by_quality = metrics.get("win_rate_by_quality", {})
        if pnl_by_quality:
            lines.extend(["", "QUALITY PERFORMANCE:"])
            for label in ("HIGH", "MEDIUM", "LOW", "UNKNOWN"):
                if label not in pnl_by_quality:
                    continue
                lines.append(
                    f"{label} pnl={float(pnl_by_quality.get(label, 0.0)):.4f} "
                    f"win_rate={float(win_rate_by_quality.get(label, 0.0)) * 100:.1f}%"
                )
        diagnosis = analyze_latency_performance(metrics)
        status_label = {
            "losing": "PERDIENDO DINERO",
            "neutral": "NEUTRAL",
            "profitable": "GENERANDO BENEFICIO",
        }.get(str(diagnosis["status"]), str(diagnosis["status"]).upper())
        lines.extend(
            [
                "",
                "========================",
                "DIAGNOSTICO AUTOMATICO",
                "========================",
                "",
                f"Estado: {status_label}",
                "",
                "Motivo principal:",
                f"- {diagnosis['primary_reason']}",
            ]
        )
        if diagnosis["secondary_reasons"]:
            lines.extend(["", "Causas secundarias:"])
            for reason in diagnosis["secondary_reasons"]:
                lines.append(f"- {reason}")
        lines.extend(["", f"Confianza: {float(diagnosis['confidence']):.2f}"])
        if diagnosis["recommendations"]:
            lines.extend(["", "Recomendaciones:"])
            for recommendation in diagnosis["recommendations"]:
                lines.append(f"- {recommendation}")
        print("\n".join(lines))
        return

    if args.command == "momentum-status":
        logger.info("momentum_status db_path=%s", db_path)
        tracker = PerformanceTracker(db, config.settings)
        metrics = tracker.compute_latency_metrics(strategy_mode="momentum_scalping")
        lines = [
            "MOMENTUM SCALPING PERFORMANCE",
            "",
            f"db path: {db_path}",
            f"trades: {metrics['total_trades']}",
            f"avg net pnl: {metrics['avg_net_pnl']:.4f}",
            f"avg profit per second: {metrics['avg_profit_per_second']:.6f}",
            f"momentum win rate: {metrics['momentum_win_rate'] * 100:.1f}%",
            f"avg velocity entry: {metrics['avg_velocity_entry']:.6f}",
            f"avg trade duration: {metrics['avg_trade_duration']:.1f}s",
            f"avg movement capture: {metrics['avg_movement_capture']:.4f}",
            f"avg entry latency: {metrics['avg_entry_latency_ms']:.1f}ms",
            f"avg exit latency: {metrics['avg_exit_latency_ms']:.1f}ms",
            f"last activation: {metrics['last_activation_time'] or '-'}",
            f"trades after activation: {metrics['trades_after_activation']}",
            f"pnl after activation: {metrics['pnl_after_activation']:.4f}",
        ]
        trades_by_asset = metrics.get("trades_by_asset", {})
        pnl_by_asset = metrics.get("pnl_by_asset", {})
        win_rate_by_asset = metrics.get("win_rate_by_asset", {})
        if trades_by_asset:
            lines.extend(["", "ASSET PERFORMANCE:"])
            for asset in sorted(trades_by_asset):
                lines.append(
                    f"{asset} trades={int(trades_by_asset.get(asset, 0))} "
                    f"pnl={float(pnl_by_asset.get(asset, 0.0)):.4f} "
                    f"win_rate={float(win_rate_by_asset.get(asset, 0.0)) * 100:.1f}%"
                )
        trades_by_regime = metrics.get("trades_by_regime", {})
        pnl_by_regime = metrics.get("pnl_by_regime", {})
        win_rate_by_regime = metrics.get("win_rate_by_regime", {})
        if trades_by_regime:
            lines.extend(["", "REGIME PERFORMANCE:"])
            for regime in sorted(trades_by_regime):
                lines.append(
                    f"{regime} trades={int(trades_by_regime.get(regime, 0))} "
                    f"pnl={float(pnl_by_regime.get(regime, 0.0)):.4f} "
                    f"win_rate={float(win_rate_by_regime.get(regime, 0.0)) * 100:.1f}%"
                )
        pnl_by_entry_timing = metrics.get("pnl_by_entry_timing", {})
        win_rate_by_entry_timing = metrics.get("win_rate_by_entry_timing", {})
        if pnl_by_entry_timing:
            lines.extend(["", "ENTRY TIMING PERFORMANCE:"])
            for label in ("early", "late"):
                if label not in pnl_by_entry_timing:
                    continue
                lines.append(
                    f"{label} pnl={float(pnl_by_entry_timing.get(label, 0.0)):.4f} "
                    f"win_rate={float(win_rate_by_entry_timing.get(label, 0.0)) * 100:.1f}%"
                )
        momentum_performance = metrics.get("momentum_performance", {})
        if momentum_performance:
            lines.extend(["", "MOMENTUM PERFORMANCE:"])
            for asset_symbol, asset_metrics in sorted(momentum_performance.items()):
                lines.append(
                    f"{asset_symbol} avg_velocity={float(asset_metrics['avg_velocity']):.6f} "
                    f"win_rate={float(asset_metrics['win_rate']) * 100:.1f}% pnl={float(asset_metrics['avg_net_pnl']):.4f}"
                )
        diagnosis = analyze_latency_performance(metrics)
        lines.extend(["", "DIAGNOSTICO:"])
        lines.append(f"estado={diagnosis['status']} confianza={float(diagnosis['confidence']):.2f}")
        lines.append(f"motivo={diagnosis['primary_reason']}")
        print("\n".join(lines))
        return

    if args.command == "validate-paper":
        import os

        os.environ["APP_MAX_CYCLES"] = str(args.cycles)
        run_runtime(once=False)
        return

    if args.command == "status":
        tracker = PerformanceTracker(db, config.settings)
        print(json.dumps(tracker.summarize_status(), indent=2))
        return

    if args.command == "refresh-metrics":
        service = RecalibrationService(config.settings, db)
        metrics = service.refresh_runtime_metrics()
        print(json.dumps(metrics, indent=2))
        return

    logger.error("unsupported command=%s", args.command)


def parse_datetime(value: str) -> datetime:
    if "T" in value:
        parsed = datetime.fromisoformat(value)
    else:
        parsed = datetime.fromisoformat(f"{value}T00:00:00")
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def load_settings_file(path: Path) -> dict:
    loaded = yaml.safe_load(path.read_text())
    return loaded
