from __future__ import annotations

import argparse
import json
import tempfile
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
from prediction_market_bot.adapters.polymarket import PolymarketPaperMarketDataProvider, PolymarketProviderError
from prediction_market_bot.services.review import render_source_diagnostics
from prediction_market_bot.services.performance import PerformanceTracker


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
    if args.command in {"polymarket-paper", "status", "refresh-metrics"}:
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
                    markets_fetched=provider.last_diagnostics.markets_fetched,
                    markets_filtered_out=provider.last_diagnostics.markets_filtered_out,
                    filtered_reasons=provider.last_diagnostics.filtered_reasons,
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
