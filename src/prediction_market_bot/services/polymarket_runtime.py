from __future__ import annotations

import json
import logging
import time
from collections import Counter
from datetime import datetime, timedelta, timezone

from prediction_market_bot.adapters.polymarket import PolymarketPaperMarketDataProvider, PolymarketProviderError
from prediction_market_bot.adapters.telegram import TelegramClient
from prediction_market_bot.db import Database
from prediction_market_bot.models.enums import AppMode, DecisionAction
from prediction_market_bot.services.commands import TelegramCommandService
from prediction_market_bot.services.correlation import CorrelatedMarketScanner
from prediction_market_bot.services.decision_engine import DecisionEngine
from prediction_market_bot.services.ev import ExpectedValueGate
from prediction_market_bot.services.execution import ExecutionRouter
from prediction_market_bot.services.ingestion import MarketStateIngestionService
from prediction_market_bot.services.opportunity import OpportunityManager
from prediction_market_bot.services.performance import PerformanceTracker
from prediction_market_bot.services.polymarket_paper import PolymarketPaperTradingService
from prediction_market_bot.services.probability import ProbabilityRevisionEngine
from prediction_market_bot.services.recalibration import RecalibrationService
from prediction_market_bot.services.repricing import RepricingCaptureEngine
from prediction_market_bot.services.reporting import ReportingService
from prediction_market_bot.services.review import probability_bucket, render_source_diagnostics
from prediction_market_bot.services.risk import RiskGuardrails
from prediction_market_bot.services.sizing import PositionSizingController


class PolymarketRuntimeService:
    def __init__(
        self,
        settings: dict,
        paper_db: Database,
        trust_db: Database,
        telegram: TelegramClient,
        logger: logging.Logger,
        mode: AppMode = AppMode.PAPER,
        snapshot_file: str | None = None,
        use_sample: bool = False,
    ) -> None:
        self.settings = settings
        self.paper_db = paper_db
        self.trust_db = trust_db
        self.telegram = telegram
        self.logger = logger
        self.mode = mode
        self.runtime = settings.get("runtime", {})
        self.provider = PolymarketPaperMarketDataProvider(settings, snapshot_file=snapshot_file, use_sample=use_sample)
        self.ingestion = MarketStateIngestionService(paper_db)
        self.probability = ProbabilityRevisionEngine(settings, db=trust_db)
        self.ev_gate = ExpectedValueGate(settings)
        self.sizing = PositionSizingController(settings)
        self.correlation = CorrelatedMarketScanner(settings)
        self.risk = RiskGuardrails(settings, paper_db)
        self.execution = ExecutionRouter(mode, settings, paper_db)
        self.performance = PerformanceTracker(paper_db, settings)
        self.opportunity_manager = OpportunityManager(settings)
        self.repricing = RepricingCaptureEngine(settings, mode=mode.value)
        self.decision_engine = DecisionEngine(
            probability=self.probability,
            ev_gate=self.ev_gate,
            sizing=self.sizing,
            correlation=self.correlation,
            risk=self.risk,
            execution=self.execution,
            performance=self.performance,
            opportunity_manager=self.opportunity_manager,
            repricing=self.repricing,
        )
        self.reporting = ReportingService(paper_db)
        self.recalibration = RecalibrationService(settings, paper_db)
        self.command_service = TelegramCommandService(telegram, self.performance, self.risk, mode)
        self.consecutive_provider_failures = 0

    def run_loop(self, limit: int | None = None, once: bool = False, max_cycles: int = 0) -> dict | None:
        cycle = 0
        last_result: dict | None = None
        self.logger.info("polymarket runtime starting mode=%s once=%s", self.mode.value, once)
        if not self.telegram.enabled:
            self.logger.warning("telegram disabled: configure TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID to receive alerts")
        self._notify_system("startup", self._format_startup())
        try:
            while True:
                cycle += 1
                self.logger.info("runtime cycle=%s started", cycle)
                cycle_result = self.run_cycle(limit=limit)
                last_result = cycle_result
                if cycle_result["status"] == "ok":
                    self.consecutive_provider_failures = 0
                    self.logger.info(
                        "runtime cycle=%s completed reviewed=%s entered=%s rejected=%s positions=%s unrealized_pnl=%.4f",
                        cycle,
                        cycle_result["summary"]["markets_reviewed"],
                        cycle_result["summary"]["entered_count"],
                        cycle_result["summary"]["rejected_count"],
                        cycle_result["summary"]["positions_count"],
                        cycle_result["summary"]["unrealized_pnl"],
                    )
                else:
                    self.consecutive_provider_failures += 1
                    self.logger.warning("runtime cycle=%s provider_error=%s", cycle, cycle_result["error"])
                self._maybe_send_cycle_messages(cycle, cycle_result)
                if cycle % int(self.runtime.get("learning_refresh_every_cycles", 12)) == 0:
                    metrics = self.recalibration.refresh_runtime_metrics()
                    self._maybe_send_learning_update(metrics)
                if cycle % int(self.runtime.get("recalibration_every_cycles", 24)) == 0:
                    suggestions = self.recalibration.generate_suggestions()
                    if suggestions:
                        self._notify_system("learning", self._format_suggestions(suggestions))
                if once or (max_cycles and cycle >= max_cycles):
                    break
                time.sleep(int(self.runtime.get("loop_interval_seconds", self.settings["system"]["loop_interval_seconds"])))
        except KeyboardInterrupt:
            self.logger.info("runtime interrupted by user")
            self._notify_system("shutdown", self._format_shutdown("keyboard_interrupt"))
        except Exception as exc:
            self.performance.record_error("runtime_loop", "critical", str(exc), {"cycle": cycle})
            self.logger.exception("runtime fatal error: %s", exc)
            self._notify_system("fatal", self._format_error_alert("runtime_fatal", str(exc)))
            raise
        else:
            if once:
                return last_result
            self._notify_system("shutdown", self._format_shutdown("clean_exit"))
        return last_result

    def run_cycle(self, limit: int | None = None) -> dict:
        started_at = datetime.now(timezone.utc)
        if bool(self.settings.get("telegram", {}).get("poll_commands", True)):
            self.command_service.poll()
        try:
            snapshots = self._fetch_with_retry(limit=limit)
        except PolymarketProviderError as exc:
            completed_at = datetime.now(timezone.utc)
            payload = {
                "error": str(exc),
                "consecutive_provider_failures": self.consecutive_provider_failures + 1,
            }
            self.performance.record_error("polymarket_provider", "error", str(exc), payload)
            self.performance.record_runtime_cycle(
                started_at=started_at,
                completed_at=completed_at,
                status="provider_error",
                markets_fetched=0,
                markets_reviewed=0,
                entered_count=0,
                rejected_count=0,
                provider_errors=[str(exc)],
                summary=payload,
            )
            return {
                "status": "provider_error",
                "started_at": started_at,
                "completed_at": completed_at,
                "error": str(exc),
                "provider_errors": [str(exc)],
                "rendered": f"provider_error={exc}",
                "records": [],
                "summary": payload,
            }

        self.ingestion.record(snapshots)
        PolymarketPaperTradingService.persist_market_state(self.paper_db, snapshots)

        by_id = {snapshot.market_id: snapshot for snapshot in snapshots}
        exits = self._apply_exit_logic(by_id)
        exited_market_ids = {exit_record["market_id"] for exit_record in exits}
        records: list[dict] = []
        filtered_non_target_universe = 0
        gate_reasons: Counter[str] = Counter()
        rationales: Counter[str] = Counter()
        reviewed_by_slice: Counter[str] = Counter()
        entered_by_slice: Counter[str] = Counter()
        for snapshot in snapshots:
            if snapshot.market_id in exited_market_ids:
                continue
            strategy_slice = self.repricing.strategy_slice(snapshot)
            if not self.repricing.is_target_slice(strategy_slice):
                filtered_non_target_universe += 1
                continue
            related = [by_id[m_id] for m_id in snapshot.related_market_ids if m_id in by_id]
            decision, order, signal = self.decision_engine.evaluate_snapshot(
                snapshot,
                related,
                reference_time=snapshot.timestamp,
            )
            scale_allowed = decision.action == DecisionAction.SCALE_IN
            scale_requested = decision.scale_factor > 1.0
            record = {
                "market_id": snapshot.market_id,
                "question": snapshot.question,
                "asset": str(snapshot.metadata.get("asset", "n/a")),
                "timeframe": str(snapshot.metadata.get("timeframe", "event")),
                "regime": signal.regime,
                "raw_probability": signal.raw_probability,
                "model_probability": signal.model_probability,
                "market_probability": snapshot.implied_probability,
                "expected_value": decision.expected_value,
                "edge": decision.edge,
                "confidence_score": signal.confidence_score,
                "probability_trust_score": signal.probability_trust_score,
                "walkforward_trust_score": signal.walkforward_trust_score,
                "bootstrap_trust_score": signal.bootstrap_trust_score,
                "trust_tier": signal.trust_tier,
                "liquidity_score": signal.liquidity_score,
                "volatility_score": signal.volatility_score,
                "final_score": signal.final_score,
                "trade_direction": decision.trade_direction,
                "bucket": probability_bucket(signal.model_probability),
                "bucket_calibration_error": signal.bucket_calibration_error,
                "slice_calibration_error": signal.slice_calibration_error,
                "regime_calibration_error": signal.regime_calibration_error,
                "decision": decision.action.value,
                "rationale": decision.rationale,
                "suggested_size": decision.suggested_size_fraction,
                "allowed_size": decision.allowed_size_fraction,
                "scale_in_status": "allowed" if scale_allowed else ("blocked" if scale_requested else "not_requested"),
                "entered": order is not None,
                "market_type": snapshot.market_type,
                "strategy_slice": decision.strategy_slice,
                "expected_repricing_window_seconds": decision.expected_repricing_window_seconds,
                "expected_repricing_magnitude": decision.expected_repricing_magnitude,
                "edge_half_life_estimate_seconds": decision.edge_half_life_estimate_seconds,
                "execution_feasibility_score": decision.execution_feasibility_score,
                "marketability_score": decision.marketability_score,
                "opportunity_age_seconds": decision.opportunity_age_seconds,
                "opportunity_freshness": decision.opportunity_freshness,
                "entry_gate_reason": decision.entry_gate_reason,
            }
            if order is not None and decision.action in {DecisionAction.ENTER, DecisionAction.SCALE_IN}:
                self._upsert_position_context(snapshot, decision)
            gate_reasons[decision.entry_gate_reason or "unknown"] += 1
            rationales[decision.rationale or "unknown"] += 1
            reviewed_by_slice[decision.strategy_slice] += 1
            if order is not None:
                entered_by_slice[decision.strategy_slice] += 1
            self.performance.update_market_memory(
                market_id=snapshot.market_id,
                question=snapshot.question,
                market_type=snapshot.market_type,
                decision=decision.action.value,
                rationale=decision.rationale,
                model_probability=decision.model_probability,
                market_probability=decision.market_probability,
                edge=decision.edge,
                final_score=decision.final_score,
            )
            records.append(record)

        mtm = PolymarketPaperTradingService.mark_to_market(self.paper_db, {snapshot.market_id: snapshot for snapshot in snapshots})
        mtm["exits"] = exits
        completed_at = datetime.now(timezone.utc)
        summary = {
            "markets_reviewed": len(records),
            "entered_count": sum(1 for record in records if record["entered"]),
            "rejected_count": sum(1 for record in records if record["decision"] == DecisionAction.REJECT.value),
            "positions_count": len(mtm["positions"]),
            "unrealized_pnl": mtm["unrealized_pnl"],
            "exits_count": len(exits),
            "filtered_non_target_universe": filtered_non_target_universe,
            "gate_reasons": dict(gate_reasons.most_common()),
            "rationales": dict(rationales.most_common()),
            "reviewed_by_slice": dict(reviewed_by_slice),
            "entered_by_slice": dict(entered_by_slice),
            "data_source": self.provider.last_diagnostics.data_source,
            "markets_fetched": self.provider.last_diagnostics.markets_fetched,
            "markets_filtered_out": self.provider.last_diagnostics.markets_filtered_out,
        }
        self.performance.record_runtime_cycle(
            started_at=started_at,
            completed_at=completed_at,
            status="ok",
            markets_fetched=self.provider.last_diagnostics.markets_fetched,
            markets_reviewed=len(records),
            entered_count=summary["entered_count"],
            rejected_count=summary["rejected_count"],
            provider_errors=self.provider.last_diagnostics.errors,
            summary=summary,
        )
        self.performance.record_system_event(
            "cycle_completed",
            "polymarket_runtime_cycle_completed",
            summary,
        )
        rendered = (
                render_source_diagnostics(
                    data_source=self.provider.last_diagnostics.data_source,
                    raw_markets_loaded=self.provider.last_diagnostics.raw_markets_loaded,
                    markets_fetched=self.provider.last_diagnostics.markets_fetched,
                    markets_filtered_out=self.provider.last_diagnostics.markets_filtered_out,
                    filtered_reasons=self.provider.last_diagnostics.filtered_reasons,
                    candidate_by_slice=self.provider.last_diagnostics.candidate_by_slice,
                    surviving_by_slice=self.provider.last_diagnostics.surviving_by_slice,
                    errors=self.provider.last_diagnostics.errors,
                )
            + "\n"
            + self._render_cycle(records, summary, mtm)
        )
        return {
            "status": "ok",
            "started_at": started_at,
            "completed_at": completed_at,
            "records": records,
            "summary": summary,
            "provider_errors": self.provider.last_diagnostics.errors,
            "mtm": mtm,
            "exits": exits,
            "rendered": rendered,
        }

    def _fetch_with_retry(self, limit: int | None = None):
        attempts = int(self.runtime.get("provider_max_retries", 3))
        backoff = int(self.runtime.get("provider_retry_backoff_seconds", 5))
        last_error: PolymarketProviderError | None = None
        for attempt in range(1, attempts + 1):
            try:
                return self.provider.fetch(limit=limit)
            except PolymarketProviderError as exc:
                last_error = exc
                self.logger.warning("provider fetch attempt=%s failed: %s", attempt, exc)
                if attempt < attempts:
                    time.sleep(backoff * attempt)
        assert last_error is not None
        raise last_error

    def _maybe_send_cycle_messages(self, cycle: int, cycle_result: dict) -> None:
        if cycle_result["status"] != "ok":
            if self._should_send_alert(
                alert_key="provider_error",
                dedupe_seconds=int(self.runtime.get("error_alert_dedupe_seconds", 900)),
            ):
                self._notify_system("provider_error", self._format_error_alert("provider_error", cycle_result["error"]))
            if self.consecutive_provider_failures >= int(self.runtime.get("safe_mode_after_failures", 3)):
                self._notify_system(
                    "safe_mode",
                    self._format_error_alert(
                        "safe_mode",
                        f"provider_failures={self.consecutive_provider_failures} trading_skipped=true",
                    ),
                )
            return

        records = cycle_result["records"]
        signal_min_edge = float(self.runtime.get("signal_alert_min_edge", 0.02))
        signal_min_final_score = float(self.runtime.get("signal_alert_min_final_score", 0.58))
        signal_min_trust = float(self.runtime.get("signal_alert_min_trust", 0.52))
        for record in records:
            if record["decision"] not in {"enter", "scale_in"}:
                continue
            if record["edge"] < signal_min_edge:
                continue
            if record["final_score"] < signal_min_final_score:
                continue
            if record["probability_trust_score"] < signal_min_trust:
                continue
            alert_key = f"signal:{record['market_id']}:{record['decision']}"
            if not self._should_send_alert(alert_key, int(self.runtime.get("alert_dedupe_seconds", 1800))):
                continue
            self.telegram.send_message(self._format_entry_alert(record))
            self.performance.record_alert(alert_key, record["market_id"], "signal", record)
            self.performance.mark_market_alerted(record["market_id"])
        for exit_record in cycle_result.get("exits", []):
            alert_key = f"exit:{exit_record['market_id']}:{exit_record['exit_reason']}"
            if not self._should_send_alert(alert_key, int(self.runtime.get("alert_dedupe_seconds", 1800))):
                continue
            message = self._format_exit_alert(exit_record)
            self.telegram.send_message(message)
            self.performance.record_alert(alert_key, exit_record["market_id"], "exit", exit_record)

        if bool(self.settings.get("telegram", {}).get("heartbeat_enabled", True)):
            heartbeat_minutes = int(self.settings.get("telegram", {}).get("summary_every_minutes", 60))
            if self._should_send_alert("heartbeat_summary", heartbeat_minutes * 60):
                self._notify_system("heartbeat", self._format_heartbeat(self.performance.summarize_status()))
        no_opportunity_every = int(self.runtime.get("no_opportunity_alert_every_cycles", 0))
        if (
            no_opportunity_every > 0
            and cycle % no_opportunity_every == 0
            and cycle_result["summary"].get("entered_count", 0) == 0
        ):
            self._notify_system("no_opportunity", self._format_no_opportunity(cycle_result["summary"]))

    def _maybe_send_learning_update(self, metrics: dict) -> None:
        if not bool(self.settings.get("telegram", {}).get("heartbeat_enabled", True)):
            return
        summary = (
            "🧠 Learning refresh\n"
            f"decisions={metrics['decisions_count']} open_positions={metrics['open_positions']} "
            f"latest_unrealized={metrics['latest_unrealized_pnl']:.2f}€"
        )
        self._notify_system("learning_refresh", summary)

    def _notify_system(self, alert_type: str, message: str) -> None:
        alert_key = f"system:{alert_type}:{message[:120]}"
        dedupe_seconds = int(self.runtime.get("system_alert_dedupe_seconds", 300))
        if alert_type in {"startup", "shutdown", "fatal"}:
            dedupe_seconds = 0
        if dedupe_seconds and not self._should_send_alert(alert_key, dedupe_seconds):
            return
        if self.telegram.send_message(message):
            self.performance.record_alert(alert_key, "", alert_type, {"message": message})

    def _should_send_alert(self, alert_key: str, dedupe_seconds: int) -> bool:
        if dedupe_seconds <= 0:
            return True
        row = self.paper_db.fetchone(
            "SELECT sent_at FROM alert_history WHERE alert_key = ? ORDER BY id DESC LIMIT 1",
            (alert_key,),
        )
        if row is None:
            return True
        sent_at = datetime.fromisoformat(str(row["sent_at"]))
        return datetime.now(timezone.utc) - sent_at >= timedelta(seconds=dedupe_seconds)

    @staticmethod
    def _render_cycle(records: list[dict], summary: dict, mtm: dict) -> str:
        lines = [
            "Polymarket Runtime Cycle",
            (
                f"reviewed={summary['markets_reviewed']} entered={summary['entered_count']} "
                f"rejected={summary['rejected_count']} filtered_non_target_universe={summary.get('filtered_non_target_universe', 0)} "
                f"exits={summary.get('exits_count', 0)} positions={summary['positions_count']} "
                f"unrealized_pnl={summary['unrealized_pnl']:.4f}"
            ),
            f"gate_reasons={summary.get('gate_reasons', {})}",
            f"rationales={summary.get('rationales', {})}",
            f"reviewed_by_slice={summary.get('reviewed_by_slice', {})} entered_by_slice={summary.get('entered_by_slice', {})}",
            "",
        ]
        for record in records[: min(8, len(records))]:
            lines.append(
                (
                    f"market={record['market_id']} decision={record['decision']} "
                    f"direction={record['trade_direction']} "
                    f"model={record['model_probability']:.4f} market={record['market_probability']:.4f} "
                    f"edge={record['edge']:.4f} trust={record['probability_trust_score']:.4f} "
                    f"slice={record['strategy_slice']} marketability={record['marketability_score']:.4f} "
                    f"execution_feasibility={record['execution_feasibility_score']:.4f} final={record['final_score']:.4f} size={record['allowed_size']:.4f}"
                )
            )
        lines.append("")
        if summary.get("exits_count", 0):
            lines.append("Recent Exits")
            for exit_record in mtm.get("exits", []):
                lines.append(
                    f"  market={exit_record['market_id']} reason={exit_record['exit_reason']} pnl_estimate={exit_record['pnl_estimate']:.4f} captured_fraction={exit_record['captured_fraction_of_expected_repricing']:.4f}"
                )
            lines.append("")
        lines.append(PolymarketPaperTradingService.render_mtm(mtm).strip())
        return "\n".join(lines) + "\n"

    @classmethod
    def _format_entry_alert(cls, record: dict) -> str:
        size_label = f"{abs(record['allowed_size']):.4f}"
        slice_label = cls._slice_label(record["strategy_slice"])
        return "\n".join(
            [
                f"🟢 Entrada | {slice_label} | {record['trade_direction'].upper()}",
                f"{record['market_id']}",
                "",
                f"🎯 mkt {record['market_probability']:.3f} → model {record['model_probability']:.3f}",
                f"edge {record['edge']:.3f} | EV {record['expected_value']:.3f}",
                f"⚙️ exec {record['execution_feasibility_score']:.3f} | mkt {record['marketability_score']:.3f}",
                f"size {size_label}",
                f"⏱️ ventana {record['expected_repricing_window_seconds']:.0f}s",
                f"half-life {record['edge_half_life_estimate_seconds']:.0f}s",
                f"✅ gate {record['entry_gate_reason']}",
            ]
        )

    @classmethod
    def _format_exit_alert(cls, exit_record: dict) -> str:
        direction = str(exit_record.get("trade_direction", "")).upper() if exit_record.get("trade_direction") else "-"
        slice_label = cls._slice_label(exit_record.get("strategy_slice", ""))
        return "\n".join(
            [
                f"🔴 Salida | {slice_label} | {direction}",
                f"{exit_record['market_id']}",
                "",
                f"💸 PnL {exit_record['pnl_estimate']:+.2f}€",
                f"📊 cap {exit_record['captured_fraction_of_expected_repricing']:.3f}",
                f"🚪 {cls._human_exit_reason(exit_record['exit_reason'])}",
            ]
        )

    def _format_heartbeat(self, status: dict) -> str:
        equity = status.get("paper_equity", {})
        summary = status.get("validation_summary_by_slice", {})
        open_positions = status.get("validation_open_positions", [])
        long_count = sum(int(item.get("long_count", 0)) for item in summary.values())
        short_count = sum(int(item.get("short_count", 0)) for item in summary.values())
        total_trades = sum(int(item.get("entered_count", 0)) for item in summary.values())
        btc_label = self._slice_label("BTC_FAST")
        wth_label = self._slice_label("WEATHER")
        lines = [
            "📡 Heartbeat paper",
            "",
            "💰 Capital",
            f"inicial {equity.get('starting_bankroll', 0.0):.2f}€",
            f"equity {equity.get('equity', 0.0):.2f}€",
            f"PnL total {(equity.get('equity', 0.0) - equity.get('starting_bankroll', 0.0)):+.2f}€",
            f"realizado {equity.get('realized_pnl', 0.0):+.2f}€ | no realizado {equity.get('unrealized_pnl', 0.0):+.2f}€",
            "",
            "📈 Actividad",
            f"abiertas {len(open_positions)} | total trades {total_trades}",
            (
                f"{btc_label} {summary.get('BTC_FAST', {}).get('entered_count', 0)}"
                + (
                    f" | {wth_label} {summary.get('WEATHER', {}).get('entered_count', 0)}"
                    if not self._slice_is_empty(summary.get('WEATHER', {}))
                    else ""
                )
            ),
            f"long {long_count} / short {short_count}",
            "",
            "⚡ Calidad de entrada",
            f"{btc_label} rate {summary.get('BTC_FAST', {}).get('enter_rate', 0.0):.2f} | edge {summary.get('BTC_FAST', {}).get('avg_edge_at_entry', 0.0):.3f} | exec {summary.get('BTC_FAST', {}).get('avg_execution_feasibility', 0.0):.3f}",
            "",
        ]
        if not self._slice_is_empty(summary.get('WEATHER', {})):
            lines.insert(-1, f"{wth_label} rate {summary.get('WEATHER', {}).get('enter_rate', 0.0):.2f} | edge {summary.get('WEATHER', {}).get('avg_edge_at_entry', 0.0):.3f} | exec {summary.get('WEATHER', {}).get('avg_execution_feasibility', 0.0):.3f}")
        btc_ttff = self._format_optional_seconds(summary.get('BTC_FAST', {}).get('median_time_to_first_favorable_move_seconds'))
        wth_ttff = self._format_optional_seconds(summary.get('WEATHER', {}).get('median_time_to_first_favorable_move_seconds'))
        if btc_ttff != "-" or wth_ttff != "-":
            timing_lines = ["⏱️ Timing", f"{btc_label} ttff {btc_ttff}"]
            if not self._slice_is_empty(summary.get('WEATHER', {})) and wth_ttff != "-":
                timing_lines.append(f"{wth_label} ttff {wth_ttff}")
            timing_lines.append("")
            lines.extend(timing_lines)
        btc_cap = summary.get('BTC_FAST', {}).get('avg_captured_fraction', 0.0)
        btc_mfe = summary.get('BTC_FAST', {}).get('avg_mfe_probability_move', 0.0)
        btc_mae = summary.get('BTC_FAST', {}).get('avg_mae_probability_move', 0.0)
        wth_cap = summary.get('WEATHER', {}).get('avg_captured_fraction', 0.0)
        wth_mfe = summary.get('WEATHER', {}).get('avg_mfe_probability_move', 0.0)
        wth_mae = summary.get('WEATHER', {}).get('avg_mae_probability_move', 0.0)
        lines.extend(
            [
                "📊 Captura",
                f"{btc_label} cap {btc_cap:.3f} | MFE {btc_mfe:.3f} | MAE {btc_mae:.3f}",
            ]
        )
        if not self._slice_is_empty(summary.get('WEATHER', {})):
            lines.append(f"{wth_label} cap {wth_cap:.3f} | MFE {wth_mfe:.3f} | MAE {wth_mae:.3f}")
        if open_positions:
            position = open_positions[0]
            lines.extend(
                [
                    "",
                    "🧭 Posición activa",
                    f"{position['market_id']}",
                    f"{self._slice_label(position['strategy_slice'])} | {position['trade_direction'].upper()}",
                    f"entry {position['market_probability_at_entry']:.3f} → now {position['current_mark_probability']:.3f}",
                    f"move {position['current_move_vs_entry']:+.3f}",
                    f"edge {position['edge_at_entry']:.3f} | cap {position['captured_fraction_of_initial_edge_so_far']:.3f}",
                    f"MFE {position['mfe_probability_move']:.3f} | MAE {position['mae_probability_move']:.3f}",
                    f"ttff {self._format_optional_seconds(position.get('time_to_first_favorable_move_seconds'))} | hold {self._format_optional_seconds(position.get('holding_time_seconds'))}",
                    f"window {position['expected_repricing_window_seconds']:.0f}s | half-life {position['edge_half_life_estimate_seconds']:.0f}s",
                    f"exec {position['execution_feasibility_score_at_entry']:.3f}",
                ]
            )
        return "\n".join(lines)

    @staticmethod
    def _format_startup() -> str:
        return "🟢 Bot online\n\npaper mode activo\nuniverso: WEATHER + BTC_FAST"

    @staticmethod
    def _format_shutdown(reason: str) -> str:
        return f"⏹️ Bot detenido\n\nmotivo: {reason}"

    @staticmethod
    def _format_error_alert(kind: str, detail: str) -> str:
        return f"🔴 Error crítico\n\n{kind}\n{detail[:300]}"

    @classmethod
    def _format_no_opportunity(cls, summary: dict) -> str:
        return "\n".join(
            [
                "🟡 Sin entradas",
                "",
                f"reviewed {summary.get('markets_reviewed', 0)} | filtered {summary.get('filtered_non_target_universe', 0)}",
                f"por slice {summary.get('reviewed_by_slice', {})}",
                f"gate {summary.get('gate_reasons', {})}",
                f"rationale {summary.get('rationales', {})}",
            ]
        )

    @staticmethod
    def _format_optional_seconds(value: float | None) -> str:
        if value is None:
            return "-"
        return f"{value:.0f}s"

    @staticmethod
    def _slice_label(value: str) -> str:
        if value == "BTC_FAST":
            return "BTC"
        if value == "WEATHER":
            return "WTH"
        return value or "-"

    @staticmethod
    def _slice_is_empty(payload: dict) -> bool:
        if not payload:
            return True
        return (
            int(payload.get("reviewed_count", 0)) == 0
            and int(payload.get("entered_count", 0)) == 0
            and int(payload.get("long_count", 0)) == 0
            and int(payload.get("short_count", 0)) == 0
            and float(payload.get("avg_edge_at_entry", 0.0)) == 0.0
            and float(payload.get("avg_execution_feasibility", 0.0)) == 0.0
            and float(payload.get("avg_captured_fraction", 0.0)) == 0.0
            and float(payload.get("avg_mfe_probability_move", 0.0)) == 0.0
            and float(payload.get("avg_mae_probability_move", 0.0)) == 0.0
        )

    @staticmethod
    def _human_exit_reason(value: str) -> str:
        mapping = {
            "exit_timeout": "tiempo agotado",
            "exit_edge_decay": "edge degradado",
            "exit_spread_deterioration": "spread empeoró",
            "exit_repricing_captured": "repricing capturado",
            "exit_edge_reversed": "edge revertido",
        }
        return mapping.get(value, value.replace("_", " "))

    @staticmethod
    def _format_suggestions(suggestions: list[dict]) -> str:
        formatted = ["recalibration_suggestions"]
        for suggestion in suggestions[:5]:
            formatted.append(
                (
                    f"{suggestion['suggestion_type']} current={suggestion['current_value']} "
                    f"suggested={suggestion['suggested_value']} reason={suggestion['reason']}"
                )
            )
        return "\n".join(formatted)

    def _upsert_position_context(self, snapshot, decision) -> None:
        validation_ts = decision.timestamp.isoformat()
        self.paper_db.execute(
            """
            INSERT OR REPLACE INTO paper_position_context (
                market_id, strategy_slice, opened_at, entry_probability, model_probability, edge_at_entry,
                expected_repricing_window_seconds, expected_repricing_magnitude, edge_half_life_estimate_seconds,
                execution_feasibility_score_at_entry, marketability_score_at_entry, spread_at_entry, last_updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                decision.market_id,
                decision.strategy_slice,
                decision.timestamp.isoformat(),
                decision.market_probability,
                decision.model_probability,
                decision.edge,
                decision.expected_repricing_window_seconds,
                decision.expected_repricing_magnitude,
                decision.edge_half_life_estimate_seconds,
                decision.execution_feasibility_score,
                decision.marketability_score,
                float(snapshot.metadata.get("spread_estimate", 0.0)),
                validation_ts,
            ),
        )
        self.paper_db.execute(
            """
            INSERT OR REPLACE INTO paper_position_validation_metrics (
                market_id, strategy_slice, opened_at, edge_at_entry, market_probability_at_entry,
                model_probability_at_entry, execution_feasibility_score_at_entry, marketability_score_at_entry,
                mfe_probability_move, mae_probability_move, time_to_first_favorable_move_seconds, time_to_mfe_seconds,
                captured_fraction_of_initial_edge, holding_time_seconds, exit_reason, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                decision.market_id,
                decision.strategy_slice,
                validation_ts,
                decision.edge,
                decision.market_probability,
                decision.model_probability,
                decision.execution_feasibility_score,
                decision.marketability_score,
                0.0,
                0.0,
                None,
                None,
                0.0,
                None,
                "",
                validation_ts,
            ),
        )

    def _apply_exit_logic(self, snapshots_by_id: dict) -> list[dict]:
        contexts = self.paper_db.fetchall("SELECT * FROM paper_position_context ORDER BY opened_at DESC")
        exits: list[dict] = []
        now = datetime.now(timezone.utc)
        latest_states = {
            str(row["market_id"]): {
                "mark_probability": float(row["implied_probability"]),
                "spread_estimate": float(row["last_trade_probability"] or row["implied_probability"]) - float(row["implied_probability"]),
            }
            for row in self.paper_db.fetchall(
                """
                SELECT pms.market_id, pms.implied_probability, pms.last_trade_probability
                FROM paper_market_state pms
                JOIN (
                    SELECT market_id, MAX(id) AS max_id
                    FROM paper_market_state
                    GROUP BY market_id
                ) latest ON latest.market_id = pms.market_id AND latest.max_id = pms.id
                """
            )
        }
        for context in contexts:
            market_id = str(context["market_id"])
            snapshot = snapshots_by_id.get(market_id)
            state = (
                {
                    "mark_probability": float(snapshot.implied_probability),
                    "spread_estimate": float(snapshot.metadata.get("spread_estimate", 0.0)),
                }
                if snapshot is not None
                else latest_states.get(market_id)
            )
            if not state:
                continue
            direction = 1.0 if float(context["edge_at_entry"]) >= 0 else -1.0
            exit_assessment = self.repricing.assess_exit(
                position_context=dict(context),
                current_probability=state["mark_probability"],
                spread_estimate=abs(float(state["spread_estimate"])),
                reference_time=now,
            )
            self.paper_db.execute(
                """
                INSERT INTO paper_position_observations (
                    market_id, created_at, edge, mark_probability, spread_estimate, opportunity_age_seconds,
                    captured_fraction_of_expected_repricing
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    market_id,
                    now.isoformat(),
                    exit_assessment.edge_at_exit,
                    state["mark_probability"],
                    abs(float(state["spread_estimate"])),
                    exit_assessment.time_to_exit_seconds,
                    exit_assessment.captured_fraction_of_expected_repricing,
                ),
            )
            validation_metrics = self.paper_db.fetchone(
                "SELECT * FROM paper_position_validation_metrics WHERE market_id = ?",
                (market_id,),
            )
            if validation_metrics is not None:
                entry_probability = float(validation_metrics["market_probability_at_entry"])
                favorable_probability_move = direction * (float(state["mark_probability"]) - entry_probability)
                mfe_probability_move = max(float(validation_metrics["mfe_probability_move"]), favorable_probability_move)
                mae_probability_move = min(float(validation_metrics["mae_probability_move"]), favorable_probability_move)
                time_to_first_favorable = validation_metrics["time_to_first_favorable_move_seconds"]
                if time_to_first_favorable is None and favorable_probability_move > 0:
                    time_to_first_favorable = exit_assessment.time_to_exit_seconds
                time_to_mfe = validation_metrics["time_to_mfe_seconds"]
                if favorable_probability_move >= mfe_probability_move and favorable_probability_move > 0:
                    time_to_mfe = exit_assessment.time_to_exit_seconds
                initial_edge = max(abs(float(validation_metrics["edge_at_entry"])), 1e-9)
                captured_fraction = max(-3.0, min(3.0, favorable_probability_move / initial_edge))
                self.paper_db.execute(
                    """
                    UPDATE paper_position_validation_metrics
                    SET mfe_probability_move = ?,
                        mae_probability_move = ?,
                        time_to_first_favorable_move_seconds = ?,
                        time_to_mfe_seconds = ?,
                        captured_fraction_of_initial_edge = ?,
                        updated_at = ?
                    WHERE market_id = ?
                    """,
                    (
                        mfe_probability_move,
                        mae_probability_move,
                        time_to_first_favorable,
                        time_to_mfe,
                        captured_fraction,
                        now.isoformat(),
                        market_id,
                    ),
                )
            if not exit_assessment.should_exit:
                continue
            notional_row = self.paper_db.fetchone("SELECT * FROM positions WHERE market_id = ?", (market_id,))
            if not notional_row:
                continue
            notional = float(notional_row["notional"])
            entry_probability = float(notional_row["entry_probability"])
            pnl_estimate = notional * (state["mark_probability"] - entry_probability)
            self.execution.settle_position(
                market_id=market_id,
                pnl=pnl_estimate,
                resolved_probability=state["mark_probability"],
                resolved_at=now,
            )
            self.paper_db.execute(
                """
                INSERT INTO paper_position_exits (
                    market_id, strategy_slice, opened_at, exited_at, exit_reason, edge_at_entry, edge_at_exit,
                    edge_after_n_cycles, time_to_repricing_seconds, time_to_exit_seconds,
                    captured_fraction_of_expected_repricing, execution_feasibility_score_at_entry,
                    marketability_score_at_entry, pnl_estimate
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    market_id,
                    str(context["strategy_slice"]),
                    str(context["opened_at"]),
                    now.isoformat(),
                    exit_assessment.exit_reason,
                    float(context["edge_at_entry"]),
                    exit_assessment.edge_at_exit,
                    exit_assessment.edge_at_exit,
                    exit_assessment.time_to_repricing_seconds,
                    exit_assessment.time_to_exit_seconds,
                    exit_assessment.captured_fraction_of_expected_repricing,
                    float(context["execution_feasibility_score_at_entry"]),
                    float(context["marketability_score_at_entry"]),
                    pnl_estimate,
                ),
            )
            self.paper_db.execute(
                """
                UPDATE paper_position_validation_metrics
                SET closed_at = ?,
                    captured_fraction_of_initial_edge = ?,
                    holding_time_seconds = ?,
                    exit_reason = ?,
                    updated_at = ?
                WHERE market_id = ?
                """,
                (
                    now.isoformat(),
                    exit_assessment.captured_fraction_of_expected_repricing,
                    exit_assessment.time_to_exit_seconds,
                    exit_assessment.exit_reason,
                    now.isoformat(),
                    market_id,
                ),
            )
            self.paper_db.execute("DELETE FROM paper_position_context WHERE market_id = ?", (market_id,))
            exits.append(
                {
                    "market_id": market_id,
                    "strategy_slice": str(context["strategy_slice"]),
                    "trade_direction": "long" if float(context["edge_at_entry"]) >= 0 else "short",
                    "exit_reason": exit_assessment.exit_reason,
                    "pnl_estimate": pnl_estimate,
                    "captured_fraction_of_expected_repricing": exit_assessment.captured_fraction_of_expected_repricing,
                }
            )
        return exits
