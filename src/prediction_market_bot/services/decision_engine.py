from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone

from prediction_market_bot.logging_setup import JsonlAuditLogger
from prediction_market_bot.models.core import DecisionRecord, MarketSnapshot
from prediction_market_bot.models.enums import DecisionAction
from prediction_market_bot.services.correlation import CorrelatedMarketScanner
from prediction_market_bot.services.ev import ExpectedValueGate
from prediction_market_bot.services.execution import ExecutionRouter
from prediction_market_bot.services.opportunity import OpportunityManager
from prediction_market_bot.services.performance import PerformanceTracker
from prediction_market_bot.services.probability import ProbabilityRevisionEngine
from prediction_market_bot.services.repricing import RepricingCaptureEngine
from prediction_market_bot.services.risk import RiskGuardrails
from prediction_market_bot.services.sizing import PositionSizingController


class DecisionEngine:
    def __init__(
        self,
        probability: ProbabilityRevisionEngine,
        ev_gate: ExpectedValueGate,
        sizing: PositionSizingController,
        correlation: CorrelatedMarketScanner,
        risk: RiskGuardrails,
        execution: ExecutionRouter,
        performance: PerformanceTracker,
        opportunity_manager: OpportunityManager | None = None,
        audit: JsonlAuditLogger | None = None,
        repricing: RepricingCaptureEngine | None = None,
    ) -> None:
        self.probability = probability
        self.ev_gate = ev_gate
        self.sizing = sizing
        self.correlation = correlation
        self.risk = risk
        self.execution = execution
        self.performance = performance
        self.opportunity_manager = opportunity_manager
        self.audit = audit
        self.repricing = repricing

    def evaluate_snapshot(
        self,
        snapshot: MarketSnapshot,
        related_snapshots: list[MarketSnapshot],
        reference_time: datetime | None = None,
    ) -> tuple[DecisionRecord, object | None, object]:
        signal = self.probability.evaluate(snapshot)
        self.performance.record_signal(snapshot, signal)
        _, ev_net, edge = self.ev_gate.compute(
            signal.model_probability,
            snapshot.implied_probability,
            liquidity=snapshot.liquidity,
            spread_estimate=float(snapshot.metadata.get("spread_estimate", 0.0)),
        )
        trade_direction = "long" if edge >= 0 else "short"
        sizing_model_probability = signal.model_probability if trade_direction == "long" else 1.0 - signal.model_probability
        sizing_market_probability = snapshot.implied_probability if trade_direction == "long" else 1.0 - snapshot.implied_probability
        feature_data = snapshot.metadata.get("feature_vector", {})
        slice_quality_score = float(snapshot.metadata.get("slice_quality_score", 0.5))
        recent_calibration_error = float(snapshot.metadata.get("recent_calibration_error", 0.0))
        final_score = signal.final_score
        repricing = (
            self.repricing.assess_entry(snapshot, signal, ev_net, edge, reference_time)
            if self.repricing
            else None
        )
        opportunity = None
        if self.opportunity_manager:
            opportunity = self.opportunity_manager.assess(snapshot, signal)
            slice_quality_score = (slice_quality_score + self.opportunity_manager.slice_performance_score(opportunity.slice_key)) / 2
        suggested_fraction = 0.0
        action = DecisionAction.REJECT
        rationale = "ev_or_confidence_below_threshold"
        allowed_fraction = 0.0
        kl_value = 0.0
        bucket_mid_high_zone = 0.60 <= signal.model_probability < 0.80
        sufficient_bucket_history = signal.bucket_sample_size >= max(8, self.probability.calibration_min_samples // 8)
        bucket_problematic = (
            bucket_mid_high_zone
            and sufficient_bucket_history
            and signal.bucket_calibration_error >= self.probability.bucket_block_threshold
            and signal.bucket_trust_score < max(0.48, signal.bootstrap_trust_score - 0.03)
        )
        strong_local_context = (
            signal.slice_trust_score >= 0.62
            and signal.regime_trust_score >= 0.58
            and (opportunity.cluster_score if opportunity else 0.0) >= 0.68
        )

        if opportunity and opportunity.trailing_exit_triggered:
            rationale = opportunity.rationale
        elif opportunity and not opportunity.reentry_allowed:
            rationale = opportunity.rationale
        elif repricing and not repricing.target_slice:
            rationale = repricing.entry_gate_reason
        elif repricing and not repricing.tradable:
            rationale = repricing.entry_gate_reason
        elif (
            self.probability.bucket_is_untrusted(signal)
            and signal.probability_trust_score < 0.50
            and signal.bootstrap_trust_score < 0.58
            and not strong_local_context
        ):
            rationale = "blocked_untrusted_probability_bucket"
        elif self.ev_gate.passes(
            ev_net,
            signal.confidence_score,
            self.risk.risk["min_confidence_score"],
            regime=signal.regime,
            signal_quality_score=signal.signal_quality_score,
            slice_quality_score=slice_quality_score,
            liquidity=snapshot.liquidity,
        ) and final_score >= 0.52:
            suggested_fraction = self.sizing.compute_fraction(
                sizing_model_probability,
                sizing_market_probability,
                confidence_score=signal.confidence_score,
                regime=signal.regime,
                signal_quality_score=signal.signal_quality_score,
                slice_quality_score=slice_quality_score,
                recent_calibration_error=recent_calibration_error,
                active_drawdown_fraction=self.risk.current_daily_drawdown_fraction(reference_time),
                probability_trust_score=signal.probability_trust_score,
            )
            suggested_fraction *= max(0.35, min(1.25, 0.55 + final_score))
            if repricing:
                suggested_fraction *= max(
                    0.20,
                    min(
                        1.20,
                        (0.55 + (0.45 * repricing.execution_feasibility_score))
                        * (0.55 + (0.45 * repricing.marketability_score))
                        * (0.50 + (0.50 * repricing.opportunity_freshness)),
                    ),
                )
            if opportunity:
                suggested_fraction *= opportunity.scale_factor * opportunity.reduce_factor
                if (
                    (signal.probability_trust_score < 0.58 or signal.trust_tier == "low")
                    and (sufficient_bucket_history or signal.bootstrap_trust_score < 0.58)
                    and not strong_local_context
                ):
                    suggested_fraction *= 0.55
                if signal.regime_trust_score < 0.50:
                    suggested_fraction *= 0.70
                if (
                    opportunity.scale_factor > 1.0
                    and signal.probability_trust_score < 0.68
                    and (sufficient_bucket_history or signal.bootstrap_trust_score < 0.60)
                ):
                    suggested_fraction *= 0.70
                if bucket_problematic and not strong_local_context:
                    suggested_fraction *= 0.35
                elif bucket_problematic and strong_local_context:
                    suggested_fraction *= 0.65
            kl_value = self.correlation.scan(snapshot, related_snapshots)
            risk_decision = self.risk.evaluate(
                snapshot.market_type,
                suggested_fraction,
                kl_value,
                reference_time=reference_time,
            )
            action = risk_decision.action
            rationale = opportunity.rationale if opportunity and opportunity.rationale != "opportunity_normal" else risk_decision.rationale
            allowed_fraction = risk_decision.allowed_size_fraction
            if trade_direction == "short":
                suggested_fraction = -abs(suggested_fraction)
                allowed_fraction = -abs(allowed_fraction)
            if (
                opportunity
                and opportunity.scale_factor > 1.0
                and action == DecisionAction.ENTER
                and (
                    signal.probability_trust_score >= 0.68
                    or (
                        signal.bootstrap_trust_score >= 0.60
                        and not sufficient_bucket_history
                    )
                )
                and signal.regime_trust_score >= 0.55
                and signal.bucket_trust_score >= 0.55
                and not bucket_problematic
            ):
                action = DecisionAction.SCALE_IN
        elif ev_net > 0 and final_score < 0.52:
            rationale = "final_score_below_threshold"

        decision = DecisionRecord(
            market_id=snapshot.market_id,
            action=action,
            rationale=rationale,
            model_probability=signal.model_probability,
            market_probability=snapshot.implied_probability,
            expected_value=ev_net,
            edge=edge,
            suggested_size_fraction=suggested_fraction,
            allowed_size_fraction=allowed_fraction,
            related_kl_divergence=kl_value,
            timestamp=reference_time or datetime.now(timezone.utc),
            opportunity_id=opportunity.opportunity_id if opportunity else "",
            persistence_score=opportunity.persistence_score if opportunity else 0.0,
            signal_consistency_score=opportunity.signal_consistency_score if opportunity else 0.0,
            regime_confidence=opportunity.regime_confidence if opportunity else 0.0,
            edge_persistence_score=opportunity.edge_persistence_score if opportunity else 0.0,
            cluster_score=opportunity.cluster_score if opportunity else 0.0,
            scale_factor=opportunity.scale_factor if opportunity else 1.0,
            trailing_exit_triggered=opportunity.trailing_exit_triggered if opportunity else False,
            probability_trust_score=signal.probability_trust_score,
            trust_tier=signal.trust_tier,
            final_score=final_score,
            trade_direction=trade_direction,
            strategy_slice=repricing.strategy_slice if repricing else "IGNORE",
            expected_repricing_window_seconds=repricing.expected_repricing_window_seconds if repricing else 0.0,
            expected_repricing_magnitude=repricing.expected_repricing_magnitude if repricing else 0.0,
            edge_half_life_estimate_seconds=repricing.edge_half_life_estimate_seconds if repricing else 0.0,
            execution_feasibility_score=repricing.execution_feasibility_score if repricing else 0.0,
            marketability_score=repricing.marketability_score if repricing else 0.0,
            opportunity_age_seconds=repricing.opportunity_age_seconds if repricing else 0.0,
            opportunity_freshness=repricing.opportunity_freshness if repricing else 0.0,
            entry_gate_reason=repricing.entry_gate_reason if repricing else "",
        )
        self.performance.record_decision(decision)
        order = None
        if action in {DecisionAction.ENTER, DecisionAction.REDUCE, DecisionAction.SCALE_IN}:
            order = self.execution.route(decision, execution_timestamp=reference_time)
            if opportunity and self.opportunity_manager:
                self.opportunity_manager.register_entry(
                    opportunity.slice_key,
                    decision.model_probability,
                    signal.confidence_score,
                )
        if self.audit:
            self.audit.write(
                "decision",
                {
                    "decision": asdict(decision),
                    "order": asdict(order) if order else None,
                    "signal": asdict(signal),
                    "opportunity": asdict(opportunity) if opportunity else None,
                },
            )
        return decision, order, signal
