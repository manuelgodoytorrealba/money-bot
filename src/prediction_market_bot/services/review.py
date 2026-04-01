from __future__ import annotations

import tempfile
from pathlib import Path
from statistics import mean
from collections import Counter

from prediction_market_bot.db import Database
from prediction_market_bot.models.core import MarketSnapshot
from prediction_market_bot.models.enums import AppMode, DecisionAction
from prediction_market_bot.services.correlation import CorrelatedMarketScanner
from prediction_market_bot.services.decision_engine import DecisionEngine
from prediction_market_bot.services.ev import ExpectedValueGate
from prediction_market_bot.services.execution import ExecutionRouter
from prediction_market_bot.services.opportunity import OpportunityManager
from prediction_market_bot.services.performance import PerformanceTracker
from prediction_market_bot.services.probability import ProbabilityRevisionEngine
from prediction_market_bot.services.repricing import RepricingCaptureEngine
from prediction_market_bot.services.risk import RiskGuardrails
from prediction_market_bot.services.sizing import PositionSizingController


def probability_bucket(probability: float) -> str:
    lower = int(probability * 10) / 10
    upper = lower + 0.1
    return f"{lower:.1f}-{upper:.1f}"


class ManualReviewService:
    def __init__(self, settings: dict, trust_db: Database | None = None) -> None:
        self.settings = settings
        self.trust_db = trust_db

    def review_snapshots(
        self,
        snapshots: list[MarketSnapshot],
        entered_only: bool = False,
        persist_orders: bool = False,
        paper_db: Database | None = None,
    ) -> dict:
        own_db = False
        if paper_db is None:
            temp_path = Path(tempfile.mkdtemp()) / "manual_review.db"
            paper_db = Database(temp_path)
            paper_db.initialize()
            own_db = True
        probability = ProbabilityRevisionEngine(self.settings, db=self.trust_db)
        ev_gate = ExpectedValueGate(self.settings)
        sizing = PositionSizingController(self.settings)
        correlation = CorrelatedMarketScanner(self.settings)
        risk = RiskGuardrails(self.settings, paper_db)
        execution = ExecutionRouter(AppMode.PAPER, self.settings, paper_db)
        performance = PerformanceTracker(paper_db, self.settings)
        opportunity_manager = OpportunityManager(self.settings)
        repricing = RepricingCaptureEngine(self.settings, mode=AppMode.PAPER.value)
        decision_engine = DecisionEngine(
            probability=probability,
            ev_gate=ev_gate,
            sizing=sizing,
            correlation=correlation,
            risk=risk,
            execution=execution,
            performance=performance,
            opportunity_manager=opportunity_manager,
            repricing=repricing,
        )
        records: list[dict] = []
        filtered_non_target_universe = 0
        gate_reasons: Counter[str] = Counter()
        rationales: Counter[str] = Counter()
        reviewed_by_slice: Counter[str] = Counter()
        entered_by_slice: Counter[str] = Counter()
        by_id = {snapshot.market_id: snapshot for snapshot in snapshots}
        for snapshot in snapshots:
            strategy_slice = repricing.strategy_slice(snapshot)
            if not repricing.is_target_slice(strategy_slice):
                filtered_non_target_universe += 1
                records.append(
                    {
                        "market_id": snapshot.market_id,
                        "opportunity_id": "-",
                        "question": snapshot.question,
                        "asset": str(snapshot.metadata.get("asset", "n/a")),
                        "timeframe": str(snapshot.metadata.get("timeframe", "n/a")),
                        "regime": "n/a",
                        "raw_probability": None,
                        "model_probability": None,
                        "market_probability": snapshot.implied_probability,
                        "expected_value": None,
                        "edge": None,
                        "confidence_score": None,
                        "probability_trust_score": None,
                        "walkforward_trust_score": None,
                        "bootstrap_trust_score": None,
                        "trust_tier": "n/a",
                        "liquidity_score": None,
                        "volatility_score": None,
                        "final_score": None,
                        "bucket": "n/a",
                        "bucket_calibration_error": None,
                        "slice_calibration_error": None,
                        "regime_calibration_error": None,
                        "decision": "discarded",
                        "rationale": "out_of_universe",
                        "suggested_size": None,
                        "allowed_size": None,
                        "scale_in_status": "n/a",
                        "strategy_slice": strategy_slice,
                        "expected_repricing_window_seconds": None,
                        "expected_repricing_magnitude": None,
                        "edge_half_life_estimate_seconds": None,
                        "execution_feasibility_score": None,
                        "marketability_score": None,
                        "opportunity_age_seconds": None,
                        "opportunity_freshness": None,
                        "entry_gate_reason": "out_of_universe",
                        "entered": False,
                        "out_of_universe": True,
                    }
                )
                continue
            related = [by_id[market_id] for market_id in snapshot.related_market_ids if market_id in by_id]
            decision, order, signal = decision_engine.evaluate_snapshot(
                snapshot,
                related,
                reference_time=snapshot.timestamp,
            )
            if order is None and not persist_orders:
                paper_db.execute("DELETE FROM positions WHERE market_id = ?", (decision.market_id,))
            if entered_only and decision.action == DecisionAction.REJECT:
                continue
            scale_allowed = decision.action == DecisionAction.SCALE_IN
            scale_requested = decision.scale_factor > 1.0
            gate_reasons[decision.entry_gate_reason or "unknown"] += 1
            rationales[decision.rationale or "unknown"] += 1
            reviewed_by_slice[decision.strategy_slice] += 1
            if order is not None:
                entered_by_slice[decision.strategy_slice] += 1
            records.append(
                {
                    "market_id": snapshot.market_id,
                    "opportunity_id": decision.opportunity_id or "-",
                    "question": snapshot.question,
                    "asset": str(snapshot.metadata.get("asset", "n/a")),
                    "timeframe": str(snapshot.metadata.get("timeframe", "n/a")),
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
                    "strategy_slice": decision.strategy_slice,
                    "expected_repricing_window_seconds": decision.expected_repricing_window_seconds,
                    "expected_repricing_magnitude": decision.expected_repricing_magnitude,
                    "edge_half_life_estimate_seconds": decision.edge_half_life_estimate_seconds,
                    "execution_feasibility_score": decision.execution_feasibility_score,
                    "marketability_score": decision.marketability_score,
                    "opportunity_age_seconds": decision.opportunity_age_seconds,
                    "opportunity_freshness": decision.opportunity_freshness,
                    "entry_gate_reason": decision.entry_gate_reason,
                    "entered": order is not None,
                    "out_of_universe": False,
                }
            )
        summary = {
            "reviewed_count": sum(1 for record in records if not record["out_of_universe"]),
            "entered_count": sum(1 for record in records if not record["out_of_universe"] and record["entered"]),
            "rejected_count": sum(1 for record in records if not record["out_of_universe"] and record["decision"] == DecisionAction.REJECT.value),
            "filtered_non_target_universe": filtered_non_target_universe,
            "gate_reasons": dict(gate_reasons.most_common()),
            "rationales": dict(rationales.most_common()),
            "reviewed_by_slice": dict(reviewed_by_slice),
            "entered_by_slice": dict(entered_by_slice),
            "avg_probability_trust_score": mean(
                record["probability_trust_score"]
                for record in records
                if not record["out_of_universe"] and record["probability_trust_score"] is not None
            ) if any(not record["out_of_universe"] and record["probability_trust_score"] is not None for record in records) else 0.0,
        }
        rendered = self.render(records, summary)
        if own_db:
            paper_db.close()
        return {"summary": summary, "records": records, "rendered": rendered}

    @staticmethod
    def render(records: list[dict], summary: dict) -> str:
        lines = [
            "Manual Review Summary",
            (
                f"reviewed={summary['reviewed_count']} entered={summary['entered_count']} "
                f"rejected={summary['rejected_count']} filtered_non_target_universe={summary['filtered_non_target_universe']} "
                f"avg_trust={summary['avg_probability_trust_score']:.4f}"
            ),
            f"gate_reasons={summary.get('gate_reasons', {})}",
            f"rationales={summary.get('rationales', {})}",
            f"reviewed_by_slice={summary.get('reviewed_by_slice', {})} entered_by_slice={summary.get('entered_by_slice', {})}",
            "",
        ]
        for index, record in enumerate(records, start=1):
            if record["out_of_universe"]:
                lines.extend(
                    [
                        f"[{index}] market={record['market_id']} opportunity_id={record['opportunity_id']}",
                        f"  asset={record['asset']} timeframe={record['timeframe']} strategy_slice={record['strategy_slice']}",
                        "  decision=discarded rationale=out_of_universe entry_gate_reason=out_of_universe",
                        "",
                    ]
                )
                continue
            lines.extend(
                [
                    f"[{index}] market={record['market_id']} opportunity_id={record['opportunity_id']}",
                        f"  asset={record['asset']} timeframe={record['timeframe']} regime={record['regime']} bucket={record['bucket']}",
                    f"  direction={record['trade_direction']} raw_probability={record['raw_probability']:.4f} model_probability={record['model_probability']:.4f} market_probability={record['market_probability']:.4f}",
                    f"  ev_net={record['expected_value']:.4f} edge={record['edge']:.4f} confidence_score={record['confidence_score']:.4f}",
                    f"  probability_trust_score={record['probability_trust_score']:.4f} walkforward_trust_score={record['walkforward_trust_score']:.4f} bootstrap_trust_score={record['bootstrap_trust_score']:.4f} trust_tier={record['trust_tier']}",
                    f"  liquidity_score={record['liquidity_score']:.4f} volatility_score={record['volatility_score']:.4f} final_score={record['final_score']:.4f}",
                    (
                        f"  strategy_slice={record['strategy_slice']} marketability_score={record['marketability_score']:.4f} "
                        f"execution_feasibility_score={record['execution_feasibility_score']:.4f} opportunity_freshness={record['opportunity_freshness']:.4f}"
                    ),
                    (
                        f"  expected_repricing_window_seconds={record['expected_repricing_window_seconds']:.1f} "
                        f"expected_repricing_magnitude={record['expected_repricing_magnitude']:.4f} "
                        f"edge_half_life_estimate_seconds={record['edge_half_life_estimate_seconds']:.1f}"
                    ),
                    f"  bucket_calibration_error={record['bucket_calibration_error']:.4f} slice_calibration_error={record['slice_calibration_error']:.4f} regime_calibration_error={record['regime_calibration_error']:.4f}",
                    f"  decision={record['decision']} rationale={record['rationale']} entry_gate_reason={record['entry_gate_reason']}",
                    f"  suggested_size={record['suggested_size']:.4f} allowed_size={record['allowed_size']:.4f} scale_in={record['scale_in_status']}",
                    "",
                ]
            )
        return "\n".join(lines).strip() + "\n"


def render_source_diagnostics(
    data_source: str,
    raw_markets_loaded: int,
    markets_fetched: int,
    markets_filtered_out: int,
    filtered_reasons: dict[str, int],
    candidate_by_slice: dict[str, int] | None = None,
    surviving_by_slice: dict[str, int] | None = None,
    errors: list[str] | None = None,
) -> str:
    lines = [
        f"data_source={data_source}",
        f"candidate_markets_fetched={raw_markets_loaded}",
        f"markets_fetched={markets_fetched}",
        f"markets_filtered_out={markets_filtered_out}",
    ]
    if candidate_by_slice is not None:
        lines.append(f"candidate_by_slice={candidate_by_slice}")
    if surviving_by_slice is not None:
        lines.append(f"slice_candidates_surviving_first_pass={surviving_by_slice}")
    for reason, count in sorted(filtered_reasons.items()):
        lines.append(f"{reason}={count}")
    for error in errors or []:
        lines.append(f"provider_error_detail={error}")
    return "\n".join(lines) + "\n"
