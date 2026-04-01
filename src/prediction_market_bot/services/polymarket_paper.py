from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone

from prediction_market_bot.adapters.polymarket import PolymarketPaperMarketDataProvider
from prediction_market_bot.db import Database
from prediction_market_bot.models.enums import AppMode, DecisionAction
from prediction_market_bot.services.correlation import CorrelatedMarketScanner
from prediction_market_bot.services.decision_engine import DecisionEngine
from prediction_market_bot.services.ev import ExpectedValueGate
from prediction_market_bot.services.execution import ExecutionRouter
from prediction_market_bot.services.ingestion import MarketStateIngestionService
from prediction_market_bot.services.opportunity import OpportunityManager
from prediction_market_bot.services.performance import PerformanceTracker
from prediction_market_bot.services.probability import ProbabilityRevisionEngine
from prediction_market_bot.services.review import ManualReviewService, render_source_diagnostics
from prediction_market_bot.services.risk import RiskGuardrails
from prediction_market_bot.services.sizing import PositionSizingController


class PolymarketPaperTradingService:
    def __init__(self, settings: dict, paper_db: Database, trust_db: Database | None = None) -> None:
        self.settings = settings
        self.paper_db = paper_db
        self.trust_db = trust_db
        self.ingestion = MarketStateIngestionService(paper_db)
        self.provider = PolymarketPaperMarketDataProvider(settings)
        self.review = ManualReviewService(settings, trust_db=trust_db)

    def run_cycle(
        self,
        limit: int | None = None,
        snapshot_file: str | None = None,
        entered_only: bool = False,
        use_sample: bool = False,
    ) -> dict:
        provider = (
            PolymarketPaperMarketDataProvider(self.settings, snapshot_file=snapshot_file, use_sample=use_sample)
            if snapshot_file or use_sample
            else self.provider
        )
        snapshots = provider.fetch(limit=limit)
        self.ingestion.record(snapshots)
        self.persist_market_state(self.paper_db, snapshots)
        review = self.review.review_snapshots(
            snapshots,
            entered_only=entered_only,
            persist_orders=True,
            paper_db=self.paper_db,
        )
        mtm = self.mark_to_market(self.paper_db, {snapshot.market_id: snapshot for snapshot in snapshots})
        return {
            "markets_reviewed": len(snapshots),
            "entered_count": review["summary"]["entered_count"],
            "rejected_count": review["summary"]["rejected_count"],
            "positions_count": len(mtm["positions"]),
            "unrealized_pnl": mtm["unrealized_pnl"],
            "records": review["records"],
            "rendered": (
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
                + review["rendered"]
                + "\n"
                + self.render_mtm(mtm)
            ),
        }

    @staticmethod
    def persist_market_state(paper_db: Database, snapshots: list) -> None:
        for snapshot in snapshots:
            paper_db.execute(
                """
                INSERT INTO paper_market_state (
                    market_id, question, market_type, venue, status, end_date, yes_token_id, no_token_id,
                    implied_probability, last_trade_probability, liquidity, volume, snapshot_ts, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snapshot.market_id,
                    snapshot.question,
                    snapshot.market_type,
                    "polymarket",
                    str(snapshot.metadata.get("venue_status", "active")),
                    str(snapshot.metadata.get("raw_payload", {}).get("endDate") or ""),
                    str(snapshot.metadata.get("yes_token_id", "")),
                    str(snapshot.metadata.get("no_token_id", "")),
                    snapshot.implied_probability,
                    float(snapshot.metadata.get("last_trade_probability") or snapshot.implied_probability),
                    snapshot.liquidity,
                    float(snapshot.metadata.get("raw_payload", {}).get("volume") or 0.0),
                    snapshot.timestamp.isoformat(),
                    json.dumps(asdict(snapshot), default=str),
                ),
            )

    @staticmethod
    def mark_to_market(paper_db: Database, snapshots_by_id: dict) -> dict:
        positions = paper_db.fetchall("SELECT * FROM positions ORDER BY opened_at DESC")
        latest_states = {
            str(row["market_id"]): float(row["implied_probability"])
            for row in paper_db.fetchall(
                """
                SELECT pms.market_id, pms.implied_probability
                FROM paper_market_state pms
                JOIN (
                    SELECT market_id, MAX(id) AS max_id
                    FROM paper_market_state
                    GROUP BY market_id
                ) latest ON latest.market_id = pms.market_id AND latest.max_id = pms.id
                """
            )
        }
        records: list[dict] = []
        unrealized_total = 0.0
        now = datetime.now(timezone.utc).isoformat()
        for row in positions:
            snapshot = snapshots_by_id.get(row["market_id"])
            if not snapshot and row["market_id"] not in latest_states:
                continue
            entry_probability = float(row["entry_probability"])
            notional = float(row["notional"])
            mark_probability = (
                float(snapshot.implied_probability)
                if snapshot is not None
                else float(latest_states[str(row["market_id"])])
            )
            unrealized_pnl = notional * (mark_probability - entry_probability)
            unrealized_total += unrealized_pnl
            paper_db.execute(
                """
                INSERT INTO paper_position_marks (market_id, mark_probability, unrealized_pnl, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (row["market_id"], mark_probability, unrealized_pnl, now),
            )
            records.append(
                {
                    "market_id": row["market_id"],
                    "trade_direction": "long" if notional >= 0 else "short",
                    "entry_probability": entry_probability,
                    "mark_probability": mark_probability,
                    "notional": notional,
                    "unrealized_pnl": unrealized_pnl,
                    "mark_source": "current_cycle_snapshot" if snapshot is not None else "latest_db_state",
                }
            )
        return {"positions": records, "unrealized_pnl": unrealized_total}

    @staticmethod
    def render_mtm(mtm: dict) -> str:
        lines = [
            "Paper MTM",
            f"positions={len(mtm['positions'])} unrealized_pnl={mtm['unrealized_pnl']:.4f}",
        ]
        for record in mtm["positions"]:
            lines.append(
                f"  market={record['market_id']} entry={record['entry_probability']:.4f} mark={record['mark_probability']:.4f} notional={record['notional']:.2f} unrealized_pnl={record['unrealized_pnl']:.4f} source={record.get('mark_source', 'unknown')}"
            )
        return "\n".join(lines) + "\n"
