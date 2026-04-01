from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json

from prediction_market_bot.db import Database


class ReportingService:
    def __init__(self, db: Database) -> None:
        self.db = db
        self.reports_dir = Path("reports")
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def generate_daily_report(self) -> dict:
        day = datetime.now(timezone.utc).date().isoformat()
        decisions = self.db.fetchall(
            "SELECT * FROM decisions WHERE substr(created_at, 1, 10) = ?",
            (day,),
        )
        orders = self.db.fetchall(
            "SELECT * FROM orders WHERE substr(created_at, 1, 10) = ?",
            (day,),
        )
        fills = self.db.fetchall(
            "SELECT * FROM fills WHERE substr(created_at, 1, 10) = ?",
            (day,),
        )
        positions = self.db.fetchall("SELECT * FROM positions ORDER BY opened_at DESC")
        latest_marks = self.db.fetchall(
            """
            SELECT ppm.unrealized_pnl
            FROM paper_position_marks ppm
            JOIN (
                SELECT market_id, MAX(id) AS max_id
                FROM paper_position_marks
                GROUP BY market_id
            ) latest ON latest.market_id = ppm.market_id AND latest.max_id = ppm.id
            """
        )
        pnl = sum(float(row["pnl"]) for row in fills)
        report = {
            "date": day,
            "decisions": len(decisions),
            "orders": len(orders),
            "realized_pnl": pnl,
            "open_positions": len(positions),
            "unrealized_pnl": sum(float(row["unrealized_pnl"]) for row in latest_marks),
        }
        target = self.reports_dir / f"daily_{day}.json"
        target.write_text(json.dumps(report, indent=2))
        return report
