from datetime import datetime, timezone
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prediction_market_bot.config import load_config
from prediction_market_bot.db import Database
from prediction_market_bot.services.recalibration import RecalibrationService


def test_recalibration_generates_safe_suggestions(tmp_path, monkeypatch):
    monkeypatch.setenv("APP_CONFIG_PATH", "config/settings.example.yaml")
    monkeypatch.setenv("APP_DB_PATH", str(tmp_path / "test.db"))
    config = load_config()
    db = Database(config.db_path)
    db.initialize()

    now = datetime.now(timezone.utc).isoformat()
    for idx in range(config.settings["learning"]["recalibration_min_samples"]):
        market_id = f"mkt-{idx}"
        db.execute(
            """
            INSERT INTO market_snapshots (
                market_id, question, market_type, implied_probability, liquidity, snapshot_ts, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (market_id, "q", "election", 0.5, 1000, now, "{}"),
        )
        db.execute(
            """
            INSERT INTO signals (market_id, prior_probability, model_probability, confidence_score, evidence_trace_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (market_id, 0.52, 0.53, 0.65, "[]", now),
        )
        db.execute(
            """
            INSERT INTO decisions (
                market_id, action, rationale, model_probability, market_probability, expected_value, edge,
                suggested_size_fraction, allowed_size_fraction, related_kl_divergence, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (market_id, "enter", "test", 0.53, 0.5, 0.005, 0.03, 0.019, 0.019, 0.0, now),
        )

    service = RecalibrationService(config.settings, db)
    suggestions = service.generate_suggestions()

    assert suggestions
    assert any(item["suggestion_type"] == "min_ev_threshold" for item in suggestions)
