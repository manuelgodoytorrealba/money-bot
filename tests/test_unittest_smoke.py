import os
import tempfile
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prediction_market_bot.adapters.market_data import MockMarketDataProvider
from prediction_market_bot.config import load_config
from prediction_market_bot.db import Database
from prediction_market_bot.services.ev import ExpectedValueGate
from prediction_market_bot.services.probability import ProbabilityRevisionEngine
from prediction_market_bot.services.recalibration import RecalibrationService
from prediction_market_bot.services.sizing import PositionSizingController


class PipelineSmokeTest(unittest.TestCase):
    def test_pipeline_and_recalibration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            os.environ["APP_CONFIG_PATH"] = "config/settings.example.yaml"
            os.environ["APP_DB_PATH"] = f"{tmp_dir}/test.db"
            config = load_config()
            db = Database(config.db_path)
            db.initialize()

            provider = MockMarketDataProvider()
            snapshot = provider.fetch()[0]
            probability = ProbabilityRevisionEngine(config.settings)
            ev_gate = ExpectedValueGate(config.settings)
            sizing = PositionSizingController(config.settings)

            signal = probability.evaluate(snapshot)
            _, ev_net, _ = ev_gate.compute(signal.model_probability, snapshot.implied_probability)
            size_fraction = sizing.compute_fraction(signal.model_probability, snapshot.implied_probability)

            self.assertGreater(signal.model_probability, 0.0)
            self.assertLess(signal.model_probability, 1.0)
            self.assertGreaterEqual(size_fraction, 0.0)
            self.assertLessEqual(size_fraction, config.settings["risk"]["max_trade_fraction"])
            self.assertGreater(ev_net, -0.5)

            now = snapshot.timestamp.isoformat()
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
            self.assertTrue(suggestions)


if __name__ == "__main__":
    unittest.main()
