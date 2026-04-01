from __future__ import annotations

import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prediction_market_bot.services.diagnostics import analyze_latency_performance


class TestDiagnostics(unittest.TestCase):
    def test_no_trades_reports_no_opportunities(self) -> None:
        diagnosis = analyze_latency_performance({"total_trades": 0})
        self.assertEqual(diagnosis["status"], "neutral")
        self.assertIn("contexto explotable", diagnosis["primary_reason"])
        self.assertEqual(diagnosis["confidence"], 1.0)

    def test_timeout_negative_case_reports_clear_reasons(self) -> None:
        diagnosis = analyze_latency_performance(
            {
                "total_trades": 6,
                "timeout_rate": 1.0,
                "avg_net_pnl": -0.0038,
                "avg_edge_capture_ratio": -0.0239,
                "avg_edge_survival_time_ms": 2628346.0,
                "event_trades": 6,
                "event_avg_pnl": -0.0038,
            }
        )
        self.assertEqual(diagnosis["status"], "losing")
        self.assertEqual(diagnosis["primary_reason"], "El precio no converge antes del timeout")
        self.assertIn("El edge no es capturable tras costes", diagnosis["secondary_reasons"])
        self.assertIn("Los mercados EVENT_DRIVEN no son explotables en este contexto", diagnosis["secondary_reasons"])
        self.assertGreaterEqual(diagnosis["confidence"], 0.9)

    def test_zero_trades_reports_market_without_activity(self) -> None:
        diagnosis = analyze_latency_performance({"total_trades": 0})
        self.assertEqual(diagnosis["primary_reason"], "No hay activos con contexto explotable")

    def test_zero_velocity_reports_selected_asset_without_movement(self) -> None:
        diagnosis = analyze_latency_performance(
            {
                "total_trades": 1,
                "avg_velocity_entry": 0.0,
            }
        )
        self.assertIn("activo seleccionado no tiene movimiento", diagnosis["secondary_reasons"][0])


if __name__ == "__main__":
    unittest.main()
