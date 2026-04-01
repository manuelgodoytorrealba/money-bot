from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prediction_market_bot.config import load_config
from prediction_market_bot.services.ev import ExpectedValueGate
from prediction_market_bot.services.probability import ProbabilityRevisionEngine
from prediction_market_bot.services.sizing import PositionSizingController
from prediction_market_bot.adapters.market_data import MockMarketDataProvider


def test_probability_ev_and_sizing_pipeline(monkeypatch):
    monkeypatch.setenv("APP_CONFIG_PATH", "config/settings.example.yaml")
    config = load_config()
    provider = MockMarketDataProvider()
    snapshot = provider.fetch()[0]
    probability = ProbabilityRevisionEngine(config.settings)
    ev_gate = ExpectedValueGate(config.settings)
    sizing = PositionSizingController(config.settings)

    signal = probability.evaluate(snapshot)
    _, ev_net, edge = ev_gate.compute(signal.model_probability, snapshot.implied_probability)
    size_fraction = sizing.compute_fraction(signal.model_probability, snapshot.implied_probability)

    assert 0.0 < signal.model_probability < 1.0
    assert edge > 0.0
    assert ev_net > -0.5
    assert 0.0 <= size_fraction <= config.settings["risk"]["max_trade_fraction"]
