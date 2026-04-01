from __future__ import annotations

from dataclasses import dataclass

from prediction_market_bot.services.latency_state import LatencySnapshot


@dataclass(slots=True)
class CrossMarketSignal:
    pair: str
    divergence_score: float
    lead_asset: str
    lag_asset: str


class CrossMarketSignalService:
    def evaluate(self, market_states: dict[str, LatencySnapshot]) -> list[CrossMarketSignal]:
        btc = market_states.get("BTC")
        eth = market_states.get("ETH")
        signals: list[CrossMarketSignal] = []
        if btc is not None and eth is not None:
            btc_move = btc.velocity_3s
            eth_move = eth.velocity_3s
            divergence = btc_move - eth_move
            if abs(divergence) > 0.0005:
                signals.append(
                    CrossMarketSignal(
                        pair="BTC_ETH",
                        divergence_score=abs(divergence),
                        lead_asset="BTC" if divergence > 0 else "ETH",
                        lag_asset="ETH" if divergence > 0 else "BTC",
                    )
                )
        return signals
