from __future__ import annotations

from datetime import datetime, timezone

from prediction_market_bot.models.core import ExitAssessment, MarketSnapshot, RepricingAssessment, SignalEvaluation


class RepricingCaptureEngine:
    def __init__(self, settings: dict, mode: str = "paper") -> None:
        self.settings = settings
        self.mode = mode
        self.config = settings.get("repricing", {})
        self.weather = self.config.get("weather", {})
        self.btc_fast = self.config.get("btc_fast", {})
        self.enabled_slices = {str(value).upper() for value in self.config.get("enabled_strategy_slices", ["WEATHER", "BTC_FAST"])}

    def assess_entry(
        self,
        snapshot: MarketSnapshot,
        signal: SignalEvaluation,
        ev_net: float,
        edge: float,
        reference_time: datetime | None = None,
    ) -> RepricingAssessment:
        now = reference_time or datetime.now(timezone.utc)
        feature_data = snapshot.metadata.get("feature_vector", {})
        spread = float(snapshot.metadata.get("spread_estimate", 0.0))
        time_hours = float(feature_data.get("time_to_resolution_hours", 24.0))
        opportunity_age_seconds = max(0.0, (now - snapshot.timestamp).total_seconds())
        strategy_slice = self.strategy_slice(snapshot)
        marketability = self.marketability_score(snapshot)
        execution = self.execution_feasibility_score(
            snapshot,
            signal,
            edge,
            reference_time=now,
        )
        if strategy_slice == "WEATHER":
            expected_window = max(20.0 * 60.0, min(time_hours * 3600.0 * 0.40, 6.0 * 3600.0))
            expected_magnitude = max(0.008, min(0.090, abs(edge) * 0.90 + spread * 0.80))
            half_life = max(15.0 * 60.0, min(expected_window * 0.55, 2.0 * 3600.0))
            freshness_horizon = self._freshness_horizon_seconds(
                max_age_seconds=float(self.weather.get("max_opportunity_age_seconds", 4.0 * 3600.0)),
                edge_half_life_seconds=half_life,
                half_life_multiple=float(self.weather.get("freshness_half_life_multiple", 1.10)),
            )
            freshness = 1.0 - min(1.0, opportunity_age_seconds / max(freshness_horizon, 1.0))
            entry_gate_reason = self._weather_gate(snapshot, edge, ev_net, marketability, execution, freshness)
        elif strategy_slice == "BTC_FAST":
            expected_window = max(60.0, min(time_hours * 3600.0 * 0.15, 15.0 * 60.0))
            expected_magnitude = max(0.010, min(0.120, abs(edge) * 1.10 + spread * 0.35))
            half_life = max(45.0, min(expected_window * 0.50, 7.0 * 60.0))
            freshness_horizon = self._freshness_horizon_seconds(
                max_age_seconds=float(self.btc_fast.get("max_opportunity_age_seconds", 10.0 * 60.0)),
                edge_half_life_seconds=half_life,
                half_life_multiple=float(self.btc_fast.get("freshness_half_life_multiple", 0.85)),
            )
            freshness = 1.0 - min(1.0, opportunity_age_seconds / max(freshness_horizon, 1.0))
            entry_gate_reason = self._btc_fast_gate(snapshot, edge, ev_net, marketability, execution, freshness)
        else:
            expected_window = 0.0
            expected_magnitude = 0.0
            half_life = 0.0
            freshness = 0.0
            entry_gate_reason = "non_target_strategy_slice"
        tradable = strategy_slice in self.enabled_slices and entry_gate_reason == "repricing_checks_passed"
        return RepricingAssessment(
            strategy_slice=strategy_slice,
            target_slice=strategy_slice in self.enabled_slices,
            expected_repricing_window_seconds=expected_window,
            expected_repricing_magnitude=expected_magnitude,
            edge_half_life_estimate_seconds=half_life,
            execution_feasibility_score=execution,
            marketability_score=marketability,
            opportunity_age_seconds=opportunity_age_seconds,
            opportunity_freshness=max(0.0, min(1.0, freshness)),
            entry_gate_reason=entry_gate_reason,
            tradable=tradable,
        )

    def assess_exit(
        self,
        position_context: dict,
        current_probability: float,
        spread_estimate: float,
        reference_time: datetime,
    ) -> ExitAssessment:
        entry_probability = float(position_context["entry_probability"])
        edge_at_entry = float(position_context["edge_at_entry"])
        expected_magnitude = max(float(position_context["expected_repricing_magnitude"]), 1e-9)
        direction = 1.0 if edge_at_entry >= 0 else -1.0
        edge_at_exit = direction * (float(position_context["model_probability"]) - current_probability)
        time_to_exit = max(0.0, (reference_time - datetime.fromisoformat(str(position_context["opened_at"]))).total_seconds())
        favorable_move = direction * (current_probability - entry_probability)
        capture = max(0.0, min(3.0, favorable_move / expected_magnitude))
        time_to_repricing = time_to_exit if capture > 0.10 else 0.0

        if spread_estimate >= float(position_context["spread_at_entry"]) * float(self.config.get("spread_deterioration_exit_multiple", 1.75)):
            return ExitAssessment(True, "exit_spread_deterioration", edge_at_exit, capture, time_to_exit, time_to_repricing)
        if time_to_exit >= float(position_context["expected_repricing_window_seconds"]) * float(self.config.get("timeout_exit_fraction_of_window", 1.25)):
            return ExitAssessment(True, "exit_timeout", edge_at_exit, capture, time_to_exit, time_to_repricing)
        if edge_at_exit <= abs(edge_at_entry) * float(self.config.get("edge_decay_exit_fraction", 0.35)):
            return ExitAssessment(True, "exit_edge_decay", edge_at_exit, capture, time_to_exit, time_to_repricing)
        if capture >= float(self.config.get("capture_exit_fraction", 0.70)) and edge_at_exit <= float(self.config.get("post_capture_edge_floor", 0.01)):
            return ExitAssessment(True, "exit_repricing_captured", edge_at_exit, capture, time_to_exit, time_to_repricing)
        if edge_at_exit <= 0:
            return ExitAssessment(True, "exit_edge_reversed", edge_at_exit, capture, time_to_exit, time_to_repricing)
        return ExitAssessment(False, "", edge_at_exit, capture, time_to_exit, time_to_repricing)

    def strategy_slice(self, snapshot: MarketSnapshot) -> str:
        question = snapshot.question.lower()
        slug = str(snapshot.metadata.get("asset", "")).lower()
        feature_data = snapshot.metadata.get("feature_vector", {})
        time_hours = float(feature_data.get("time_to_resolution_hours", 24.0))
        if self._matches_keywords(question, slug, self.weather.get("keywords", [])):
            if time_hours <= float(self.weather.get("max_time_to_resolution_hours", 72.0)):
                return "WEATHER"
        if self._matches_keywords(question, slug, self.btc_fast.get("keywords", [])) and self._matches_keywords(question, slug, self.btc_fast.get("horizon_keywords", [])):
            if time_hours <= float(self.btc_fast.get("max_time_to_resolution_hours", 6.0)):
                return "BTC_FAST"
        return "IGNORE"

    def is_target_slice(self, strategy_slice: str) -> bool:
        return strategy_slice in self.enabled_slices

    def marketability_score(self, snapshot: MarketSnapshot) -> float:
        feature_data = snapshot.metadata.get("feature_vector", {})
        spread = float(snapshot.metadata.get("spread_estimate", 0.0))
        liquidity_score = float(feature_data.get("liquidity_score", 0.5))
        volatility_score = float(feature_data.get("volatility_score", 0.5))
        spread_score = max(0.0, 1.0 - min(1.0, spread / max(float(self.config.get("max_acceptable_spread", 0.12)), 0.001)))
        score = (0.40 * liquidity_score) + (0.35 * spread_score) + (0.25 * volatility_score)
        return max(0.0, min(1.0, score))

    def execution_feasibility_score(
        self,
        snapshot: MarketSnapshot,
        signal: SignalEvaluation,
        edge: float,
        reference_time: datetime | None = None,
    ) -> float:
        feature_data = snapshot.metadata.get("feature_vector", {})
        relative_volume = float(feature_data.get("relative_volume_20", 1.0))
        spread = float(snapshot.metadata.get("spread_estimate", 0.0))
        age_anchor = reference_time or datetime.now(timezone.utc)
        age_seconds = max(0.0, (age_anchor - snapshot.timestamp).total_seconds())
        age_penalty = min(0.42, age_seconds / 1500.0)
        spread_penalty = min(0.45, spread / 0.09)
        score = (
            (0.40 * self.marketability_score(snapshot))
            + (0.18 * min(1.0, abs(edge) / 0.08))
            + (0.18 * signal.confidence_score)
            + (0.15 * min(1.0, relative_volume / 2.0))
            + (0.09 * signal.probability_trust_score)
            - age_penalty
            - spread_penalty
        )
        return max(0.0, min(1.0, score))

    def _weather_gate(
        self,
        snapshot: MarketSnapshot,
        edge: float,
        ev_net: float,
        marketability: float,
        execution: float,
        freshness: float,
    ) -> str:
        if marketability < float(self.weather.get("min_marketability_score", 0.48)):
            return "low_marketability_weather"
        if execution < float(self.weather.get("min_execution_feasibility_score", 0.45)):
            return "low_execution_feasibility_weather"
        if freshness < float(self.weather.get("min_opportunity_freshness", 0.25)):
            return "stale_weather_opportunity"
        if abs(edge) < float(self.weather.get("min_edge", 0.015)):
            return "repricing_too_small_weather"
        if ev_net < float(self.weather.get("min_ev_net", 0.008)):
            return "ev_too_small_weather"
        return "repricing_checks_passed"

    def _btc_fast_gate(
        self,
        snapshot: MarketSnapshot,
        edge: float,
        ev_net: float,
        marketability: float,
        execution: float,
        freshness: float,
    ) -> str:
        min_marketability = float(self.btc_fast.get("min_marketability_score", 0.62))
        min_execution = float(self.btc_fast.get("min_execution_feasibility_score", 0.62))
        min_freshness = float(self.btc_fast.get("min_opportunity_freshness", 0.55))
        min_ev_net = float(self.btc_fast.get("min_ev_net", 0.010))
        if self.mode == "paper":
            min_marketability = float(self.btc_fast.get("paper_min_marketability_score", min_marketability))
            min_execution = float(self.btc_fast.get("paper_min_execution_feasibility_score", min_execution))
            min_freshness = float(self.btc_fast.get("paper_min_opportunity_freshness", min_freshness))
            min_ev_net = float(self.btc_fast.get("paper_min_ev_net", min_ev_net))
        if marketability < min_marketability:
            return "low_marketability_btc_fast"
        if execution < min_execution:
            return "low_execution_feasibility_btc_fast"
        if freshness < min_freshness:
            return "stale_btc_fast_opportunity"
        if abs(edge) < float(self.btc_fast.get("min_edge", 0.012)):
            return "repricing_too_small_btc_fast"
        if ev_net < min_ev_net:
            return "ev_too_small_btc_fast"
        return "repricing_checks_passed"

    @staticmethod
    def _matches_keywords(question: str, slug: str, keywords: list[str]) -> bool:
        haystack = f"{question} {slug}"
        return any(keyword.lower() in haystack for keyword in keywords)

    @staticmethod
    def _freshness_horizon_seconds(max_age_seconds: float, edge_half_life_seconds: float, half_life_multiple: float) -> float:
        if edge_half_life_seconds <= 0:
            return max_age_seconds
        return min(max_age_seconds, edge_half_life_seconds * half_life_multiple)
