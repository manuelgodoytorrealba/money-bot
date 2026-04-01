from __future__ import annotations

import json

from prediction_market_bot.adapters.telegram import TelegramClient
from prediction_market_bot.models.enums import AppMode, SystemStatus
from prediction_market_bot.services.performance import PerformanceTracker
from prediction_market_bot.services.risk import RiskGuardrails


class TelegramCommandService:
    def __init__(
        self,
        telegram: TelegramClient,
        performance: PerformanceTracker,
        risk: RiskGuardrails,
        mode: AppMode,
    ) -> None:
        self.telegram = telegram
        self.performance = performance
        self.risk = risk
        self.mode = mode

    def poll(self) -> None:
        for command in self.telegram.fetch_commands():
            response = self.handle(command.text.strip())
            if response:
                self.telegram.send_message(response)

    def handle(self, command: str) -> str:
        if command == "/status":
            return json.dumps(self.performance.summarize_status(), indent=2)
        if command == "/pause":
            self.risk.set_status(SystemStatus.PAUSED)
            return "system_status=paused"
        if command == "/resume":
            self.risk.set_status(SystemStatus.RUNNING)
            return "system_status=running"
        if command == "/mode":
            return f"mode={self.mode.value}"
        if command == "/positions":
            return json.dumps(self.performance.summarize_status()["open_positions"], indent=2)
        if command == "/risk":
            return (
                f"status={self.risk.status.value} "
                f"exposure={self.risk.current_exposure_fraction():.4f} "
                f"daily_dd={self.risk.current_daily_drawdown_fraction():.4f} "
                f"weekly_dd={self.risk.current_weekly_drawdown_fraction():.4f}"
            )
        if command == "/pnl":
            return (
                f"daily_drawdown_fraction={self.risk.current_daily_drawdown_fraction():.4f} "
                f"weekly_drawdown_fraction={self.risk.current_weekly_drawdown_fraction():.4f}"
            )
        if command == "/recalibration":
            return "see latest JSON report under reports/"
        if command == "/last_signals":
            return json.dumps(self.performance.last_signals(), indent=2)
        if command == "/kill_switch":
            self.risk.set_status(SystemStatus.KILLED)
            return "kill_switch=active"
        return ""
