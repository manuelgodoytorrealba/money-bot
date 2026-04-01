from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import requests


@dataclass(slots=True)
class TelegramCommand:
    chat_id: str
    text: str
    update_id: int


class TelegramClient:
    def __init__(self, bot_token: str, chat_id: str, enabled: bool = True) -> None:
        self.bot_token = bot_token
        self.chat_id = chat_id
        self.enabled = enabled and bool(bot_token) and bool(chat_id)
        self.base_url = f"https://api.telegram.org/bot{bot_token}" if self.enabled else ""
        self.last_update_id = 0

    def send_message(self, text: str) -> bool:
        if not self.enabled:
            return False
        try:
            response = requests.post(
                f"{self.base_url}/sendMessage",
                json={"chat_id": self.chat_id, "text": text[:4000]},
                timeout=10,
            )
            response.raise_for_status()
            return True
        except requests.RequestException:
            return False

    def fetch_commands(self) -> list[TelegramCommand]:
        if not self.enabled:
            return []
        try:
            response = requests.get(
                f"{self.base_url}/getUpdates",
                params={"offset": self.last_update_id + 1, "timeout": 1},
                timeout=10,
            )
            data: dict[str, Any] = response.json()
        except requests.RequestException:
            return []
        commands: list[TelegramCommand] = []
        for result in data.get("result", []):
            update_id = int(result["update_id"])
            self.last_update_id = max(self.last_update_id, update_id)
            message = result.get("message", {})
            text = message.get("text", "")
            chat_id = str(message.get("chat", {}).get("id", ""))
            if text.startswith("/"):
                commands.append(TelegramCommand(chat_id=chat_id, text=text, update_id=update_id))
        return commands
