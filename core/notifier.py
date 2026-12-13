"""
Binance Trading Bot — Alert Notifier
====================================
Sends real-time alerts to Telegram and/or Discord when trades open,
close, hit Moon Ladder milestones, or when critical errors occur.
Uses stdlib urllib so no extra dependencies are required.
"""

import json
import urllib.request
import urllib.error

import config
from core.utils import get_logger

logger = get_logger("Notifier")


class Notifier:
    """Dispatches notifications to configured Telegram / Discord channels."""

    def __init__(self):
        self.telegram_enabled = bool(config.TELEGRAM_BOT_TOKEN and config.TELEGRAM_CHAT_ID)
        self.discord_enabled = bool(config.DISCORD_WEBHOOK_URL)

        if self.telegram_enabled:
            logger.info("📨 Telegram notifications ENABLED")
        if self.discord_enabled:
            logger.info("📨 Discord notifications ENABLED")

    def send(self, title: str, message: str, level: str = "INFO") -> None:
        """Send a formatted alert to all enabled channels."""
        if not self.telegram_enabled and not self.discord_enabled:
            return

        emoji_map = {
            "INFO": "ℹ️",
            "BUY": "🟢",
            "SELL": "🔴",
            "PROFIT": "🚀",
            "LOSS": "🛑",
            "AI": "🧠",
            "ERROR": "⚠️",
        }
        emoji = emoji_map.get(level.upper(), "🤖")
        full_text = f"{emoji} *{title}*\n{message}"

        if self.telegram_enabled:
            self._send_telegram(full_text)
        if self.discord_enabled:
            self._send_discord(f"{emoji} **{title}**\n{message}")

    def _send_telegram(self, text: str) -> None:
        url = f"https://api.telegram.org/bot{config.TELEGRAM_BOT_TOKEN}/sendMessage"
        payload = json.dumps({
            "chat_id": config.TELEGRAM_CHAT_ID,
            "text": text,
            "parse_mode": "Markdown",
        }).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5):
                pass
        except Exception as e:
            logger.warning("⚠ Telegram alert failed: %s", e)

    def _send_discord(self, content: str) -> None:
        payload = json.dumps({"content": content}).encode("utf-8")
        req = urllib.request.Request(
            config.DISCORD_WEBHOOK_URL,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "User-Agent": "Binance-AI-Trading-Bot/2.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5):
                pass
        except Exception as e:
            logger.warning("⚠ Discord alert failed: %s", e)


_notifier_instance = None


def get_notifier() -> Notifier:
    global _notifier_instance
    if _notifier_instance is None:
        _notifier_instance = Notifier()
    return _notifier_instance
