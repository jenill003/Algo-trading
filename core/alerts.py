"""
INCOME MACHINE — Telegram Alerts
==================================
Send alerts to Telegram for trade entries, exits, and daily summaries.
"""

import os
import requests
from loguru import logger


TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")


def send_alert(message: str) -> bool:
    """
    Send a message to Telegram.
    Returns True if sent successfully, False otherwise.
    Silently fails if credentials are not configured.
    """
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        # Telegram not configured — that's OK, just log locally
        return False

    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        payload = {
            "chat_id": TELEGRAM_CHAT_ID,
            "text": f"🤖 INCOME MACHINE\n{'─' * 25}\n{message}",
            "parse_mode": "HTML",
        }
        response = requests.post(url, json=payload, timeout=5)
        return response.status_code == 200

    except Exception as e:
        logger.debug(f"Telegram alert failed: {e}")
        return False


def send_daily_report(
    date: str,
    trades: int,
    wins: int,
    losses: int,
    daily_pnl: float,
    capital: float,
) -> bool:
    """Send formatted daily report to Telegram."""
    emoji = "✅" if daily_pnl > 0 else ("🔴" if daily_pnl < 0 else "⚪")

    message = (
        f"{emoji} DAILY REPORT — {date}\n\n"
        f"Trades: {trades} ({wins}W / {losses}L)\n"
        f"P&L: ₹{daily_pnl:,.0f}\n"
        f"Capital: ₹{capital:,.0f}\n"
    )

    return send_alert(message)
