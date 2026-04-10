"""
INCOME MACHINE — Live Deployment Entry Point
============================================
Run this script every morning at 9:15 AM to launch the paper trader.
The system will automatically:
1. Connect to Kite WebSocket
2. Build 15-minute candles from live ticks
3. Detect ORB breakouts across BankNifty, Nifty50, Sensex
4. Pick the best 1-2 signals using quality ranking
5. Simulate trades with proper lot sizing and costs
6. Log everything to disk
7. Send Telegram alerts
"""

import sys
from loguru import logger
from dotenv import load_dotenv

from config.settings import KITE_API_KEY, KITE_ACCESS_TOKEN
from core.execution.paper_trader import PaperTrader


def check_env():
    load_dotenv()
    if not KITE_API_KEY or not KITE_ACCESS_TOKEN:
        logger.error(
            "Missing Kite API credentials.\n"
            "1. Run scripts/download_kite_data.py to authenticate\n"
            "2. Set KITE_ACCESS_TOKEN in .env\n"
            "3. Access tokens expire daily — regenerate each morning"
        )
        sys.exit(1)


def main():
    logger.info("═" * 50)
    logger.info("  INCOME MACHINE v3.0 — PAPER TRADING")
    logger.info("═" * 50)

    check_env()

    paper_engine = PaperTrader(
        api_key=KITE_API_KEY,
        access_token=KITE_ACCESS_TOKEN,
    )

    logger.success("✅ INCOME MACHINE READY — Starting paper trading...")
    logger.info("Rules: 2 trades/day max | A+ 3rd trade if 1W+1L | ₹20k daily loss cap")

    try:
        paper_engine.start()
    except KeyboardInterrupt:
        logger.info("Stopped by user.")
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        raise


if __name__ == "__main__":
    main()
