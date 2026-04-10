"""
INCOME MACHINE — Trade Logger
===============================
Logs every trade, signal, and daily summary to disk.
No trade should ever be lost.
"""

import csv
import os
from pathlib import Path
from datetime import datetime
from typing import List
from loguru import logger

from config.settings import LOG_DIR


class TradeLogger:
    """Persistent trade logger that writes to CSV files."""

    def __init__(self, log_dir: Path = None):
        self.log_dir = log_dir or LOG_DIR
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.trades_file = self.log_dir / "trades.csv"
        self.daily_file = self.log_dir / "daily_summary.csv"
        self.signals_file = self.log_dir / "signals.csv"

        # Create headers if files don't exist
        self._init_trades_file()
        self._init_daily_file()
        self._init_signals_file()

    def _init_trades_file(self):
        if not self.trades_file.exists():
            with open(self.trades_file, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "date", "entry_time", "exit_time", "symbol", "side",
                    "entry_price", "exit_price", "lots", "lot_size", "quantity",
                    "stop_price", "target_price", "pnl_points", "pnl_gross",
                    "tx_cost", "slippage_cost", "pnl_net", "exit_reason",
                    "trade_number", "quality_score", "is_aplus",
                ])

    def _init_daily_file(self):
        if not self.daily_file.exists():
            with open(self.daily_file, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "date", "trades", "wins", "losses", "daily_pnl",
                    "capital_after", "done_reason",
                ])

    def _init_signals_file(self):
        if not self.signals_file.exists():
            with open(self.signals_file, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "timestamp", "symbol", "side", "quality_score",
                    "body_pct", "atr_ratio", "rsi", "cross_index",
                    "is_aplus", "action_taken",
                ])

    def log_trade(self, trade) -> None:
        """Log a completed trade."""
        with open(self.trades_file, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                trade.date, trade.entry_time, trade.exit_time,
                trade.symbol, trade.side, f"{trade.entry_price:.2f}",
                f"{trade.exit_price:.2f}", trade.lots, trade.lot_size,
                trade.quantity, f"{trade.stop_price:.2f}",
                f"{trade.target_price:.2f}", f"{trade.pnl_points:.2f}",
                f"{trade.pnl_gross:.2f}", f"{trade.tx_cost:.2f}",
                f"{trade.slippage_cost:.2f}", f"{trade.pnl_net:.2f}",
                trade.exit_reason, trade.trade_number,
                f"{trade.quality_score:.1f}", trade.is_aplus,
            ])

    def log_daily_summary(self, date, trades, wins, losses, daily_pnl, capital_after, done_reason) -> None:
        """Log daily summary."""
        with open(self.daily_file, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                date, trades, wins, losses, f"{daily_pnl:.2f}",
                f"{capital_after:.2f}", done_reason,
            ])

    def log_signal(self, timestamp, symbol, side, quality_score, body_pct, atr_ratio, rsi, cross_index, is_aplus, action) -> None:
        """Log a signal (taken or skipped)."""
        with open(self.signals_file, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                timestamp, symbol, side, f"{quality_score:.1f}",
                f"{body_pct:.3f}", f"{atr_ratio:.3f}", f"{rsi:.1f}",
                cross_index, is_aplus, action,
            ])
