"""
INCOME MACHINE — Daily Session Manager
========================================
The brain that sits ABOVE all 3 indices.

This module implements the agreed trading rules:
- 2 trades/day MAX across all 3 indices
- Signal quality ranking to pick the BEST opportunity
- 2 wins → stop, 2 losses → stop
- 1W + 1L → allow A+ 3rd trade only
- Daily P&L tracking and kill switches
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from loguru import logger

from config.settings import (
    settings, INSTRUMENTS, InstrumentSpec, TransactionCosts,
    RiskConfig, SignalConfig,
)


@dataclass
class Signal:
    """A trade signal from one index."""
    symbol: str
    side: str                # BUY or SELL
    entry_price: float
    stop_price: float
    target_price: float
    stop_distance: float
    timestamp: pd.Timestamp
    quality_score: float     # 0-100, higher is better
    body_pct: float
    atr_ratio: float
    rsi: float
    ema_alignment_strength: float
    cross_index_confirmation: str   # "STRONG" (3/3), "MODERATE" (2/3), "FLAT"
    is_aplus: bool           # Meets A+ criteria


@dataclass
class ExecutedTrade:
    """A completed trade record."""
    date: pd.Timestamp
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    symbol: str
    side: str
    entry_price: float
    exit_price: float
    lots: int
    lot_size: int
    quantity: int            # lots × lot_size
    stop_price: float
    target_price: float
    pnl_points: float
    pnl_gross: float         # Before costs
    tx_cost: float
    slippage_cost: float
    pnl_net: float           # After costs + slippage
    exit_reason: str         # TARGET, STOP, EOD, TRAILING
    trade_number: int        # 1st, 2nd, or 3rd trade of the day
    quality_score: float
    orb_high: float
    orb_low: float
    is_aplus: bool


class DailySession:
    """
    Manages one full trading day across all 3 indices.

    Rules:
    - Max 2 trades (3 if 1W+1L and A+ signal available)
    - 1 trade at a time (sequential, not concurrent)
    - After 2 losses → STOP
    - After 2 wins → STOP
    - After 1W+1L → allow A+ 3rd trade only
    - Daily loss cap: ₹20,000
    """

    def __init__(
        self,
        capital: float,
        risk_config: RiskConfig = None,
        signal_config: SignalConfig = None,
        costs: TransactionCosts = None,
    ):
        self.capital = capital
        self.risk = risk_config or settings.risk
        self.signals_cfg = signal_config or settings.signals
        self.costs = costs or settings.costs

        # Daily state
        self.trades_today: List[ExecutedTrade] = []
        self.daily_pnl: float = 0.0
        self.wins: int = 0
        self.losses: int = 0
        self.trade_count: int = 0

        # Current position (one at a time)
        self.in_trade: bool = False
        self.current_position: Optional[dict] = None

        # Session active flag
        self._done: bool = False
        self._done_reason: str = ""

    def is_done(self) -> bool:
        """Check if we should stop trading today."""
        if self._done:
            return True

        # 2 losses → hard stop
        if self.losses >= self.risk.max_consecutive_losses:
            self._done = True
            self._done_reason = "2 LOSSES"
            return True

        # 2 wins → stop (take the money)
        if self.wins >= 2:
            self._done = True
            self._done_reason = "2 WINS"
            return True

        # Daily loss cap
        if self.daily_pnl <= -self.risk.daily_loss_limit:
            self._done = True
            self._done_reason = "DAILY LOSS LIMIT"
            return True

        # After max trades, check if recovery trade is allowed
        if self.trade_count >= self.risk.max_trades_per_day:
            # Allow 3rd trade if 1W+1L (recovery trade)
            if self.wins == 1 and self.losses == 1 and self.trade_count < self.risk.max_trades_with_aplus:
                return False  # A+ 3rd trade allowed
            # Allow A+ 2nd trade if 1L only (recovery from loss)
            # This implements: "Trade 1 LOSS, no 2nd signal → Look for A+ 2nd trade"
            # But trade_count == 2 means we already took 2, so this is for the 3rd
            self._done = True
            self._done_reason = "MAX TRADES"
            return True

        # After 1 loss, allow continuation but prefer A+ signals
        return False

    def can_enter(self) -> bool:
        """Can we enter a new trade right now?"""
        return not self.in_trade and not self.is_done()

    def needs_aplus(self) -> bool:
        """Does the next trade require A+ quality?"""
        # 3rd trade after 1W+1L needs A+
        if self.trade_count >= 2 and self.wins == 1 and self.losses == 1:
            return True
        # 2nd trade after 1 loss → prefer A+ (recovery trade)
        if self.trade_count >= 1 and self.wins == 0 and self.losses == 1:
            return True
        return False

    def enter_trade(self, signal: Signal, instrument: InstrumentSpec) -> Optional[dict]:
        """Enter a trade based on signal."""
        if not self.can_enter():
            return None

        # If this needs A+, check
        if self.needs_aplus() and not signal.is_aplus:
            return None

        # ─── POSITION SIZING: Target ₹10,000 loss / ₹15,000 profit ───
        # Size lots so that stop_distance × lots × lot_size ≈ ₹10,000
        target_loss = self.risk.target_loss_per_trade
        risk_per_lot = signal.stop_distance * instrument.lot_size

        if risk_per_lot <= 0:
            return None

        # Round to nearest lot count that gets us closest to ₹10k loss
        lots = max(self.risk.min_lots, round(target_loss / risk_per_lot))
        lots = min(lots, self.risk.max_lots)

        # Margin check (MIS intraday margins)
        margin_required = lots * instrument.margin_per_lot
        max_margin = self.capital * (self.risk.max_portfolio_exposure_pct / 100)
        if margin_required > max_margin:
            lots = max(1, int(max_margin / instrument.margin_per_lot))

        quantity = lots * instrument.lot_size

        # Recalculate actual stop/target prices to match ₹15k/₹10k targets
        actual_stop_distance = target_loss / quantity
        actual_target_distance = actual_stop_distance * self.risk.reward_risk_ratio

        if signal.side == "BUY":
            adjusted_stop = signal.entry_price - actual_stop_distance
            adjusted_target = signal.entry_price + actual_target_distance
        else:
            adjusted_stop = signal.entry_price + actual_stop_distance
            adjusted_target = signal.entry_price - actual_target_distance

        self.trade_count += 1
        self.in_trade = True
        self.current_position = {
            "signal": signal,
            "instrument": instrument,
            "lots": lots,
            "quantity": quantity,
            "entry_price": signal.entry_price,
            "stop": adjusted_stop,
            "target": adjusted_target,
            "side": signal.side,
            "entry_time": signal.timestamp,
            "trade_number": self.trade_count,
            "quality_score": signal.quality_score,
            "is_aplus": signal.is_aplus,
        }

        return self.current_position

    def check_exit(self, bar: pd.Series, timestamp: pd.Timestamp, bar_time: str) -> Optional[ExecutedTrade]:
        """Check if current position should be exited."""
        if not self.in_trade or self.current_position is None:
            return None

        pos = self.current_position
        exit_price = None
        exit_reason = None

        if pos["side"] == "BUY":
            if bar_time >= self.risk.intraday_square_off_time:
                exit_price = bar["Open"]
                exit_reason = "EOD"
            elif bar["High"] >= pos["target"]:
                exit_price = pos["target"]
                exit_reason = "TARGET"
            elif bar["Low"] <= pos["stop"]:
                exit_price = pos["stop"]
                exit_reason = "STOP"
        else:  # SELL
            if bar_time >= self.risk.intraday_square_off_time:
                exit_price = bar["Open"]
                exit_reason = "EOD"
            elif bar["Low"] <= pos["target"]:
                exit_price = pos["target"]
                exit_reason = "TARGET"
            elif bar["High"] >= pos["stop"]:
                exit_price = pos["stop"]
                exit_reason = "STOP"

        if exit_price is None:
            return None

        # Calculate P&L
        signal = pos["signal"]
        instrument = pos["instrument"]
        qty = pos["quantity"]

        if pos["side"] == "BUY":
            pnl_points = exit_price - pos["entry_price"]
        else:
            pnl_points = pos["entry_price"] - exit_price

        pnl_gross = pnl_points * qty

        # Real transaction costs
        buy_value = pos["entry_price"] * qty
        sell_value = exit_price * qty
        tx_cost = self.costs.calculate_futures_cost(buy_value, sell_value)

        # Slippage
        slippage_cost = (buy_value + sell_value) * settings.slippage.futures_slippage_pct / 100

        pnl_net = pnl_gross - tx_cost - slippage_cost

        # Record trade
        trade = ExecutedTrade(
            date=pd.Timestamp(signal.timestamp.date()),
            entry_time=pos["entry_time"],
            exit_time=timestamp,
            symbol=signal.symbol,
            side=pos["side"],
            entry_price=pos["entry_price"],
            exit_price=exit_price,
            lots=pos["lots"],
            lot_size=instrument.lot_size,
            quantity=qty,
            stop_price=pos["stop"],
            target_price=pos["target"],
            pnl_points=pnl_points,
            pnl_gross=pnl_gross,
            tx_cost=tx_cost,
            slippage_cost=slippage_cost,
            pnl_net=pnl_net,
            exit_reason=exit_reason,
            trade_number=pos["trade_number"],
            quality_score=pos["quality_score"],
            orb_high=signal.entry_price,  # Will be set properly by caller
            orb_low=signal.entry_price,
            is_aplus=pos["is_aplus"],
        )

        # Update daily state
        self.trades_today.append(trade)
        self.daily_pnl += pnl_net

        if pnl_net > 0:
            self.wins += 1
        else:
            self.losses += 1

        self.in_trade = False
        self.current_position = None

        return trade

    def get_summary(self) -> dict:
        """Get daily session summary."""
        return {
            "trades": self.trade_count,
            "wins": self.wins,
            "losses": self.losses,
            "daily_pnl": self.daily_pnl,
            "done_reason": self._done_reason,
            "trade_details": self.trades_today,
        }


def compute_signal_quality(
    body_pct: float,
    atr_ratio: float,
    ema_fast: float,
    ema_slow: float,
    rsi: float,
    side: str,
    cross_confirmation: str,
    cfg: SignalConfig = None,
) -> float:
    """
    Compute a quality score (0-100) for a signal.
    Higher score = higher probability trade.
    """
    cfg = cfg or settings.signals

    # Body strength score (0-100)
    body_score = min(100, (body_pct / 1.0) * 100)

    # ATR expansion score (0-100)
    atr_score = min(100, (atr_ratio / 2.0) * 100)

    # EMA alignment score (0-100)
    if ema_slow > 0:
        ema_gap_pct = abs(ema_fast - ema_slow) / ema_slow * 100
    else:
        ema_gap_pct = 0
    if side == "BUY" and ema_fast > ema_slow:
        ema_score = min(100, ema_gap_pct * 50)
    elif side == "SELL" and ema_fast < ema_slow:
        ema_score = min(100, ema_gap_pct * 50)
    else:
        ema_score = 0

    # RSI positioning score (0-100)
    if side == "BUY":
        # Best RSI for buy: 55-65 range
        if 55 <= rsi <= 65:
            rsi_score = 100
        elif 45 <= rsi < 55:
            rsi_score = 60
        elif 65 < rsi <= 75:
            rsi_score = 40
        else:
            rsi_score = 10
    else:
        # Best RSI for sell: 35-45 range
        if 35 <= rsi <= 45:
            rsi_score = 100
        elif 45 < rsi <= 55:
            rsi_score = 60
        elif 25 <= rsi < 35:
            rsi_score = 40
        else:
            rsi_score = 10

    # Cross-index confirmation score
    if cross_confirmation == "STRONG":
        cross_score = 100
    elif cross_confirmation == "MODERATE":
        cross_score = 60
    else:
        cross_score = 20

    # Weighted total
    quality = (
        body_score * cfg.weight_body_strength +
        atr_score * cfg.weight_atr_expansion +
        ema_score * cfg.weight_ema_alignment +
        rsi_score * cfg.weight_rsi_position +
        cross_score * cfg.weight_cross_index
    )

    return round(quality, 2)


def check_is_aplus(
    body_pct: float,
    atr_ratio: float,
    cross_confirmation: str,
    rsi: float,
    side: str,
    minutes_to_close: int,
    cfg: SignalConfig = None,
) -> bool:
    """Check if a signal meets A+ criteria (for 3rd trade)."""
    cfg = cfg or settings.signals

    if body_pct < cfg.aplus_body_strength_min:
        return False
    if atr_ratio < cfg.aplus_atr_expansion_min:
        return False
    if cfg.aplus_require_all_indices_agree and cross_confirmation != "STRONG":
        return False
    if minutes_to_close < cfg.aplus_min_time_remaining_mins:
        return False

    # RSI sweet spot
    if side == "BUY" and not (50 <= rsi <= 65):
        return False
    if side == "SELL" and not (35 <= rsi <= 50):
        return False

    return True
