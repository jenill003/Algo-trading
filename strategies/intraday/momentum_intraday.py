"""
INCOME MACHINE — Intraday Momentum Strategy v3.0
==================================================
Strategy: Opening Range Breakout (ORB) + Price-Action Momentum
           with Multi-Index Cross-Validation

Architecture:
- Signal generation (per-index, per-bar)
- Signal quality scoring
- A+ filtering for 3rd trade
- Proper lot-size position sizing
- Real transaction cost deduction

This module generates SIGNALS. The DailySession manager decides
which signals to ACT on based on the 2-trade daily cap rules.
"""

import numpy as np
import pandas as pd
from typing import List, Optional, Tuple, Dict
from loguru import logger

from config.settings import settings, SignalConfig, INSTRUMENTS
from core.session_manager import Signal, compute_signal_quality, check_is_aplus


class IntradayMomentumStrategy:
    """
    Opening Range Breakout (ORB) Intraday Momentum Strategy v3.0

    Designed for Indian index futures (BankNifty, Nifty50, Sensex).
    Uses price-action confirmation (no volume on indices).
    """

    def __init__(self, signal_config: SignalConfig = None):
        self.cfg = signal_config or settings.signals
        logger.info(
            f"IntradayMomentum v3.0 initialized | "
            f"Body>{self.cfg.body_strength_min:.0%} | "
            f"ATR>{self.cfg.atr_expansion_min:.1f}x | "
            f"EMA {self.cfg.ema_fast}/{self.cfg.ema_slow}"
        )

    def compute_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add RSI, EMAs, ATR, and ADX indicators."""
        df = data.copy()

        # ─── RSI ──────────────────────────────────────
        delta = df["Close"].diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.ewm(span=self.cfg.rsi_period, adjust=False).mean()
        avg_loss = loss.ewm(span=self.cfg.rsi_period, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0, 1e-10)
        df["RSI"] = 100 - (100 / (1 + rs))

        # ─── EMAs ─────────────────────────────────────
        df["EMA_fast"] = df["Close"].ewm(span=self.cfg.ema_fast, adjust=False).mean()
        df["EMA_slow"] = df["Close"].ewm(span=self.cfg.ema_slow, adjust=False).mean()

        # ─── ATR (Average True Range) ─────────────────
        high_low = df["High"] - df["Low"]
        high_close = (df["High"] - df["Close"].shift(1)).abs()
        low_close = (df["Low"] - df["Close"].shift(1)).abs()
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df["ATR"] = true_range.ewm(span=self.cfg.atr_period, adjust=False).mean()

        return df

    def get_orb(self, day_data: pd.DataFrame, orb_minutes: int = 30) -> Optional[dict]:
        """Establish the Opening Range for the day."""
        orb_bar_count = max(orb_minutes // 15, 2)
        orb_bars = day_data.head(orb_bar_count)

        if len(orb_bars) < 2:
            return None

        orb_high = orb_bars["High"].max()
        orb_low = orb_bars["Low"].min()
        orb_range = orb_high - orb_low

        # Skip dead opens or gap-open chaos
        price_ref = orb_bars["Close"].iloc[-1]
        range_pct = orb_range / price_ref * 100
        if range_pct < 0.05 or range_pct > 2.5:
            return None

        return {
            "high": orb_high,
            "low": orb_low,
            "range": orb_range,
            "bar_count": orb_bar_count,
        }

    def check_entry_signal(
        self,
        bar: pd.Series,
        orb_high: float,
        orb_low: float,
        cross_confirmation: str = "FLAT",
        minutes_to_close: int = 300,
    ) -> Optional[Signal]:
        """
        Check if current bar gives a valid ORB breakout signal.
        Returns a Signal object or None.
        """
        open_p = bar["Open"]
        close = bar["Close"]
        high = bar["High"]
        low = bar["Low"]
        rsi = bar.get("RSI", 50)
        ema_fast = bar.get("EMA_fast", close)
        ema_slow = bar.get("EMA_slow", close)
        atr = bar.get("ATR", 1)

        bar_range = high - low
        if bar_range <= 0:
            return None

        body = abs(close - open_p)
        body_pct = body / bar_range
        atr_ratio = bar_range / max(atr, 1)

        signal_side = None

        # BUY: ORB Breakout
        if (
            close > orb_high
            and close > open_p
            and body_pct >= self.cfg.body_strength_min
            and atr_ratio >= self.cfg.atr_expansion_min
            and ema_fast > ema_slow
            and rsi > 45 and rsi < self.cfg.rsi_overbought
        ):
            signal_side = "BUY"

        # SELL: ORB Breakdown
        elif (
            close < orb_low
            and close < open_p
            and body_pct >= self.cfg.body_strength_min
            and atr_ratio >= self.cfg.atr_expansion_min
            and ema_fast < ema_slow
            and rsi < 55 and rsi > self.cfg.rsi_oversold
        ):
            signal_side = "SELL"

        if signal_side is None:
            return None

        # Cross-index filter: skip if directly opposing
        if cross_confirmation == "OPPOSING":
            return None

        # EMA alignment strength
        ema_alignment = abs(ema_fast - ema_slow) / max(ema_slow, 1)

        # Quality score
        quality = compute_signal_quality(
            body_pct=body_pct,
            atr_ratio=atr_ratio,
            ema_fast=ema_fast,
            ema_slow=ema_slow,
            rsi=rsi,
            side=signal_side,
            cross_confirmation=cross_confirmation,
            cfg=self.cfg,
        )

        # A+ check
        is_aplus = check_is_aplus(
            body_pct=body_pct,
            atr_ratio=atr_ratio,
            cross_confirmation=cross_confirmation,
            rsi=rsi,
            side=signal_side,
            minutes_to_close=minutes_to_close,
            cfg=self.cfg,
        )

        # Stop and target using ATR
        stop_mult = settings.risk.atr_stop_multiplier
        rr_ratio = settings.risk.reward_risk_ratio
        orb_range = orb_high - orb_low
        stop_distance = max(atr * stop_mult, orb_range * 0.15)

        if signal_side == "BUY":
            entry_price = close
            stop_price = entry_price - stop_distance
            target_price = entry_price + (stop_distance * rr_ratio)
        else:
            entry_price = close
            stop_price = entry_price + stop_distance
            target_price = entry_price - (stop_distance * rr_ratio)

        return Signal(
            symbol=bar.name if hasattr(bar, 'name') else "",
            side=signal_side,
            entry_price=entry_price,
            stop_price=stop_price,
            target_price=target_price,
            stop_distance=stop_distance,
            timestamp=bar.name if isinstance(bar.name, pd.Timestamp) else pd.Timestamp.now(),
            quality_score=quality,
            body_pct=body_pct,
            atr_ratio=atr_ratio,
            rsi=rsi,
            ema_alignment_strength=ema_alignment,
            cross_index_confirmation=cross_confirmation,
            is_aplus=is_aplus,
        )


def compute_cross_index_trend(
    indices_data: Dict[str, pd.DataFrame],
) -> Dict[str, Dict[str, str]]:
    """
    Compute daily trend direction for each index and cross-index confirmation.

    Returns: {date_str: {symbol: "UP"/"DOWN"/"FLAT"}}
    AND a consensus per day.
    """
    daily_trends: Dict[str, Dict[str, str]] = {}

    for symbol, df in indices_data.items():
        daily_close = df["Close"].resample("D").last().dropna()
        ema9 = daily_close.ewm(span=9, adjust=False).mean()
        ema21 = daily_close.ewm(span=21, adjust=False).mean()

        for date in daily_close.index:
            date_str = str(date.date())
            if date_str not in daily_trends:
                daily_trends[date_str] = {}

            e9 = ema9.get(date)
            e21 = ema21.get(date)

            if pd.notna(e9) and pd.notna(e21):
                if e9 > e21:
                    daily_trends[date_str][symbol] = "UP"
                elif e9 < e21:
                    daily_trends[date_str][symbol] = "DOWN"
                else:
                    daily_trends[date_str][symbol] = "FLAT"

    return daily_trends


def get_cross_confirmation(
    trends: Dict[str, Dict[str, str]],
    date_str: str,
    signal_side: str,
    signal_symbol: str,
) -> str:
    """
    Get cross-index confirmation level for a signal.

    Returns:
    - "STRONG": 3/3 indices agree with signal direction
    - "MODERATE": 2/3 agree
    - "FLAT": 1/3 agree or neutral
    - "OPPOSING": 2+ indices oppose signal direction
    """
    day_trends = trends.get(date_str, {})
    if not day_trends:
        return "FLAT"

    target_direction = "UP" if signal_side == "BUY" else "DOWN"
    opposite_direction = "DOWN" if signal_side == "BUY" else "UP"

    agree = 0
    oppose = 0

    for sym, trend in day_trends.items():
        if trend == target_direction:
            agree += 1
        elif trend == opposite_direction:
            oppose += 1

    total = len(day_trends)

    if agree >= 3:
        return "STRONG"
    elif agree >= 2:
        return "MODERATE"
    elif oppose >= 2:
        return "OPPOSING"
    else:
        return "FLAT"
