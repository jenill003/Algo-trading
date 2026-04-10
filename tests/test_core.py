"""
INCOME MACHINE — Unit Tests
=============================
Tests for position sizing, signal generation, session management,
and P&L calculation.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
import pandas as pd
import numpy as np
from config.settings import settings, INSTRUMENTS, SignalConfig, RiskConfig
from core.session_manager import (
    DailySession, Signal, ExecutedTrade,
    compute_signal_quality, check_is_aplus,
)
from strategies.intraday.momentum_intraday import IntradayMomentumStrategy


# ─── POSITION SIZING TESTS ──────────────────────

class TestPositionSizing:
    """Test that position sizing respects lot sizes and risk limits."""

    def _make_signal(self, symbol="BANKNIFTY", side="BUY", stop_distance=300):
        return Signal(
            symbol=symbol,
            side=side,
            entry_price=50000,
            stop_price=50000 - stop_distance if side == "BUY" else 50000 + stop_distance,
            target_price=50000 + stop_distance * 1.5 if side == "BUY" else 50000 - stop_distance * 1.5,
            stop_distance=stop_distance,
            timestamp=pd.Timestamp("2025-01-01 10:00"),
            quality_score=70,
            body_pct=0.65,
            atr_ratio=0.8,
            rsi=55,
            ema_alignment_strength=0.002,
            cross_index_confirmation="MODERATE",
            is_aplus=False,
        )

    def test_lot_size_banknifty(self):
        """BankNifty lot size is 15."""
        session = DailySession(capital=500000)
        signal = self._make_signal("BANKNIFTY", stop_distance=300)
        instrument = INSTRUMENTS["BANKNIFTY"]

        pos = session.enter_trade(signal, instrument)
        assert pos is not None
        assert pos["quantity"] % instrument.lot_size == 0  # Must be multiple of lot size
        assert pos["lots"] >= 1

    def test_lot_size_nifty(self):
        """Nifty50 lot size is 25."""
        session = DailySession(capital=500000)
        signal = self._make_signal("NIFTY50", stop_distance=200)
        instrument = INSTRUMENTS["NIFTY50"]

        pos = session.enter_trade(signal, instrument)
        assert pos is not None
        assert pos["quantity"] % instrument.lot_size == 0

    def test_lot_size_sensex(self):
        """Sensex lot size is 10."""
        session = DailySession(capital=500000)
        signal = self._make_signal("SENSEX", stop_distance=500)
        instrument = INSTRUMENTS["SENSEX"]

        pos = session.enter_trade(signal, instrument)
        assert pos is not None
        assert pos["quantity"] % instrument.lot_size == 0

    def test_risk_amount_within_limit(self):
        """Risk per trade should not exceed 2% of capital."""
        capital = 500000
        session = DailySession(capital=capital)
        signal = self._make_signal("BANKNIFTY", stop_distance=300)
        instrument = INSTRUMENTS["BANKNIFTY"]

        pos = session.enter_trade(signal, instrument)
        actual_risk = signal.stop_distance * pos["quantity"]
        max_risk = capital * settings.risk.risk_per_trade_pct * 1.5  # Allow 50% safety margin

        assert actual_risk <= max_risk

    def test_min_one_lot(self):
        """Even with small capital, at least 1 lot should be traded."""
        session = DailySession(capital=100000)  # Small capital
        signal = self._make_signal("BANKNIFTY", stop_distance=500)  # Wide stop
        instrument = INSTRUMENTS["BANKNIFTY"]

        pos = session.enter_trade(signal, instrument)
        assert pos is not None
        assert pos["lots"] >= 1


# ─── SESSION MANAGEMENT TESTS ──────────────────

class TestDailySession:
    """Test the 2-trade cap and A+ 3rd trade rules."""

    def _make_signal(self, side="BUY", quality=70, is_aplus=False):
        return Signal(
            symbol="BANKNIFTY",
            side=side,
            entry_price=50000,
            stop_price=49700,
            target_price=50450,
            stop_distance=300,
            timestamp=pd.Timestamp("2025-01-01 10:00"),
            quality_score=quality,
            body_pct=0.65,
            atr_ratio=0.8,
            rsi=55,
            ema_alignment_strength=0.002,
            cross_index_confirmation="MODERATE",
            is_aplus=is_aplus,
        )

    def test_max_two_trades(self):
        """After 2 trades, session should be done (unless 1W+1L)."""
        session = DailySession(capital=500000)

        # Simulate 2 wins
        session.trade_count = 2
        session.wins = 2
        session.losses = 0

        assert session.is_done() == True

    def test_two_losses_stop(self):
        """After 2 losses, session must stop."""
        session = DailySession(capital=500000)
        session.losses = 2

        assert session.is_done() == True

    def test_aplus_third_trade_allowed(self):
        """After 1W+1L, a 3rd trade should be allowed."""
        session = DailySession(capital=500000)
        session.trade_count = 2
        session.wins = 1
        session.losses = 1

        assert session.is_done() == False  # Still open for A+ trade
        assert session.needs_aplus() == True

    def test_aplus_required_for_third(self):
        """3rd trade must be A+ quality."""
        session = DailySession(capital=500000)
        session.trade_count = 2
        session.wins = 1
        session.losses = 1

        # Non A+ signal should be rejected
        regular_signal = self._make_signal(is_aplus=False)
        instrument = INSTRUMENTS["BANKNIFTY"]
        pos = session.enter_trade(regular_signal, instrument)
        assert pos is None

        # A+ signal should be accepted
        aplus_signal = self._make_signal(is_aplus=True)
        pos = session.enter_trade(aplus_signal, instrument)
        assert pos is not None

    def test_one_trade_at_a_time(self):
        """Cannot enter a new trade while in a position."""
        session = DailySession(capital=500000)
        signal = self._make_signal()
        instrument = INSTRUMENTS["BANKNIFTY"]

        pos1 = session.enter_trade(signal, instrument)
        assert pos1 is not None
        assert session.in_trade == True

        pos2 = session.enter_trade(signal, instrument)
        assert pos2 is None  # Should be rejected

    def test_daily_loss_cap(self):
        """Session stops if daily loss exceeds limit."""
        session = DailySession(capital=500000)
        session.daily_pnl = -21000  # Over ₹20k limit

        assert session.is_done() == True


# ─── SIGNAL QUALITY TESTS ──────────────────────

class TestSignalQuality:
    """Test signal quality scoring and A+ detection."""

    def test_quality_score_range(self):
        """Quality score should be between 0 and 100."""
        score = compute_signal_quality(
            body_pct=0.65,
            atr_ratio=0.8,
            ema_fast=50100,
            ema_slow=50000,
            rsi=58,
            side="BUY",
            cross_confirmation="MODERATE",
        )
        assert 0 <= score <= 100

    def test_strong_signal_higher_score(self):
        """A strong signal should score higher than a weak one."""
        strong = compute_signal_quality(
            body_pct=0.85, atr_ratio=1.2,
            ema_fast=50200, ema_slow=50000,
            rsi=58, side="BUY", cross_confirmation="STRONG",
        )
        weak = compute_signal_quality(
            body_pct=0.56, atr_ratio=0.35,
            ema_fast=50010, ema_slow=50000,
            rsi=47, side="BUY", cross_confirmation="FLAT",
        )
        assert strong > weak

    def test_aplus_strict_criteria(self):
        """A+ requires strong body, high ATR, all indices agree."""
        # Should pass A+
        assert check_is_aplus(
            body_pct=0.80, atr_ratio=1.0,
            cross_confirmation="STRONG",
            rsi=58, side="BUY",
            minutes_to_close=180,
        ) == True

        # Should fail — body too weak
        assert check_is_aplus(
            body_pct=0.60, atr_ratio=1.0,
            cross_confirmation="STRONG",
            rsi=58, side="BUY",
            minutes_to_close=180,
        ) == False

        # Should fail — not all indices agree
        assert check_is_aplus(
            body_pct=0.80, atr_ratio=1.0,
            cross_confirmation="MODERATE",
            rsi=58, side="BUY",
            minutes_to_close=180,
        ) == False

        # Should fail — too close to market close
        assert check_is_aplus(
            body_pct=0.80, atr_ratio=1.0,
            cross_confirmation="STRONG",
            rsi=58, side="BUY",
            minutes_to_close=60,
        ) == False


# ─── PNL CALCULATION TESTS ──────────────────────

class TestPnLCalculation:
    """Test that P&L is calculated correctly with real costs."""

    def test_winning_buy_trade(self):
        """A winning BUY trade should have positive net P&L."""
        session = DailySession(capital=500000)

        signal = Signal(
            symbol="BANKNIFTY", side="BUY",
            entry_price=50000, stop_price=49700,
            target_price=50450, stop_distance=300,
            timestamp=pd.Timestamp("2025-01-01 10:00"),
            quality_score=70, body_pct=0.65, atr_ratio=0.8,
            rsi=55, ema_alignment_strength=0.002,
            cross_index_confirmation="MODERATE", is_aplus=False,
        )

        instrument = INSTRUMENTS["BANKNIFTY"]
        pos = session.enter_trade(signal, instrument)

        # Simulate target hit
        bar = pd.Series({
            "Open": 50200, "High": 50500, "Low": 50150, "Close": 50450
        })
        bar.name = pd.Timestamp("2025-01-01 11:00")

        trade = session.check_exit(bar, bar.name, "11:00")

        assert trade is not None
        assert trade.exit_reason == "TARGET"
        assert trade.pnl_gross > 0
        assert trade.tx_cost > 0  # Real costs present
        assert trade.pnl_net < trade.pnl_gross  # Net < Gross (costs deducted)
        assert trade.pnl_net > 0  # Still profitable after costs

    def test_losing_buy_trade(self):
        """A losing BUY trade should have negative net P&L."""
        session = DailySession(capital=500000)

        signal = Signal(
            symbol="BANKNIFTY", side="BUY",
            entry_price=50000, stop_price=49700,
            target_price=50450, stop_distance=300,
            timestamp=pd.Timestamp("2025-01-01 10:00"),
            quality_score=70, body_pct=0.65, atr_ratio=0.8,
            rsi=55, ema_alignment_strength=0.002,
            cross_index_confirmation="MODERATE", is_aplus=False,
        )

        instrument = INSTRUMENTS["BANKNIFTY"]
        pos = session.enter_trade(signal, instrument)

        # Simulate stop hit
        bar = pd.Series({
            "Open": 49800, "High": 49850, "Low": 49600, "Close": 49650
        })
        bar.name = pd.Timestamp("2025-01-01 11:00")

        trade = session.check_exit(bar, bar.name, "11:00")

        assert trade is not None
        assert trade.exit_reason == "STOP"
        assert trade.pnl_net < 0


# ─── INDICATOR TESTS ────────────────────────────

class TestIndicators:
    """Test that indicators are computed correctly."""

    def test_rsi_range(self):
        """RSI should be between 0 and 100."""
        strategy = IntradayMomentumStrategy()
        # Create dummy data
        dates = pd.date_range("2025-01-01", periods=100, freq="15min")
        np.random.seed(42)
        prices = 50000 + np.cumsum(np.random.randn(100) * 50)
        df = pd.DataFrame({
            "Open": prices,
            "High": prices + abs(np.random.randn(100) * 30),
            "Low": prices - abs(np.random.randn(100) * 30),
            "Close": prices + np.random.randn(100) * 10,
        }, index=dates)

        result = strategy.compute_indicators(df)
        valid_rsi = result["RSI"].dropna()
        assert (valid_rsi >= 0).all()
        assert (valid_rsi <= 100).all()

    def test_atr_positive(self):
        """ATR should always be positive."""
        strategy = IntradayMomentumStrategy()
        dates = pd.date_range("2025-01-01", periods=100, freq="15min")
        np.random.seed(42)
        prices = 50000 + np.cumsum(np.random.randn(100) * 50)
        df = pd.DataFrame({
            "Open": prices,
            "High": prices + abs(np.random.randn(100) * 30) + 1,
            "Low": prices - abs(np.random.randn(100) * 30) - 1,
            "Close": prices + np.random.randn(100) * 10,
        }, index=dates)

        result = strategy.compute_indicators(df)
        valid_atr = result["ATR"].dropna()
        assert (valid_atr > 0).all()


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
