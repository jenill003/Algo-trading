"""
INCOME MACHINE — Configuration
===============================
Central configuration for the entire platform.
All settings flow from environment variables with sane defaults.
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
LOG_DIR = Path(os.getenv("LOG_DIR", BASE_DIR / "logs"))

# Ensure directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

# Kite API Credentials
KITE_API_KEY = os.getenv("KITE_API_KEY", "")
KITE_API_SECRET = os.getenv("KITE_API_SECRET", "")
KITE_ACCESS_TOKEN = os.getenv("KITE_ACCESS_TOKEN", "")


class TradingMode(Enum):
    BACKTEST = "backtest"
    PAPER = "paper"
    LIVE = "live"


class Exchange(Enum):
    NSE = "NSE"
    BSE = "BSE"
    NFO = "NFO"
    BFO = "BFO"


class Timeframe(Enum):
    TICK = "tick"
    M1 = "1m"
    M5 = "5m"
    M15 = "15m"
    M30 = "30m"
    H1 = "1h"
    D1 = "1D"
    W1 = "1W"


# ===================================================================
# INSTRUMENT SPECIFICATIONS (Real lot sizes as of April 2026)
# ===================================================================

@dataclass(frozen=True)
class InstrumentSpec:
    """Specification for a tradeable instrument."""
    name: str
    token: int
    lot_size: int
    exchange: str
    margin_per_lot: float     # Approximate margin required per lot
    tick_size: float = 0.05


# Real instrument specs — the foundation of proper position sizing
INSTRUMENTS: Dict[str, InstrumentSpec] = {
    "BANKNIFTY": InstrumentSpec(
        name="BANKNIFTY",
        token=260105,
        lot_size=15,
        exchange="NFO",
        margin_per_lot=30000,     # MIS intraday margin (NOT overnight NRML)
    ),
    "NIFTY50": InstrumentSpec(
        name="NIFTY50",
        token=256265,
        lot_size=25,
        exchange="NFO",
        margin_per_lot=25000,     # MIS intraday margin
    ),
    "SENSEX": InstrumentSpec(
        name="SENSEX",
        token=265,
        lot_size=10,
        exchange="BFO",
        margin_per_lot=15000,     # MIS intraday margin
    ),
}


# ===================================================================
# INDIAN MARKET TRANSACTION COSTS (Updated April 2026)
# ===================================================================

@dataclass(frozen=True)
class TransactionCosts:
    """Zerodha's actual fee structure for Indian markets."""

    # Brokerage
    equity_intraday_brokerage_pct: float = 0.0003
    equity_intraday_brokerage_max: float = 20.0
    equity_delivery_brokerage: float = 0.0
    fno_brokerage_per_order: float = 20.0

    # STT (Securities Transaction Tax)
    equity_intraday_stt_pct: float = 0.00025
    equity_delivery_stt_pct: float = 0.001
    futures_stt_pct: float = 0.0001
    options_stt_pct: float = 0.000625

    # Exchange Transaction Charges
    nse_equity_pct: float = 0.0000297
    nse_futures_pct: float = 0.0000188
    nse_options_pct: float = 0.0003503

    # GST on (brokerage + exchange charges)
    gst_pct: float = 0.18

    # SEBI Charges
    sebi_per_crore: float = 10.0

    # Stamp Duty
    equity_stamp_pct: float = 0.00015
    futures_stamp_pct: float = 0.00002
    options_stamp_pct: float = 0.00003

    def calculate_futures_cost(self, buy_value: float, sell_value: float) -> float:
        """Total cost for a futures round trip — THIS is what we actually use."""
        turnover = buy_value + sell_value

        # Brokerage (flat per order, 2 orders)
        brokerage = self.fno_brokerage_per_order * 2

        # STT (sell side)
        stt = sell_value * self.futures_stt_pct

        # Exchange charges
        exchange = turnover * self.nse_futures_pct

        # GST
        gst = (brokerage + exchange) * self.gst_pct

        # SEBI
        sebi = turnover * self.sebi_per_crore / 1e7

        # Stamp duty (buy side)
        stamp = buy_value * self.futures_stamp_pct

        return brokerage + stt + exchange + gst + sebi + stamp


# ===================================================================
# TRADING UNIVERSE
# ===================================================================

NIFTY_50_SYMBOLS = [
    "RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK",
    "HINDUNILVR", "ITC", "SBIN", "BHARTIARTL", "KOTAKBANK",
    "LT", "AXISBANK", "ASIANPAINT", "MARUTI", "HCLTECH",
    "SUNPHARMA", "TITAN", "BAJFINANCE", "WIPRO", "ULTRACEMCO",
    "NESTLEIND", "NTPC", "TATAMOTORS", "ONGC", "M&M",
    "JSWSTEEL", "POWERGRID", "ADANIENT", "ADANIPORTS", "TATASTEEL",
    "TECHM", "HDFCLIFE", "BAJAJFINSV", "INDUSINDBK", "HINDALCO",
    "SBILIFE", "DIVISLAB", "GRASIM", "CIPLA", "BRITANNIA",
    "COALINDIA", "BPCL", "EICHERMOT", "DRREDDY", "TATACONSUM",
    "APOLLOHOSP", "HEROMOTOCO", "BAJAJ-AUTO", "SHRIRAMFIN", "LTIM",
]

YFINANCE_SYMBOLS = {
    "NIFTY50": "^NSEI",
    "BANKNIFTY": "^NSEBANK",
    "SENSEX": "^BSESN",
    "INDIAVIX": "^INDIAVIX",
}

def nse_to_yfinance(symbol: str) -> str:
    return f"{symbol}.NS"


# ===================================================================
# RISK PARAMETERS
# ===================================================================

@dataclass
class RiskConfig:
    """Risk management configuration — survival rules."""

    # Account-level
    max_drawdown_pct: float = float(os.getenv("MAX_DRAWDOWN_PCT", "15"))
    max_daily_loss_pct: float = float(os.getenv("MAX_DAILY_LOSS_PCT", "3"))

    # Position-level
    risk_per_trade_pct: float = 0.02       # 2% of current capital per trade
    max_position_pct: float = float(os.getenv("MAX_POSITION_PCT", "5"))
    max_portfolio_exposure_pct: float = float(os.getenv("MAX_PORTFOLIO_EXPOSURE_PCT", "80"))

    # Daily trading rules (our agreed design)
    max_trades_per_day: int = 2            # Hard cap: 2 trades/day
    max_trades_with_aplus: int = 3         # 3rd only if 1W+1L and A+ signal
    max_consecutive_losses: int = 2        # 2 losses → stop for the day
    daily_loss_limit: float = 20000.0      # Max ₹20,000 loss per day

    # Fixed P&L targets per trade (the Income Machine design)
    target_profit_per_trade: float = 15000.0    # ₹15,000 win
    target_loss_per_trade: float = 10000.0      # ₹10,000 loss
    reward_risk_ratio: float = 1.5              # 15000/10000 = 1.5:1

    # Stop-loss
    atr_stop_multiplier: float = 1.2       # Stop = ATR × 1.2 (tighter for more lots)

    # Position sizing
    min_lots: int = 1
    max_lots: int = 10                     # MIS margins allow more lots

    # Time-based
    intraday_square_off_time: str = "15:15"
    entry_cutoff_time: str = "14:30"       # Extended from 14:00 — more opportunities
    orb_minutes: int = 30

    # Kill switches
    kill_switch_drawdown_pct: float = 25.0
    reduce_size_drawdown_pct: float = 15.0
    daily_loss_kill_pct: float = 3.0


# ===================================================================
# SIGNAL QUALITY THRESHOLDS
# ===================================================================

@dataclass
class SignalConfig:
    """Quality thresholds for signal generation."""

    # Standard signal filters
    body_strength_min: float = 0.50          # Slightly relaxed for more signals
    atr_expansion_min: float = 0.3
    rsi_period: int = 14
    rsi_overbought: float = 75
    rsi_oversold: float = 25
    ema_fast: int = 9
    ema_slow: int = 21
    atr_period: int = 14

    # A+ signal filters (for recovery trades — must actually trigger)
    aplus_body_strength_min: float = 0.65    # Lowered from 0.75 (never triggered)
    aplus_atr_expansion_min: float = 0.5     # Lowered from 0.8 (never triggered)
    aplus_require_all_indices_agree: bool = False  # 2/3 is enough
    aplus_min_time_remaining_mins: int = 90   # 1.5 hours before close

    # Quality scoring weights
    weight_body_strength: float = 0.25
    weight_atr_expansion: float = 0.25
    weight_ema_alignment: float = 0.20
    weight_rsi_position: float = 0.15
    weight_cross_index: float = 0.15


# ===================================================================
# SLIPPAGE MODEL
# ===================================================================

@dataclass
class SlippageConfig:
    """Slippage modeling for realistic backtesting."""
    default_slippage_pct: float = 0.05
    futures_slippage_pct: float = 0.01   # BankNifty/Nifty are among the most liquid instruments globally
    options_slippage_pct: float = 0.10


# ===================================================================
# MAIN SETTINGS OBJECT
# ===================================================================

@dataclass
class Settings:
    """Master settings object. Single source of truth."""

    mode: TradingMode = TradingMode(os.getenv("TRADING_MODE", "backtest"))
    base_dir: Path = BASE_DIR
    data_dir: Path = DATA_DIR
    log_dir: Path = LOG_DIR

    # Sub-configs
    costs: TransactionCosts = field(default_factory=TransactionCosts)
    risk: RiskConfig = field(default_factory=RiskConfig)
    signals: SignalConfig = field(default_factory=SignalConfig)
    slippage: SlippageConfig = field(default_factory=SlippageConfig)

    # Market hours (IST)
    market_open: str = "09:15"
    market_close: str = "15:30"

    # Backtest defaults
    initial_capital: float = 500000.0

    def is_backtest(self) -> bool:
        return self.mode == TradingMode.BACKTEST

    def is_paper(self) -> bool:
        return self.mode == TradingMode.PAPER

    def is_live(self) -> bool:
        return self.mode == TradingMode.LIVE


# Global settings instance
settings = Settings()
