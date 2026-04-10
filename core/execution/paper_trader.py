"""
INCOME MACHINE — Paper Trader v3.0
====================================
Live execution engine that simulates trades over Kite WebSocket.

Architecture:
- Connects to Kite WebSocket for real-time tick data
- Builds 15-min OHLC candles from ticks (using MODE_FULL)
- Maintains a rolling historical buffer for indicator computation
- Uses IntradayMomentumStrategy for signal generation
- Uses DailySession for trade management (2-trade cap, A+ rules)
- Logs every trade and signal to disk
- Sends Telegram alerts for entries/exits
- Auto-reconnects on disconnect
"""

import time
import threading
from datetime import datetime, timedelta
from collections import deque
import pandas as pd
import numpy as np
from loguru import logger

from config.settings import (
    settings, INSTRUMENTS, KITE_API_KEY, KITE_ACCESS_TOKEN,
)
from core.session_manager import DailySession, Signal
from core.trade_logger import TradeLogger
from core.alerts import send_alert
from strategies.intraday.momentum_intraday import (
    IntradayMomentumStrategy,
    compute_cross_index_trend,
    get_cross_confirmation,
)

try:
    from kiteconnect import KiteTicker
except ImportError:
    KiteTicker = None
    logger.warning("kiteconnect not installed. Paper trader will not work.")


class LiveCandleBuilder:
    """
    Builds 15-minute OHLC candles from real-time ticks.
    Maintains a rolling buffer of completed candles for indicator computation.
    """

    def __init__(self, symbol: str, buffer_size: int = 50):
        self.symbol = symbol
        self.buffer_size = buffer_size

        # Current forming candle
        self.current_candle = None
        self.current_period_start = None

        # Completed candles buffer (for indicators)
        self.completed_candles: deque = deque(maxlen=buffer_size)

    def _get_period_start(self, dt: datetime) -> datetime:
        """Get the start of the current 15-minute period."""
        minute = dt.minute - (dt.minute % 15)
        return dt.replace(minute=minute, second=0, microsecond=0)

    def on_tick(self, ltp: float, timestamp: datetime) -> bool:
        """
        Process a tick. Returns True if a new 15-min candle was completed.
        """
        period_start = self._get_period_start(timestamp)

        # New period → finalize current candle and start new one
        if self.current_period_start is not None and period_start != self.current_period_start:
            if self.current_candle is not None:
                self.completed_candles.append(self.current_candle.copy())
                self.current_candle = None
            self.current_period_start = period_start
            self._start_new_candle(ltp, period_start)
            return True

        # Same period → update current candle
        if self.current_candle is None:
            self.current_period_start = period_start
            self._start_new_candle(ltp, period_start)
        else:
            self.current_candle["Close"] = ltp
            self.current_candle["High"] = max(self.current_candle["High"], ltp)
            self.current_candle["Low"] = min(self.current_candle["Low"], ltp)

        return False

    def _start_new_candle(self, ltp: float, period_start: datetime):
        self.current_candle = {
            "timestamp": period_start,
            "Open": ltp,
            "High": ltp,
            "Low": ltp,
            "Close": ltp,
            "Volume": 0,
        }

    def get_dataframe(self) -> pd.DataFrame:
        """Get all completed candles as a DataFrame (for indicator computation)."""
        if not self.completed_candles:
            return pd.DataFrame()

        candles = list(self.completed_candles)
        if self.current_candle is not None:
            candles.append(self.current_candle)

        df = pd.DataFrame(candles)
        df.index = pd.to_datetime(df["timestamp"])
        df.drop(columns=["timestamp"], inplace=True)
        return df

    def has_enough_history(self) -> bool:
        """Do we have enough bars to compute indicators?"""
        return len(self.completed_candles) >= 25


class PaperTrader:
    """
    Live paper trading engine with full strategy integration.

    Connects to Kite WebSocket, builds 15-minute candles from ticks,
    computes indicators, generates signals, and simulates trades using
    the DailySession manager.
    """

    def __init__(self, api_key: str = None, access_token: str = None):
        self.api_key = api_key or KITE_API_KEY
        self.access_token = access_token or KITE_ACCESS_TOKEN

        # Strategy and session
        self.strategy = IntradayMomentumStrategy()
        self.session: DailySession = None
        self.session_date = None

        # Candle builders for each index
        self.candle_builders: dict = {}
        for symbol, spec in INSTRUMENTS.items():
            self.candle_builders[symbol] = LiveCandleBuilder(symbol)

        # Token → symbol mapping
        self.token_map = {spec.token: symbol for symbol, spec in INSTRUMENTS.items()}

        # Trade logger
        self.trade_logger = TradeLogger()

        # ORB tracking
        self.orbs: dict = {}
        self.orb_established = False

        # Cross-index trends (computed from historical buffer)
        self.cross_trends: dict = {}

        # State
        self.running = False
        self._reconnect_count = 0
        self._max_reconnects = 10

        logger.info("⚡ PaperTrader v3.0 initialized with 3-Index Session Manager")

    def _ensure_session(self):
        """Create a new daily session if needed."""
        today = datetime.now().date()
        if self.session is None or self.session_date != today:
            capital = 500000  # TODO: Load from persistent state
            self.session = DailySession(capital=capital)
            self.session_date = today
            self.orbs = {}
            self.orb_established = False
            logger.info(f"📅 New daily session created for {today} | Capital: ₹{capital:,.0f}")

    def _try_establish_orb(self):
        """Try to establish ORB from completed candles."""
        if self.orb_established:
            return

        now = datetime.now()
        # ORB needs first 30 min (9:15 - 9:45), so wait until 9:46
        if now.hour < 9 or (now.hour == 9 and now.minute < 46):
            return

        all_orbs_found = True
        for symbol, builder in self.candle_builders.items():
            if symbol in self.orbs:
                continue

            df = builder.get_dataframe()
            if df.empty:
                all_orbs_found = False
                continue

            # Get candles between 9:15 and 9:45
            orb_candles = df.between_time("09:15", "09:44")
            if len(orb_candles) >= 2:
                orb_high = orb_candles["High"].max()
                orb_low = orb_candles["Low"].min()
                orb_range = orb_high - orb_low
                price_ref = orb_candles["Close"].iloc[-1]
                range_pct = orb_range / price_ref * 100

                if 0.05 <= range_pct <= 2.5:
                    self.orbs[symbol] = {
                        "high": orb_high,
                        "low": orb_low,
                        "range": orb_range,
                    }
                    logger.info(f"📊 [{symbol}] ORB established: "
                                f"High={orb_high:.0f} Low={orb_low:.0f} Range={orb_range:.0f}")
            else:
                all_orbs_found = False

        if self.orbs:
            self.orb_established = True
            logger.info(f"✅ ORB established for {list(self.orbs.keys())}")

    def _update_cross_trends(self):
        """Update cross-index trends from current candle buffers."""
        indices_data = {}
        for symbol, builder in self.candle_builders.items():
            df = builder.get_dataframe()
            if not df.empty and len(df) > 21:
                indices_data[symbol] = df

        if len(indices_data) >= 2:
            self.cross_trends = compute_cross_index_trend(indices_data)

    def _on_candle_complete(self, symbol: str):
        """Called when a 15-minute candle completes for any index."""
        self._ensure_session()

        if self.session.is_done():
            return

        self._try_establish_orb()
        if not self.orb_established:
            return

        now = datetime.now()
        bar_time = now.strftime("%H:%M")

        # Check exits first
        if self.session.in_trade and self.session.current_position is not None:
            pos_symbol = self.session.current_position["signal"].symbol
            builder = self.candle_builders.get(pos_symbol)
            if builder and builder.current_candle:
                bar = pd.Series(builder.current_candle)
                bar.name = pd.Timestamp(now)
                trade = self.session.check_exit(bar, pd.Timestamp(now), bar_time)
                if trade:
                    self.trade_logger.log_trade(trade)
                    self._log_trade_alert(trade)

        # Check entries
        if not self.session.can_enter():
            return

        if bar_time < "09:45" or bar_time >= settings.risk.entry_cutoff_time:
            return

        # Update cross-index trends
        self._update_cross_trends()

        # Collect signals from all indices
        pending_signals = []

        for sym, builder in self.candle_builders.items():
            if sym not in self.orbs:
                continue
            if not builder.has_enough_history():
                continue

            df = builder.get_dataframe()
            df = self.strategy.compute_indicators(df)

            if df.empty:
                continue

            last_bar = df.iloc[-1]
            orb = self.orbs[sym]

            minutes_to_close = max(0, (15 * 60 + 15) - (now.hour * 60 + now.minute))
            date_str = str(now.date())

            cross_conf = get_cross_confirmation(
                self.cross_trends, date_str,
                "BUY" if last_bar["Close"] > last_bar["Open"] else "SELL",
                sym,
            )

            signal = self.strategy.check_entry_signal(
                bar=last_bar,
                orb_high=orb["high"],
                orb_low=orb["low"],
                cross_confirmation=cross_conf,
                minutes_to_close=minutes_to_close,
            )

            if signal:
                signal.symbol = sym
                signal.timestamp = pd.Timestamp(now)
                pending_signals.append(signal)

        if pending_signals:
            pending_signals.sort(key=lambda s: s.quality_score, reverse=True)
            best = pending_signals[0]

            if self.session.needs_aplus() and not best.is_aplus:
                logger.info(f"⏭️ Signal on {best.symbol} skipped (needs A+ for 3rd trade, score={best.quality_score:.0f})")
                return

            instrument = INSTRUMENTS.get(best.symbol)
            if instrument:
                pos = self.session.enter_trade(best, instrument)
                if pos:
                    self.trade_logger.log_signal(
                        pd.Timestamp(now), best.symbol, best.side,
                        best.quality_score, best.body_pct,
                        best.atr_ratio, best.rsi,
                        best.cross_index_confirmation,
                        best.is_aplus, "ENTERED",
                    )
                    self._log_entry_alert(best, pos)

    def _log_entry_alert(self, signal: Signal, pos: dict):
        """Log and alert on trade entry."""
        msg = (
            f"🟢 ENTRY: {signal.side} {signal.symbol}\n"
            f"Price: {signal.entry_price:.0f}\n"
            f"Stop: {signal.stop_price:.0f}\n"
            f"Target: {signal.target_price:.0f}\n"
            f"Lots: {pos['lots']} | Qty: {pos['quantity']}\n"
            f"Quality: {signal.quality_score:.0f}/100"
            f"{' ⭐ A+' if signal.is_aplus else ''}\n"
            f"Trade #{pos['trade_number']} today"
        )
        logger.info(msg)
        send_alert(msg)

    def _log_trade_alert(self, trade):
        """Log and alert on trade exit."""
        emoji = "✅" if trade.pnl_net > 0 else "🔴"
        msg = (
            f"{emoji} EXIT: {trade.side} {trade.symbol}\n"
            f"Entry: {trade.entry_price:.0f} → Exit: {trade.exit_price:.0f}\n"
            f"P&L: ₹{trade.pnl_net:,.0f} ({trade.exit_reason})\n"
            f"Costs: ₹{trade.tx_cost + trade.slippage_cost:,.0f}\n"
            f"Daily P&L: ₹{self.session.daily_pnl:,.0f} "
            f"({self.session.wins}W/{self.session.losses}L)"
        )
        logger.info(msg)
        send_alert(msg)

    # ─── WebSocket Callbacks ──────────────────────

    def on_connect(self, ws, response):
        logger.info("✅ Connected to Kite WebSocket")
        token_ids = list(self.token_map.keys())
        ws.subscribe(token_ids)
        ws.set_mode(ws.MODE_FULL, token_ids)  # FULL mode for proper OHLC
        logger.info(f"Subscribed to {list(self.token_map.values())} (MODE_FULL)")
        self._reconnect_count = 0

    def on_close(self, ws, code, reason):
        logger.warning(f"WebSocket closed: {code} - {reason}")
        if self.running and self._reconnect_count < self._max_reconnects:
            self._reconnect_count += 1
            logger.info(f"Attempting reconnect {self._reconnect_count}/{self._max_reconnects}...")
            time.sleep(5)
            try:
                ws.connect(threaded=True)
            except Exception as e:
                logger.error(f"Reconnect failed: {e}")

    def on_ticks(self, ws, ticks):
        for tick in ticks:
            token = tick.get("instrument_token")
            symbol = self.token_map.get(token)
            if not symbol:
                continue

            ltp = tick.get("last_price", 0)
            if ltp <= 0:
                continue

            timestamp = datetime.now()
            builder = self.candle_builders[symbol]
            candle_completed = builder.on_tick(ltp, timestamp)

            if candle_completed:
                self._on_candle_complete(symbol)

    def on_error(self, ws, code, reason):
        logger.error(f"WebSocket error: {code} - {reason}")

    # ─── Main Control ────────────────────────────

    def start(self):
        """Start the paper trading engine."""
        if KiteTicker is None:
            logger.error("kiteconnect not installed!")
            return

        if not self.api_key or not self.access_token:
            logger.error("Missing API credentials!")
            return

        self.running = True
        self._ensure_session()

        ticker = KiteTicker(self.api_key, self.access_token)
        ticker.on_ticks = self.on_ticks
        ticker.on_connect = self.on_connect
        ticker.on_close = self.on_close
        ticker.on_error = self.on_error

        logger.info("🚀 Starting Paper Trader v3.0...")
        send_alert("🚀 Income Machine Paper Trader started!")

        ticker.connect(threaded=True)

        # Keep main thread alive with periodic health checks
        try:
            while self.running:
                time.sleep(10)

                now = datetime.now()

                # EOD square-off at 15:15
                if now.hour == 15 and now.minute >= 15:
                    if self.session and self.session.in_trade:
                        logger.info("⏰ EOD Square-off triggered")
                        # Force close will happen on next tick via check_exit

                # Daily summary at 15:30
                if now.hour == 15 and now.minute == 30:
                    if self.session:
                        summary = self.session.get_summary()
                        msg = (
                            f"📊 DAILY SUMMARY\n"
                            f"Trades: {summary['trades']} "
                            f"({summary['wins']}W/{summary['losses']}L)\n"
                            f"P&L: ₹{summary['daily_pnl']:,.0f}\n"
                            f"Reason: {summary['done_reason']}"
                        )
                        logger.info(msg)
                        send_alert(msg)

                # Heartbeat every 5 minutes
                if now.minute % 5 == 0 and now.second < 12:
                    if 9 <= now.hour <= 15:
                        for sym, builder in self.candle_builders.items():
                            if builder.current_candle:
                                c = builder.current_candle
                                logger.debug(f"💓 [{sym}] LTP={c['Close']:.0f}")

        except KeyboardInterrupt:
            logger.info("Stopping Paper Trader...")
            self.running = False
            if ticker.is_connected():
                ticker.close()

    def stop(self):
        """Stop the paper trading engine."""
        self.running = False
        logger.info("Paper Trader stopped.")
        send_alert("🛑 Income Machine Paper Trader stopped.")
