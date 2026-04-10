"""
INCOME MACHINE — Session-Based Backtest Engine v3.0
====================================================
This is the REAL backtest. It processes all 3 indices simultaneously,
bar-by-bar, using the DailySession manager for trade decisions.

Features:
- Synchronized bar-by-bar processing across 3 indices
- DailySession manager enforcing 2-trade cap + A+ 3rd trade
- Proper lot-size position sizing
- Real Zerodha transaction costs
- Slippage modeling
- Train/Test split validation
- Full reporting with monthly breakdown
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from loguru import logger
from dataclasses import asdict
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from config.settings import settings, INSTRUMENTS, SignalConfig, RiskConfig
from core.session_manager import DailySession, ExecutedTrade, Signal
from core.trade_logger import TradeLogger
from strategies.intraday.momentum_intraday import (
    IntradayMomentumStrategy,
    compute_cross_index_trend,
    get_cross_confirmation,
)


def load_zerodha_data(filename: str) -> pd.DataFrame:
    file_path = BASE_DIR / "data" / "zerodha" / filename
    if not file_path.exists():
        logger.error(f"Cannot find {file_path}")
        return pd.DataFrame()

    df = pd.read_csv(file_path, parse_dates=["date"], index_col="date")
    return df


def run_session_backtest(
    bn_data: pd.DataFrame,
    nf_data: pd.DataFrame,
    sx_data: pd.DataFrame,
    initial_capital: float = 500000,
    label: str = "FULL",
) -> dict:
    """
    Run the session-based backtest across all 3 indices.

    This processes every trading day bar-by-bar across all indices
    simultaneously, with the DailySession manager controlling
    trade entry/exit decisions.
    """
    strategy = IntradayMomentumStrategy()
    trade_logger = TradeLogger(log_dir=BASE_DIR / "logs" / label.lower())

    # Compute indicators for all indices
    logger.info(f"[{label}] Computing indicators...")
    bn_data = strategy.compute_indicators(bn_data)
    nf_data = strategy.compute_indicators(nf_data)
    sx_data = strategy.compute_indicators(sx_data)

    # Compute cross-index daily trends
    logger.info(f"[{label}] Computing cross-index trends...")
    cross_trends = compute_cross_index_trend({
        "BANKNIFTY": bn_data,
        "NIFTY50": nf_data,
        "SENSEX": sx_data,
    })

    # Get all trading dates
    all_dates = sorted(list(
        set(bn_data.index.date) |
        set(nf_data.index.date) |
        set(sx_data.index.date)
    ))

    logger.info(f"[{label}] Backtesting {len(all_dates)} trading days: {all_dates[0]} → {all_dates[-1]}")

    capital = initial_capital
    peak_capital = capital
    all_trades: list = []
    daily_results: list = []
    equity_curve: list = []

    for trade_date in all_dates:
        date_str = str(trade_date)

        # Get day data for each index
        bn_day = bn_data[bn_data.index.date == trade_date]
        nf_day = nf_data[nf_data.index.date == trade_date]
        sx_day = sx_data[sx_data.index.date == trade_date]

        # Need minimum bars
        indices_day = {}
        if len(bn_day) >= 6:
            indices_day["BANKNIFTY"] = bn_day
        if len(nf_day) >= 6:
            indices_day["NIFTY50"] = nf_day
        if len(sx_day) >= 6:
            indices_day["SENSEX"] = sx_day

        if not indices_day:
            continue

        # Check kill switch: drawdown from peak
        drawdown_pct = (peak_capital - capital) / peak_capital * 100
        if drawdown_pct >= settings.risk.kill_switch_drawdown_pct:
            logger.warning(f"[{date_str}] KILL SWITCH: {drawdown_pct:.1f}% drawdown. Stopping all trading.")
            break

        # Create daily session
        session = DailySession(capital=capital)

        # Compute ORBs for each index
        orbs = {}
        post_orb_data = {}
        for symbol, day_data in indices_day.items():
            orb = strategy.get_orb(day_data, settings.risk.orb_minutes)
            if orb is not None:
                orbs[symbol] = orb
                post_orb_data[symbol] = day_data.iloc[orb["bar_count"]:]

        if not orbs:
            continue

        # Get all post-ORB timestamps across all indices (unified timeline)
        all_timestamps = set()
        for symbol, post_data in post_orb_data.items():
            all_timestamps.update(post_data.index)
        all_timestamps = sorted(all_timestamps)

        # Bar-by-bar processing across all indices simultaneously
        for timestamp in all_timestamps:
            if session.is_done():
                break

            bar_time = timestamp.strftime("%H:%M")

            # ── CHECK EXITS FIRST ──
            if session.in_trade and session.current_position is not None:
                pos_symbol = session.current_position["signal"].symbol
                if pos_symbol in post_orb_data and timestamp in post_orb_data[pos_symbol].index:
                    bar = post_orb_data[pos_symbol].loc[timestamp]
                    trade = session.check_exit(bar, timestamp, bar_time)
                    if trade is not None:
                        trade_logger.log_trade(trade)
                        all_trades.append(trade)

                        if trade.exit_reason == "EOD":
                            break

            # ── CHECK ENTRIES ──
            if (
                session.can_enter()
                and bar_time >= "09:45"
                and bar_time < settings.risk.entry_cutoff_time
            ):
                # Collect signals from all indices at this timestamp
                pending_signals: list = []

                for symbol, post_data in post_orb_data.items():
                    if timestamp not in post_data.index:
                        continue

                    bar = post_data.loc[timestamp]
                    orb = orbs[symbol]

                    # Minutes to market close
                    minutes_to_close = max(0, (15 * 60 + 15) - (timestamp.hour * 60 + timestamp.minute))

                    # Get cross-index confirmation for this signal direction
                    # We check both BUY and SELL possibilities
                    for check_side in ["BUY", "SELL"]:
                        cross_conf = get_cross_confirmation(
                            cross_trends, date_str, check_side, symbol
                        )

                    # Let strategy check if bar generates a signal
                    # Get the best cross confirmation for whatever signal comes out
                    signal = strategy.check_entry_signal(
                        bar=bar,
                        orb_high=orb["high"],
                        orb_low=orb["low"],
                        cross_confirmation=get_cross_confirmation(
                            cross_trends, date_str,
                            "BUY" if bar["Close"] > bar["Open"] else "SELL",
                            symbol,
                        ),
                        minutes_to_close=minutes_to_close,
                    )

                    if signal is not None:
                        signal.symbol = symbol
                        signal.timestamp = timestamp
                        pending_signals.append(signal)

                if pending_signals:
                    # Sort by quality score (highest first)
                    pending_signals.sort(key=lambda s: s.quality_score, reverse=True)
                    best_signal = pending_signals[0]

                    # If session needs A+, check
                    if session.needs_aplus() and not best_signal.is_aplus:
                        continue  # Skip — not good enough for 3rd trade

                    # Enter the best signal
                    instrument = INSTRUMENTS.get(best_signal.symbol)
                    if instrument:
                        pos = session.enter_trade(best_signal, instrument)
                        if pos:
                            trade_logger.log_signal(
                                timestamp, best_signal.symbol, best_signal.side,
                                best_signal.quality_score, best_signal.body_pct,
                                best_signal.atr_ratio, best_signal.rsi,
                                best_signal.cross_index_confirmation,
                                best_signal.is_aplus, "ENTERED"
                            )

        # EOD: Force close any open position
        if session.in_trade and session.current_position is not None:
            pos_symbol = session.current_position["signal"].symbol
            if pos_symbol in post_orb_data and len(post_orb_data[pos_symbol]) > 0:
                last_bar = post_orb_data[pos_symbol].iloc[-1]
                last_ts = post_orb_data[pos_symbol].index[-1]
                trade = session.check_exit(last_bar, last_ts, "15:15")
                if trade is not None:
                    trade_logger.log_trade(trade)
                    all_trades.append(trade)

        # Update capital
        summary = session.get_summary()
        capital += summary["daily_pnl"]
        peak_capital = max(peak_capital, capital)

        daily_results.append({
            "date": date_str,
            "trades": summary["trades"],
            "wins": summary["wins"],
            "losses": summary["losses"],
            "daily_pnl": summary["daily_pnl"],
            "capital": capital,
            "done_reason": summary["done_reason"],
        })

        equity_curve.append({
            "date": pd.Timestamp(trade_date),
            "equity": capital,
            "daily_pnl": summary["daily_pnl"],
        })

        trade_logger.log_daily_summary(
            date_str, summary["trades"], summary["wins"],
            summary["losses"], summary["daily_pnl"],
            capital, summary["done_reason"],
        )

    # Compile results
    return compile_results(all_trades, equity_curve, daily_results, initial_capital, capital, label)


def compile_results(
    trades: list,
    equity_curve: list,
    daily_results: list,
    initial_capital: float,
    final_capital: float,
    label: str,
) -> dict:
    """Compile comprehensive results."""
    equity_df = pd.DataFrame(equity_curve).set_index("date") if equity_curve else pd.DataFrame()
    daily_df = pd.DataFrame(daily_results)

    if not trades:
        logger.warning(f"[{label}] No trades executed!")
        return {"total_trades": 0, "label": label}

    total_trades = len(trades)
    wins = [t for t in trades if t.pnl_net > 0]
    losses = [t for t in trades if t.pnl_net <= 0]
    win_rate = len(wins) / total_trades * 100

    total_pnl = sum(t.pnl_net for t in trades)
    total_tx_costs = sum(t.tx_cost for t in trades)
    total_slippage = sum(t.slippage_cost for t in trades)
    gross_profit = sum(t.pnl_net for t in wins) if wins else 0
    gross_loss = abs(sum(t.pnl_net for t in losses)) if losses else 1

    # Daily stats
    trading_days = len(daily_df)
    days_with_trades = daily_df[daily_df["trades"] > 0]
    profitable_days = (days_with_trades["daily_pnl"] > 0).sum() if len(days_with_trades) > 0 else 0

    # Drawdown
    if len(equity_df) > 0:
        eq = equity_df["equity"]
        rolling_max = eq.cummax()
        drawdown = (eq - rolling_max) / rolling_max * 100
        max_dd = abs(drawdown.min())
    else:
        max_dd = 0

    # Consecutive losses
    max_consec_loss = 0
    current_streak = 0
    for t in trades:
        if t.pnl_net <= 0:
            current_streak += 1
            max_consec_loss = max(max_consec_loss, current_streak)
        else:
            current_streak = 0

    # Sharpe ratio (using rolling capital for proper calculation)
    if len(days_with_trades) > 1:
        # Use capital at the START of each day for returns
        daily_returns = []
        for _, row in days_with_trades.iterrows():
            day_capital = row["capital"] - row["daily_pnl"]  # Capital at start of day
            if day_capital > 0:
                daily_returns.append(row["daily_pnl"] / day_capital)
        if daily_returns and np.std(daily_returns) > 0:
            # Annualize using actual trading days ratio
            trading_days_ratio = len(days_with_trades) / max(trading_days, 1)
            annualization_factor = np.sqrt(252 * trading_days_ratio)
            sharpe = (np.mean(daily_returns) / np.std(daily_returns)) * annualization_factor
        else:
            sharpe = 0
    else:
        sharpe = 0

    # Exit reason breakdown
    exit_reasons = {}
    for t in trades:
        r = t.exit_reason
        if r not in exit_reasons:
            exit_reasons[r] = {"count": 0, "pnl": 0}
        exit_reasons[r]["count"] += 1
        exit_reasons[r]["pnl"] += t.pnl_net

    # Monthly breakdown
    if len(daily_df) > 0:
        daily_df["month"] = pd.to_datetime(daily_df["date"]).dt.to_period("M")
        monthly = daily_df.groupby("month").agg(
            trades=("trades", "sum"),
            pnl=("daily_pnl", "sum"),
            days=("date", "count"),
            wins=("wins", "sum"),
            losses=("losses", "sum"),
        ).reset_index()
    else:
        monthly = pd.DataFrame()

    # Trade frequency analysis
    avg_trades_per_day = total_trades / max(len(days_with_trades), 1)
    zero_trade_days = trading_days - len(days_with_trades)

    # Per-symbol breakdown
    symbol_stats = {}
    for symbol in set(t.symbol for t in trades):
        sym_trades = [t for t in trades if t.symbol == symbol]
        sym_wins = [t for t in sym_trades if t.pnl_net > 0]
        symbol_stats[symbol] = {
            "trades": len(sym_trades),
            "wins": len(sym_wins),
            "win_rate": len(sym_wins) / len(sym_trades) * 100,
            "pnl": sum(t.pnl_net for t in sym_trades),
            "avg_pnl": np.mean([t.pnl_net for t in sym_trades]),
        }

    # Annualized return
    years = trading_days / 252
    if years > 0 and final_capital > 0 and initial_capital > 0:
        annualized_return = ((final_capital / initial_capital) ** (1 / years) - 1) * 100
    else:
        annualized_return = 0

    result = {
        "label": label,
        "initial_capital": initial_capital,
        "final_capital": final_capital,
        "total_return_pct": (final_capital - initial_capital) / initial_capital * 100,
        "annualized_return_pct": annualized_return,
        "total_pnl": total_pnl,
        "total_tx_costs": total_tx_costs,
        "total_slippage": total_slippage,
        "total_trades": total_trades,
        "trading_days": trading_days,
        "days_with_trades": len(days_with_trades),
        "zero_trade_days": zero_trade_days,
        "avg_trades_per_active_day": avg_trades_per_day,
        "winning_trades": len(wins),
        "losing_trades": len(losses),
        "win_rate": win_rate,
        "profit_factor": gross_profit / max(gross_loss, 1),
        "avg_win": np.mean([t.pnl_net for t in wins]) if wins else 0,
        "avg_loss": np.mean([t.pnl_net for t in losses]) if losses else 0,
        "largest_win": max(t.pnl_net for t in trades),
        "largest_loss": min(t.pnl_net for t in trades),
        "avg_daily_pnl_active": days_with_trades["daily_pnl"].mean() if len(days_with_trades) > 0 else 0,
        "profitable_days": profitable_days,
        "profitable_days_pct": profitable_days / max(len(days_with_trades), 1) * 100,
        "max_drawdown_pct": max_dd,
        "max_consecutive_losses": max_consec_loss,
        "sharpe_ratio": sharpe,
        "exit_reasons": exit_reasons,
        "symbol_stats": symbol_stats,
        "equity_curve": equity_df,
        "daily_results": daily_df,
        "monthly_results": monthly,
        "trades": trades,
    }

    print_report(result)
    return result


def print_report(r: dict):
    """Print the income machine report."""
    label = r["label"]
    print(f"""
╔══════════════════════════════════════════════════════════════════╗
║     INCOME MACHINE v3.0 — [{label:^10}] RESULTS                ║
╠══════════════════════════════════════════════════════════════════╣
║ CAPITAL                                                         ║
║   Initial Capital:    ₹{r['initial_capital']:>12,.0f}                          ║
║   Final Capital:      ₹{r['final_capital']:>12,.0f}                          ║
║   Total P&L:          ₹{r['total_pnl']:>12,.0f}                          ║
║   Total Return:        {r['total_return_pct']:>11.2f}%                          ║
║   Annualized Return:   {r['annualized_return_pct']:>11.2f}%                          ║
╠══════════════════════════════════════════════════════════════════╣
║ COSTS (Reality Check)                                           ║
║   Transaction Costs:  ₹{r['total_tx_costs']:>12,.0f}                          ║
║   Slippage Costs:     ₹{r['total_slippage']:>12,.0f}                          ║
╠══════════════════════════════════════════════════════════════════╣
║ DAILY INCOME                                                    ║
║   Avg Daily P&L:      ₹{r['avg_daily_pnl_active']:>12,.0f}  (active days)        ║
║   Avg Trades/Day:      {r['avg_trades_per_active_day']:>11.1f}  (active days)        ║
║   Profitable Days:     {r['profitable_days_pct']:>11.1f}%                          ║
║   Trading Days:        {r['trading_days']:>11}                           ║
║   Days with Trades:    {r['days_with_trades']:>11}                           ║
║   Zero-Trade Days:     {r['zero_trade_days']:>11}                           ║
╠══════════════════════════════════════════════════════════════════╣
║ TRADE STATS                                                     ║
║   Total Trades:        {r['total_trades']:>11}                           ║
║   Win Rate:            {r['win_rate']:>11.1f}%                          ║
║   Profit Factor:       {r['profit_factor']:>11.2f}                           ║
║   Avg Win:            ₹{r['avg_win']:>12,.0f}                          ║
║   Avg Loss:           ₹{r['avg_loss']:>12,.0f}                          ║
║   Largest Win:        ₹{r['largest_win']:>12,.0f}                          ║
║   Largest Loss:       ₹{r['largest_loss']:>12,.0f}                          ║
║   Sharpe Ratio:        {r['sharpe_ratio']:>11.2f}                           ║
╠══════════════════════════════════════════════════════════════════╣
║ RISK                                                            ║
║   Max Drawdown:        {r['max_drawdown_pct']:>11.2f}%                          ║
║   Max Consec. Losses:  {r['max_consecutive_losses']:>11}                           ║
╚══════════════════════════════════════════════════════════════════╝
""")

    # Exit reasons
    print("─── EXIT REASONS ───")
    for reason, stats in r["exit_reasons"].items():
        avg = stats["pnl"] / max(stats["count"], 1)
        print(f"  {reason:<15} {stats['count']:>5} trades | "
              f"Total: ₹{stats['pnl']:>10,.0f} | Avg: ₹{avg:>8,.0f}")

    # Edge calculation
    avg_win = r['avg_win']
    avg_loss = abs(r['avg_loss'])
    breakeven = (avg_loss / (avg_win + avg_loss) * 100) if (avg_win + avg_loss) > 0 else 50.0
    print(f"\n  Breakeven win rate needed: {breakeven:.1f}%")
    print(f"  Our actual win rate:        {r['win_rate']:.1f}%")
    edge = r['win_rate'] - breakeven
    print(f"  Edge over breakeven:        {edge:+.1f}%")

    # Per-symbol stats
    print("\n─── PER-INDEX BREAKDOWN ───")
    for sym, stats in r.get("symbol_stats", {}).items():
        print(f"  {sym:<12} {stats['trades']:>5} trades | "
              f"WR: {stats['win_rate']:>5.1f}% | "
              f"P&L: ₹{stats['pnl']:>10,.0f} | "
              f"Avg: ₹{stats['avg_pnl']:>8,.0f}")

    # Monthly P&L
    if len(r.get("monthly_results", [])) > 0:
        print("\n─── MONTHLY P&L BREAKDOWN ───")
        print(f"  {'Month':<12} {'Trades':>7} {'Wins':>6} {'Losses':>6} {'P&L':>12} {'Days':>6}")
        print("  " + "-" * 55)
        profitable_months = 0
        for _, row in r["monthly_results"].iterrows():
            marker = "✅" if row["pnl"] > 0 else "❌"
            if row["pnl"] > 0:
                profitable_months += 1
            print(f"  {str(row['month']):<12} {int(row['trades']):>7} "
                  f"{int(row['wins']):>6} {int(row['losses']):>6} "
                  f"₹{row['pnl']:>10,.0f} {int(row['days']):>6} {marker}")
        total_months = len(r["monthly_results"])
        print(f"\n  Profitable months: {profitable_months}/{total_months} "
              f"({profitable_months/max(total_months,1)*100:.0f}%)")


def run_full_backtest():
    """
    Run the complete Income Machine backtest:
    1. TRAIN: COVID (2020-01) → 2023-12
    2. TEST:  2024-01 → Present (out-of-sample validation)
    3. FULL:  All available data
    """
    logger.info("=" * 70)
    logger.info("  INCOME MACHINE v3.0 — FULL BACKTEST SUITE")
    logger.info("=" * 70)

    # Load data
    logger.info("Loading 15-minute data...")
    bn_data = load_zerodha_data("BANKNIFTY_15m.csv")
    nf_data = load_zerodha_data("NIFTY50_15m.csv")
    sx_data = load_zerodha_data("SENSEX_15m.csv")

    if bn_data.empty or nf_data.empty or sx_data.empty:
        logger.error("Missing data files!")
        return

    logger.info(f"Data range: {bn_data.index[0]} → {bn_data.index[-1]}")
    logger.info(f"Total bars: BN={len(bn_data)}, NF={len(nf_data)}, SX={len(sx_data)}")

    # ─── TRAIN PERIOD: 2020-01 → 2023-12 ───
    train_start = "2020-01-01"
    train_end = "2023-12-31"

    bn_train = bn_data[train_start:train_end]
    nf_train = nf_data[train_start:train_end]
    sx_train = sx_data[train_start:train_end]

    print("\n" + "█" * 70)
    print("  TRAIN PERIOD: COVID-19 Start → Dec 2023")
    print("  (This is what the model learned from)")
    print("█" * 70)

    train_results = run_session_backtest(
        bn_train, nf_train, sx_train,
        initial_capital=500000,
        label="TRAIN",
    )

    # ─── TEST PERIOD: 2024-01 → Present ───
    test_start = "2024-01-01"

    bn_test = bn_data[test_start:]
    nf_test = nf_data[test_start:]
    sx_test = sx_data[test_start:]

    print("\n" + "█" * 70)
    print("  TEST PERIOD: Jan 2024 → Present (OUT-OF-SAMPLE)")
    print("  (This is the TRUTH — data the model has NEVER seen)")
    print("█" * 70)

    test_results = run_session_backtest(
        bn_test, nf_test, sx_test,
        initial_capital=500000,
        label="TEST",
    )

    # ─── FULL PERIOD: All available data ───
    print("\n" + "█" * 70)
    print("  FULL PERIOD: All Available Data (2019 → Present)")
    print("█" * 70)

    full_results = run_session_backtest(
        bn_data, nf_data, sx_data,
        initial_capital=500000,
        label="FULL",
    )

    # ─── COMPARISON ───
    print("\n" + "=" * 70)
    print("  TRAIN vs TEST COMPARISON (The Moment of Truth)")
    print("=" * 70)

    for metric, fmt in [
        ("win_rate", "{:.1f}%"),
        ("profit_factor", "{:.2f}"),
        ("avg_daily_pnl_active", "₹{:,.0f}"),
        ("max_drawdown_pct", "{:.2f}%"),
        ("avg_trades_per_active_day", "{:.1f}"),
        ("profitable_days_pct", "{:.1f}%"),
        ("sharpe_ratio", "{:.2f}"),
    ]:
        train_val = train_results.get(metric, 0)
        test_val = test_results.get(metric, 0)
        if isinstance(train_val, (int, float)) and isinstance(test_val, (int, float)):
            train_str = fmt.format(train_val)
            test_str = fmt.format(test_val)
            diff = test_val - train_val
            status = "✅" if abs(diff) < train_val * 0.15 else "⚠️"
            print(f"  {metric:<30} TRAIN: {train_str:>12}  TEST: {test_str:>12}  {status}")

    print("\n" + "=" * 70)
    if test_results.get("total_trades", 0) > 0:
        test_wr = test_results["win_rate"]
        train_wr = train_results.get("win_rate", 0)
        if test_wr >= train_wr * 0.85:
            print("  ✅ OUT-OF-SAMPLE VALIDATION: PASSED")
            print(f"     Test win rate ({test_wr:.1f}%) is within acceptable range of train ({train_wr:.1f}%)")
        else:
            print("  ⚠️  OUT-OF-SAMPLE VALIDATION: WARNING")
            print(f"     Test win rate ({test_wr:.1f}%) dropped significantly from train ({train_wr:.1f}%)")
            print("     The model may be partially overfit. Proceed with caution.")
    print("=" * 70)


if __name__ == "__main__":
    run_full_backtest()
