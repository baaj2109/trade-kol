#!/usr/bin/env python3
"""Backtest for KOL_V1_1M strategy — bar-by-bar simulation on historical data."""

import sys, os, json, time
from datetime import datetime, timedelta
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kol_shared import calculate_kol_features, get_factor_scores
from trader_data_loader import load_profiles, load_ic_weights

# ---------------------------------------------------------------------------
# Strategy config (identical to live trade_kol_1m_full.py)
# ---------------------------------------------------------------------------
CONFIG = {
    "atr_stop_mult": 2.5,
    "be_atr_mult": 1.0,
    "trail_trigger_atr_mult": 1.5,
    "trail_atr_mult": 1.5,
    "tp_atr_mult": 3.0,
    "bias_threshold": 0.002,
    "bias_std_mult": 1.0,
    "direct_factor_weight": 0.5,
    "confirmation_bars": 3,
    "confirmation_min": 2,
    "cooldown_after_loss": 5,
    "max_position": 1,
}

# ---------------------------------------------------------------------------
# Shared state (mirrors trade_state in live code)
# ---------------------------------------------------------------------------
class State:
    position = 0               # signed quantity (+2 = 2 long, -3 = 3 short)
    entry_price = 0.0
    sl_trigger = 0.0
    is_be_active = False
    max_pnl_pts = 0.0
    total_profit = 0.0
    is_skip_generate_signal = False
    effective_threshold = CONFIG["bias_threshold"]
    signal_history = []
    cooldown_bars = 0
    last_bias = 0.0
    bias_history = []
    top_factors = []
    profiles = {}
    ic_weights = pd.DataFrame()
    bar_history = pd.DataFrame()

    def reset(self):
        self.position = 0
        self.entry_price = 0.0
        self.sl_trigger = 0.0
        self.is_be_active = False
        self.max_pnl_pts = 0.0
        self.total_profit = 0.0
        self.is_skip_generate_signal = False
        self.effective_threshold = CONFIG["bias_threshold"]
        self.signal_history = []
        self.cooldown_bars = 0
        self.last_bias = 0.0
        self.bias_history = []
        self.top_factors = []


def calc_signal(state, df):
    """Replica of calculate_indicators from live code, reads from `state`."""
    if len(df) < 50:
        return 0
    # NOTE: df already has all indicators pre-computed by the caller
    factor_scores = get_factor_scores(df)
    if not factor_scores:
        return 0

    trader_signals = []
    profiles = state.profiles
    ic_weights = state.ic_weights

    for handle, profile in profiles.items():
        if handle not in ic_weights.index:
            continue
        ic = ic_weights.loc[handle, 'ic_30d']
        weights = profile.get('weights', {})
        raw_sig = 0.0
        for factor_id, weight in weights.items():
            score = factor_scores.get(factor_id, 0.0)
            raw_sig += score * weight
        trader_signals.append(raw_sig * ic)

    if not trader_signals:
        return 0

    final_bias = sum(trader_signals) / len(trader_signals)
    # 直通因子
    direct_scores = [
        factor_scores.get('cap_momentum_5', 0.0),
        factor_scores.get('cap_rsi_deviation', 0.0),
    ]
    active = [s for s in direct_scores if s != 0.0]
    direct_bias = sum(active) / len(active) if active else 0.0
    w = CONFIG["direct_factor_weight"]
    final_bias = (1 - w) * final_bias + w * direct_bias
    state.last_bias = final_bias
    state.bias_history.append(final_bias)
    if len(state.bias_history) > 500:
        state.bias_history = state.bias_history[-500:]

    if len(state.bias_history) >= 30:
        bias_std = float(np.std(state.bias_history))
        state.effective_threshold = max(CONFIG["bias_threshold"],
                                        bias_std * CONFIG["bias_std_mult"])
    else:
        state.effective_threshold = CONFIG["bias_threshold"]

    sorted_factors = sorted(factor_scores.items(), key=lambda x: abs(x[1]), reverse=True)
    state.top_factors = [f"{k}: {v:.1f}" for k, v in sorted_factors[:3] if v != 0]

    if state.position != 0 or state.cooldown_bars > 0:
        if state.cooldown_bars > 0:
            state.cooldown_bars -= 1
        return 0

    raw_dir = 0
    if final_bias > state.effective_threshold:
        raw_dir = 1
    elif final_bias < -state.effective_threshold:
        raw_dir = -1

    state.signal_history.append(raw_dir)
    conf = CONFIG["confirmation_bars"]
    if len(state.signal_history) > conf:
        state.signal_history = state.signal_history[-conf:]

    if raw_dir != 0 and len(state.signal_history) >= conf:
        same = sum(1 for s in state.signal_history if s == raw_dir)
        if same >= CONFIG["confirmation_min"]:
            return raw_dir
    return 0


def bar_has_stopped(bar, sl, pos):
    """Return True if the stop was touched intra-bar."""
    if pos > 0 and bar['low'] <= sl:
        return True
    if pos < 0 and bar['high'] >= sl:
        return True
    return False


def is_session_end(bar_time):
    t = bar_time.time()
    return (t >= pd.Timestamp("13:40").time() and t <= pd.Timestamp("13:45").time()) or \
           (t >= pd.Timestamp("04:55").time() and t <= pd.Timestamp("05:00").time())


# ---------------------------------------------------------------------------
# Trade log helpers
# ---------------------------------------------------------------------------
TradeLog = []  # list of dicts

def log_trade(entry_dt, exit_dt, direction, qty, entry_price, exit_price, pnl, reason):
    TradeLog.append({
        "entry_time": entry_dt,
        "exit_time": exit_dt,
        "direction": "LONG" if direction > 0 else "SHORT",
        "qty": qty,
        "entry_price": entry_price,
        "exit_price": exit_price,
        "pnl": pnl,
        "reason": reason,
    })

# ---------------------------------------------------------------------------
# Main backtest
# ---------------------------------------------------------------------------
def run_backtest(df, profiles, ic_weights):
    # Pre-compute indicators ONCE on full data
    df = calculate_kol_features(df.copy())

    state = State()
    state.profiles = profiles
    state.ic_weights = ic_weights
    state.bar_history = df
    TradeLog.clear()

    in_position = False
    entry_time = None
    entry_price = 0
    direction = 0
    position_qty = 0
    exit_reason = ""

    # Warm up signal state with initial data
    calc_signal(state, df.iloc[:50])
    state.position = 0
    state.cooldown_bars = 0

    total = len(df)
    for i in range(50, total):
        bar = df.iloc[i]
        ts = bar.name
        atr_val = df['atr'].iloc[i] if 'atr' in df.columns else 0.0

        if not in_position:
            sig = calc_signal(state, df.iloc[:i+1])
            if sig != 0:
                bias = abs(state.last_bias)
                if state.effective_threshold > 0 and len(state.bias_history) >= 30:
                    ratio = bias / state.effective_threshold
                    qty = min(CONFIG["max_position"], max(1, int(ratio)))
                else:
                    qty = 1

                direction = sig
                position_qty = qty
                entry_price = bar['close']
                entry_time = ts
                state.position = direction * qty
                state.entry_price = entry_price
                state.is_be_active = False
                state.max_pnl_pts = 0.0
                sl_pts = CONFIG["atr_stop_mult"] * atr_val
                state.sl_trigger = entry_price - sl_pts if direction > 0 else entry_price + sl_pts
                in_position = True
                exit_reason = ""
        else:
            pos = state.position
            entry = state.entry_price
            pnl_pts = (bar['close'] - entry) if pos > 0 else (entry - bar['close'])
            state.max_pnl_pts = max(state.max_pnl_pts, pnl_pts)

            # Intra-bar stop check (use low/high)
            if bar_has_stopped(bar, state.sl_trigger, pos):
                exit_reason = "SL / Trailing Stop"
                exit_price = state.sl_trigger
            elif is_session_end(ts):
                exit_reason = "Session End"
                exit_price = bar['close']
            else:
                last_bias = state.last_bias
                eff_th = state.effective_threshold
                if (pos > 0 and last_bias < -eff_th) or (pos < 0 and last_bias > eff_th):
                    exit_reason = "Signal Reversal"
                    exit_price = bar['close']

            if exit_reason:
                pnl = (exit_price - entry) * abs(pos) if pos > 0 else (entry - exit_price) * abs(pos)
                state.total_profit += pnl
                log_trade(entry_time, ts, direction, position_qty, entry, exit_price, pnl, exit_reason)
                state.position = 0
                in_position = False
                if pnl < 0:
                    state.cooldown_bars = CONFIG["cooldown_after_loss"]
                exit_reason = ""
                continue

            # Breakeven
            if not state.is_be_active and pnl_pts >= CONFIG['be_atr_mult'] * atr_val:
                state.is_be_active = True
                state.sl_trigger = entry + 2 if pos > 0 else entry - 2

            # Trailing stop
            if pnl_pts >= CONFIG['trail_trigger_atr_mult'] * atr_val:
                trail_sl = bar['close'] - (CONFIG['trail_atr_mult'] * atr_val) if pos > 0 else bar['close'] + (CONFIG['trail_atr_mult'] * atr_val)
                if pos > 0:
                    state.sl_trigger = max(state.sl_trigger, trail_sl)
                else:
                    state.sl_trigger = min(state.sl_trigger, trail_sl)

            # Partial take-profit
            if abs(pos) > 1 and pnl_pts >= CONFIG['tp_atr_mult'] * atr_val:
                cover_qty = abs(pos) // 2
                cover_pnl = (bar['close'] - entry) * cover_qty if pos > 0 else (entry - bar['close']) * cover_qty
                state.total_profit += cover_pnl
                log_trade(entry_time, ts, direction, cover_qty, entry, bar['close'], cover_pnl, "Partial TP")
                if pos > 0:
                    state.position = pos - cover_qty
                else:
                    state.position = pos + cover_qty
                position_qty = abs(state.position)

        if (i + 1) % 2000 == 0:
            print(f"  Progress: {i+1}/{total} bars  |  trades: {len(TradeLog)}")

    # Close open position at end
    if in_position:
        last_bar = df.iloc[-1]
        last_ts = last_bar.name
        exit_price = last_bar['close']
        pnl = (exit_price - state.entry_price) * abs(state.position) if state.position > 0 else (state.entry_price - exit_price) * abs(state.position)
        state.total_profit += pnl
        log_trade(entry_time, last_ts, direction, position_qty, state.entry_price, exit_price, pnl, "End of Data")
        state.position = 0

    return state


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def print_report(state):
    print(f"\n{'='*60}")
    print(f"  KOL_V1_1M Backtest Report")
    print(f"{'='*60}")

    if not TradeLog:
        print("  No trades executed.")
        return

    df_trades = pd.DataFrame(TradeLog)
    df_trades['entry_time'] = pd.to_datetime(df_trades['entry_time'])
    df_trades['exit_time'] = pd.to_datetime(df_trades['exit_time'])

    total_trades = len(df_trades)
    wins = df_trades[df_trades['pnl'] > 0]
    losses = df_trades[df_trades['pnl'] < 0]
    win_rate = len(wins) / total_trades * 100 if total_trades else 0
    avg_win = wins['pnl'].mean() if len(wins) else 0.0
    avg_loss = losses['pnl'].mean() if len(losses) else 0.0
    total_pnl = df_trades['pnl'].sum()
    gross_profit = wins['pnl'].sum() if len(wins) else 0.0
    gross_loss = abs(losses['pnl'].sum()) if len(losses) else 0.0
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

    # Drawdown: cumulative PnL series
    df_trades = df_trades.sort_values('exit_time')
    df_trades['cum_pnl'] = df_trades['pnl'].cumsum()
    df_trades['peak'] = df_trades['cum_pnl'].cummax()
    df_trades['dd'] = df_trades['cum_pnl'] - df_trades['peak']
    max_dd = df_trades['dd'].min()

    # Approx Sharpe (assuming daily returns from trades → simplified)
    if len(df_trades) > 1:
        daily_pnl = df_trades.set_index('exit_time').resample('D')['pnl'].sum()
        sharpe = (daily_pnl.mean() / daily_pnl.std() * np.sqrt(252)) if daily_pnl.std() > 0 else 0.0
    else:
        sharpe = 0.0

    print(f"\n  Period:         {df_trades['entry_time'].min().strftime('%Y-%m-%d')} → {df_trades['exit_time'].max().strftime('%Y-%m-%d')}")
    print(f"  Total Trades:   {total_trades}")
    print(f"  Total PnL:      {total_pnl:+.0f} pts")
    print(f"  Win Rate:       {win_rate:.1f}%")
    print(f"  Avg Win:        {avg_win:+.1f}")
    print(f"  Avg Loss:       {avg_loss:+.1f}")
    print(f"  Profit Factor:  {profit_factor:.2f}")
    print(f"  Max Drawdown:   {max_dd:.0f} pts")
    print(f"  Sharpe (approx):{sharpe:.2f}")
    print(f"\n  Top 10 Trades:")
    cols = ['entry_time', 'exit_time', 'direction', 'qty', 'entry_price', 'exit_price', 'pnl', 'reason']
    print(df_trades.sort_values('pnl', key=abs, ascending=False).head(10).to_string(index=False, col_space=12))

    # Save CSV
    csv_path = f"backtest_kol_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
    df_trades.to_csv(csv_path, index=False)
    print(f"\n  Trade log saved → {csv_path}")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def fetch_data(days=30):
    """Fetch 1-min kbars from shioaji API."""
    import shioaji as sj
    from dotenv import load_dotenv

    load_dotenv()
    api_key = os.getenv("SHIOAJI_API_KEY")
    secret_key = os.getenv("SHIOAJI_SECRET_KEY")
    if not api_key or not secret_key:
        print("❌ SHIOAJI_API_KEY / SHIOAJI_SECRET_KEY not set in .env")
        sys.exit(1)

    api = sj.Shioaji(simulation=True)
    api.login(api_key=api_key, secret_key=secret_key)

    contract = api.Contracts.Futures["MXF"]["MXFR1"]
    print(f"Fetching {days}d of 1-min bars for MXF...")

    end = datetime.now()
    start = end - timedelta(days=days)

    bars = api.kbars(contract, start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"))
    df = pd.DataFrame({
        "open": bars.Open, "high": bars.High, "low": bars.Low,
        "close": bars.Close, "volume": bars.Volume,
    }, index=pd.to_datetime(bars.ts, unit="ns"))
    print(f"  Got {len(df)} bars.")
    return df


def load_data(path):
    """Load 1-min bars from CSV (must have columns: timestamp,open,high,low,close,volume)."""
    df = pd.read_csv(path, parse_dates=['timestamp'])
    df = df.set_index('timestamp')
    df.index.name = None
    return df


# ---------------------------------------------------------------------------
# Entry
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="KOL_V1_1M Backtest")
    parser.add_argument("--days", type=int, default=30, help="Days of data to fetch from API (default: 30)")
    parser.add_argument("--csv", type=str, help="Load from CSV instead of API")
    parser.add_argument("--save", type=str, help="Save fetched data to CSV")
    args = parser.parse_args()

    print("Loading KOL profiles and IC weights...")
    profiles = load_profiles()
    ic_weights = load_ic_weights()
    print(f"  Loaded {len(profiles)} profiles.")

    if args.csv:
        df = load_data(args.csv)
    else:
        df = fetch_data(args.days)
        if args.save:
            df.to_csv(args.save)
            print(f"  Saved → {args.save}")

    print(f"Running backtest on {len(df)} bars...")
    t0 = time.time()
    state = run_backtest(df, profiles, ic_weights)
    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.1f}s")

    print_report(state)
