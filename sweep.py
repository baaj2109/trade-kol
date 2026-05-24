#!/usr/bin/env python3
"""Hyperparameter sweep for EMA Bounce Scalp strategy."""

import os, itertools, time
import pandas as pd
import numpy as np
import pandas_ta as ta

CSV = os.path.join(os.path.dirname(__file__), "mxf_6mo.csv")

BASE = {
    "sl_atr": 2.5,
    "be_offset": 2,
    "trail_trigger_atr": 1.0,
    "trail_atr": 1.0,
    "cont_trail_start": 1.3,
    "cont_trail_decay": 0.25,
    "cont_trail_min": 0.4,
}

def run(cfg):
    df = pd.read_csv(CSV, index_col=0, parse_dates=True)
    df['ema20'] = ta.ema(df['close'], length=20)
    df['rsi14'] = ta.rsi(df['close'], length=14)
    adx_df = ta.adx(df['high'], df['low'], df['close'], length=14)
    if adx_df is not None:
        adx_col = [c for c in adx_df.columns if 'ADX' in c][0]
        df['adx'] = adx_df[adx_col]
    df['vol_ma20'] = ta.sma(df['volume'], length=20)
    df['atr'] = ta.atr(df['high'], df['low'], df['close'], length=14)

    total = len(df)
    warmup = 100
    in_pos = False
    position = 0
    entry_price = 0
    sl_trigger = 0
    is_be = False
    total_pnl = 0
    trades = 0
    wins = 0
    win_sum = 0
    loss_sum = 0

    for i in range(warmup, total):
        bar = df.iloc[i]
        atr_val = bar['atr']
        if pd.isna(atr_val) or atr_val <= 0:
            continue
        close = bar['close']

        if not in_pos:
            ema20 = bar['ema20']
            rsi = bar['rsi14']
            adx = bar['adx']
            vol_ratio = bar['volume'] / bar['vol_ma20'] if bar['vol_ma20'] > 0 else 1.0
            if pd.isna(ema20) or pd.isna(rsi) or pd.isna(adx):
                continue

            sig = 0
            if close < ema20 * 1.002 and rsi >= 40 and adx >= 20 and vol_ratio >= 1.0:
                sig = 1
            elif close > ema20 * 0.998 and rsi <= 60 and adx >= 20 and vol_ratio >= 1.0:
                sig = -1

            if sig != 0:
                position = sig
                entry_price = close
                in_pos = True
                is_be = False
                sl_trigger = entry_price - cfg["sl_atr"] * atr_val if sig > 0 else entry_price + cfg["sl_atr"] * atr_val
        else:
            pos = position
            pnl_pts = (close - entry_price) if pos > 0 else (entry_price - close)

            if (pos > 0 and bar['low'] <= sl_trigger) or (pos < 0 and bar['high'] >= sl_trigger):
                pnl = (sl_trigger - entry_price) * abs(pos) if pos > 0 else (entry_price - sl_trigger) * abs(pos)
                total_pnl += pnl
                trades += 1
                if pnl > 0:
                    wins += 1
                    win_sum += pnl
                else:
                    loss_sum += abs(pnl)
                in_pos = False
            else:
                if not is_be and pnl_pts >= cfg["trail_trigger_atr"] * atr_val:
                    is_be = True
                    sl_trigger = entry_price + 2 if pos > 0 else entry_price - 2

                if is_be:
                    trail_sl = close - (cfg["trail_atr"] * atr_val) if pos > 0 else close + (cfg["trail_atr"] * atr_val)
                    if pos > 0:
                        sl_trigger = max(sl_trigger, trail_sl)
                    else:
                        sl_trigger = min(sl_trigger, trail_sl)

                pnl_atr = pnl_pts / atr_val if atr_val > 0 else 0
                if pnl_atr >= 1.0:
                    tight = max(cfg["cont_trail_start"] - pnl_atr * cfg["cont_trail_decay"], cfg["cont_trail_min"]) * atr_val
                    lock_sl = close - tight if pos > 0 else close + tight
                    if pos > 0:
                        sl_trigger = max(sl_trigger, lock_sl)
                    else:
                        sl_trigger = min(sl_trigger, lock_sl)

    if in_pos:
        last = df.iloc[-1]
        pnl = (last['close'] - entry_price) * abs(position) if position > 0 else (entry_price - last['close']) * abs(position)
        total_pnl += pnl
        trades += 1
        if pnl > 0:
            wins += 1
            win_sum += pnl
        else:
            loss_sum += abs(pnl)

    pf = win_sum / loss_sum if loss_sum > 0 else 999
    wr = wins / trades * 100 if trades > 0 else 0
    bh = df['close'].iloc[-1] - df['close'].iloc[0]
    vs_bh = (total_pnl / bh * 100 - 100) if bh != 0 else 0
    return total_pnl, pf, wr, trades, vs_bh


def grid_one(param, values):
    best = None
    best_pnl = -999999
    print(f"\n=== Sweeping {param} ===")
    for v in values:
        c = BASE.copy()
        c[param] = v
        pnl, pf, wr, tr, vs = run(c)
        flag = " ★" if pnl > best_pnl else ""
        if pnl > best_pnl:
            best_pnl = pnl
            best = (v, pnl, pf, wr, tr, vs)
        print(f"  {param}={v:6}  →  PnL:{pnl:+7.0f}  PF:{pf:.2f}  WR:{wr:.1f}%  Trades:{tr:5d}  vsBH:{vs:+.1f}%{flag}")
    print(f"  Best: {param}={best[0]}  PnL={best[1]:+.0f}  PF={best[2]:.2f}  WR={best[3]:.1f}%  vsBH={best[5]:+.1f}%")
    return best


t0 = time.time()

grid_one("sl_atr", [1.5, 2.0, 2.5, 3.0, 4.0])
grid_one("trail_trigger_atr", [0.5, 0.8, 1.0, 1.2, 1.5])
grid_one("trail_atr", [0.5, 0.8, 1.0, 1.2, 1.5])
grid_one("cont_trail_start", [0.8, 1.0, 1.3, 1.5, 2.0])
grid_one("cont_trail_decay", [0.15, 0.20, 0.25, 0.30, 0.35])
grid_one("cont_trail_min", [0.2, 0.3, 0.4, 0.5, 0.6])

print(f"\nDone in {time.time()-t0:.0f}s")
