#!/usr/bin/env python3
"""EMA Bounce Scalp — 1-min ES/MES 均線反彈策略

重點：
  1. EMA(20) 均線反彈 + RSI(14) + ADX(14) + 成交量過 20MA
  2. 初始停損 2.5 × ATR
  3. 獲利達 1.0 × ATR 後啟動移動停損
  4. 連續鎖利：獲利每多 1×ATR，trail 縮緊 0.25×ATR（最小 0.4×ATR）
  5. 只開一口，不用 TP 分批出場

改編自 hockeybrown2011 / TradingView ES 1m EMA Bounce Scalp
"""

import sys, os, time
import pandas as pd
import numpy as np
import pandas_ta as ta

CSV = os.path.join(os.path.dirname(__file__), "mxf_6mo.csv")

CONFIG = {
    "ema_fast": 13,
    "rsi_len": 14,
    "rsi_long_min": 40,
    "rsi_short_max": 60,
    "adx_len": 14,
    "adx_min": 15,
    "vol_mult": 1.0,
    "atr_len": 14,
    "sl_atr": 3.5,
    "be_atr": 0.20,
    "trail_trigger_atr": 1.2,
    "trail_atr": 1.2,
    "cont_trail_start": 1.5,
    "cont_trail_decay": 0.15,
    "cont_trail_min": 0.4,
    "max_bars": 30,
}

logs = []

def log_trade(entry_dt, exit_dt, direction, entry_px, exit_px, pnl, reason):
    logs.append({
        "entry_time": entry_dt, "exit_time": exit_dt,
        "direction": "LONG" if direction > 0 else "SHORT",
        "entry_price": entry_px, "exit_price": exit_px,
        "pnl": pnl, "reason": reason,
    })

def run():
    df = pd.read_csv(CSV, index_col=0, parse_dates=True)
    print(f"Loaded {len(df)} bars")
    df = df.copy()

    cfg = CONFIG
    df['ema20'] = ta.ema(df['close'], length=cfg["ema_fast"])
    df['rsi14'] = ta.rsi(df['close'], length=cfg["rsi_len"])
    adx_df = ta.adx(df['high'], df['low'], df['close'], length=cfg["adx_len"])
    if adx_df is not None:
        adx_col = [c for c in adx_df.columns if 'ADX' in c][0]
        df['adx'] = adx_df[adx_col]
    df['vol_ma20'] = ta.sma(df['volume'], length=20)
    df['atr'] = ta.atr(df['high'], df['low'], df['close'], length=cfg["atr_len"])

    total = len(df)
    warmup = 100
    total_pnl = 0
    in_position = False
    position = 0
    entry_price = 0
    entry_time = None
    sl_trigger = 0
    is_be_active = False
    entry_bar_idx = 0

    for i in range(warmup, total):
        bar = df.iloc[i]
        atr_val = bar['atr']
        if pd.isna(atr_val) or atr_val <= 0:
            continue

        close = bar['close']

        if not in_position:
            ema20 = bar['ema20']
            rsi = bar['rsi14']
            adx = bar['adx']
            vol_ratio = bar['volume'] / bar['vol_ma20'] if bar['vol_ma20'] > 0 else 1.0
            if pd.isna(ema20) or pd.isna(rsi) or pd.isna(adx):
                continue

            sig = 0
            if close < ema20 * 1.002 and rsi >= cfg["rsi_long_min"] and adx >= cfg["adx_min"] and vol_ratio >= cfg["vol_mult"]:
                sig = 1
            elif close > ema20 * 0.998 and rsi <= cfg["rsi_short_max"] and adx >= cfg["adx_min"] and vol_ratio >= cfg["vol_mult"]:
                sig = -1

            if sig != 0:
                position = sig
                entry_price = round(close)
                entry_time = bar.name
                in_position = True
                is_be_active = False
                entry_bar_idx = i
                sl_pts = cfg["sl_atr"] * atr_val
                sl_trigger = round(entry_price - sl_pts) if sig > 0 else round(entry_price + sl_pts)
        else:
            pos = position
            pnl_pts = (close - entry_price) if pos > 0 else (entry_price - close)

            exit_reason = ""
            exit_price = 0

            # 時間出場：持倉超過 N 根 K 線
            if cfg["max_bars"] < 99999 and (i - entry_bar_idx) >= cfg["max_bars"]:
                exit_reason = "MaxBars"
                exit_price = round(close)

            # 觸及停損
            if (pos > 0 and bar['low'] <= sl_trigger) or (pos < 0 and bar['high'] >= sl_trigger):
                exit_reason = "Stop"
                exit_price = round(sl_trigger)
            elif not exit_reason:
                if not is_be_active and pnl_pts >= cfg["trail_trigger_atr"] * atr_val:
                    be_offset = round(cfg["be_atr"] * atr_val) if cfg["be_atr"] > 0 else 2
                    is_be_active = True
                    sl_trigger = round(entry_price + be_offset if pos > 0 else entry_price - be_offset)

                if is_be_active:
                    trail_sl = round(close - (cfg["trail_atr"] * atr_val) if pos > 0 else close + (cfg["trail_atr"] * atr_val))
                    if pos > 0:
                        sl_trigger = max(sl_trigger, trail_sl)
                    else:
                        sl_trigger = min(sl_trigger, trail_sl)

                pnl_atr = pnl_pts / atr_val if atr_val > 0 else 0
                if pnl_atr >= 1.0:
                    tight_trail = max(cfg["cont_trail_start"] - pnl_atr * cfg["cont_trail_decay"], cfg["cont_trail_min"]) * atr_val
                    lock_sl = round(close - tight_trail if pos > 0 else close + tight_trail)
                    if pos > 0:
                        sl_trigger = max(sl_trigger, lock_sl)
                    else:
                        sl_trigger = min(sl_trigger, lock_sl)

            if exit_reason:
                pnl = (exit_price - entry_price) * abs(pos) if pos > 0 else (entry_price - exit_price) * abs(pos)
                total_pnl += pnl
                log_trade(entry_time, bar.name, position, entry_price, exit_price, pnl, exit_reason)
                in_position = False
                position = 0

        if (i + 1) % 20000 == 0:
            print(f"  Progress: {i+1}/{total} bars  |  trades: {len(logs)}")

    if in_position:
        last = df.iloc[-1]
        pnl = (round(last['close']) - entry_price) * abs(position) if position > 0 else (entry_price - round(last['close'])) * abs(position)
        total_pnl += pnl
        log_trade(entry_time, last.name, position, entry_price, last['close'], pnl, "End")

    wins = [t for t in logs if t['pnl'] > 0]
    losses = [t for t in logs if t['pnl'] <= 0]
    longs = [t for t in logs if t['direction'] == 'LONG']
    shorts = [t for t in logs if t['direction'] == 'SHORT']
    long_pnl = sum(t['pnl'] for t in longs)
    short_pnl = sum(t['pnl'] for t in shorts)
    avg_w = np.mean([t['pnl'] for t in wins]) if wins else 0
    avg_l = np.mean([t['pnl'] for t in losses]) if losses else 0
    pf = sum(t['pnl'] for t in wins) / abs(sum(t['pnl'] for t in losses)) if losses else 999
    bh = df['close'].iloc[-1] - df['close'].iloc[0]

    print(f"""
============================================
  EMA Bounce Scalp (MXF 1m)
============================================
  Period:     {df.index[0]} → {df.index[-1]}
  Trades:     {len(logs)}
  Total PnL:  {total_pnl:+.0f} pts
  Win Rate:   {len(wins)/len(logs)*100:.1f}%  ({len(wins)}W / {len(losses)}L)
  Avg Win:    {avg_w:.1f}
  Avg Loss:   {avg_l:.1f}
  Profit Factor: {pf:.2f}
  Long PnL:   {long_pnl:+.0f}  ({len(longs)} trades)
  Short PnL:  {short_pnl:+.0f}  ({len(shorts)} trades)
  Buy & Hold: {bh:.0f} pts
  vs B&H:     {total_pnl/bh*100-100:+.1f}%
============================================
""")

if __name__ == "__main__":
    t0 = time.time()
    run()
    print(f"Done in {time.time()-t0:.1f}s")
