#!/usr/bin/env python3
"""Compare all versions: trades, max drawdown"""
import os, pandas as pd, numpy as np, pandas_ta as ta

CSV = os.path.join(os.path.dirname(__file__), "mxf_6mo.csv")

def run(cfg, label):
    df = pd.read_csv(CSV, index_col=0, parse_dates=True)
    df['ema'] = ta.ema(df['close'], length=cfg['ema'])
    df['rsi14'] = ta.rsi(df['close'], length=14)
    adx_df = ta.adx(df['high'], df['low'], df['close'], length=14)
    if adx_df is not None:
        ac = [c for c in adx_df.columns if 'ADX' in c][0]
        df['adx'] = adx_df[ac]
    df['vm20'] = ta.sma(df['volume'], length=20)
    df['atr'] = ta.atr(df['high'], df['low'], df['close'], length=14)
    total = len(df); warmup = 200
    in_pos = False; pos = 0; ep = 0; sl = 0; be = False
    eq = 0; peak = 0; mdd = 0; nt = 0; wins = 0; ws = 0; ls = 0

    for i in range(warmup, total):
        bar = df.iloc[i]
        av = bar['atr']
        if pd.isna(av) or av <= 0: continue
        c = bar['close']
        if not in_pos:
            ema = bar['ema']; rsi = bar['rsi14']; adx = bar['adx']
            vr = bar['volume'] / bar['vm20'] if bar['vm20'] > 0 else 1.0
            if pd.isna(ema) or pd.isna(rsi) or pd.isna(adx): continue
            sig = 0
            if c < ema * 1.002 and rsi >= 40 and adx >= cfg['adx_min'] and vr >= 1.0:
                sig = 1
            elif c > ema * 0.998 and rsi <= 60 and adx >= cfg['adx_min'] and vr >= 1.0:
                sig = -1
            if sig != 0:
                pos = sig; ep = c; in_pos = True; be = False
                sl = ep - cfg['sl'] * av if sig > 0 else ep + cfg['sl'] * av
        else:
            pnl_pts = (c - ep) if pos > 0 else (ep - c)
            if (pos > 0 and bar['low'] <= sl) or (pos < 0 and bar['high'] >= sl):
                p = (sl - ep) * abs(pos) if pos > 0 else (ep - sl) * abs(pos)
                eq += p; nt += 1
                if p > 0: wins += 1; ws += p
                else: ls += abs(p)
                in_pos = False
            else:
                if not be and pnl_pts >= cfg['trig'] * av:
                    be = True; sl = ep + 2 if pos > 0 else ep - 2
                if be:
                    ts = c - (cfg['tr_a'] * av) if pos > 0 else c + (cfg['tr_a'] * av)
                    sl = max(sl, ts) if pos > 0 else min(sl, ts)
                pnl_a = pnl_pts / av if av > 0 else 0
                if pnl_a >= 1.0:
                    tight = max(cfg['cs'] - pnl_a * cfg['cd'], cfg['cm']) * av
                    ls_ = c - tight if pos > 0 else c + tight
                    sl = max(sl, ls_) if pos > 0 else min(sl, ls_)
        # track equity
        if in_pos:
            unrealized = (c - ep) * abs(pos) if pos > 0 else (ep - c) * abs(pos)
            cur_eq = eq + unrealized
        else:
            cur_eq = eq
        peak = max(peak, cur_eq)
        dd = peak - cur_eq
        mdd = max(mdd, dd)
    if in_pos:
        last = df.iloc[-1]; p = (last['close'] - ep) * abs(pos) if pos > 0 else (ep - last['close']) * abs(pos)
        eq += p; nt += 1
        if p > 0: wins += 1; ws += p
        else: ls += abs(p)
    pf = ws / ls if ls > 0 else 999; wr = wins / nt * 100 if nt > 0 else 0
    bh = df['close'].iloc[-1] - df['close'].iloc[0]
    vs = (eq / bh * 100 - 100) if bh != 0 else 0
    print(f"  {label:25s}  PnL:{eq:+7.0f}  PF:{pf:.2f}  WR:{wr:.1f}%  T:{nt:5d}  MDD:{mdd:,.0f}  vsBH:{vs:+.1f}%")

CFGS = [
    dict(ema=20, adx_min=20, sl=2.5, trig=1.0, tr_a=1.0, cs=1.3, cd=0.25, cm=0.4, label="v0.4.0 EMA20/ADX20"),
    dict(ema=20, adx_min=20, sl=3.0, trig=1.0, tr_a=1.2, cs=1.5, cd=0.15, cm=0.5, label="v0.4.1 exit opt"),
    dict(ema=13, adx_min=15, sl=3.0, trig=1.2, tr_a=1.2, cs=1.5, cd=0.15, cm=0.5, label="v0.5.0 EMA13/ADX15"),
]

print(f"{'Version':25s}  {'PnL':>7s}  {'PF':>4s}  {'WR':>5s}  {'T':>5s}  {'MDD':>6s}  {'vsB&H':>7s}")
print("-"*75)
for cfg in CFGS:
    run(cfg, cfg["label"])
