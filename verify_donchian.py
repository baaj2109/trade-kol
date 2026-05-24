"""Detailed analysis of best Donchian configs."""
import pandas as pd
import numpy as np

df = pd.read_csv('/Users/kehwaweng/Desktop/trade/trade-kol/mxf_3yr_60min.csv')
df['time'] = pd.to_datetime(df['time'])
df = df.sort_values('time').reset_index(drop=True)

COST = 2.44
n = len(df)
o, h, l, c = df['open'].values, df['high'].values, df['low'].values, df['close'].values

MAX_PERIOD = 100
roll_h_max = {}
roll_l_min = {}
for p in range(1, MAX_PERIOD + 1):
    roll_h_max[p] = pd.Series(h).rolling(p, min_periods=1).max().values
    roll_l_min[p] = pd.Series(l).rolling(p, min_periods=1).min().values

def bt_detailed(enter, exit_p, mid):
    trades = []
    pos = 0
    entry_price = 0.0
    entry_idx = 0
    
    for i in range(max(enter, exit_p) + 1, n):
        be_hi = roll_h_max[enter][i-1]
        bx_hi = roll_h_max[exit_p][i]
        bx_lo = roll_l_min[exit_p][i]
        bx = (bx_hi + bx_lo) * 0.5 if mid else bx_lo
        
        if pos == 0:
            if h[i] >= be_hi:
                pos = 1
                entry_price = max(o[i], be_hi)
                entry_idx = i
        elif pos == 1:
            if l[i] <= bx:
                pnl = bx - entry_price
                trades.append({
                    'entry': entry_idx, 'exit': i,
                    'entry_price': entry_price, 'exit_price': bx,
                    'pnl': pnl, 'bars': i - entry_idx
                })
                pos = 0
    
    return trades

# Analyze the best config
enter, exit_p, mid = 14, 60, True
trades = bt_detailed(enter, exit_p, mid)

pnls = [t['pnl'] for t in trades]
bars = [t['bars'] for t in trades]
wins = [t for t in trades if t['pnl'] > 0]
losses = [t for t in trades if t['pnl'] <= 0]
gross = sum(pnls)
net = gross - len(trades) * COST
BH = c[-1] - c[0]

print(f"=== enter={enter}, exit={exit_p}, mid={mid} ===")
print(f"Trades: {len(trades)}")
print(f"Gross: {gross:+.0f}")
print(f"Cost: {len(trades)*COST:.0f}")
print(f"Net: {net:+.0f}")
print(f"B&H: {BH:+.0f}")
print(f"vsBH: {net-BH:+.0f}")
print(f"Win%: {len(wins)/len(trades)*100:.1f}%")
if wins:
    print(f"Avg Win: {np.mean([t['pnl'] for t in wins]):+.0f}")
    print(f"Avg Loss: {np.mean([t['pnl'] for t in losses]):+.0f}")
    print(f"W/L Ratio: {abs(np.mean([t['pnl'] for t in wins]) / np.mean([t['pnl'] for t in losses])):.1f}")
print(f"Avg Bars: {np.mean(bars):.1f}")
print(f"Med Bars: {np.median(bars):.0f}")
print(f"Max Bars: {max(bars)}")
print(f"Min Bars: {min(bars)}")

# Trade distribution
sorted_pnls = sorted(pnls)
print(f"\nTop 5 losers: {[f'{p:.0f}' for p in sorted_pnls[:5]]}")
print(f"Top 5 winners: {[f'{p:.0f}' for p in sorted_pnls[-5:]]}")
print(f"\nWin distribution:")
ranges = [(0, 0), (1, 50), (51, 100), (101, 500), (501, 1000), (1001, 5000), (5001, 10000), (10001, float('inf'))]
for lo, hi in ranges:
    cnt = sum(1 for t in trades if lo < t['pnl'] <= hi)
    if cnt > 0:
        lab = f"+{lo}" if lo == 0 else f"{lo}-{hi}"
        print(f"  {lab:>12}: {cnt:>4} trades")

# Yearly breakdown
print(f"\nYearly breakdown:")
df['year'] = df['time'].dt.year
for yr in sorted(df['year'].unique()):
    yr_trades = [t for t in trades if df.loc[t['entry'], 'year'] == yr]
    if yr_trades:
        yr_gross = sum(t['pnl'] for t in yr_trades)
        yr_net = yr_gross - len(yr_trades) * COST
        yr_win = sum(1 for t in yr_trades if t['pnl'] > 0)
        print(f"  {yr}: {len(yr_trades):>4} trades, gross={yr_gross:+.0f}, net={yr_net:+.0f}, win%={yr_win/len(yr_trades)*100:.0f}%")

# Also check 3,60 config
print(f"\n{'='*60}")
enter2, exit2, mid2 = 3, 60, True
trades2 = bt_detailed(enter2, exit2, mid2)
pnls2 = [t['pnl'] for t in trades2]
gross2 = sum(pnls2)
net2 = gross2 - len(trades2) * COST
wins2 = [t for t in trades2 if t['pnl'] > 0]

print(f"=== enter={enter2}, exit={exit2}, mid={mid2} ===")
print(f"Trades: {len(trades2)}")
print(f"Gross: {gross2:+.0f}, Net: {net2:+.0f}")
print(f"Win%: {len(wins2)/len(trades2)*100:.1f}%")
if wins2:
    print(f"Avg Win: {np.mean([t['pnl'] for t in wins2]):+.0f}")
    print(f"Avg Loss: {np.mean([t['pnl'] for t in trades2 if t['pnl'] <= 0]):+.0f}")

# Biggest winners/losers
sorted2 = sorted(pnls2)
print(f"Top 5 losers: {[f'{p:.0f}' for p in sorted2[:5]]}")
print(f"Top 5 winners: {[f'{p:.0f}' for p in sorted2[-5:]]}")
print(f"Bars: avg={np.mean([t['bars'] for t in trades2]):.1f}, max={max([t['bars'] for t in trades2])}")

# Yearly breakdown
print(f"\nYearly breakdown:")
for yr in sorted(df['year'].unique()):
    yr_trades = [t for t in trades2 if df.loc[t['entry'], 'year'] == yr]
    if yr_trades:
        yr_gross = sum(t['pnl'] for t in yr_trades)
        yr_net = yr_gross - len(yr_trades) * COST
        print(f"  {yr}: {len(yr_trades)} trades, gross={yr_gross:+.0f}, net={yr_net:+.0f}")
