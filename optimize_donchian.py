"""Optimize Donchian Breakout 60-min parameters to beat B&H."""
import pandas as pd
import numpy as np
from itertools import product

df = pd.read_csv('/Users/kehwaweng/Desktop/trade/trade-kol/mxf_3yr_60min.csv')
df['time'] = pd.to_datetime(df['time'])
df = df.sort_values('time').reset_index(drop=True)
df['year'] = df['time'].dt.year

COST = 2.44
n = len(df)
o, h, l, c = df['open'].values, df['high'].values, df['low'].values, df['close'].values

tr = np.maximum(h-l, np.maximum(np.abs(h-np.roll(c,1)), np.abs(l-np.roll(c,1))))

def backtest_donchian(lb, sl_atr, trig_atr, trail_atr):
    """Donchian Breakout 60-min with ATR trailing stop (no donchian low exit)."""
    atr = pd.Series(tr).rolling(20, min_periods=1).mean().values  # ATR(20)
    
    donchian_hi = pd.Series(h).rolling(lb, min_periods=1).max().values
    donchian_lo = pd.Series(l).rolling(lb, min_periods=1).min().values
    
    pos = 0
    gp, tc = 0.0, 0
    entry_stop = 0.0  # initial stop
    highest_since_entry = 0.0
    
    for i in range(1, n):
        if pos == 0:
            # Entry: close crosses above donchian high + trigger
            if c[i] > donchian_hi[i-1] + trig_atr * atr[i]:
                pos = 1
                entry_price = c[i]
                entry_stop = entry_price - sl_atr * atr[i]
                highest_since_entry = entry_price
        elif pos == 1:
            # Trail: update trailing stop based on highest close
            if c[i] > highest_since_entry:
                highest_since_entry = c[i]
                new_stop = highest_since_entry - trail_atr * atr[i]
                if new_stop > entry_stop:
                    entry_stop = new_stop
            
            # Exit: close below trailing stop
            if c[i] < entry_stop:
                gp += c[i] - entry_price
                tc += 1
                pos = 0
    
    net = gp - tc * COST
    return round(net, 1), tc

BH = c[-1] - c[0]
print(f"B&H baseline: {BH:.0f}")
print(f"\nOptimizing Donchian...")
print(f"{'lb':>3} {'sl_atr':>6} {'trig_atr':>7} {'trail_atr':>8} {'NET':>8} {'Trades':>7} {'vsBH':>8}")
print("-" * 55)

# Parameter sweeps
lbs = range(5, 31, 5)         # 5,10,15,20,25,30
sl_atrs = [1.0, 1.5, 2.0, 2.5, 3.0]
trig_atrs = [5, 7, 10, 12, 15, 20]
trail_atrs = [2, 3, 4, 5, 6, 8]

best = {'net': -999999}
results = []

for lb, sa, ta, tra in product(lbs, sl_atrs, trig_atrs, trail_atrs):
    net, tc = backtest_donchian(lb, sa, ta, tra)
    if tc >= 5:  # at least 5 trades
        results.append((lb, sa, ta, tra, net, tc))
        if net > best['net']:
            best = {'lb': lb, 'sl_atr': sa, 'trig_atr': ta, 'trail_atr': tra, 'net': net, 'trades': tc}

# Print top 20
results.sort(key=lambda x: x[4], reverse=True)
print(f"\nTop 20 results:")
print(f"{'lb':>3} {'sl_atr':>6} {'trig_atr':>7} {'trail_atr':>8} {'NET':>8} {'Trades':>7} {'vsBH':>8}")
print("-" * 55)
for lb, sa, ta, tra, net, tc in results[:20]:
    vs = net - BH
    print(f"{lb:>3} {sa:>6.1f} {ta:>7.0f} {tra:>8.0f} {net:>8.0f} {tc:>7d} {vs:>+8.0f}")

print(f"\n{'='*55}")
print(f"BEST: lb={best['lb']}, sl_atr={best['sl_atr']}, trig_atr={best['trig_atr']}, trail_atr={best['trail_atr']}")
print(f"NET={best['net']:.0f} (vs B&H {best['net']-BH:+.0f})")
print(f"Trades: {best['trades']}")
print(f"{'='*55}")

# Print any that beat B&H
beating = [r for r in results if r[4] >= BH]
print(f"\nStrategies beating B&H ({len(beating)} found):")
if beating:
    for lb, sa, ta, tra, net, tc in beating:
        print(f"  lb={lb} sl_atr={sa} trig_atr={ta} trail_atr={tra} → NET={net:.0f} (+{net-BH:.0f}) trades={tc}")
else:
    print("  None found.")
