"""Test Donchian across full 2020-2026 data (bear + bull cycles)."""
import pandas as pd
import numpy as np

df = pd.read_csv('/Users/kehwaweng/Desktop/trade/trade-kol/mxf_2018_60min.csv')
df['time'] = pd.to_datetime(df['time'])
df = df.sort_values('time').reset_index(drop=True)

COST = 2.44
n = len(df)
o, h, l, c = df['open'].values, df['high'].values, df['low'].values, df['close'].values
df['year'] = df['time'].dt.year

MAX_PERIOD = 100
roll_h_max = {}
roll_l_min = {}
for p in range(1, MAX_PERIOD + 1):
    roll_h_max[p] = pd.Series(h).rolling(p, min_periods=1).max().values
    roll_l_min[p] = pd.Series(l).rolling(p, min_periods=1).min().values

def bt(enter, exit_p, mid):
    gp, tc = 0.0, 0
    pos = 0
    start = max(enter, exit_p) + 1
    trade_years = []
    
    for i in range(start, n):
        be_hi = roll_h_max[enter][i-1]
        bx_hi = roll_h_max[exit_p][i]
        bx_lo = roll_l_min[exit_p][i]
        bx = (bx_hi + bx_lo) * 0.5 if mid else bx_lo
        
        if pos == 0:
            if h[i] >= be_hi:
                pos = 1
                entry_price = max(o[i], be_hi)
                entry_yr = df.loc[i, 'year']
        elif pos == 1:
            if l[i] <= bx:
                gp += bx - entry_price
                tc += 1
                trade_years.append(entry_yr)
                pos = 0
    
    net = gp - tc * COST
    return net, tc, gp, trade_years

BH = c[-1] - c[0]
print("="*70)
print("B&H (2020-2026): %+.0f" % BH)
print("="*70)

# Test winning configs from 3-year test
configs = [
    (3, 60), (3, 50), (3, 40), (3, 30), (3, 20),
    (5, 60), (5, 50), (5, 40), (5, 30),
    (7, 60), (7, 50), (7, 40),
    (10, 60), (10, 50), (10, 40),
    (14, 60), (14, 50), (14, 40),
    (15, 60), (15, 50),
    (20, 60), (20, 50),
]

print("\nFull-period (2020-2026) results — mid=True:")
print("enter exit    NET trades   gross    vsBH")
print("-"*55)

results = []
for enter, exit_p in configs:
    net, tc, gross, _ = bt(enter, exit_p, True)
    vs = net - BH
    results.append((enter, exit_p, net, tc, gross, vs))
    flag = " ***" if vs > 0 else " (loses)"
    print("%5d %5d %7.0f %5d %7.0f %+7.0f%s" % (enter, exit_p, net, tc, gross, vs, flag))

# Year-by-year analysis for the best config
print("\n" + "="*70)
best_config = (14, 60)
enter, exit_p = best_config
print(f"Year-by-year for enter={enter}, exit={exit_p}, mid=True:")
print("year trades   gross    net   bh   vsBH")
print("-"*50)

# Run year by year
for yr in sorted(df['year'].unique()):
    yr_mask = df['year'] == yr
    yr_df = df[yr_mask].reset_index(drop=True)
    yr_h = yr_df['high'].values
    yr_l = yr_df['low'].values
    yr_o = yr_df['open'].values
    yr_c = yr_df['close'].values
    yr_n = len(yr_df)
    yr_bh = yr_c[-1] - yr_c[0]
    
    # Recompute rolling stats for this year slice
    yr_roll_h = {}
    yr_roll_l = {}
    for p in range(1, MAX_PERIOD + 1):
        yr_roll_h[p] = pd.Series(yr_h).rolling(p, min_periods=1).max().values
        yr_roll_l[p] = pd.Series(yr_l).rolling(p, min_periods=1).min().values
    
    gp, tc = 0.0, 0
    pos = 0
    start = max(enter, exit_p) + 1
    for i in range(start, yr_n):
        be_hi = yr_roll_h[enter][i-1]
        bx_hi = yr_roll_h[exit_p][i]
        bx_lo = yr_roll_l[exit_p][i]
        bx = (bx_hi + bx_lo) * 0.5
        if pos == 0:
            if yr_h[i] >= be_hi:
                pos = 1
                entry_price = max(yr_o[i], be_hi)
        elif pos == 1:
            if yr_l[i] <= bx:
                gp += bx - entry_price
                tc += 1
                pos = 0
    
    yr_net = gp - tc * COST
    print(f"{yr}: {tc:>4d} {gp:>+7.0f} {yr_net:>+7.0f} {yr_bh:>+5.0f} {yr_net-yr_bh:>+7.0f}")

# Also check period 2020-2022 (bear+COVID)
print(f"\nFull-cycle analysis for enter={enter}, exit={exit_p}:")
for label, s, e in [("2020-2022 (bear)", 2020, 2022), ("2023-2026 (bull)", 2023, 2026)]:
    mask = (df['year'] >= s) & (df['year'] <= e)
    sub = df[mask].reset_index(drop=True)
    sub_h = sub['high'].values
    sub_l = sub['low'].values
    sub_o = sub['open'].values
    sub_c = sub['close'].values
    sub_n = len(sub)
    sub_bh = sub_c[-1] - sub_c[0]
    
    sub_rh = {}
    sub_rl = {}
    for p in range(1, MAX_PERIOD + 1):
        sub_rh[p] = pd.Series(sub_h).rolling(p, min_periods=1).max().values
        sub_rl[p] = pd.Series(sub_l).rolling(p, min_periods=1).min().values
    
    gp, tc = 0.0, 0
    pos = 0
    start = max(enter, exit_p) + 1
    for i in range(start, sub_n):
        be_hi = sub_rh[enter][i-1]
        bx_hi = sub_rh[exit_p][i]
        bx_lo = sub_rl[exit_p][i]
        bx = (bx_hi + bx_lo) * 0.5
        if pos == 0:
            if sub_h[i] >= be_hi:
                pos = 1
                entry_price = max(sub_o[i], be_hi)
        elif pos == 1:
            if sub_l[i] <= bx:
                gp += bx - entry_price
                tc += 1
                pos = 0
    
    net = gp - tc * COST
    print(f"  {label}: B&H={sub_bh:+.0f}, NET={net:+.0f} (vsBH={net-sub_bh:+.0f}), trades={tc}")
