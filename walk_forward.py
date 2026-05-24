"""Walk-forward validation & parameter sensitivity for Donchian strategy."""
import pandas as pd
import numpy as np

df = pd.read_csv('/Users/kehwaweng/Desktop/trade/trade-kol/mxf_2018_60min.csv')
df['time'] = pd.to_datetime(df['time'])
df = df.sort_values('time').reset_index(drop=True)
df['year'] = df['time'].dt.year

COST = 2.44
MAX_PERIOD = 100

# Precompute rolling stats
roll_h_max, roll_l_min = {}, {}
for p in range(1, MAX_PERIOD + 1):
    roll_h_max[p] = pd.Series(df['high']).rolling(p, min_periods=1).max().values
    roll_l_min[p] = pd.Series(df['low']).rolling(p, min_periods=1).min().values

def bt_detail(enter, exit_p, mid, years=None):
    """Backtest with optional year filter. Returns net, trades, trade_pnls, max_dd."""
    if years:
        mask = df['year'].isin(years)
        sub = df[mask].reset_index(drop=True)
        offset = df[mask].index[0]  # original df row index of first row
    else:
        sub = df.copy()
        offset = 0
    
    o, h, l, c = sub['open'].values, sub['high'].values, sub['low'].values, sub['close'].values
    nn = len(sub)
    
    gp, tc = 0.0, 0
    pos = 0; ep = 0.0
    trade_pnls = []
    equity = [0.0]
    peak = 0.0
    max_dd = 0.0
    
    start = max(enter, exit_p)
    for i in range(start, nn):
        idx = offset + i
        be_hi = roll_h_max[enter][idx - 1]
        bx_hi = roll_h_max[exit_p][idx]
        bx_lo = roll_l_min[exit_p][idx]
        bx = (bx_hi + bx_lo) * 0.5 if mid else bx_lo
        
        if pos == 0:
            if h[i] >= be_hi:
                pos = 1; ep = max(o[i], be_hi)
        elif pos == 1:
            if l[i] <= bx:
                pnl = bx - ep
                gp += pnl
                tc += 1
                trade_pnls.append(pnl)
                pos = 0
                equity.append(gp - tc * COST)
                peak = max(peak, equity[-1])
                dd = peak - equity[-1]
                max_dd = max(max_dd, dd)
    
    net = gp - tc * COST
    return net, tc, trade_pnls, max_dd

# ═══════════════════════════════════════
# STEP 1: Narrow best config
# ═══════════════════════════════════════
print("="*70)
print("STEP 1: Narrowing best config (full 2020-2026)")
print("="*70)

candidates = []
for enter in range(8, 21):
    for exit_p in range(30, 71, 5):
        net, tc, _, _ = bt_detail(enter, exit_p, True)
        candidates.append((enter, exit_p, net, tc))
        
candidates.sort(key=lambda x: x[2], reverse=True)
print(f"{'Enter':>5} {'Exit':>5} {'NET':>8} {'Trades':>6}")
for r in candidates[:15]:
    print(f"{r[0]:>5} {r[1]:>5} {r[2]:>8.0f} {r[3]:>6d}")

# ═══════════════════════════════════════
# STEP 2: Walk-forward (train 2020-2022, test 2023-2026)
# ═══════════════════════════════════════
print("\n" + "="*70)
print("STEP 2: Walk-forward validation")
print("="*70)

# Find best config on training period 2020-2022
train_results = []
for enter in range(8, 21):
    for exit_p in range(30, 71, 5):
        net, tc, _, _ = bt_detail(enter, exit_p, True, years=[2020, 2021, 2022])
        train_results.append((enter, exit_p, net, tc))

train_results.sort(key=lambda x: x[2], reverse=True)
best_enter, best_exit = train_results[0][0], train_results[0][1]
print(f"Best on 2020-2022 (train): enter={best_enter}, exit={best_exit} (NET={train_results[0][2]:.0f})")

# Test this config on 2023-2026 (out-of-sample)
for period, yrs in [("2023-2024 (OOS1)", [2023, 2024]), ("2025-2026 (OOS2)", [2025, 2026]), ("2023-2026 (OOS full)", [2023, 2024, 2025, 2026])]:
    net, tc, pnls, mdd = bt_detail(best_enter, best_exit, True, years=yrs)
    bh = df[df['year'].isin(yrs)]['close'].values
    bh_ret = bh[-1] - bh[0]
    wins = sum(1 for p in pnls if p > 0)
    wr = wins / tc * 100 if tc > 0 else 0
    pf = abs(sum(p for p in pnls if p > 0) / sum(abs(p) for p in pnls if p <= 0)) if any(p <= 0 for p in pnls) else float('inf')
    print(f"  {period}: NET={net:+.0f}, B&H={bh_ret:+.0f}, vsBH={net-bh_ret:+.0f}, trades={tc}, win%={wr:.0f}%, PF={pf:.2f}, MDD={mdd:.0f}")

# ═══════════════════════════════════════
# STEP 3: Parameter sensitivity + stability
# ═══════════════════════════════════════
print("\n" + "="*70)
print(f"STEP 3: Parameter sensitivity around enter={best_enter}, exit={best_exit}")
print("="*70)

print(f"{'Enter':>5} {'Exit':>5} {'2020-22':>8} {'2023-26':>8} {'Full':>8} {'Trades':>6}")
for enter in range(best_enter-2, best_enter+3):
    for exit_p in range(best_exit-10, best_exit+11, 5):
        net_train, tc1, _, _ = bt_detail(enter, exit_p, True, years=[2020, 2021, 2022])
        net_test, tc2, _, _ = bt_detail(enter, exit_p, True, years=[2023, 2024, 2025, 2026])
        net_full, tc3, _, _ = bt_detail(enter, exit_p, True)
        print(f"{enter:>5} {exit_p:>5} {net_train:>8.0f} {net_test:>8.0f} {net_full:>8.0f} {tc3:>6d}")

# ═══════════════════════════════════════
# STEP 4: Risk metrics for best config
# ═══════════════════════════════════════
print("\n" + "="*70)
print(f"STEP 4: Risk metrics for enter={best_enter}, exit={best_exit}")
print("="*70)

net, tc, pnls, mdd = bt_detail(best_enter, best_exit, True)
pnls_arr = np.array(pnls)
wins = pnls_arr[pnls_arr > 0]
losses = pnls_arr[pnls_arr <= 0]
wr = len(wins) / tc * 100
avg_w = np.mean(wins) if len(wins) > 0 else 0
avg_l = np.mean(losses) if len(losses) > 0 else 0
pf = abs(np.sum(wins) / np.sum(np.abs(losses))) if np.sum(np.abs(losses)) > 0 else float('inf')
sharpe = np.mean(pnls_arr) / np.std(pnls_arr) * np.sqrt(365*24) if np.std(pnls_arr) > 0 else 0  # annualized (hourly data)

print(f"  NET: {net:+.0f}")
print(f"  Trades: {tc}")
print(f"  Win Rate: {wr:.1f}%")
print(f"  Avg Win: {avg_w:+.0f}")
print(f"  Avg Loss: {avg_l:+.0f}")
print(f"  Profit Factor: {pf:.2f}")
print(f"  Max Drawdown: {mdd:.0f} pts")
print(f"  Max Drawdown %: {mdd/(df['close'].max())*100:.1f}%")
print(f"  Sharpe (hourly): {sharpe:.2f}")
print(f"  Profit per Trade: {net/tc:.1f}")

# Yearly breakdown
print(f"\n  Yearly breakdown:")
for yr in sorted(df['year'].unique()):
    yr_net, yr_tc, yr_pnls, yr_mdd = bt_detail(best_enter, best_exit, True, years=[yr])
    yr_bh = df[df['year']==yr]['close'].values
    yr_bh_ret = yr_bh[-1] - yr_bh[0]
    yr_wr = sum(1 for p in yr_pnls if p > 0) / yr_tc * 100 if yr_tc > 0 else 0
    print(f"    {yr}: NET={yr_net:+.0f}, B&H={yr_bh_ret:+.0f}, trades={yr_tc}, win%={yr_wr:.0f}%, MDD={yr_mdd:.0f}")
