"""Test the ACTUAL Donchian Channel Strategy [for free bot] Pine Script on MXF 60-min."""
import pandas as pd
import numpy as np

df = pd.read_csv('/Users/kehwaweng/Desktop/trade/trade-kol/mxf_3yr_60min.csv')
df['time'] = pd.to_datetime(df['time'])
df = df.sort_values('time').reset_index(drop=True)

COST = 2.44
n = len(df)
o, h, l, c = df['open'].values, df['high'].values, df['low'].values, df['close'].values

# Default params from the script
buyPeriodEnter = 10
buyPeriodExit = 10
isMiddleBuy = True
takeProfitBuy = 0.025  # 2.5%
sellPeriodEnter = 20
sellPeriodExit = 20
isMiddleSell = True
takeProfitSell = 0.025

def backtest(isBuy=True, isSell=True):
    gp, tc = 0.0, 0
    pos = 0  # 1=long, -1=short, 0=flat
    entry_price = 0.0
    tp_price = 0.0  # take profit level
    
    for i in range(max(buyPeriodEnter, sellPeriodEnter), n):
        # Channel calculations
        buy_enter = max(h[i-buyPeriodEnter:i+1])       # highest(buyPeriodEnter)
        buy_exit_hi = max(h[i-buyExitPeriod:i+1])      # highest(buyPeriodExit)
        buy_exit_lo = min(l[i-buyExitPeriod:i+1])      # lowest(buyPeriodExit)
        buy_exit = (buy_exit_hi + buy_exit_lo) / 2 if isMiddleBuy else buy_exit_lo
        
        sell_enter = min(l[i-sellPeriodEnter:i+1])     # lowest(sellPeriodEnter)
        sell_exit_hi = max(h[i-sellExitPeriod:i+1])    # highest(sellPeriodExit)
        sell_exit_lo = min(l[i-sellExitPeriod:i+1])    # lowest(sellPeriodExit)
        sell_exit = (sell_exit_hi + sell_exit_lo) / 2 if isMiddleSell else sell_exit_hi
        
        if pos == 0:
            # Entry: stop order triggered when price touches the level
            if isBuy and h[i] >= buy_enter:
                pos = 1
                entry_price = max(o[i], buy_enter)  # fill at stop or open
                tp_price = entry_price * (1 + takeProfitBuy)
            elif isSell and l[i] <= sell_enter:
                pos = -1
                entry_price = min(o[i], sell_enter)
                tp_price = entry_price * (1 - takeProfitSell)
        
        elif pos == 1:
            # Long exit: stop at buy_exit, limit at tp
            if l[i] <= buy_exit or h[i] >= tp_price:
                exit_price = buy_exit if l[i] <= buy_exit else min(o[i], tp_price)
                gp += exit_price - entry_price
                tc += 1
                pos = 0
        
        elif pos == -1:
            # Short exit: stop at sell_exit, limit at tp
            if h[i] >= sell_exit or l[i] <= tp_price:
                exit_price = sell_exit if h[i] >= sell_exit else max(o[i], tp_price)
                gp += entry_price - exit_price
                tc += 1
                pos = 0
    
    net = gp - tc * COST
    return net, tc, gp

# Fix variable name bug above — let me redo properly
def backtest_donchian(buyPerEnter, buyPerExit, midBuy, tpBuy, sellPerEnter, sellPerExit, midSell, tpSell, isBuy, isSell):
    gp, tc = 0.0, 0
    pos = 0
    entry_price = 0.0
    tp_price = 0.0
    
    for i in range(max(buyPerEnter, sellPerEnter), n):
        # Donchian levels: HIGHEST/LOWEST of PREVIOUS bars only (not including current)
        be_hi = max(h[i-buyPerEnter:i])  # highest of prev buyPerEnter bars
        bx_hi = max(h[i-buyPerExit:i])   # highest of prev buyPerExit bars
        bx_lo = min(l[i-buyPerExit:i])   # lowest of prev buyPerExit bars
        bx = (bx_hi + bx_lo) / 2 if midBuy else bx_lo
        
        se_lo = min(l[i-sellPerEnter:i])  # lowest of prev sellPerEnter bars
        sx_hi = max(h[i-sellPerExit:i])   # highest of prev sellPerExit bars
        sx_lo = min(l[i-sellPerExit:i])   # lowest of prev sellPerExit bars
        sx = (sx_hi + sx_lo) / 2 if midSell else sx_hi
        
        if pos == 0:
            # Entry: price breaks above prev N-bar high (buy) or below prev N-bar low (sell)
            if isBuy and h[i] >= be_hi:
                pos = 1
                entry_price = max(o[i], be_hi)
                tp_price = entry_price * (1 + tpBuy)
            elif isSell and l[i] <= se_lo:
                pos = -1
                entry_price = min(o[i], se_lo)
                tp_price = entry_price * (1 - tpSell)
        
        elif pos == 1:
            # Long exit: stop at bx (mid/bottom of exit channel), limit at TP
            exit_here = None
            if l[i] <= bx:
                exit_here = bx
            if h[i] >= tp_price:
                tp_fill = min(o[i], tp_price)
                exit_here = tp_fill if exit_here is None else min(exit_here, tp_fill)
            if exit_here is not None:
                gp += exit_here - entry_price
                tc += 1
                pos = 0
        
        elif pos == -1:
            # Short exit: stop at sx (mid/top of exit channel), limit at TP
            exit_here = None
            if h[i] >= sx:
                exit_here = sx
            if l[i] <= tp_price:
                tp_fill = max(o[i], tp_price)
                exit_here = tp_fill if exit_here is None else max(exit_here, tp_fill)
            if exit_here is not None:
                gp += entry_price - exit_here
                tc += 1
                pos = 0
    
    net = gp - tc * COST
    return net, tc, gp

# Test default params
net, tc, gp = backtest_donchian(10, 10, True, 0.025, 20, 20, True, 0.025, True, True)
BH = c[-1] - c[0]
print(f"Both Long & Short (default params):")
print(f"  Gross P&L: {gp:+.0f}")
print(f"  Trades: {tc}")
print(f"  Cost: {tc * COST:.0f}")
print(f"  Net: {net:+.0f}")
print(f"  B&H: {BH:+.0f}")
print(f"  vs B&H: {net-BH:+.0f}")

# Test Long only
net_l, tc_l, gp_l = backtest_donchian(10, 10, True, 0.025, 20, 20, True, 0.025, True, False)
print(f"\nLong Only (default params):")
print(f"  Net: {net_l:+.0f}, Trades: {tc_l}, vs B&H: {net_l-BH:+.0f}")

# Test Short only
net_s, tc_s, gp_s = backtest_donchian(10, 10, True, 0.025, 20, 20, True, 0.025, False, True)
print(f"\nShort Only (default params):")
print(f"  Net: {net_s:+.0f}, Trades: {tc_s}, vs B&H: {net_s-BH:+.0f}")

# Sweep key params
print(f"\n{'='*60}")
print(f"Parameter sweep — Long only:")
print(f"{'buyEnter':>8} {'buyExit':>8} {'mid':>4} {'tp%':>5} {'NET':>8} {'Trades':>6} {'vsBH':>8}")
print("-"*50)

results = []
for be in [5, 10, 15, 20, 25, 30, 40, 50]:
    for tp in [0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.075]:
        net, tc, _ = backtest_donchian(be, be, True, tp, 20, 20, True, tp, True, False)
        if tc > 0:
            results.append((be, be, True, tp, net, tc, net-BH))

results.sort(key=lambda x: x[4], reverse=True)
for r in results[:20]:
    print(f"{r[0]:>8} {r[1]:>8} {str(r[2]):>4} {r[3]:>5.3f} {r[4]:>8.0f} {r[5]:>6d} {r[6]:>+8.0f}")
