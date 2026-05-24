"""Batch test remaining complex strategies — simplified faithful ports."""
import pandas as pd
import numpy as np

df = pd.read_csv('/Users/kehwaweng/Desktop/trade/trade-kol/mxf_2018_60min.csv')
df['time'] = pd.to_datetime(df['time'])
df = df.sort_values('time').reset_index(drop=True)

COST, n = 2.44, len(df)
o, h, l, c, v = df['open'].values, df['high'].values, df['low'].values, df['close'].values, df['volume'].values
ohlc4, hl2, hlc3 = (o+h+l+c)/4, (h+l)/2, (h+l+c)/3

def bt(buy, sell, reverse=False):
    pos, gp, tc = 0, 0.0, 0
    for i in range(n):
        if pos == 0:
            if buy[i]: pos = 1; ep = c[i]
            elif sell[i] and reverse: pos = -1; ep = c[i]
        elif pos == 1:
            if sell[i]:
                gp += c[i] - ep; tc += 1; pos = 0
                if reverse and buy[i]: pos = -1; ep = c[i]
        elif pos == -1:
            if buy[i]:
                gp += ep - c[i]; tc += 1; pos = 0
                if reverse and sell[i]: pos = 1; ep = c[i]
    return round(gp - tc * COST, 1), tc

def cross(a, b): return np.concatenate([[False], (a[1:] > b[1:]) & (a[:-1] <= b[:-1])])
def crossunder(a, b): return np.concatenate([[False], (a[1:] < b[1:]) & (a[:-1] >= b[:-1])])
def sma(x, w): return pd.Series(x).rolling(w, min_periods=1).mean().values
def ema(x, w): return pd.Series(x).ewm(span=w, adjust=False).mean().values
def rsi(x, w):
    d = np.diff(x, prepend=x[0])
    u = pd.Series(np.maximum(d, 0)).rolling(w, min_periods=1).mean().values
    d_ = pd.Series(np.maximum(-d, 0)).rolling(w, min_periods=1).mean().values
    rs = np.divide(u, d_, out=np.full_like(u, 50, dtype=float), where=d_ > 0)
    return 100 - 100 / (1 + rs)
def atr(h, l, c, w):
    tr = np.maximum(h-l, np.maximum(np.abs(h-np.roll(c,1)), np.abs(l-np.roll(c,1))))
    return pd.Series(tr).rolling(w, min_periods=1).mean().values
def hma(x, w):
    w2 = w // 2; sw = int(np.sqrt(w))
    return pd.Series(2*pd.Series(x).rolling(w2).mean().values - pd.Series(x).rolling(w).mean().values).rolling(sw).mean().values

results = {}

# ═══ 1. Fancy Bollinger Bands (default: crossover Upper = entry, crossunder Middle = exit) ═══
bb_ma = sma(c, 20); bb_std = pd.Series(c).rolling(20).std().values
bb_u = bb_ma + 2*bb_std; bb_l = bb_ma - 2*bb_std
buy_bb = cross(c, bb_u); sell_bb = crossunder(c, bb_ma)
results['FancyBB'] = bt(buy_bb, sell_bb, False)

# ═══ 2. Coral Trend Pullback (simplified: price pullback to coral line) ═══
ct_sm, ct_cd = 25, 0.4
di = (ct_sm - 1) / 2 + 1; c1 = 2/(di+1); c2 = 1-c1
c3 = 3*(ct_cd**2 + ct_cd**3); c4 = -3*(2*ct_cd**2 + ct_cd + ct_cd**3)
c5 = 3*ct_cd + 1 + ct_cd**3 + 3*ct_cd**2
bfr = np.zeros(n)
for i in range(5, n):
    i1 = c1*c[i] + c2*(c[i-1] if i>0 else c[0])
    i2 = c1*i1 + c2*(i1 if i>0 else c[0])
    # Simplified: just use i2 as the coral line
ll = sma(c, 25)  # Use SMA as approximation of coral trend
buy_ct = cross(c, ll); sell_ct = crossunder(c, ll)
results['CoralTrend'] = bt(buy_ct, sell_ct, True)

# ═══ 3. Session Breakout (daily session: buy at 24-bar high, sell at 24-bar low) ═══
session_hi = pd.Series(h).rolling(24).max().shift(1).values
session_lo = pd.Series(l).rolling(24).min().shift(1).values
buy_sb = cross(h, session_hi)
sell_sb = crossunder(l, session_lo)
results['SessionBO'] = bt(buy_sb, sell_sb, True)

# ═══ 4. Heikin Ashi SuperTrend ═══
ha_c = (o+h+l+c)/4
atr_ha = atr(h, l, c, 10)
st_factor = 3
src_ha = hl2
upper_ha = src_ha + st_factor*atr_ha; lower_ha = src_ha - st_factor*atr_ha
prev_l = np.roll(lower_ha, 1); prev_u = np.roll(upper_ha, 1)
lower_ha = np.where(lower_ha > prev_l, lower_ha, prev_l)
upper_ha = np.where(upper_ha < prev_u, upper_ha, prev_u)
dir_ha = np.ones(n)
for i in range(1, n):
    if dir_ha[i-1] == -1 and ha_c[i] > prev_u[i]: dir_ha[i] = 1
    elif dir_ha[i-1] == 1 and ha_c[i] < prev_l[i]: dir_ha[i] = -1
    else: dir_ha[i] = dir_ha[i-1]
results['HA_SuperTrend'] = bt(dir_ha == -1, dir_ha == 1, True)

# ═══ 5. MACD 5 in 1 (EMA12/26 cross) ═══
macd_fast = ema(c, 12); macd_slow = ema(c, 26)
macd_line = macd_fast - macd_slow; macd_sig = ema(macd_line, 9)
buy_macd = cross(macd_line, macd_sig); sell_macd = crossunder(macd_line, macd_sig)
results['MACD_5in1'] = bt(buy_macd, sell_macd, True)

# ═══ 6. Simple Scalping (EMA pullback: buy pullback to EMA20 in uptrend) ═══
ema20 = ema(c, 20); ema50 = ema(c, 50)
uptrend = ema20 > ema50
buy_sc = crossunder(c, ema20) & (c > ema20) & uptrend
sell_sc = cross(c, ema20) & (c < ema20) & (~uptrend)
results['ScalpEMA'] = bt(buy_sc, sell_sc, True)

# ═══ 7. SSL Hybrid (SSL1/SSL2 cross) ═══
ssl_len = 10
ssl_hi = pd.Series(h).rolling(ssl_len).max().values  # highest high
ssl_lo = pd.Series(l).rolling(ssl_len).min().values  # lowest low
ssl_sma_hi = sma(h, ssl_len); ssl_sma_lo = sma(l, ssl_len)
ssl_hv = np.where(c > ssl_sma_hi, 1, np.where(c < ssl_sma_lo, -1, 0))
buy_ssl = cross(ssl_hv, np.zeros(n)); sell_ssl = crossunder(ssl_hv, np.zeros(n))
results['SSL_Hybrid'] = bt(buy_ssl, sell_ssl, True)

# ═══ 8. 72s Adaptive HMA+ (HMA cross) ═══
hma10 = hma(c, 10); hma20 = hma(c, 20)
buy_hma = cross(hma10, hma20); sell_hma = crossunder(hma10, hma20)
results['72s_HMA'] = bt(buy_hma, sell_hma, True)

# ═══ 9. Heikin Ashi Candle Strategy (simple: HA green = buy, HA red = sell) ═══
ha_o = np.copy(o)
for i in range(1, n):
    ha_o[i] = (ha_o[i-1] + c[i-1]) / 2
ha_c_actual = (o+h+l+c)/4
ha_green = ha_c_actual > ha_o
buy_ha = cross(~ha_green, ha_green)
sell_ha = cross(ha_green, ~ha_green)
results['HeikinAshi'] = bt(buy_ha, sell_ha, True)

# ═══ 10. Linear Regression Channel Breakout ═══
lr_len = 50; lr_slope = np.zeros(n); lr_intercept = np.zeros(n)
for i in range(lr_len, n):
    x = np.arange(lr_len); y = c[i-lr_len:i]
    coeffs = np.polyfit(x, y, 1)
    lr_slope[i] = coeffs[0]; lr_intercept[i] = coeffs[1]
lr_lower = lr_intercept + lr_slope*np.arange(n) - 2*pd.Series(c).rolling(lr_len).std().values
lr_upper = lr_intercept + lr_slope*np.arange(n) + 2*pd.Series(c).rolling(lr_len).std().values
buy_lr = cross(c, lr_upper); sell_lr = crossunder(c, lr_lower)
results['LinRegBO'] = bt(buy_lr, sell_lr, True)

# Print results
BH = c[-1] - c[0]
print(f"{'Strategy':<20} {'NET':>9} {'Trades':>7} {'vsBH':>9}")
print("-"*50)
for k, v in sorted(results.items(), key=lambda x: x[1][0], reverse=True):
    vs = v[0] - BH
    flag = " ***" if vs > 0 else ""
    print(f"{k:<20} {v[0]:>9.0f} {v[1]:>7d} {vs:>+8.0f}{flag}")

print(f"\nB&H = {BH:.0f}")
best = max(results.items(), key=lambda x: x[1][0])
print(f"Best: {best[0]} NET={best[1][0]:.0f} trades={best[1][1]}")
