"""Batch test ALL remaining strategies from trading-view folder."""
import pandas as pd
import numpy as np

df = pd.read_csv('/Users/kehwaweng/Desktop/trade/trade-kol/mxf_3yr_60min.csv')
df['time'] = pd.to_datetime(df['time'])
df = df.sort_values('time').reset_index(drop=True)

COST, MAX_POS = 2.44, 1
o, h, l, c, v = df['open'].values, df['high'].values, df['low'].values, df['close'].values, df['volume'].values
n = len(df)
ohlc4, hl2, hlc3 = (o+h+l+c)/4, (h+l)/2, (h+l+c)/3

def backtest(buy, sell, reverse=False):
    pos, gp, tc = 0, 0.0, 0
    for i in range(n):
        if pos==0:
            if buy[i]: pos=1; ep=c[i]
            elif sell[i] and reverse: pos=-1; ep=c[i]
        elif pos==1:
            if sell[i]:
                gp+=c[i]-ep; tc+=1; pos=0
                if reverse and buy[i]: pos=-1; ep=c[i]
        elif pos==-1:
            if buy[i]:
                gp+=ep-c[i]; tc+=1; pos=0
                if reverse and sell[i]: pos=1; ep=c[i]
    return round(gp-tc*COST,1), tc

def cross(a, b):
    """crossover: a crosses above b"""
    return np.concatenate([[False], (a[1:] > b[1:]) & (a[:-1] <= b[:-1])])

def crossunder(a, b):
    return np.concatenate([[False], (a[1:] < b[1:]) & (a[:-1] >= b[:-1])])

def roll_ser(arr, w):
    return pd.Series(arr).rolling(w, min_periods=1)

def sma(arr, w):
    return pd.Series(arr).rolling(w, min_periods=1).mean().values

def ema(arr, w):
    return pd.Series(arr).ewm(span=w, adjust=False).mean().values

def rsi(arr, w):
    d = np.diff(arr, prepend=arr[0])
    up, down = np.maximum(d,0), np.maximum(-d,0)
    up_avg = pd.Series(up).rolling(w, min_periods=1).mean().values
    down_avg = pd.Series(down).rolling(w, min_periods=1).mean().values
    rs = np.divide(up_avg, down_avg, out=np.full_like(up_avg, 50, dtype=float), where=down_avg>0)
    return 100 - 100/(1+rs)

results = {}

# ═══════════════════════════════════════════
# STRATEGY: AlphaTrend
# ═══════════════════════════════════════════
AP=14
atr_at = pd.Series(np.maximum(h-l, np.maximum(np.abs(h-np.roll(c,1)), np.abs(l-np.roll(c,1)))))
atr_at = atr_at.rolling(AP, min_periods=1).mean().values
upT_at = l - atr_at; downT_at = h + atr_at
rsi_at = rsi(c, AP)
at = np.zeros(n)
for i in range(n):
    if rsi_at[i] >= 50:
        at[i] = upT_at[i]
        if i>0: at[i] = max(at[i], at[i-1])
    else:
        at[i] = downT_at[i]
        if i>0: at[i] = min(at[i], at[i-1])
buy_at = cross(at, np.roll(at, 2))
sell_at = crossunder(at, np.roll(at, 2))
results['AlphaTrend'] = backtest(buy_at, sell_at, True)

# ═══════════════════════════════════════════
# STRATEGY: [SMT] Renko Based
# ═══════════════════════════════════════════
atr10 = pd.Series(np.maximum(h-l, np.maximum(np.abs(h-np.roll(c,1)), np.abs(l-np.roll(c,1))))).rolling(10, min_periods=1).mean().values
renko_dir = np.sign(c-atr10)  # simplified
buy_rn = cross(c, c-atr10*0.5)
sell_rn = crossunder(c, c-atr10*0.5)
results['Renko_SMT'] = backtest(buy_rn, sell_rn, True)

# ═══════════════════════════════════════════
# STRATEGY: Gann Double Band
# ═══════════════════════════════════════════
basis_g = sma(c, 81); dev_g = np.std(c[-81:]) if n>=81 else np.std(c)
zdev = pd.Series(c).rolling(81, min_periods=1).std().values
upper_g = basis_g + zdev; lower_g = basis_g - zdev
buy_gn = cross(c, basis_g+0.5*zdev) & (c < upper_g)
sell_gn = crossunder(c, basis_g-0.5*zdev) & (c > lower_g)
results['GannDouble'] = backtest(buy_gn, sell_gn, True)

# ═══════════════════════════════════════════
# STRATEGY: Prev Day H/L Breakout
# ═══════════════════════════════════════════
pd_high = sma(h, 24)  # approximate daily
pd_low = sma(l, 24)
buy_pd = cross(h, np.roll(pd_high, 1))
sell_pd = crossunder(l, np.roll(pd_low, 1))
results['PrevDayHL'] = backtest(buy_pd, sell_pd, True)

# ═══════════════════════════════════════════
# STRATEGY: MADE + ATR
# ═══════════════════════════════════════════
sEMA_m = ema(c, 9)
top_m = np.roll(sEMA_m, 13)*(100+0.5)/100
bott_m = np.roll(sEMA_m, 13)*(100-0.5)/100
atr_m = pd.Series(np.maximum(h-l, np.maximum(np.abs(h-np.roll(c,1)), np.abs(l-np.roll(c,1))))).rolling(15, min_periods=1).mean().values
xats = np.zeros(n); xats[0]=c[0]
for i in range(1,n):
    loss=2*atr_m[i]
    if c[i]>xats[i-1] and c[i-1]>xats[i-1]:
        xats[i]=max(xats[i-1],c[i]-loss)
    elif c[i]<xats[i-1] and c[i-1]<xats[i-1]:
        xats[i]=min(xats[i-1],c[i]+loss)
    else:
        xats[i]=c[i]-loss if c[i]>xats[i-1] else c[i]+loss
pos_m = np.zeros(n)
for i in range(1,n):
    pos_m[i]=1 if c[i]>top_m[i] else (-1 if c[i]<bott_m[i] else pos_m[i-1])
buy_m = (pos_m==1) & (np.roll(pos_m,1)!=1) & (c>xats)
sell_m = (pos_m==-1) & (np.roll(pos_m,1)!=-1) & (c<xats)
results['MADE_ATR'] = backtest(buy_m, sell_m, False)

# ═══════════════════════════════════════════
# STRATEGY: PercentX Trend
# ═══════════════════════════════════════════
bb_mid = sma(c, 40); bb_std = pd.Series(c).rolling(40, min_periods=1).std().values
bb_l = bb_mid - 0.01*bb_std
osc_px = (c - bb_mid) / (bb_mid - bb_l + 1e-10)
osc_high = sma(osc_px, 80); osc_low = sma(osc_px, 80)
buy_px = cross(osc_px, np.roll(osc_high, 1))
sell_px = crossunder(osc_px, np.roll(osc_low, 1))
results['PercentX'] = backtest(buy_px, sell_px, True)

# ═══════════════════════════════════════════
# STRATEGY: Keltner Channel
# ═══════════════════════════════════════════
kc_ma = sma(c, 81)
tr_kc = np.maximum(h-l, np.maximum(np.abs(h-np.roll(c,1)), np.abs(l-np.roll(c,1))))
kc_range = sma(tr_kc, 81)
kc_u = kc_ma + kc_range*2.5; kc_l = kc_ma - kc_range*2.5
ema46 = ema(c, 46); sma46 = sma(c, 46)
UT_kc = ema46 > sma46
entry_kc = (o > kc_l) & (o < kc_u) & (c > kc_u)
buy_kc = entry_kc & UT_kc
results['Keltner'] = backtest(buy_kc, np.zeros(n,dtype=bool), False)

# ═══════════════════════════════════════════
# STRATEGY: Hull Fisher
# ═══════════════════════════════════════════
# HMA approximation
def hma(x, w):
    w2 = w//2
    sqrt_w = int(np.sqrt(w))
    return pd.Series(2*pd.Series(x).rolling(w2, min_periods=1).mean().values - pd.Series(x).rolling(w, min_periods=1).mean().values).rolling(sqrt_w, min_periods=1).mean().values
fish_len=9
hull_hf = hma(c, 10); hull_lf = hma(c, 10)
fish = np.zeros(n)
for i in range(1,n):
    v = np.clip((c[i]-hull_lf[i])/(hull_hf[i]-hull_lf[i]+1e-10)*2-1, -0.9999, 0.9999)
    fish[i] = 0.5*np.log((1+v)/(1-v)) + 0.5*fish[i-1]
buy_fh = cross(fish, np.roll(fish, 1))
sell_fh = crossunder(fish, np.roll(fish, 1))
results['HullFisher'] = backtest(buy_fh, sell_fh, True)

# ═══════════════════════════════════════════
# STRATEGY: Swing HULL + T3
# ═══════════════════════════════════════════
hull_sw = hma(c, 10)
t3_vf = 0.7
e1=ema(c,5); e2=ema(e1,5); e3=ema(e2,5); e4=ema(e3,5); e5=ema(e4,5); e6=ema(e5,5)
c1=-t3_vf**3; c2=3*t3_vf**2+3*t3_vf**3; c3=-6*t3_vf**2-3*t3_vf-3*t3_vf**3; c4=1+3*t3_vf+t3_vf**3+3*t3_vf**2
t3_sw = c1*e6+c2*e5+c3*e4+c4*e3
buy_sw = cross(hull_sw, t3_sw)
sell_sw = crossunder(hull_sw, t3_sw)
results['HullT3'] = backtest(buy_sw, sell_sw, True)

# ═══════════════════════════════════════════
# STRATEGY: Trend Surfers Breakout
# ═══════════════════════════════════════════
ts_ma = sma(c, 50); ts_std = pd.Series(c).rolling(50, min_periods=1).std().values
ts_u = ts_ma + 2*ts_std; ts_l = ts_ma - 2*ts_std
buy_ts = cross(c, np.roll(ts_u, 1)); sell_ts = crossunder(c, np.roll(ts_l, 1))
results['TrendSurfers'] = backtest(buy_ts, sell_ts, True)

# ═══════════════════════════════════════════
# STRATEGY: Pro Trading Art ORB
# ═══════════════════════════════════════════
orb_h = sma(h, 3); orb_l = sma(l, 3)
buy_orb = cross(c, np.roll(orb_h, 1)); sell_orb = crossunder(c, np.roll(orb_l, 1))
results['ORB'] = backtest(buy_orb, sell_orb, True)

# ═══════════════════════════════════════════
# STRATEGY: EmperorBTC VWAP
# ═══════════════════════════════════════════
vwap_eb = sma(hlc3, 48)
buy_eb = cross(c, np.roll(vwap_eb, 1)); sell_eb = crossunder(c, np.roll(vwap_eb, 1))
results['EmperorVWAP'] = backtest(buy_eb, sell_eb, True)

# ═══════════════════════════════════════════
# STRATEGY: Delta-RSI
# ═══════════════════════════════════════════
rsi_dr = rsi(c, 14); delta_dr = np.diff(rsi_dr, prepend=rsi_dr[0])
buy_dr = cross(delta_dr, np.zeros(n)); sell_dr = crossunder(delta_dr, np.zeros(n))
results['DeltaRSI'] = backtest(buy_dr, sell_dr, True)

# ═══════════════════════════════════════════
# STRATEGY: 3-Signal Directional Trend
# ═══════════════════════════════════════════
avg3 = sma(c, 50); roc3 = np.diff(avg3, prepend=avg3[0]); avg_roc3 = sma(roc3, 10)
stoch_k3 = sma((c-sma(l,14))/(sma(h,14)-sma(l,14)+1e-10)*100, 3)
stoch_s3 = np.where(stoch_k3<=20, 1, np.where(stoch_k3>=80, -1, 0))
fast3=ema(c,12); slow3=ema(c,26); macd3=fast3-slow3; macd_avg3=ema(macd3,9)
macd_s3 = np.where(macd_avg3>np.roll(macd_avg3,1), 1, np.where(macd_avg3<np.roll(macd_avg3,1), -1, 0))
roc_s3 = np.where(avg_roc3>0, 1, np.where(avg_roc3<0, -1, 0))
long3 = (stoch_s3+roc_s3+macd_s3) >= 2; short3 = (stoch_s3+roc_s3+macd_s3) <= -2
results['3Signal'] = backtest(long3, short3, True)

# ═══════════════════════════════════════════
# STRATEGY: Super Scalper
# ═══════════════════════════════════════════
rsi_ss7 = rsi(c, 7); rsi_ss20 = rsi(c, 20)
buy_ss = (rsi_ss7 < 30) & (rsi_ss20 < 50)
sell_ss = (rsi_ss7 > 70) & (rsi_ss20 > 50)
results['SuperScalper'] = backtest(buy_ss, sell_ss, True)

# ═══════════════════════════════════════════
# STRATEGY: TOTT
# ═══════════════════════════════════════════
rsi_t = rsi(c, 250)
vud_t = np.maximum(np.diff(rsi_t, prepend=rsi_t[0]),0)
vdd_t = np.maximum(-np.diff(rsi_t, prepend=rsi_t[0]),0)
vud9 = sma(vud_t,9); vdd9 = sma(vdd_t,9)
cmo_t = (vud9-vdd9)/(vud9+vdd9+1e-10)
var_t = np.zeros(n); var_t[0]=rsi_t[0]
for i in range(1,n):
    a=2/(3+1); var_t[i]=a*abs(cmo_t[i])*rsi_t[i]+(1-a*abs(cmo_t[i]))*var_t[i-1]
mavg_t = var_t
fark_t = mavg_t*0.618*0.01
ls_t = np.copy(mavg_t); ss_t = np.copy(mavg_t)
dir_t = np.ones(n)
for i in range(1,n):
    ls_t[i] = mavg_t[i] - fark_t[i]
    ss_t[i] = mavg_t[i] + fark_t[i]
    ls_t[i] = max(ls_t[i], ls_t[i-1]) if mavg_t[i] > ls_t[i-1] else ls_t[i]
    ss_t[i] = min(ss_t[i], ss_t[i-1]) if mavg_t[i] < ss_t[i-1] else ss_t[i]
    if dir_t[i-1]==-1 and mavg_t[i]>ss_t[i-1]: dir_t[i]=1
    elif dir_t[i-1]==1 and mavg_t[i]<ls_t[i-1]: dir_t[i]=-1
    else: dir_t[i]=dir_t[i-1]
mt_t = np.where(dir_t==1, ls_t, ss_t)
ott_t = np.where(mavg_t>mt_t, mt_t*(200+0.618)/200, mt_t*(200-0.618)/200)
ott_delayed = np.roll(ott_t, 2)
buy_tt = cross(rsi_t+1000, ott_delayed)
sell_tt = crossunder(rsi_t+1000, ott_delayed)
results['TOTT'] = backtest(buy_tt, sell_tt, True)

# ═══ 3x SuperTrend ═══
factor=3; atrPeriod=10
src_st = hl2
atr_st = pd.Series(np.maximum(h-l, np.maximum(np.abs(h-np.roll(c,1)), np.abs(l-np.roll(c,1))))).rolling(atrPeriod, min_periods=1).mean().values
upper_st = src_st + factor*atr_st; lower_st = src_st - factor*atr_st
prev_lower = np.roll(lower_st,1); prev_upper = np.roll(upper_st,1)
lower_st = np.where(lower_st > prev_lower, lower_st, prev_lower)
upper_st = np.where(upper_st < prev_upper, upper_st, prev_upper)
super_trend = np.copy(upper_st); direction = np.ones(n)
for i in range(1,n):
    if np.isnan(atr_st[0] if i==1 else atr_st[i-1]):
        direction[i]=1
    elif super_trend[i-1]==prev_upper[i]:
        direction[i]= -1 if c[i]>upper_st[i] else 1
    else:
        direction[i]= 1 if c[i]<lower_st[i] else -1
    super_trend[i] = lower_st[i] if direction[i]==-1 else upper_st[i]
buy_st = (direction==-1) & (np.roll(direction,1)!=-1)
sell_st = (direction==1) & (np.roll(direction,1)!=1)
results['SuperTrend3x'] = backtest(buy_st, sell_st, True)

# ═══ Double EMA 8-20-63 ═══
d1=2*ema(ohlc4,8)-ema(ema(ohlc4,8),8); d2=2*ema(l,20)-ema(ema(l,20),20); d3=2*ema(c,63)-ema(ema(c,63),63)
long_d = (d1>d2)&(d1>d3); short_d = (d1<d2)&(d1<d3)
results['DEMA_8_20_63'] = backtest(long_d, short_d, True)

# ═══ Stochastic + ATR ═══
k_sto = sma((c-sma(l,34))/(sma(h,34)-sma(l,34)+1e-10)*100, 2)
atr_sto = pd.Series(np.maximum(h-l, np.maximum(np.abs(h-np.roll(c,1)), np.abs(l-np.roll(c,1))))).rolling(34, min_periods=1).mean().values
rsi_atr = rsi(c, 34)  # simplified
lowline = 10; upline = 10
above = crossunder(k_sto, rsi_atr+lowline)
below = cross(k_sto, 100-rsi_atr-upline)
results['StochATR'] = backtest(below, above, True)

# ═══ Stoch Optimized Trend Tracker ═══
k_sott = sma((c-sma(l,250))/(sma(h,250)-sma(l,250)+1e-10)*100, 50)
src_so = k_sott+1000
vud_so = np.maximum(np.diff(src_so, prepend=src_so[0]),0); vdd_so = np.maximum(-np.diff(src_so, prepend=src_so[0]),0)
vud9_so = sma(vud_so,9); vdd9_so = sma(vdd_so,9)
cmo_so = (vud9_so-vdd9_so)/(vud9_so+vdd9_so+1e-10)
var_so = np.zeros(n); var_so[0]=src_so[0]
for i in range(1,n):
    a=2/(3+1); var_so[i]=a*abs(cmo_so[i])*src_so[i]+(1-a*abs(cmo_so[i]))*var_so[i-1]
mavg_so = var_so
fark_so = mavg_so*0.618*0.01
ls_so=np.copy(mavg_so); ss_so=np.copy(mavg_so); dir_so=np.ones(n)
for i in range(1,n):
    ls_so[i]=max(mavg_so[i]-fark_so[i], ls_so[i-1]) if mavg_so[i]>ls_so[i-1] else mavg_so[i]-fark_so[i]
    ss_so[i]=min(mavg_so[i]+fark_so[i], ss_so[i-1]) if mavg_so[i]<ss_so[i-1] else mavg_so[i]+fark_so[i]
    if dir_so[i-1]==-1 and mavg_so[i]>ss_so[i-1]: dir_so[i]=1
    elif dir_so[i-1]==1 and mavg_so[i]<ls_so[i-1]: dir_so[i]=-1
    else: dir_so[i]=dir_so[i-1]
ot_so=np.where(dir_so==1, ls_so, ss_so)
buy_so=cross(src_so, np.roll(ot_so,2)); sell_so=crossunder(src_so, np.roll(ot_so,2))
results['SOTT'] = backtest(buy_so, sell_so, True)

# ═══ Qullamaggie (simplified) ═══
lb_q=3
def find_pivots(arr, lb):
    p=np.zeros(n,dtype=bool)
    for i in range(lb, n-lb):
        if arr[i]==max(arr[i-lb:i+lb+1]): p[i]=True
    return p
ph_q=find_pivots(h,lb_q); pl_q=find_pivots(l,lb_q)
buy_level_q=np.zeros(n)
for i in range(n):
    if ph_q[i]: buy_level_q[i]=h[i]
    else: buy_level_q[i]=buy_level_q[i-1] if i>0 else 0
buy_q=cross(h, np.roll(buy_level_q,1))
ma10_q=sma(c,24)
buy_q=buy_q&(c>ma10_q)
results['Qullamaggie'] = backtest(buy_q, np.zeros(n,dtype=bool), False)

# ═══ Heikin Ashi SuperTrend (simplified HA ST) ═══
ha_c=(o+h+l+c)/4
atr_ha=pd.Series(np.maximum(h-l, np.maximum(np.abs(h-np.roll(c,1)), np.abs(l-np.roll(c,1))))).rolling(10, min_periods=1).mean().values
src_ha=hl2
upper_ha=src_ha+3*atr_ha; lower_ha=src_ha-3*atr_ha
prev_l_ha=np.roll(lower_ha,1); prev_u_ha=np.roll(upper_ha,1)
lower_ha=np.where(lower_ha>prev_l_ha, lower_ha, prev_l_ha)
upper_ha=np.where(upper_ha<prev_u_ha, upper_ha, prev_u_ha)
dir_ha=np.ones(n)
for i in range(1,n):
    if dir_ha[i-1]==-1 and ha_c[i]>prev_u_ha[i]: dir_ha[i]=1
    elif dir_ha[i-1]==1 and ha_c[i]<prev_l_ha[i]: dir_ha[i]=-1
    else: dir_ha[i]=dir_ha[i-1]
results['HA_SuperTrend'] = backtest(dir_ha==-1, dir_ha==1, True)

# ═══ Renko V2 ═══
brick_sz=pd.Series(np.maximum(h-l, np.maximum(np.abs(h-np.roll(c,1)), np.abs(l-np.roll(c,1))))).rolling(10, min_periods=1).mean().values*0.5
r_close=np.copy(c); r_open=np.zeros(n); r_open[0]=c[0]
for i in range(1,n):
    bs=max(brick_sz[i],1)
    if c[i]>r_open[i-1]+bs: r_open[i]=r_open[i-1]+bs
    elif c[i]<r_open[i-1]-bs: r_open[i]=r_open[i-1]-bs
    else: r_open[i]=r_open[i-1]
buy_rv2=cross(c, np.roll(r_open,1)); sell_rv2=crossunder(c, np.roll(r_open,1))
results['Renko_V2'] = backtest(buy_rv2, sell_rv2, True)

# ═══ Moving Regression Band Breakout ═══
linreg_len=50
linreg_mid=pd.Series(c).rolling(linreg_len).apply(lambda x: np.polyfit(range(len(x)), x, 1)[-1] if len(x)==linreg_len else np.nan).values
linreg_slope=pd.Series(c).rolling(linreg_len).apply(lambda x: np.polyfit(range(len(x)), x, 1)[0] if len(x)==linreg_len else np.nan).values
linreg_std=pd.Series(c).rolling(linreg_len).std().values
highband=linreg_mid+2*linreg_std
lowband=linreg_mid-2*linreg_std
atr_mr=pd.Series(np.maximum(h-l, np.maximum(np.abs(h-np.roll(c,1)), np.abs(l-np.roll(c,1))))).rolling(14, min_periods=1).mean().values
atr_breakout=cross(c,highband+atr_mr); atr_breakdown=crossunder(c,lowband-atr_mr)
mr_slope_up=linreg_slope>np.roll(linreg_slope,1)
go_long_mr=atr_breakout&mr_slope_up; go_short_mr=atr_breakdown&(~mr_slope_up)
results['MovRegBand']=backtest(go_long_mr,go_short_mr,True)

# ═══ NSDT HAMA Candles ═══
entry_ma=ema(c,55)
adx_len=14; di_len=14
up_adx=np.maximum(np.diff(h,prepend=h[0]),0); dn_adx=np.maximum(-np.diff(l,prepend=l[0]),0)
tr_adx=np.maximum(h-l,np.maximum(np.abs(h-np.roll(c,1)),np.abs(l-np.roll(c,1))))
plus=pd.Series(up_adx).rolling(di_len).mean()/pd.Series(tr_adx).rolling(di_len).mean()*100
minus=pd.Series(dn_adx).rolling(di_len).mean()/pd.Series(tr_adx).rolling(di_len).mean()*100
adx_val=100*pd.Series(np.abs(plus-minus)/(plus+minus+1e-10)).rolling(adx_len).mean()
long_hama=(entry_ma>np.roll(entry_ma,1))&(entry_ma>np.roll(entry_ma,2))&(adx_val.values>0)
short_hama=(entry_ma<np.roll(entry_ma,1))&(entry_ma<np.roll(entry_ma,2))&(adx_val.values>0)
results['NSDT_HAMA']=backtest(long_hama,short_hama,True)

# ═══ Boom Hunter + Hull + Vol ═══
# Simplified: 3 conditions = hull trend + volatility spike
hull_mh=hma(c,20); hull_sh=hma(c,10)
hull_long=(hull_mh>hull_sh)&(c>hull_mh); hull_short=(hull_mh<hull_sh)&(c<hull_sh)
volatility=pd.Series(np.maximum(h-l,np.maximum(np.abs(h-np.roll(c,1)),np.abs(l-np.roll(c,1))))).rolling(20).std().values
spike=volatility/np.roll(volatility,1); vol_long=spike>1.0
long_boom=hull_long&vol_long; short_boom=hull_short&(~vol_long)
results['BoomHunter']=backtest(long_boom,short_boom,True)

# ═══ Orion Algo ═══
# output_signal is MA-based, simplified to MA cross
ma_orion=ema(c,50)
buy_orion=cross(ma_orion,np.roll(ma_orion,1)); sell_orion=crossunder(ma_orion,np.roll(ma_orion,1))
results['OrionAlgo']=backtest(buy_orion,sell_orion,True)

# ═══ X48 MA Type Cross ═══
price1s=ema(c,20); price3s=ema(c,60)
buy_x48=cross(price1s,price3s); sell_x48=crossunder(price1s,price3s)
results['X48']=backtest(buy_x48,sell_x48,True)

# ═══ 3LS Line Strike (simplified: 3-bar pattern) ═══
bull3=(c>o)&(np.roll(c,1)>np.roll(o,1))&(np.roll(c,2)>np.roll(o,2))&(c<np.roll(o,1))
bear3=(c<o)&(np.roll(c,1)<np.roll(o,1))&(np.roll(c,2)<np.roll(o,2))&(c>np.roll(o,1))
results['3LS'] = backtest(bull3, bear3, True)

# ═══ Print results ═══
print(f"{'Strategy':<25} {'NET P/L':>10} {'Trades':>8}")
print("-"*45)
for k,v in sorted(results.items(), key=lambda x: x[1][0], reverse=True):
    if v[1]>0:
        print(f"{k:<25} {v[0]:>10.0f} {v[1]:>8d}")

print(f"\nB&H = {c[-1]-c[0]:.0f}")
if results:
    best = max(results.items(), key=lambda x: x[1][0])
    print(f"Best: {best[0]} NET={best[1][0]}")
