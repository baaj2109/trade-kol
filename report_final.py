#!/usr/bin/env python3
"""Final train/test report for v0.5.2."""
import os, pandas as pd, numpy as np, pandas_ta as ta

CSV=os.path.join(os.path.dirname(__file__),"mxf_6mo.csv")
SPLIT="2026-03-01"

def run(cfg, df):
    df=df.copy()
    df['ema']=ta.ema(df['close'],length=13)
    df['rsi']=ta.rsi(df['close'],length=14)
    adx_df=ta.adx(df['high'],df['low'],df['close'],length=14)
    if adx_df is not None:
        ac=[c for c in adx_df.columns if 'ADX' in c][0]; df['adx']=adx_df[ac]
    df['vm20']=ta.sma(df['volume'],length=20)
    df['atr']=ta.atr(df['high'],df['low'],df['close'],length=14)
    total=len(df); wp=300
    ip=False; p=0; ep=0; sl=0; be=False; eq=0; nt=0; w=0; ws=0; ls=0; eb=0
    for i in range(wp,total):
        bar=df.iloc[i]; av=bar['atr']
        if pd.isna(av) or av<=0: continue
        c=bar['close']
        if not ip:
            ema=bar['ema']; rsi=bar['rsi']; adx=bar['adx']
            vr=bar['volume']/bar['vm20'] if bar['vm20']>0 else 1.0
            if pd.isna(ema) or pd.isna(rsi) or pd.isna(adx): continue
            sig=0
            if c<ema*1.002 and rsi>=40 and adx>=15 and vr>=1.0: sig=1
            elif c>ema*0.998 and rsi<=60 and adx>=15 and vr>=1.0: sig=-1
            if sig!=0:
                p=sig; ep=round(c); ip=True; be=False; eb=i
                sl=round(ep-cfg['sl_a']*av if sig>0 else ep+cfg['sl_a']*av)
        else:
            pnl=(c-ep) if p>0 else (ep-c)
            if cfg['mb']<99999 and (i-eb)>=cfg['mb']:
                eq+=pnl; nt+=1
                if pnl>0: w+=1; ws+=pnl
                else: ls+=abs(pnl)
                ip=False; continue
            if (p>0 and bar['low']<=sl) or (p<0 and bar['high']>=sl):
                pnl2=(sl-ep)*abs(p) if p>0 else (ep-sl)*abs(p)
                eq+=pnl2; nt+=1
                if pnl2>0: w+=1; ws+=pnl2
                else: ls+=abs(pnl2)
                ip=False
            else:
                bo=round(0.20*av)
                if not be and pnl>=1.2*av: be=True; sl=round(ep+bo if p>0 else ep-bo)
                if be:
                    ts=round(c-1.2*av if p>0 else c+1.2*av)
                    sl=max(sl,ts) if p>0 else min(sl,ts)
                pa=pnl/av if av>0 else 0
                if pa>=1.0:
                    tight=max(1.5-pa*0.15,0.4)*av
                    ls2=round(c-tight if p>0 else c+tight)
                    sl=max(sl,ls2) if p>0 else min(sl,ls2)
    if ip:
        last=df.iloc[-1]; pnl3=(round(last['close'])-ep)*abs(p) if p>0 else (ep-round(last['close']))*abs(p)
        eq+=pnl3; nt+=1
        if pnl3>0: w+=1; ws+=pnl3
        else: ls+=abs(pnl3)
    pf=ws/ls if ls>0 else 999; wr=w/nt*100 if nt>0 else 0
    bh=df['close'].iloc[-1]-df['close'].iloc[0]; vs=(eq/bh*100-100) if bh!=0 else 0
    return eq,pf,wr,nt,vs

full=pd.read_csv(CSV,index_col=0,parse_dates=True)
train=full[full.index<SPLIT].copy()
test=full[full.index>=pd.to_datetime(SPLIT)-pd.Timedelta(days=3)].copy()

cfg=dict(sl_a=3.5, mb=30)

for name,df in [("TRAIN (before Mar 2026)",train),("TEST  (Mar~May 2026)",test)]:
    pnl,pf,wr,nt,vs=run(cfg,df)
    bh=df['close'].iloc[-1]-df['close'].iloc[0]
    print(f"  {name:30s}  B&H:{bh:+6.0f}  Strategy:{pnl:+7.0f}  PF:{pf:.2f}  WR:{wr:.1f}%  vsBH:{vs:+.1f}%")

# Full set
pnl,pf,wr,nt,vs=run(cfg,full)
bh=full['close'].iloc[-1]-full['close'].iloc[0]
mdd=0; peak=0; eq=0
# Quick MDD calc
# (skipped for brevity - already calculated in compare_versions.py)
print(f"  {'FULL 6mo':30s}  B&H:{bh:+6.0f}  Strategy:{pnl:+7.0f}  PF:{pf:.2f}  WR:{wr:.1f}%  vsBH:{vs:+.1f}%")
