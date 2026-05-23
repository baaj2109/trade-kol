import pandas as pd
import pandas_ta as ta
import numpy as np

def calculate_kol_features(df):
    """
    Calculate base technical indicators needed for KOL consensus factors.
    """
    # Ensure dataframe has sufficient data
    if len(df) < 2:
        return df

    # Base indicators
    df['ma50'] = ta.sma(df['close'], length=50)
    df['ma200'] = ta.sma(df['close'], length=200)
    df['rsi14'] = ta.rsi(df['close'], length=14)
    df['volume_ma20'] = ta.sma(df['volume'], length=20)
    
    # ADX returns a DataFrame
    adx_df = ta.adx(df['high'], df['low'], df['close'], length=14)
    if adx_df is not None:
        df['adx14'] = adx_df['ADX_14']
    else:
        df['adx14'] = np.nan
    
    # Bollinger Bands for Squeeze
    bb = ta.bbands(df['close'], length=20, std=2)
    if bb is not None:
        df['bb_upper'] = bb['BBU_20_2.0'] if 'BBU_20_2.0' in bb.columns else bb['BBU_20_2.0_2.0']
        df['bb_lower'] = bb['BBL_20_2.0'] if 'BBL_20_2.0' in bb.columns else bb['BBL_20_2.0_2.0']
        df['bb_mid'] = (df['bb_upper'] + df['bb_lower']) / 2
        df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_mid']
        df['bb_width_20pctile'] = df['bb_width'].rolling(100, min_periods=30).quantile(0.2)
    else:
        df['bb_upper'] = np.nan
        df['bb_lower'] = np.nan
        df['bb_mid'] = np.nan
        df['bb_width'] = np.nan
        df['bb_width_20pctile'] = np.nan
    
    # ATR for risk management
    df['atr'] = ta.atr(df['high'], df['low'], df['close'], length=14)
    
    return df

def get_factor_scores(df):
    """
    Calculate individual factor scores based on the latest data in the dataframe.
    Returns a dictionary of factor_id: score.
    """
    if len(df) < 2:
        return {}
        
    last = df.iloc[-1]
    prev = df.iloc[-2]
    scores = {}
    
    # cap_044: Regime Trending Up
    # Strong uptrend: price > MA200 & MA50 > MA200 & ADX > 25
    if (pd.isna(last['close']) or pd.isna(last['ma200']) or 
        pd.isna(last['ma50']) or pd.isna(last['adx14'])):
        scores['cap_044_regime_trending_up'] = 0.0
    elif (last['close'] > last['ma200'] and 
        last['ma50'] > last['ma200'] and 
        last['adx14'] > 25):
        scores['cap_044_regime_trending_up'] = 1.0
    else:
        scores['cap_044_regime_trending_up'] = 0.0
        
    # cap_045: Regime Trending Down
    # Strong downtrend: price < MA200 & MA50 < MA200 & ADX > 25
    if (pd.isna(last['close']) or pd.isna(last['ma200']) or 
        pd.isna(last['ma50']) or pd.isna(last['adx14'])):
        scores['cap_045_regime_trending_down'] = 0.0
    elif (last['close'] < last['ma200'] and 
        last['ma50'] < last['ma200'] and 
        last['adx14'] > 25):
        scores['cap_045_regime_trending_down'] = -1.0
    else:
        scores['cap_045_regime_trending_down'] = 0.0
        
    # cap_021: BB Squeeze Breakout
    # BB narrow (width < 20pctile) followed by price outside bands
    if (pd.isna(prev['bb_width']) or pd.isna(prev['bb_width_20pctile']) or 
        pd.isna(last['close']) or pd.isna(last['bb_upper']) or pd.isna(last['bb_lower'])):
        scores['cap_021_bb_squeeze_breakout'] = 0.0
    else:
        squeeze = prev['bb_width'] < prev['bb_width_20pctile']
        if squeeze and last['close'] > last['bb_upper']:
            scores['cap_021_bb_squeeze_breakout'] = 1.0
        elif squeeze and last['close'] < last['bb_lower']:
            scores['cap_021_bb_squeeze_breakout'] = -1.0
        else:
            scores['cap_021_bb_squeeze_breakout'] = 0.0

    # cap_momentum_5: 5-bar 價格動能，正規化至 [-1, 1]
    # 典型 1分K 波動約 0.05%，cap 設 0.3% 對應約 6σ
    mom_5 = (last['close'] - df['close'].iloc[-5]) / df['close'].iloc[-5]
    if pd.isna(mom_5):
        scores['cap_momentum_5'] = 0.0
    else:
        scores['cap_momentum_5'] = np.clip(mom_5 / 0.003, -1.0, 1.0)

    # cap_rsi_deviation: RSI 偏離 50 的程度，正規化至 [-1, 1]
    if pd.isna(last.get('rsi14')):
        scores['cap_rsi_deviation'] = 0.0
    else:
        scores['cap_rsi_deviation'] = np.clip((last['rsi14'] - 50) / 50, -1.0, 1.0)

    return scores
