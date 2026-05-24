"""Fetch MXF 60-min data from 2018 to present."""
import shioaji as sj
import pandas as pd
from datetime import datetime, timedelta
import os
from dotenv import load_dotenv

load_dotenv('/Users/kehwaweng/Desktop/trade/trade-kol/.env')

api = sj.Shioaji(simulation=True)
api.login(
    api_key=os.getenv('TEST_SHIOAJI_API_KEY'),
    secret_key=os.getenv('TEST_SHIOAJI_SECRET_KEY')
)

contract = api.Contracts.Futures.MXF.MXFR1
print(f"Contract: {contract}")

# Fetch from 2018 to 2026 in 6-month chunks
chunks = []
end = datetime(2026, 5, 24)
start = datetime(2018, 1, 1)
chunk_months = 6
cur = start
while cur < end:
    chunk_end = min(cur + timedelta(days=chunk_months*30), end)
    print(f"Fetching {cur.date()} to {chunk_end.date()}...")
    try:
        kbars = api.kbars(
            contract=contract,
            start=cur.strftime('%Y-%m-%d'),
            end=chunk_end.strftime('%Y-%m-%d')
        )
        if len(kbars.ts) > 0:
            df_chunk = pd.DataFrame({
                'time': pd.to_datetime(kbars.ts, unit='ns'),
                'open': kbars.Open,
                'high': kbars.High,
                'low': kbars.Low,
                'close': kbars.Close,
                'volume': kbars.Volume,
            })
            chunks.append(df_chunk)
            print(f"  Got {len(df_chunk)} rows")
        else:
            print(f"  No data")
    except Exception as e:
        print(f"  Error: {e}")
    cur = chunk_end

if chunks:
    df = pd.concat(chunks).drop_duplicates(subset=['time']).sort_values('time').reset_index(drop=True)
    print(f"\nTotal 1-min rows: {len(df)}")
    print(f"Range: {df['time'].min()} to {df['time'].max()}")

    # Resample to 60-min
    df = df.set_index('time')
    dfo = df.resample('60min', label='left', closed='left').agg({
        'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'
    }).dropna().reset_index()
    dfo['time'] = dfo['time'].dt.tz_localize(None)
    dfo['year'] = dfo['time'].dt.year
    print(f"\n60-min bars: {len(dfo)}")
    print(f"Close range: {dfo['close'].min():.0f} - {dfo['close'].max():.0f}")
    print(f"Years: {sorted(dfo['year'].unique())}")

    for yr in sorted(dfo['year'].unique()):
        yr_data = dfo[dfo['year'] == yr]
        yr_bh = yr_data['close'].iloc[-1] - yr_data['close'].iloc[0]
        print(f"  {yr}: {len(yr_data)} bars, range {yr_data['close'].min():.0f}-{yr_data['close'].max():.0f}, B&H={yr_bh:+.0f}")

    # Save
    dfo.to_csv('/Users/kehwaweng/Desktop/trade/trade-kol/mxf_2018_60min.csv', index=False)
    print("\nSaved to mxf_2018_60min.csv")
else:
    print("No data fetched!")

api.logout()
