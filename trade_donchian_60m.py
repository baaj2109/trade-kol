"""
Donchian Channel Strategy v1.0 (enter=8, exit=70, 60-min)
Long-only breakout strategy on MXF mini-TAIEX futures.

Entry:  price > highest high of last 8 bars
Exit:   price < midpoint (high+low)/2 of last 70 bars
Max:    1 position
Cost:   2.44 pts/RT built into strategy design
"""
import shioaji as sj
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
import os
import signal
import sys
import pickle
import threading
from dotenv import load_dotenv

VERSION = "DC_V1_60M"
IS_SIMULATION = True
if len(sys.argv) > 1 and sys.argv[1].strip().lower() in ("t", "true", "1"):
    IS_SIMULATION = False

DEAL_STATE_FILE = f"trade_state_{VERSION}_{'sim' if IS_SIMULATION else 'real'}.pkl"
CONTRACT_TAG = "MXF"
COST = 2.44

# ── 策略參數 ──
ENTER = 8     # Donchian entry: highest high of last N bars
EXIT = 70     # Donchian exit: midpoint of last N bars
MAX_POS = 1

# ── 全域狀態 ──
lock = threading.Lock()
state = {
    "api": None,
    "contract": None,
    "bars": pd.DataFrame(),
    "pos": 0,
    "entry_price": 0.0,
    "total_pnl": 0.0,
    "trade_count": 0,
}

def calc_donchian(bars):
    """Return (entry_level, exit_level) for last complete bar."""
    if len(bars) < EXIT + 1:
        return None, None
    h = bars["high"].values
    l = bars["low"].values
    c = bars["close"].values
    n = len(bars)
    # Entry: highest high of last ENTER bars (excluding current)
    entry_lvl = max(h[n - ENTER - 1 : n - 1])
    # Exit: midpoint of last EXIT bars (including current for trailing)
    hi = max(h[n - EXIT : n])
    lo = min(l[n - EXIT : n])
    exit_lvl = (hi + lo) / 2
    return entry_lvl, exit_lvl

def get_signal(bars):
    """Return 1 (buy), 0 (hold/flat), or -1 (sell)."""
    if len(bars) < EXIT + 2:
        return 0
    h = bars["high"].values
    l = bars["low"].values
    c = bars["close"].values
    n = len(bars)
    entry_lvl, exit_lvl = calc_donchian(bars)
    if entry_lvl is None:
        return 0
    if state["pos"] == 0:
        if h[-1] >= entry_lvl:
            return 1
    else:
        if l[-1] <= exit_lvl:
            return -1
    return 0

def send_order(action, octype, qty=1):
    api = state["api"]
    contract = state["contract"]
    act = sj.constant.Action.Buy if action == "Buy" else sj.constant.Action.Sell
    order = sj.Order(
        action=act, price=0, quantity=qty,
        price_type=sj.constant.FuturesPriceType.MKT,
        order_type=sj.constant.OrderType.IOC,
        account=api.futopt_account, octype=octype,
    )
    trade_id = api.place_order(contract, order)
    return trade_id

def handle_order(stat, msg):
    if stat != sj.order.OrderState.FuturesDeal:
        return
    with lock:
        deal = msg
        qty = deal["quantity"]
        price = deal["price"]
        if state["pos"] == 0:
            dir = 1 if deal["action"] == sj.constant.Action.Buy else -1
            state["pos"] = dir * qty
            state["entry_price"] = price
            now_str = datetime.now().strftime("%H:%M:%S")
            print(f"\n🟢 [{now_str}] ENTRY LONG {price}×{qty}")
        else:
            entry = state["entry_price"]
            pnl = (price - entry) * qty if state["pos"] > 0 else (entry - price) * qty
            state["total_pnl"] += pnl
            state["trade_count"] += 1
            state["pos"] = 0
            now_str = datetime.now().strftime("%H:%M:%S")
            icon = "✅" if pnl >= 0 else "❌"
            print(f"\n{icon} [{now_str}] EXIT {price} | PnL: {pnl:+.0f} | Total: {state['total_pnl']:+.0f} | Trades: {state['trade_count']}")
        save_state()

def on_tick(exchange, tick):
    """Called on each tick. Check if a new 60-min bar has formed."""
    with lock:
        ts = pd.to_datetime(tick.datetime)
        if len(state["bars"]) == 0:
            return
        last_bar_ts = state["bars"]["time"].iloc[-1]
        # If tick minute is 0 mod 60 (new 60-min bar start)
        tick_min = ts.floor("60min")
        if tick_min > last_bar_ts:
            fetch_new_bars()
            sig = get_signal(state["bars"])
            if sig == 1 and state["pos"] == 0:
                send_order("Buy", sj.constant.FuturesOCType.New, MAX_POS)
            elif sig == -1 and state["pos"] != 0:
                qty = abs(state["pos"])
                send_order("Sell", sj.constant.FuturesOCType.Cover, qty)

def fetch_new_bars():
    """Fetch latest 60-min bars, update state."""
    api = state["api"]
    contract = state["contract"]
    try:
        end = datetime.now()
        start = end - timedelta(days=30)
        kbars = api.kbars(contract, start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"))
        df = pd.DataFrame({
            "time": pd.to_datetime(kbars.ts, unit="ns"),
            "open": kbars.Open, "high": kbars.High,
            "low": kbars.Low, "close": kbars.Close, "volume": kbars.Volume,
        })
        if len(df) == 0:
            return
        # Resample to 60-min
        df = df.set_index("time")
        df = df.resample("60min", label="left", closed="left").agg({
            "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"
        }).dropna().reset_index()
        df["time"] = df["time"].dt.tz_localize(None)
        state["bars"] = df
    except Exception as e:
        print(f"\n⚠️ Fetch bars error: {e}")

def save_state():
    with open(DEAL_STATE_FILE, "wb") as f:
        pickle.dump({
            "pos": state["pos"],
            "entry_price": state["entry_price"],
            "total_pnl": state["total_pnl"],
            "trade_count": state["trade_count"],
        }, f)

def load_state():
    if os.path.exists(DEAL_STATE_FILE):
        with open(DEAL_STATE_FILE, "rb") as f:
            s = pickle.load(f)
            state["pos"] = s.get("pos", 0)
            state["entry_price"] = s.get("entry_price", 0.0)
            state["total_pnl"] = s.get("total_pnl", 0.0)
            state["trade_count"] = s.get("trade_count", 0)

def shutdown(sig, frame):
    print("\n🛑 Shutting down...")
    api = state["api"]
    if api:
        try:
            api.quote.unsubscribe(state["contract"], sj.constant.QuoteType.Tick)
        except Exception:
            pass
    sys.exit(0)

def main():
    load_dotenv()
    api_key = os.getenv("SHIOAJI_API_KEY")
    secret_key = os.getenv("SHIOAJI_SECRET_KEY")
    ca_path = os.getenv("CA_CERT_PATH")
    ca_passwd = os.getenv("CA_PASSWORD")
    if not all([api_key, secret_key, ca_path, ca_passwd]):
        print("❌ 請設定 SHIOAJI_API_KEY, SHIOAJI_SECRET_KEY, CA_CERT_PATH, CA_PASSWORD")
        sys.exit(1)

    api = sj.Shioaji(simulation=IS_SIMULATION)
    state["api"] = api
    try:
        api.login(api_key=api_key, secret_key=secret_key)
        api.activate_ca(ca_path=ca_path, ca_passwd=ca_passwd)
    except Exception as e:
        print(f"❌ Login failed: {e}")
        sys.exit(1)

    contract = api.Contracts.Futures[CONTRACT_TAG][f"{CONTRACT_TAG}R1"]
    state["contract"] = contract

    # 取得歷史資料
    fetch_new_bars()
    print(f"📊 Loaded {len(state['bars'])} bars ({state['bars']['time'].min()} ~ {state['bars']['time'].max()})")

    # 顯示最新訊號狀態
    entry_lvl, exit_lvl = calc_donchian(state["bars"])
    last = state["bars"].iloc[-1]
    print(f"   Last bar: {last['time']} O={last['open']:.0f} H={last['high']:.0f} L={last['low']:.0f} C={last['close']:.0f}")
    print(f"   Entry level (highest {ENTER}): {entry_lvl:.0f}")
    print(f"   Exit level (midpoint {EXIT}): {exit_lvl:.0f}")
    sig = get_signal(state["bars"])
    print(f"   Signal: {'BUY' if sig==1 else 'SELL' if sig==-1 else 'HOLD'}")

    load_state()
    api.set_order_callback(handle_order)
    api.quote.set_on_tick_fop_v1_callback(on_tick)
    api.quote.subscribe(contract, sj.constant.QuoteType.Tick)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    mode = "SIM" if IS_SIMULATION else "REAL"
    print(f"\n{'='*50}")
    print(f"  Donchian Channel v1 | {mode} | {CONTRACT_TAG}")
    print(f"  Enter={ENTER} | Exit={EXIT} | MaxPos={MAX_POS}")
    print(f"  State: pos={state['pos']} total={state['total_pnl']:+.0f}")
    print(f"{'='*50}\n")

    while True:
        time.sleep(1)

if __name__ == "__main__":
    main()
