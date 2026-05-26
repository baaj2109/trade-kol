"""
Donchian Channel Strategy v1.1 (enter=3, exit=30, 60-min)
Long-only breakout strategy on MXF mini-TAIEX futures.
Signal only on bar completion (matches backtest logic).
"""
import shioaji as sj
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time, os, signal, sys, pickle, threading
from dotenv import load_dotenv

VERSION = "DC_V1P1_60M"
IS_SIMULATION = True
if len(sys.argv) > 1 and sys.argv[1].strip().lower() in ("t", "true", "1"):
    IS_SIMULATION = False

DEAL_STATE_FILE = f"trade_state_{VERSION}_{'sim' if IS_SIMULATION else 'real'}.pkl"
CONTRACT_TAG = "MXF"
COST = 2.44

ENTER = 3
EXIT = 30
MAX_POS = 1

lock = threading.Lock()
state = {
    "api": None, "contract": None,
    "bars": pd.DataFrame(),
    "pos": 0, "entry_price": 0.0,
    "total_pnl": 0.0, "trade_count": 0,
    "tick_buffer": [],
    "current_bar_start": None,
}

api = sj.Shioaji(simulation=IS_SIMULATION)
state["api"] = api

def calc_donchian(bars):
    if len(bars) < EXIT + 1:
        return None, None
    h = bars["high"].values; l = bars["low"].values
    n = len(bars)
    entry_lvl = max(h[n - ENTER - 1 : n - 1])
    hi = max(h[n - EXIT : n]); lo = min(l[n - EXIT : n])
    exit_lvl = (hi + lo) / 2
    return entry_lvl, exit_lvl

def get_signal(bars):
    if len(bars) < EXIT + 2: return 0
    h = bars["high"].values; l = bars["low"].values
    n = len(bars)
    entry_lvl, exit_lvl = calc_donchian(bars)
    if entry_lvl is None: return 0
    if state["pos"] == 0:
        if h[-1] >= entry_lvl: return 1
    else:
        if l[-1] <= exit_lvl: return -1
    return 0

def send_order(action, octype, qty=1):
    api = state["api"]; contract = state["contract"]
    act = sj.constant.Action.Buy if action == "Buy" else sj.constant.Action.Sell
    order = sj.Order(
        action=act, price=0, quantity=qty,
        price_type=sj.constant.FuturesPriceType.MKT,
        order_type=sj.constant.OrderType.IOC,
        account=api.futopt_account, octype=octype,
    )
    try:
        api.place_order(contract, order)
    except Exception as e:
        if "401" in str(e) or "expired" in str(e).lower():
            print("\n🔄 Token expired, reconnecting...")
            api.login(
                api_key=os.environ["SHIOAJI_API_KEY"],
                secret_key=os.environ["SHIOAJI_SECRET_KEY"],
            )
            api.activate_ca(
                ca_path=os.environ["CA_CERT_PATH"],
                ca_passwd=os.environ["CA_PASSWORD"],
            )
            api.quote.subscribe(contract, sj.constant.QuoteType.Tick)
            print("  Reconnected, retrying order...")
            api.place_order(contract, order)
        else:
            print(f"\n⚠️ Order error: {e}")

def handle_order(stat, msg):
    if stat != sj.order.OrderState.FuturesDeal: return
    with lock:
        deal = msg; qty = deal["quantity"]; price = deal["price"]
        if state["pos"] == 0:
            state["pos"] = qty; state["entry_price"] = price
            now_str = datetime.now().strftime("%H:%M:%S")
            print(f"\n🟢 [{now_str}] ENTRY LONG {price}×{qty}")
        else:
            pnl = (price - state["entry_price"]) * qty
            state["total_pnl"] += pnl; state["trade_count"] += 1; state["pos"] = 0
            now_str = datetime.now().strftime("%H:%M:%S")
            icon = "✅" if pnl >= 0 else "❌"
            print(f"\n{icon} [{now_str}] EXIT {price} | PnL: {pnl:+.0f} | Total: {state['total_pnl']:+.0f} | Trades: {state['trade_count']}")
        save_state()

def on_bar_complete():
    """Called when a 60-min bar finishes. Check signal and act."""
    buf = state["tick_buffer"]
    if not buf: return
    df = pd.DataFrame(buf)
    ts = df["ts"].iloc[0].floor("60min")
    new_bar = pd.DataFrame([{
        "time": ts,
        "open": float(df["price"].iloc[0]),
        "high": float(df["price"].max()),
        "low": float(df["price"].min()),
        "close": float(df["price"].iloc[-1]),
        "volume": int(df["volume"].sum()),
    }])
    bars = state["bars"]
    bars = pd.concat([bars, new_bar], ignore_index=True).tail(500)
    bars["time"] = pd.to_datetime(bars["time"])
    state["bars"] = bars
    entry_lvl, exit_lvl = calc_donchian(bars)
    last = bars.iloc[-1]
    print(f"\n📊 Bar: {ts} O={last['open']:.0f} H={last['high']:.0f} L={last['low']:.0f} C={last['close']:.0f}  Entry={entry_lvl:.0f} Exit={exit_lvl:.0f}")
    sig = get_signal(bars)
    if sig == 1 and state["pos"] == 0:
        print(f"  → BUY signal triggered")
        send_order("Buy", sj.constant.FuturesOCType.New, MAX_POS)
    elif sig == -1 and state["pos"] != 0:
        print(f"  → SELL signal triggered")
        send_order("Sell", sj.constant.FuturesOCType.Cover, abs(state["pos"]))

@api.on_tick_fop_v1()
def on_tick(exchange, tick):
    try:
        with lock:
            price = float(tick.close)
            ts = pd.Timestamp(tick.datetime)
            if ts.tz is not None: ts = ts.tz_localize(None)
            if state["current_bar_start"] is None:
                state["current_bar_start"] = ts.floor("60min")
            bar_start = ts.floor("60min")
            if bar_start != state["current_bar_start"]:
                new_bar_start = bar_start
                try:
                    on_bar_complete()
                finally:
                    state["tick_buffer"] = []
                    state["current_bar_start"] = new_bar_start
            state["tick_buffer"].append({
                "ts": ts, "price": price, "volume": int(tick.volume),
            })
            # 即時顯示（同 V5 風格）
            entry_lvl, exit_lvl = calc_donchian(state["bars"])
            pos = state["pos"]
            if pos == 0:
                status = f"📊 價格:{price:.0f} Entry:{entry_lvl:.0f} Exit:{exit_lvl:.0f} 等待訊號"
            else:
                pnl = price - state["entry_price"]
                status = f"🔵 持倉多 {state['entry_price']:.0f}→{price:.0f} PnL:{pnl:+.0f} Exit:{exit_lvl:.0f}"
            print(f"\r{status} | 總損益:{state['total_pnl']:+.0f} 交易:{state['trade_count']}   ", end="", flush=True)
    except Exception as e:
        print(f"\n⚠️ on_tick error: {e}")

def fetch_initial_bars():
    contract = state["contract"]
    try:
        end = datetime.now(); start = end - timedelta(days=30)
        kbars = api.kbars(contract, start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"))
        df = pd.DataFrame({
            "time": pd.to_datetime(kbars.ts, unit="ns"),
            "open": kbars.Open, "high": kbars.High,
            "low": kbars.Low, "close": kbars.Close, "volume": kbars.Volume,
        })
        if len(df) == 0: return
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
            "pos": state["pos"], "entry_price": state["entry_price"],
            "total_pnl": state["total_pnl"], "trade_count": state["trade_count"],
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
    if api:
        try: api.quote.unsubscribe(state["contract"], sj.constant.QuoteType.Tick)
        except: pass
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
    try:
        api.login(api_key=api_key, secret_key=secret_key)
        api.activate_ca(ca_path=ca_path, ca_passwd=ca_passwd)
    except Exception as e:
        print(f"❌ Login failed: {e}"); sys.exit(1)
    contract = api.Contracts.Futures[CONTRACT_TAG][f"{CONTRACT_TAG}R1"]
    state["contract"] = contract
    fetch_initial_bars()
    print(f"📊 Loaded {len(state['bars'])} bars ({state['bars']['time'].min()} ~ {state['bars']['time'].max()})")
    entry_lvl, exit_lvl = calc_donchian(state["bars"])
    last = state["bars"].iloc[-1] if len(state["bars"]) > 0 else None
    if last is not None:
        print(f"   Last bar: {last['time']} O={last['open']:.0f} H={last['high']:.0f} L={last['low']:.0f} C={last['close']:.0f}")
    print(f"   Entry level (highest {ENTER}): {entry_lvl:.0f}")
    print(f"   Exit level (midpoint {EXIT}): {exit_lvl:.0f}")
    load_state()
    api.set_order_callback(handle_order)
    api.quote.subscribe(contract, sj.constant.QuoteType.Tick)
    print("  Subscribed to Tick, waiting for bars...")
    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)
    mode = "SIM" if IS_SIMULATION else "REAL"
    print(f"\n{'='*50}")
    print(f"  Donchian Channel v1 | {mode} | {CONTRACT_TAG}")
    print(f"  Enter={ENTER} | Exit={EXIT} | MaxPos={MAX_POS}")
    print(f"  State: pos={state['pos']} total={state['total_pnl']:+.0f}")
    print(f"{'='*50}\n")
    while True: time.sleep(1)

if __name__ == "__main__":
    main()
