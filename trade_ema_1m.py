"""EMA Bounce Scalp — MXF 1-min live trading (shioaji)

Signal:
  - LONG: close near/below EMA20 + RSI>40 + ADX>20 + vol>vol_ma20
  - SHORT: close near/above EMA20 + RSI<60 + ADX>20 + vol>vol_ma20

Exit:
  - Initial SL: 2.5 × ATR
  - BE at +1.0 × ATR
  - Continuous tightening trail after +1.0 × ATR
"""

import shioaji as sj
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import pandas_ta as ta
import time, os, signal, threading, pickle, sys
from dotenv import load_dotenv
from colorama import Fore, Style, init

init(autoreset=True)

IS_SIMULATION = True
if len(sys.argv) > 1 and sys.argv[1].strip().lower() in ("t", "true", "1"):
    IS_SIMULATION = False

VERSION = "EMA_V1"
DEAL_STATE_FILE = f"trade_state_{VERSION}_{'sim' if IS_SIMULATION else 'real'}.pkl"
CONTRACT_TAG = "MXF"

CFG = {
    "ema_fast": 13,
    "rsi_long_min": 40,
    "rsi_short_max": 60,
    "adx_min": 15,
    "sl_atr": 3.5,
    "be_offset": 0,
    "be_atr": 0.20,
    "trail_trigger_atr": 1.2,
    "trail_atr": 1.2,
    "cont_trail_start": 1.5,
    "cont_trail_decay": 0.15,
    "cont_trail_min": 0.4,
    "max_bars": 30,
    "warmup_bars": 100,
    "max_history": 500,
}

print(f"\n*** EMA Bounce Scalp - {VERSION} ***")
print(f"Mode: {'SIM' if IS_SIMULATION else 'REAL'}\n")

trade_lock = threading.Lock()

trade_state = {
    "api": None,
    "contract": None,
    "bar_history": pd.DataFrame(),
    "tick_buffer": [],
    "position": 0,
    "entry_price": 0.0,
    "sl_trigger": 0.0,
    "is_be_active": False,
    "max_pnl_pts": 0.0,
    "total_profit": 0.0,
    "cooldown_bars": 0,
    "exit_attempt_ts": 0.0,
}


def calc_indicators(df):
    df = df.copy()
    df['ema20'] = ta.ema(df['close'], length=CFG["ema_fast"])
    df['rsi14'] = ta.rsi(df['close'], length=14)
    adx_df = ta.adx(df['high'], df['low'], df['close'], length=14)
    if adx_df is not None:
        adx_col = [c for c in adx_df.columns if 'ADX' in c][0]
        df['adx'] = adx_df[adx_col]
    df['vol_ma20'] = ta.sma(df['volume'], length=20)
    df['atr'] = ta.atr(df['high'], df['low'], df['close'], length=14)
    return df


def generate_signal(df):
    if len(df) < CFG["warmup_bars"]:
        return 0
    df = calc_indicators(df)
    bar = df.iloc[-1]
    if pd.isna(bar.get('ema20')) or pd.isna(bar.get('rsi14')) or pd.isna(bar.get('adx')):
        return 0
    vol_ratio = bar['volume'] / bar['vol_ma20'] if bar.get('vol_ma20', 0) > 0 else 1.0

    if bar['close'] < bar['ema20'] * 1.002 and bar['rsi14'] >= CFG["rsi_long_min"] and bar['adx'] >= CFG["adx_min"] and vol_ratio >= 1.0:
        return 1
    elif bar['close'] > bar['ema20'] * 0.998 and bar['rsi14'] <= CFG["rsi_short_max"] and bar['adx'] >= CFG["adx_min"] and vol_ratio >= 1.0:
        return -1
    return 0


def check_exit(price, ts):
    if trade_state['position'] == 0:
        return
    pos = trade_state['position']
    entry = trade_state['entry_price']
    pnl_pts = (price - entry) if pos > 0 else (entry - price)
    trade_state['max_pnl_pts'] = max(trade_state['max_pnl_pts'], pnl_pts)

    bar = trade_state["bar_history"]
    if bar.empty or 'atr' not in bar.columns or pd.isna(bar['atr'].iloc[-1]):
        return
    atr = bar['atr'].iloc[-1]
    if atr <= 0:
        return

    exit_reason = None

    # Stop loss hit
    if (pos > 0 and price <= trade_state['sl_trigger']) or (pos < 0 and price >= trade_state['sl_trigger']):
        exit_reason = "Stop"
    else:
        if not trade_state['is_be_active'] and pnl_pts >= CFG["trail_trigger_atr"] * atr:
            trade_state['is_be_active'] = True
            be_off = round(CFG.get("be_atr", 0) * atr) if CFG.get("be_atr", 0) > 0 else 2
            trade_state['sl_trigger'] = round(entry + be_off if pos > 0 else entry - be_off)
            print(f"{Fore.GREEN}[BE] 保本啟動，止損移至 {trade_state['sl_trigger']:.0f}{Style.RESET_ALL}")

        if trade_state['is_be_active']:
            trail_sl = round(price - (CFG["trail_atr"] * atr) if pos > 0 else price + (CFG["trail_atr"] * atr))
            if pos > 0:
                trade_state['sl_trigger'] = max(trade_state['sl_trigger'], trail_sl)
            else:
                trade_state['sl_trigger'] = min(trade_state['sl_trigger'], trail_sl)

        pnl_atr = pnl_pts / atr if atr > 0 else 0
        if pnl_atr >= 1.0:
            tight_trail = max(CFG["cont_trail_start"] - pnl_atr * CFG["cont_trail_decay"], CFG["cont_trail_min"]) * atr
            lock_sl = round(price - tight_trail if pos > 0 else price + tight_trail)
            if pos > 0:
                trade_state['sl_trigger'] = max(trade_state['sl_trigger'], lock_sl)
            else:
                trade_state['sl_trigger'] = min(trade_state['sl_trigger'], lock_sl)

    if exit_reason:
        exit_now(price, exit_reason)


def exit_now(price, reason):
    trade_state['exit_attempt_ts'] = time.time()
    qty = abs(trade_state['position'])
    action = "Sell" if trade_state['position'] > 0 else "Buy"
    print(f"{Fore.RED}[EXIT] {reason} | price={price:.0f} qty={qty}{Style.RESET_ALL}")
    send_order(action, sj.constant.FuturesOCType.Cover, qty)


def send_order(direction, octype, quantity=1):
    api = trade_state["api"]
    contract = trade_state["contract"]
    action = sj.constant.Action.Buy if direction == "Buy" else sj.constant.Action.Sell
    order = sj.Order(
        action=action, price=0, quantity=quantity,
        price_type=sj.constant.FuturesPriceType.MKT,
        order_type=sj.constant.OrderType.IOC,
        account=api.futopt_account, octype=octype,
    )
    api.place_order(contract, order)


def handle_order(stat, msg):
    if stat != sj.order.OrderState.FuturesDeal:
        return
    with trade_lock:
        deal = msg
        qty = deal["quantity"]
        if trade_state["position"] == 0:
            pos = 1 if deal["action"] == sj.constant.Action.Buy else -1
            trade_state["position"] = pos * qty
            trade_state["entry_price"] = deal["price"]
            trade_state["is_be_active"] = False
            trade_state["max_pnl_pts"] = 0.0
            trade_state["exit_attempt_ts"] = 0.0
            bar = trade_state["bar_history"]
            if not bar.empty and 'atr' in bar.columns and not pd.isna(bar['atr'].iloc[-1]):
                atr = bar['atr'].iloc[-1]
                sl_pts = CFG["sl_atr"] * atr
                trade_state["sl_trigger"] = round(deal["price"] - sl_pts if pos > 0 else deal["price"] + sl_pts)
            print(f"{Fore.GREEN}[ENTRY] {'LONG' if pos>0 else 'SHORT'} @ {deal['price']} | SL={trade_state['sl_trigger']:.0f}{Style.RESET_ALL}")
        else:
            pos_dir = 1 if trade_state["position"] > 0 else -1
            entry = trade_state["entry_price"]
            pnl = (deal["price"] - entry) * qty if pos_dir > 0 else (entry - deal["price"]) * qty
            trade_state["total_profit"] += pnl
            new_pos = trade_state["position"] - (qty if trade_state["position"] > 0 else -qty)
            trade_state["position"] = new_pos
            if trade_state["position"] == 0:
                trade_state["exit_attempt_ts"] = 0.0
                if pnl < 0:
                    trade_state["cooldown_bars"] = 5
                    print(f"{Fore.RED}[LOSS] {pnl:+.0f} | cooldown=5 | total={trade_state['total_profit']:.0f}{Style.RESET_ALL}")
                else:
                    print(f"{Fore.BLUE}[WIN] {pnl:+.0f} | total={trade_state['total_profit']:.0f}{Style.RESET_ALL}")
            else:
                print(f"[PARTIAL] {pnl:+.0f} remain={abs(new_pos)}")
        save_state()


def save_state():
    with open(DEAL_STATE_FILE, "wb") as f:
        pickle.dump({
            "position": trade_state["position"],
            "entry_price": trade_state["entry_price"],
            "sl_trigger": trade_state["sl_trigger"],
            "is_be_active": trade_state["is_be_active"],
            "max_pnl_pts": trade_state["max_pnl_pts"],
            "total_profit": trade_state["total_profit"],
            "cooldown_bars": trade_state["cooldown_bars"],
        }, f)


def load_state():
    if os.path.exists(DEAL_STATE_FILE):
        with open(DEAL_STATE_FILE, "rb") as f:
            st = pickle.load(f)
        trade_state["position"] = st.get("position", 0)
        trade_state["entry_price"] = st.get("entry_price", 0.0)
        trade_state["sl_trigger"] = st.get("sl_trigger", 0.0)
        trade_state["is_be_active"] = st.get("is_be_active", False)
        trade_state["max_pnl_pts"] = st.get("max_pnl_pts", 0.0)
        trade_state["total_profit"] = st.get("total_profit", 0.0)
        trade_state["cooldown_bars"] = st.get("cooldown_bars", 0)
        print(f"{Fore.CYAN}Restored state: pos={trade_state['position']} total={trade_state['total_profit']:.0f}{Style.RESET_ALL}")


def update_bar(ticks):
    if not ticks:
        return
    df = pd.DataFrame(ticks)
    ts = df['ts'].iloc[0].replace(second=0, microsecond=0)
    new_bar = pd.DataFrame({
        "open": [df['price'].iloc[0]],
        "high": [df['price'].max()],
        "low": [df['price'].min()],
        "close": [df['price'].iloc[-1]],
        "volume": [df['volume'].sum()],
    }, index=[ts])
    old = trade_state["bar_history"]
    trade_state["bar_history"] = pd.concat([old[old.index < ts], new_bar]).tail(CFG["max_history"])


def handle_tick(exchange, tick):
    with trade_lock:
        ts = pd.to_datetime(tick.datetime) if hasattr(tick, "datetime") else pd.to_datetime(f"{tick.date} {tick.time}")
        price = float(tick.close)
        volume = int(tick.volume)

        # New minute
        buf = trade_state["tick_buffer"]
        if buf and buf[0]['ts'].minute != ts.minute:
            update_bar(buf)
            trade_state["tick_buffer"] = []
            if trade_state["cooldown_bars"] > 0:
                trade_state["cooldown_bars"] -= 1
            elif trade_state["position"] == 0 and not trade_state["exit_attempt_ts"]:
                sig = generate_signal(trade_state["bar_history"])
                if sig != 0:
                    send_order("Buy" if sig == 1 else "Sell", sj.constant.FuturesOCType.New, 1)

        buf.append({'ts': ts, 'price': price, 'volume': volume})
        check_exit(price, ts)

    # Display
    pos = trade_state['position']
    if pos == 0:
        status = f"{Fore.YELLOW}[WAIT]{Style.RESET_ALL}"
    else:
        qty = abs(pos)
        pnl = (price - trade_state['entry_price']) * qty if pos > 0 else (trade_state['entry_price'] - price) * qty
        color = Fore.GREEN if pnl >= 0 else Fore.RED
        status = f"{color}[{'L' if pos>0 else 'S'}×{qty}] PnL:{pnl:+.0f} SL:{trade_state['sl_trigger']:.0f}{Style.RESET_ALL}"
    print(f"\r{status} {price:.0f} | Total:{trade_state['total_profit']:.0f}  ", end="", flush=True)


def shutdown(signum, frame):
    print(f"\n{Fore.YELLOW}Shutting down...{Style.RESET_ALL}")
    api = trade_state["api"]
    if api:
        try:
            api.quote.unsubscribe(trade_state["contract"], sj.constant.QuoteType.Tick)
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
        print("Missing env vars")
        sys.exit(1)

    api = sj.Shioaji(simulation=IS_SIMULATION)
    trade_state["api"] = api
    try:
        api.login(api_key=api_key, secret_key=secret_key)
        api.activate_ca(ca_path=ca_path, ca_passwd=ca_passwd)
    except Exception as e:
        print(f"Login failed: {e}")
        sys.exit(1)

    contract = api.Contracts.Futures[CONTRACT_TAG][f"{CONTRACT_TAG}R1"]
    trade_state["contract"] = contract
    print(f"Contract: {contract.code}")

    print("Fetching history...")
    try:
        bars = api.kbars(contract, start=(datetime.now() - timedelta(days=5)).strftime("%Y-%m-%d"))
    except Exception as e:
        print(f"History fetch failed: {e}")
        sys.exit(1)
    trade_state["bar_history"] = pd.DataFrame({
        "open": bars.Open, "high": bars.High, "low": bars.Low,
        "close": bars.Close, "volume": bars.Volume,
    }, index=pd.to_datetime(bars.ts, unit="ns"))

    load_state()
    api.set_order_callback(handle_order)
    api.quote.set_on_tick_fop_v1_callback(handle_tick)
    api.quote.subscribe(contract, sj.constant.QuoteType.Tick)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    print(f"\n{Fore.CYAN}--- EMA Bounce Scalp 已啟動 ---{Style.RESET_ALL}")
    while True:
        time.sleep(1)


if __name__ == "__main__":
    main()
