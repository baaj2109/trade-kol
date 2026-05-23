import shioaji as sj
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import pandas_ta as ta
import time
import os
import signal
import threading
from dotenv import load_dotenv
import pickle
import sys
from colorama import Fore, Style, init

from kol_shared import calculate_kol_features, get_factor_scores
from trader_data_loader import load_profiles, load_ic_weights

init(autoreset=True)

# --- 1. 設定與參數 ---
IS_SIMULATION = True 
if sys.argv and len(sys.argv) > 1:
    if sys.argv[1].strip().lower() in ["t", "true", "1"]:
        IS_SIMULATION = False

CONTRACT_TAG = "MXF" 
VERSION = "KOL_V1_5M"
DEAL_STATE_FILE = f"trade_state_{VERSION}_{'sim' if IS_SIMULATION else 'real'}.pkl"

# 交易參數
CONFIG = {
    "atr_stop_mult": 1.0,
    "be_atr_mult": 0.5,
    "trail_trigger_atr_mult": 1.0,
    "trail_atr_mult": 1.0,
    "tp_atr_mult": 2.0,
    "bias_threshold": 0.002,
    "bias_std_mult": 1.0,
    "direct_factor_weight": 0.5,
    "confirmation_bars": 2,
    "confirmation_min": 2,
    "cooldown_after_loss": 5,
    "max_position": 3,
}

print(f"{Fore.MAGENTA}\n*** KOL Consensus Trading System - {VERSION} ***\n{Style.RESET_ALL}")
print(f"模式: {'模擬單' if IS_SIMULATION else '真實交易'}")

# --- 2. 交易狀態管理 ---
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
    "is_skip_generate_signal": False,
    "exit_attempt_ts": 0.0,
    "effective_threshold": 0.002,
    "signal_history": [],
    "cooldown_bars": 0,
    "entry_bar_idx": 0,
    "profiles": {},
    "ic_weights": pd.DataFrame(),
    "last_bias": 0.0,
    "bias_history": [],
    "top_factors": []
}

def calculate_indicators(df):
    """
    KOL Consensus Logic:
    1. Calculate base features.
    2. Get factor scores.
    3. Aggregate signals from all KOL profiles.
    """
    if len(df) < 50: return 0
    
    # 1. 計算特徵
    df = calculate_kol_features(df)
    factor_scores = get_factor_scores(df)
    
    if not factor_scores:
        return 0
        
    profiles = trade_state["profiles"]
    ic_weights = trade_state["ic_weights"]
    
    trader_signals = []
    
    # 2. 對每個交易員進行訊號加權
    for handle, profile in profiles.items():
        if handle not in ic_weights.index:
            continue
            
        ic = ic_weights.loc[handle, 'ic_30d']
        weights = profile.get('weights', {})
        
        # Calculate raw signal for this trader
        raw_sig = 0.0
        for factor_id, weight in weights.items():
            score = factor_scores.get(factor_id, 0.0)
            raw_sig += score * weight
            
        # Adjust by IC sign and weight by abs(IC)
        # weighted_sig = raw_sig * sign(ic) * abs(ic) = raw_sig * ic
        weighted_sig = raw_sig * ic
        trader_signals.append(weighted_sig)
        
    if not trader_signals:
        return 0
        
    # 3. 綜合偏差 (KOL consensus)
    final_bias = sum(trader_signals) / len(trader_signals) if trader_signals else 0.0
    
    # 直通因子：繞過 profile weights，直接將連續因子混入 bias
    direct_scores = [
        factor_scores.get('cap_momentum_5', 0.0),
        factor_scores.get('cap_rsi_deviation', 0.0),
    ]
    active = [s for s in direct_scores if s != 0.0]
    direct_bias = sum(active) / len(active) if active else 0.0
    w = CONFIG["direct_factor_weight"]
    final_bias = (1 - w) * final_bias + w * direct_bias
    
    trade_state["last_bias"] = final_bias
    trade_state["bias_history"].append(final_bias)
    if len(trade_state["bias_history"]) > 500:
        trade_state["bias_history"] = trade_state["bias_history"][-500:]
    
    # 動態 threshold：取 bias_std 與設定 floor 的較大值
    if len(trade_state["bias_history"]) >= 30:
        bias_std = float(np.std(trade_state["bias_history"]))
        effective_threshold = max(CONFIG["bias_threshold"], bias_std * CONFIG["bias_std_mult"])
    else:
        effective_threshold = CONFIG["bias_threshold"]
    trade_state["effective_threshold"] = effective_threshold
    
    # 記錄 Top Factors (選出絕對值最大的得分)
    sorted_factors = sorted(factor_scores.items(), key=lambda x: abs(x[1]), reverse=True)
    trade_state["top_factors"] = [f"{k}: {v:.1f}" for k, v in sorted_factors[:3] if v != 0]
    
    if trade_state['position'] != 0 or trade_state['cooldown_bars'] > 0:
        if trade_state['cooldown_bars'] > 0:
            trade_state['cooldown_bars'] -= 1
        return 0
    
    # 決定原始方向
    raw_dir = 0
    if final_bias > effective_threshold:
        raw_dir = 1
    elif final_bias < -effective_threshold:
        raw_dir = -1
    
    # 更新訊號歷史
    trade_state["signal_history"].append(raw_dir)
    conf = CONFIG["confirmation_bars"]
    if len(trade_state["signal_history"]) > conf:
        trade_state["signal_history"] = trade_state["signal_history"][-conf:]
    
    # 連續確認：最近 N 根中至少 M 根同向才進
    if raw_dir != 0 and len(trade_state["signal_history"]) >= conf:
        same = sum(1 for s in trade_state["signal_history"] if s == raw_dir)
        if same >= CONFIG["confirmation_min"]:
            return raw_dir
    
    return 0

def update_bar_history(new_tick_data):
    if not new_tick_data: return
    df = pd.DataFrame(new_tick_data)
    ts = df['ts'].iloc[0].replace(second=0, microsecond=0)
    new_bar = pd.DataFrame({
        "open": [df['price'].iloc[0]],
        "high": [df['price'].max()],
        "low": [df['price'].min()],
        "close": [df['price'].iloc[-1]],
        "volume": [df['volume'].sum()]
    }, index=[ts])
    trade_state["bar_history"] = pd.concat([
        trade_state["bar_history"][trade_state["bar_history"].index < ts],
        new_bar
    ]).tail(500)

def check_exit_logic(price, ts):
    if trade_state['position'] == 0: return
    if trade_state['is_skip_generate_signal']:
        if trade_state['exit_attempt_ts'] and time.time() - trade_state['exit_attempt_ts'] > 5:
            trade_state['is_skip_generate_signal'] = False
            trade_state['exit_attempt_ts'] = 0.0
        else:
            return
    pos = trade_state['position']
    entry = trade_state['entry_price']
    curr_time = ts.time()
    pnl_pts = (price - entry) if pos > 0 else (entry - price)
    trade_state['max_pnl_pts'] = max(trade_state['max_pnl_pts'], pnl_pts)
    atr = trade_state['bar_history']['atr'].iloc[-1]
    
    # 4. 訊號反轉出場
    last_bias = trade_state['last_bias']
    eff_th = trade_state['effective_threshold']
    if (pos > 0 and last_bias < -eff_th) or (pos < 0 and last_bias > eff_th):
        exit_now(price, f"Signal Reversal (bias={last_bias:+.3f})")
        return

    # 1. 保本 (ATR-based)
    if not trade_state['is_be_active'] and pnl_pts >= CONFIG['be_atr_mult'] * atr:
        trade_state['is_be_active'] = True
        trade_state['sl_trigger'] = entry + 2 if pos > 0 else entry - 2
        print(f"\n{Fore.GREEN}--- [BE ACTIVE] 已獲利 {pnl_pts:.0f} 點，啟動保本。止損: {trade_state['sl_trigger']}{Style.RESET_ALL}")

    # 2. 移動停損 (ATR-based)
    if pnl_pts >= CONFIG['trail_trigger_atr_mult'] * atr:
        trail_sl = price - (CONFIG['trail_atr_mult'] * atr) if pos > 0 else price + (CONFIG['trail_atr_mult'] * atr)
        if pos > 0:
            trade_state['sl_trigger'] = max(trade_state['sl_trigger'], trail_sl)
        else:
            trade_state['sl_trigger'] = min(trade_state['sl_trigger'], trail_sl)

    # 3. 漸進停利：達 2×ATR 獲利時減倉一半
    qty = abs(pos)
    if qty > 1 and pnl_pts >= CONFIG['tp_atr_mult'] * atr:
        cover_qty = qty // 2
        trade_state['is_skip_generate_signal'] = True
        trade_state['exit_attempt_ts'] = time.time()
        direction = "Sell" if pos > 0 else "Buy"
        print(f"\n{Fore.CYAN}--- [PARTIAL TP] 獲利 {pnl_pts:.0f} 點，平 {cover_qty} 口 ---{Style.RESET_ALL}")
        send_order(direction, sj.constant.FuturesOCType.Cover, cover_qty)
        return

    # 觸及停損
    if (pos > 0 and price <= trade_state['sl_trigger']) or (pos < 0 and price >= trade_state['sl_trigger']):
        exit_now(price, "SL / Trailing Stop")
        return
        
    # 收盤出場
    if (curr_time >= pd.Timestamp("13:40").time() and curr_time <= pd.Timestamp("13:45").time()) or \
       (curr_time >= pd.Timestamp("04:55").time() and curr_time <= pd.Timestamp("05:00").time()):
        exit_now(price, "Session End Close")

def exit_now(price, reason):
    trade_state['is_skip_generate_signal'] = True
    trade_state['exit_attempt_ts'] = time.time()
    qty = abs(trade_state['position'])
    action = "Sell" if trade_state['position'] > 0 else "Buy"
    print(f"\n{Fore.RED}*** [EXIT] {reason} | 價格: {price:.0f} | 口數: {qty}{Style.RESET_ALL}")
    send_order(action, sj.constant.FuturesOCType.Cover, qty)

def send_order(direction, octype, quantity=1):
    api = trade_state["api"]
    contract = trade_state["contract"]
    action = sj.constant.Action.Buy if direction == "Buy" else sj.constant.Action.Sell
    order = sj.Order(
        action=action, price=0, quantity=quantity,
        price_type=sj.constant.FuturesPriceType.MKT,
        order_type=sj.constant.OrderType.IOC,
        account=api.futopt_account, octype=octype
    )
    api.place_order(contract, order)

def handle_order(stat, msg):
    if stat != sj.order.OrderState.FuturesDeal:
        return
    with trade_lock:
        deal = msg
        deal_qty = deal["quantity"]
        if trade_state["position"] == 0:
            pos = 1 if deal["action"] == sj.constant.Action.Buy else -1
            trade_state["position"] = pos * deal_qty
            trade_state["entry_price"] = deal["price"]
            trade_state["is_be_active"] = False
            trade_state["max_pnl_pts"] = 0.0
            trade_state["exit_attempt_ts"] = 0.0
            atr = trade_state["bar_history"]["atr"].iloc[-1]
            sl_pts = CONFIG["atr_stop_mult"] * atr
            trade_state["sl_trigger"] = deal["price"] - sl_pts if pos > 0 else deal["price"] + sl_pts
            print(f"\n{Fore.GREEN}🔥 [ENTRY] KOL 進場! 價: {deal['price']} × {deal_qty}口 | SL: {trade_state['sl_trigger']:.0f}{Style.RESET_ALL}")
        else:
            pos = trade_state["position"]
            entry = trade_state["entry_price"]
            pnl = (deal["price"] - entry) * deal_qty if pos > 0 else (entry - deal["price"]) * deal_qty
            trade_state["total_profit"] += pnl
            
            if pos > 0:
                trade_state["position"] = pos - deal_qty
            else:
                trade_state["position"] = pos + deal_qty
            
            if trade_state["position"] == 0:
                trade_state["is_skip_generate_signal"] = False
                trade_state["exit_attempt_ts"] = 0.0
                if pnl < 0:
                    trade_state["cooldown_bars"] = CONFIG["cooldown_after_loss"]
                    print(f"\n{Fore.RED}❌ [EXIT LOSS] 虧損: {pnl:+.0f} | 冷卻 {trade_state['cooldown_bars']} 根 | 累計: {trade_state['total_profit']:.0f}{Style.RESET_ALL}")
                else:
                    print(f"\n{Fore.BLUE}✅ [EXIT] 平倉成功! 盈虧: {pnl:+.0f} | 累計盈虧: {trade_state['total_profit']:.0f}{Style.RESET_ALL}")
            else:
                remain = abs(trade_state["position"])
                print(f"\n{Fore.CYAN}--- [PARTIAL] 部分平倉 {deal_qty} 口，剩 {remain} 口 | PnL: {pnl:+.0f} ---{Style.RESET_ALL}")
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
            state = pickle.load(f)
            trade_state["position"] = state.get("position", 0)
            trade_state["entry_price"] = state.get("entry_price", 0.0)
            trade_state["sl_trigger"] = state.get("sl_trigger", 0.0)
            trade_state["is_be_active"] = state.get("is_be_active", False)
            trade_state["max_pnl_pts"] = state.get("max_pnl_pts", 0.0)
            trade_state["total_profit"] = state.get("total_profit", 0.0)
            trade_state["cooldown_bars"] = state.get("cooldown_bars", 0)
            print(f"{Fore.CYAN}已恢復狀態: 持倉={trade_state['position']}, 累計盈虧={trade_state['total_profit']:.0f}{Style.RESET_ALL}")

def resample_to_5m(df_1m):
    return df_1m.resample('5T').agg({
        'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'
    }).dropna()

def handle_api_tick(exchange, tick):
    with trade_lock:
        ts = pd.to_datetime(tick.datetime) if hasattr(tick, "datetime") else pd.to_datetime(f"{tick.date} {tick.time}")
        price = float(tick.close)
        volume = int(tick.volume)

        # 檢查 5 分鐘邊界
        if trade_state["tick_buffer"]:
            bucket0 = trade_state["tick_buffer"][0]['ts'].minute // 5
            bucket_cur = ts.minute // 5
            if bucket0 != bucket_cur:
                update_bar_history(trade_state["tick_buffer"])
                trade_state["tick_buffer"] = []
                sig = calculate_indicators(trade_state["bar_history"])
                if sig != 0:
                    eff_th = trade_state["effective_threshold"]
                    bias = abs(trade_state["last_bias"])
                    if eff_th > 0 and len(trade_state["bias_history"]) >= 30:
                        ratio = bias / eff_th
                        qty = min(CONFIG["max_position"], max(1, int(ratio)))
                    else:
                        qty = 1
                    send_order("Buy" if sig == 1 else "Sell", sj.constant.FuturesOCType.New, qty)
                
        trade_state["tick_buffer"].append({'ts': ts, 'price': price, 'volume': volume})
        check_exit_logic(price, ts)
    
    # 顯示狀態
    pos = trade_state['position']
    bias = trade_state['last_bias']
    bias_color = Fore.GREEN if bias > 0.1 else (Fore.RED if bias < -0.1 else Style.BRIGHT + Fore.BLACK)
    factors_str = " | ".join(trade_state['top_factors'])
    
    if pos == 0:
        status_str = f"{Fore.YELLOW}[WAIT] Bias: {bias_color}{bias:+.3f}{Fore.YELLOW} | Factors: {factors_str}"
    else:
        qty = abs(pos)
        pnl = (price - trade_state['entry_price']) * qty if pos > 0 else (trade_state['entry_price'] - price) * qty
        pnl_color = Fore.GREEN if pnl >= 0 else Fore.RED
        status_str = f"{pnl_color}[{'LONG' if pos>0 else 'SHORT'}×{qty}] PnL: {pnl:+.1f} | Bias: {bias:+.3f} | SL: {trade_state['sl_trigger']:.0f}"

    print(f"\r{status_str} | Price: {price:.0f} | Total: {trade_state['total_profit']:.0f}  ", end="", flush=True)

def shutdown(signum, frame):
    print(f"\n{Fore.YELLOW}--- 正在優雅關閉... ---{Style.RESET_ALL}")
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
        print(f"{Fore.RED}❌ SHIOAJI_API_KEY, SHIOAJI_SECRET_KEY, CA_CERT_PATH, CA_PASSWORD 需全數設置{Style.RESET_ALL}")
        sys.exit(1)
    
    api = sj.Shioaji(simulation=IS_SIMULATION)
    trade_state["api"] = api
    try:
        api.login(api_key=api_key, secret_key=secret_key)
        api.activate_ca(ca_path=ca_path, ca_passwd=ca_passwd)
    except Exception as e:
        print(f"{Fore.RED}❌ 登入失敗: {e}{Style.RESET_ALL}")
        sys.exit(1)
    
    # 加載 KOL 資料
    print(f"Loading KOL profiles and IC weights...")
    trade_state["profiles"] = load_profiles()
    trade_state["ic_weights"] = load_ic_weights()
    print(f"Loaded {len(trade_state['profiles'])} profiles.")
    
    contract = api.Contracts.Futures[CONTRACT_TAG][f"{CONTRACT_TAG}R1"]
    trade_state["contract"] = contract
    
    print(f"Fetching history...")
    try:
        bars = api.kbars(contract, start=(datetime.now() - timedelta(days=20)).strftime("%Y-%m-%d"))
    except Exception as e:
        print(f"{Fore.RED}❌ 取得歷史資料失敗: {e}{Style.RESET_ALL}")
        sys.exit(1)
    df_1m = pd.DataFrame({
        "open": bars.Open, "high": bars.High, "low": bars.Low, "close": bars.Close, "volume": bars.Volume
    }, index=pd.to_datetime(bars.ts, unit="ns"))
    trade_state["bar_history"] = resample_to_5m(df_1m)
    
    # 初始化指標
    calculate_indicators(trade_state["bar_history"])
    
    load_state()
    api.set_order_callback(handle_order)
    api.quote.set_on_tick_fop_v1_callback(handle_api_tick)
    api.quote.subscribe(contract, sj.constant.QuoteType.Tick)
    
    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)
    
    print(f"\n{Fore.CYAN}--- KOL V1 (5M) 已啟動，監控中... ---{Style.RESET_ALL}")
    while True: time.sleep(1)

if __name__ == "__main__":
    main()
