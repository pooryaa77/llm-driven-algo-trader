#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, json, time, subprocess
from datetime import datetime, timezone, timedelta
import MetaTrader5 as mt5
import pandas as pd

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
SYMBOL      = "XAUUSD"
INTERVAL    = "1h"     # must match tradeplan5.py
FIXED_LOTS  = 0.10     # <=== YOUR LOT SIZE HERE
MAGIC       = 24091501 # any unique int for this EA/bot
DEVIATION   = 50       # slippage points
RETRY_SEC   = 8

NEWS_SCRIPT = os.path.join(BASE_DIR, "newextractor.py")
PLAN_SCRIPT = os.path.join(BASE_DIR, "tradeplan5.py")
PLAN_JSON   = os.path.join(BASE_DIR, "XAUUSD_trade_plan.json")

def require_env():
    if not os.getenv("OPENROUTER_API_KEY"):
        raise RuntimeError("OPENROUTER_API_KEY not set.")
    # NEWSAPI_KEY is optional if you pass --newsapi off in newextractor

def mt5_init():
    if mt5.initialize(): return True
    raise RuntimeError(f"MT5 initialize() failed: {mt5.last_error()}")

def mt5_shutdown():
    try: mt5.shutdown()
    except: pass

def symbol_info(symbol=SYMBOL):
    info = mt5.symbol_info(symbol)
    if info is None or not info.visible:
        if not mt5.symbol_select(symbol, True):
            raise RuntimeError(f"Cannot select symbol {symbol}")
    return mt5.symbol_info(symbol)

def get_open_positions(symbol=SYMBOL):
    poss = mt5.positions_get(symbol=symbol) or []
    return list(poss)

def wait_next_bar(interval=INTERVAL):
    # simple wait until next bar open based on UTC clock
    now = datetime.now(timezone.utc)
    if interval == "1h":
        # next whole hour
        nxt = (now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1))
    elif interval == "4h":
        base = now.replace(minute=0, second=0, microsecond=0)
        add = (4 - (base.hour % 4)) % 4
        nxt = base + timedelta(hours=add or 4)
    elif interval == "1d":
        nxt = (now.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1))
    else:
        nxt = now + timedelta(minutes=60)  # safe fallback
    sleep_s = max(5, int((nxt - now).total_seconds()))
    print(f"[neutral] Waiting until next {interval} bar (~{sleep_s}s) …")
    time.sleep(sleep_s)

def run_news():
    print("== Running news extractor ==")
    cmd = ["python3", NEWS_SCRIPT, "--symbol", SYMBOL, "--days", "3", "--limit", "40"]
    # add "--newsapi" if you want, provided NEWSAPI_KEY is set
    subprocess.run(cmd, cwd=BASE_DIR, check=True)

def run_plan():
    print("== Running trade plan generator ==")
    subprocess.run(["python3", PLAN_SCRIPT], cwd=BASE_DIR, check=True)

def read_plan():
    with open(PLAN_JSON, "r", encoding="utf-8") as f:
        return json.load(f)

def place_market_order(side: str, lots: float, sl: float, tp_first: float, symbol=SYMBOL):
    info = symbol_info(symbol)
    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        raise RuntimeError("No tick data")

    if side == "long":
        price = tick.ask
        order_type = mt5.ORDER_TYPE_BUY
        sl_price = float(sl)
        tp_price = float(tp_first)
    else:
        price = tick.bid
        order_type = mt5.ORDER_TYPE_SELL
        sl_price = float(sl)
        tp_price = float(tp_first)

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": float(lots),
        "type": order_type,
        "price": price,
        "sl": sl_price,
        "tp": tp_price,
        "deviation": DEVIATION,
        "magic": MAGIC,
        "comment": "auto_trader_openrouter",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_FOK
    }
    print("Sending order:", request)
    result = mt5.order_send(request)
    print("Result:", result)
    if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
        raise RuntimeError(f"Order failed: {result}")
    return result

def main_loop():
    require_env()
    while True:
        mt5_init()
        try:
            poss = get_open_positions()
            if len(poss) == 0:
                print("We are FLAT. Start decision cycle …")
                run_news()
                run_plan()
                plan = read_plan()
                pos   = (plan.get("position") or "neutral").lower()
                entry = float(plan.get("entry") or 0.0)
                sl    = float(plan.get("sl") or 0.0)
                tp    = plan.get("tp") or []
                tp1   = float(tp[0]) if tp else None

                print("Plan:", json.dumps(plan, indent=2))
                if pos not in ("long","short") or tp1 is None or sl <= 0:
                    print("[plan] Neutral or incomplete. Will wait for next bar …")
                    wait_next_bar(INTERVAL)
                    continue

                try:
                    place_market_order(pos, FIXED_LOTS, sl, tp1, symbol=SYMBOL)
                    print("[trade] Position opened.")
                except Exception as e:
                    print(f"[trade] open failed: {e}. Retrying in {RETRY_SEC}s …")
                    time.sleep(RETRY_SEC)
                    continue

            else:
                # We have an open position. Monitor until flat again.
                print(f"Open positions: {len(poss)} — monitoring …")
                time.sleep(20)

        finally:
            mt5_shutdown()

        # Detect position closed: loop continues; if flat → cycle restarts
        time.sleep(5)

if __name__ == "__main__":
    try:
        main_loop()
    except KeyboardInterrupt:
        print("\nExiting on Ctrl+C")
