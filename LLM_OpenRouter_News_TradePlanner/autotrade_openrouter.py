#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Orchestrator for Hooshidar Auto-Trade:
- Runs your existing scripts:
    1) newextractor2.py  => produces XAUUSD_news_relevant.json
    2) tradeplan6.py     => produces XAUUSD_trade_plan.json (uses MT5 + your logic)
- Reads the trade plan and executes the order on MetaTrader 5.
- Waits until the position closes, then repeats.
- If plan is 'neutral', waits for the next closed M15 candle, then re-runs both scripts.

IMPORTANT:
- Keep newextractor2.py and tradeplan6.py unchanged.
- Make sure both scripts read/write files in this same directory.
- Ensure your environment variables are set (OPENROUTER_API_KEY etc.) for those scripts.

Test on a DEMO account first.
"""

import os, sys, time, json, subprocess
from datetime import datetime, timezone
import MetaTrader5 as mt5
import subprocess, platform, signal

# ==========
# Config
# ==========
SYMBOL = "XAUUSD"

# Timeframe to wait on when plan is neutral (your rule)
TIMEFRAME_STR = "M15"   # M1, M5, M15, M30, H1, H4, D1
USE_NEWSAPI   = False   # if your newextractor2.py supports --newsapi and you have NEWSAPI_KEY

# File names your scripts already use
NEWS_JSON = f"{SYMBOL}_news_relevant.json"
PLAN_JSON = f"{SYMBOL}_trade_plan.json"   # tradeplan6.py should produce this

# Optional CLI args for your scripts (edit if your scripts accept them)
NEWS_DAYS   = 3
NEWS_LIMIT  = 40
NEWS_MODEL  = "openai/gpt-4o-mini"    # if your extractor needs a model arg
PLAN_MODEL  = None                    # if tradeplan6.py accepts a --model, set it here
PLAN_INTERVAL_ARG = "--interval"      # change/empty if your script uses another flag or no flag
PLAN_INTERVAL_VAL = TIMEFRAME_STR

# Execution guardrails
MAX_SPREAD_POINTS = 300   # e.g., 0.30 if digits=3 on XAUUSD
DEVIATION_POINTS  = 80
VOLUME_LOTS       = 0.10
MAGIC             = 40615
NEWS_TIMEOUT_SEC = 600   # 10 min
PLAN_TIMEOUT_SEC = 600   # 10 min

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ==========
# Utilities
# ==========
def now_utc():
    return datetime.now(timezone.utc).isoformat()

def news_is_fresh(path: str, max_age_minutes: int = 180) -> bool:
    try:
        st = os.stat(path)
        return (time.time() - st.st_mtime) <= max_age_minutes * 60
    except FileNotFoundError:
        return False
    
def run_script(pyfile: str, args: list[str] = None, timeout: int = 600):
    args = args or []
    cmd = [sys.executable, os.path.join(BASE_DIR, pyfile), *args]
    print(f"[{now_utc()}] Running: {' '.join(cmd)}")

    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONUTF8", "1")

    creationflags = 0
    if platform.system() == "Windows":
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP  # so we can kill its children

    p = subprocess.Popen(
        cmd, cwd=BASE_DIR, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        creationflags=creationflags
    )

    try:
        out, err = p.communicate(timeout=timeout)
        rc = p.returncode
    except subprocess.TimeoutExpired:
        print(f"[{now_utc()}] TIMEOUT: {pyfile} exceeded {timeout}s. Terminating…")
        if platform.system() == "Windows":
            try:
                subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except Exception:
                p.kill()
        else:
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGKILL)
            except Exception:
                p.kill()
        return (-9, True)

    print(f"[{now_utc()}] {pyfile} exit={rc}")
    if out:
        print("----- stdout -----"); print(out.strip()); print("------------------")
    if err:
        print("----- stderr -----"); print(err.strip()); print("------------------")
    return (rc, False)

def tf_to_mt5(tf: str):
    tf = tf.upper()
    return {
        "M1": mt5.TIMEFRAME_M1,
        "M5": mt5.TIMEFRAME_M5,
        "M15": mt5.TIMEFRAME_M15,
        "M30": mt5.TIMEFRAME_M30,
        "H1": mt5.TIMEFRAME_H1,
        "H4": mt5.TIMEFRAME_H4,
        "D1": mt5.TIMEFRAME_D1,
    }.get(tf, mt5.TIMEFRAME_M15)

def mt5_init():
    if not mt5.initialize():
        raise RuntimeError(f"mt5.initialize() failed: {mt5.last_error()}")
    info = mt5.account_info()
    if info is None:
        print("[warn] Not logged in; using the currently connected terminal/account.")
    symb = mt5.symbol_info(SYMBOL)
    if symb is None or not symb.visible:
        if not mt5.symbol_select(SYMBOL, True):
            raise RuntimeError(f"Failed to select {SYMBOL}")
    return True

def last_closed_bar_time(tf_const):
    rates = mt5.copy_rates_from_pos(SYMBOL, tf_const, 0, 3)
    if rates is None or len(rates) < 2:
        return None
    return int(rates[-2]["time"])

def wait_next_candle(tf_const):
    """
    Block until a new closed candle appears for the chosen timeframe.
    """
    prev = last_closed_bar_time(tf_const)
    if prev is None:
        time.sleep(10)
        return
    while True:
        time.sleep(2)
        cur = last_closed_bar_time(tf_const)
        if cur and cur != prev:
            return

def positions_open_for_symbol():
    pos = mt5.positions_get(symbol=SYMBOL)
    return 0 if pos is None else len(pos)

def wait_until_no_positions():
    while positions_open_for_symbol() > 0:
        time.sleep(5)

def place_market_order(side: str, sl: float, tp: float):
    """
    Place a market order using SL/TP from your plan.
    """
    info = mt5.symbol_info(SYMBOL)
    if info is None:
        raise RuntimeError("mt5.symbol_info() returned None")

    point  = info.point
    digits = info.digits
    tick   = mt5.symbol_info_tick(SYMBOL)
    if tick is None:
        raise RuntimeError("mt5.symbol_info_tick() returned None")

    spread_points = int(abs(tick.ask - tick.bid) / point)
    if spread_points > MAX_SPREAD_POINTS:
        raise RuntimeError(f"Spread too wide: {spread_points} > {MAX_SPREAD_POINTS}")

    price = tick.ask if side == "long" else tick.bid

    req = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": SYMBOL,
        "volume": float(VOLUME_LOTS),
        "type":   mt5.ORDER_TYPE_BUY if side == "long" else mt5.ORDER_TYPE_SELL,
        "price":  round(price, digits),
        "sl":     round(float(sl), digits),
        "tp":     round(float(tp), digits),
        "deviation": DEVIATION_POINTS,
        "magic":  MAGIC,
        "comment": f"auto:{TIMEFRAME_STR}",
        "type_filling": mt5.ORDER_FILLING_IOC
    }
    res = mt5.order_send(req)
    if res is None:
        raise RuntimeError(f"order_send() returned None: {mt5.last_error()}")
    if res.retcode != mt5.TRADE_RETCODE_DONE:
        raise RuntimeError(f"order_send() failed: retcode={res.retcode}, comment={res.comment}")
    return res.order

def read_plan_json(path: str):
    """
    Read your plan JSON and normalize fields.
    Accepts keys:
      side | position | direction | signal | action
      entry | entry_price | price | entrypoint
      sl | stop | stop_loss | stoploss
      tps | tp | targets | take_profits
      confidence | reliability | reliability_pct
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    plan = data.get("plan", data) if isinstance(data, dict) else data
    if not isinstance(plan, dict):
        raise ValueError("Trade plan JSON has unexpected structure.")

    d = { (k.lower() if isinstance(k, str) else k): v for k, v in plan.items() }

    def pick(*keys, default=None):
        for k in keys:
            if k in d and d[k] is not None:
                return d[k]
        return default

    # --- side / position ---
    side_raw = pick("side", "position", "direction", "signal", "action")
    side = "neutral"
    if isinstance(side_raw, str):
        s = side_raw.strip().lower()
        if s in ("long", "buy"):   side = "long"
        elif s in ("short", "sell"): side = "short"
        elif s in ("neutral", "flat", "none"): side = "neutral"

    # --- prices ---
    entry = pick("entry", "entry_price", "price", "entrypoint")
    sl    = pick("sl", "stop", "stop_loss", "stoploss")
    tps   = pick("tps", "tp", "targets", "take_profits", default=[])
    if isinstance(tps, (int, float)): tps = [tps]
    if not isinstance(tps, list): tps = []

    # --- confidence ---
    conf_key = None
    for k in ("confidence", "reliability", "reliability_pct"):
        if k in d:
            conf_key = k
            break
    confidence = None
    if conf_key is not None:
        try:
            val = float(d[conf_key])
            confidence = val / 100.0 if conf_key in ("reliability", "reliability_pct") else val
        except:
            confidence = None

    return {
        "side": side,
        "entry": float(entry) if entry is not None else None,
        "sl": float(sl) if sl is not None else None,
        "tps": [float(x) for x in tps if x is not None],
        "confidence": confidence,
        "rationale": pick("rationale", "reason")
    }
# ==========
# Main loop
# ==========
def main():
    print(f"[{now_utc()}] Orchestrator starting for {SYMBOL} @ {TIMEFRAME_STR}")
    mt5_init()
    tf_const = tf_to_mt5(TIMEFRAME_STR)

    while True:
        try:
            # If any position is still open (manual or previous cycle), wait for it to close
            if positions_open_for_symbol() > 0:
                print(f"[{now_utc()}] Position already open, waiting to close…")
                wait_until_no_positions()

            # =========================
            # 1) NEWS (with timeout + cached fallback)
            # =========================
            news_args = ["--symbol", SYMBOL, "--days", str(NEWS_DAYS), "--limit", str(NEWS_LIMIT)]
            if USE_NEWSAPI:
                news_args.append("--newsapi")
            if NEWS_MODEL:
                news_args.extend(["--model", NEWS_MODEL])

            news_rc, news_tmo = run_script("newextractor2.py", news_args, timeout=NEWS_TIMEOUT_SEC)
            news_path = os.path.join(BASE_DIR, NEWS_JSON)

            if news_tmo or news_rc != 0:
                print(f"[{now_utc()}] WARN: newextractor2.py "
                      f"{'timed out' if news_tmo else f'failed (rc={news_rc})'}.")
                if news_is_fresh(news_path, max_age_minutes=180):
                    print(f"[{now_utc()}] Using cached {NEWS_JSON}.")
                else:
                    print(f"[{now_utc()}] No fresh news available. Waiting next {TIMEFRAME_STR} candle and retrying…")
                    wait_next_candle(tf_const)
                    continue  # restart loop

            # =========================
            # 2) PLAN (with timeout handling)
            # =========================
            plan_args = ["--symbol", SYMBOL]
            if PLAN_INTERVAL_ARG:
                plan_args.extend([PLAN_INTERVAL_ARG, PLAN_INTERVAL_VAL])
            if PLAN_MODEL:
                plan_args.extend(["--model", PLAN_MODEL])

            plan_rc, plan_tmo = run_script("tradeplan6.py", plan_args, timeout=PLAN_TIMEOUT_SEC)
            plan_path = os.path.join(BASE_DIR, PLAN_JSON)

            if plan_tmo:
                print(f"[{now_utc()}] WARN: tradeplan6.py timed out. Waiting next candle and retrying…")
                wait_next_candle(tf_const)
                continue
            if plan_rc != 0:
                print(f"[{now_utc()}] WARN: tradeplan6.py failed (rc={plan_rc}). Waiting 30s and retrying…")
                time.sleep(30)
                continue

            # =========================
            # 3) Read plan + validate
            # =========================
            if not os.path.exists(plan_path):
                print(f"[{now_utc()}] WARN: {PLAN_JSON} not found. Waiting next candle and retrying…")
                wait_next_candle(tf_const)
                continue

            plan = read_plan_json(plan_path)
            side = plan.get("side", "neutral")
            entry = plan.get("entry")
            sl    = plan.get("sl")
            tps   = plan.get("tps") or []

            print(f"[{now_utc()}] Plan => side={side} entry={entry} sl={sl} tp1={tps[0] if tps else None}")

            if side == "neutral":
                print(f"[{now_utc()}] Neutral plan => waiting next {TIMEFRAME_STR} candle…")
                wait_next_candle(tf_const)
                continue

            if sl is None or not tps:
                print(f"[{now_utc()}] Plan missing SL or TP; waiting next candle and retrying…")
                wait_next_candle(tf_const)
                continue

            # =========================
            # 4) Execute market order (TP1) and wait for close
            # =========================
            ticket = place_market_order(side, sl=float(sl), tp=float(tps[0]))
            print(f"[{now_utc()}] Order sent, ticket={ticket}. Waiting for position to close…")

            wait_until_no_positions()
            print(f"[{now_utc()}] Position closed. Re-evaluating…")
            # Loop restarts: fetch news again, then plan, etc.

        except KeyboardInterrupt:
            print("\n[info] Interrupted by user.")
            break
        except Exception as e:
            print(f"[error] {e}")
            # Avoid hot loops on unexpected errors
            time.sleep(10)

    mt5.shutdown()
    print(f"[{now_utc()}] Orchestrator stopped.")

if __name__ == "__main__":
    main()
