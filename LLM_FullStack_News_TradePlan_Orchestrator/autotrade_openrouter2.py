#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
autotrade_openrouter.py — Orchestrator

Runs your two scripts:
  1) newextractor2.py  → produces {SYMBOL}_news_relevant.json
  2) tradeplan6.py     → produces {SYMBOL}_trade_plan.json

Then reads the plan, places a market order in MT5 with SL/TP1, waits until the
position is closed, and repeats. If the plan is "neutral", it waits for the next
closed candle on TIMEFRAME_STR and retries.

Hardened with:
  - Subprocess timeouts + kill (prevents stalls when PC is locked / network hiccups)
  - Cached-news fallback (use last fresh news if extractor fails/times out)
  - UTF-8 env for child processes (avoids Windows console encoding errors)

Added:
  - Risk/Reward gate (RR >= MIN_RR) computed from live price:
      long:  RR = (TP1 - ask) / (ask - SL)
      short: RR = (bid - TP1) / (SL - bid)
"""

import os, sys, time, json, platform, subprocess, signal
from datetime import datetime, timezone
import MetaTrader5 as mt5

# ==========
# Config
# ==========
SYMBOL = "XAUUSD"
TIMEFRAME_STR = "M15"     # waiting TF for neutral
USE_NEWSAPI   = False

NEWS_DAYS   = 3
NEWS_LIMIT  = 40
NEWS_MODEL  = "openai/gpt-4o-mini"  # optional model hint for extractor
PLAN_MODEL  = None                  # e.g. "openai/gpt-4o-mini" if you want to force it

NEWS_JSON = f"{SYMBOL}_news_relevant.json"
PLAN_JSON = f"{SYMBOL}_trade_plan.json"

PLAN_INTERVAL_ARG = "--interval"    # change if your tradeplan uses a different flag
PLAN_INTERVAL_VAL = TIMEFRAME_STR

# Execution guardrails
MAX_SPREAD_POINTS = 300
DEVIATION_POINTS  = 80
VOLUME_LOTS       = 0.10
MAGIC             = 40615

# Risk/Reward threshold
MIN_RR = 1 # require reward >= 1.6 * risk

# Timeouts for child scripts
NEWS_TIMEOUT_SEC = 600
PLAN_TIMEOUT_SEC = 600

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("OPENROUTER_API_KEY", "")

# ⚠️ Don't hardcode real keys in source files. Use env or a .env file instead.
# os.environ.setdefault("OPENROUTER_API_KEY", "")

# ==========
# Utilities
# ==========
def timeframe_seconds(tf_str: str) -> int:
    s = tf_str.upper()
    if s.startswith("M"): return int(s[1:]) * 60
    if s.startswith("H"): return int(s[1:]) * 3600
    if s.startswith("D"): return 86400
    return 900  # default 15m

def wait_next_candle_or_timeout(tf_const, max_wait_sec: int | None = None, poll_sec: int = 2) -> bool:
    """
    Wait for the next CLOSED candle on tf_const, but bail out after max_wait_sec.
    Returns True if a new closed bar appeared, False if we timed out.
    Also logs a heartbeat every ~60s and detects long periods without ticks.
    """
    start = time.time()
    if max_wait_sec is None:
        max_wait_sec = max(2 * timeframe_seconds(TIMEFRAME_STR), 1800)  # >= 30 min

    prev = last_closed_bar_time(tf_const)
    if prev is None:
        time.sleep(10)
        return False

    last_tick = mt5.symbol_info_tick(SYMBOL)
    last_tick_time = last_tick.time if last_tick else 0
    last_heartbeat = 0

    while True:
        time.sleep(poll_sec)

        cur = last_closed_bar_time(tf_const)
        if cur and cur != prev:
            return True

        now = time.time()
        # heartbeat once a minute
        if int(now - start) // 60 > last_heartbeat:
            last_heartbeat = int(now - start) // 60
            print(f"[{now_utc()}] Waiting for next {TIMEFRAME_STR} candle… elapsed={last_heartbeat}m")

        # track tick activity (can hint market pause)
        tick = mt5.symbol_info_tick(SYMBOL)
        if tick and tick.time != last_tick_time:
            last_tick_time = tick.time

        if (now - start) >= max_wait_sec:
            print(f"[{now_utc()}] No new {TIMEFRAME_STR} candle in {int(max_wait_sec/60)}m — proceeding anyway.")
            return False

def now_utc():
    return datetime.now(timezone.utc).isoformat()

def run_script(pyfile: str, args: list[str] = None, timeout: int = 600):
    """
    Run another Python file with a hard timeout.
    Returns (returncode, timed_out).
    """
    args = args or []
    cmd = [sys.executable, os.path.join(BASE_DIR, pyfile), *args]
    print(f"[{now_utc()}] Running: {' '.join(cmd)}")

    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONUTF8", "1")

    creationflags = 0
    if platform.system() == "Windows":
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP

    p = subprocess.Popen(
        cmd, cwd=BASE_DIR, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace",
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

def news_is_fresh(path: str, max_age_minutes: int = 180) -> bool:
    try:
        st = os.stat(path)
        return (time.time() - st.st_mtime) <= max_age_minutes * 60
    except FileNotFoundError:
        return False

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
        print("[warn] Not logged in; using current terminal/account.")
    symb = mt5.symbol_info(SYMBOL)
    if symb is None or not symb.visible:
        if not mt5.symbol_select(SYMBOL, True):
            raise RuntimeError(f"Failed to select {SYMBOL}")
    return True

def last_closed_bar_time(tf_const):
    rates = mt5.copy_rates_from_pos(SYMBOL, tf_const, 0, 3)
    if rates is None or len(rates) < 2: return None
    return int(rates[-2]["time"])

def wait_next_candle(tf_const):
    prev = last_closed_bar_time(tf_const)
    if prev is None:
        time.sleep(10); return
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
        "sl":     round(float(sl), digits),   # SL set here
        "tp":     round(float(tp), digits),   # TP (TP1) set here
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
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    plan = data.get("plan", data) if isinstance(data, dict) else data
    if not isinstance(plan, dict):
        raise ValueError("Trade plan JSON has unexpected structure.")

    d = { (k.lower() if isinstance(k,str) else k): v for k,v in plan.items() }

    def pick(*keys, default=None):
        for k in keys:
            if k in d and d[k] is not None:
                return d[k]
        return default

    side_raw = pick("side","position","direction","signal","action","trend")
    side = "neutral"
    if isinstance(side_raw, str):
        s = side_raw.strip().lower()
        if s in ("long","buy"): side = "long"
        elif s in ("short","sell"): side = "short"
        elif s in ("neutral","flat","none"): side = "neutral"

    entry = pick("entry","entry_price","price","entrypoint")  # kept for logging only
    sl    = pick("sl","stop","stop_loss","stoploss")
    tps   = pick("tps","tp","targets","take_profits", default=[])
    if isinstance(tps,(int,float)): tps=[tps]
    if not isinstance(tps,list): tps=[]
    try:
        confidence = pick("confidence","reliability","reliability_pct")
        if confidence is None:
            conf = None
        else:
            val = float(confidence)
            conf = val/100.0 if (isinstance(confidence,(int,float)) and val>1.0) else val
    except Exception:
        conf = None

    return {
        "side": side,
        "entry": float(entry) if entry is not None else None,   # not used in RR calc
        "sl": float(sl) if sl is not None else None,
        "tps": [float(x) for x in tps if x is not None],
        "confidence": conf,
        "rationale": pick("rationale","reason")
    }

def risk_reward_ok(side: str, sl: float, tp: float) -> tuple[bool, float | None]:
    """
    Compute RR from LIVE price only.
      long:  rr = (tp - ask) / (ask - sl)
      short: rr = (bid - tp) / (sl - bid)
    Returns (ok, rr). ok is True if rr >= MIN_RR and distances are valid.
    """
    tick = mt5.symbol_info_tick(SYMBOL)
    if tick is None:
        return (False, None)

    if side == "long":
        price = tick.ask
        risk = price - float(sl)
        reward = float(tp) - price
    else:  # short
        price = tick.bid
        risk = float(sl) - price
        reward = price - float(tp)

    if risk <= 0 or reward <= 0:
        return (False, None)

    rr = reward / risk
    return (rr >= MIN_RR, rr)

# ==========
# Main loop
# ==========
def main():
    print(f"[{now_utc()}] Orchestrator starting for {SYMBOL} @ {TIMEFRAME_STR}")
    mt5_init()
    tf_const = tf_to_mt5(TIMEFRAME_STR)

    while True:
        try:
            if positions_open_for_symbol() > 0:
                print(f"[{now_utc()}] Position already open, waiting to close…")
                wait_until_no_positions()

            # 1) NEWS (with timeout + cached fallback)
            news_args = ["--symbol", SYMBOL, "--days", str(NEWS_DAYS), "--limit", str(NEWS_LIMIT)]
            if USE_NEWSAPI: news_args.append("--newsapi")
            if NEWS_MODEL:  news_args.extend(["--model", NEWS_MODEL])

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
                    continue

            # 2) PLAN (timeout handling)
            plan_args = ["--symbol", SYMBOL]
            if PLAN_INTERVAL_ARG: plan_args.extend([PLAN_INTERVAL_ARG, PLAN_INTERVAL_VAL])
            if PLAN_MODEL:        plan_args.extend(["--model", PLAN_MODEL])

            plan_rc, plan_tmo = run_script("tradeplan7.py", plan_args, timeout=PLAN_TIMEOUT_SEC)
            plan_path = os.path.join(BASE_DIR, PLAN_JSON)

            if plan_tmo:
                print(f"[{now_utc()}] WARN: tradeplan6.py timed out. Waiting next candle and retrying…")
                wait_next_candle(tf_const); continue
            if plan_rc != 0:
                print(f"[{now_utc()}] WARN: tradeplan6.py failed (rc={plan_rc}). Waiting 30s and retrying…")
                time.sleep(30); continue

            # 3) Read & validate plan
            if not os.path.exists(plan_path):
                print(f"[{now_utc()}] WARN: {PLAN_JSON} not found. Waiting next candle and retrying…")
                wait_next_candle(tf_const); continue

            plan = read_plan_json(plan_path)
            side = plan.get("side","neutral")
            entry= plan.get("entry")  # logged for visibility only
            sl   = plan.get("sl")
            tps  = plan.get("tps") or []

            print(f"[{now_utc()}] Plan => side={side} entry={entry} sl={sl} tp1={tps[0] if tps else None}")

            if side == "neutral":
                print(f"[{now_utc()}] Neutral plan => waiting next {TIMEFRAME_STR} candle…")
                wait_next_candle_or_timeout(tf_const); continue

            if sl is None or not tps:
                print(f"[{now_utc()}] Plan missing SL or TP; waiting next candle and retrying…")
                wait_next_candle(tf_const); continue

            # 3.1) Enforce RR >= MIN_RR before entry (live price only)
            ok, rr = risk_reward_ok(side, sl, tps[0])
            if not ok:
                rr_str = f"{rr:.2f}" if isinstance(rr, (int, float)) else "n/a"
                print(f"[{now_utc()}] RR check failed (RR={rr_str} < {MIN_RR}). "
                      f"Waiting next {TIMEFRAME_STR} candle and retrying…")
                wait_next_candle_or_timeout(tf_const); continue

            # 4) Execute order (TP1) & wait for close
            ticket = place_market_order(side, sl=float(sl), tp=float(tps[0]))
            print(f"[{now_utc()}] Order sent, ticket={ticket}. Waiting for position to close…")

            wait_until_no_positions()
            print(f"[{now_utc()}] Position closed. Re-evaluating…")

        except KeyboardInterrupt:
            print("\n[info] Interrupted by user.")
            break
        except Exception as e:
            print(f"[error] {e}")
            time.sleep(10)

    mt5.shutdown()
    print(f"[{now_utc()}] Orchestrator stopped.")

if __name__ == "__main__":
    main()
