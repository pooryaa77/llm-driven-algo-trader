#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
orchestrator_signal.py — Orchestrator for justchart.py

Flow per cycle:
  1) Run justchart.py  → produces XAUUSD_signal.json (+ PNG + raw chart JSON)
  2) Read signal, sanity-check
  3) Live RR gate (RR >= MIN_RR) using current bid/ask and SL/TP1
       long:  RR = (TP1 - ask) / (ask - SL)
       short: RR = (bid - TP1) / (SL - bid)
  4) Place MT5 market order with SL and TP1
  5) Wait until position closes → repeat

If side="neutral" OR SL/TP missing, wait for the next CLOSED candle and retry.

Hardened with:
  - Subprocess timeouts + kill
  - UTF-8 env for child process I/O
  - Spread guard, deviation, magic, volume controls

Notes:
  - We read the interval from the signal JSON to choose the wait timeframe.
  - justchart.py handles OpenRouter itself.

Binding to MT5_B:
  - This script uses mt5_bootstrap(), which reads MT5_PATH (and optional login vars).
  - To trade on your second terminal, set: MT5_PATH=C:\\MT5_B\\terminal64.exe
"""

import os, sys, time, json, platform, subprocess, signal
from datetime import datetime, timezone
import MetaTrader5 as mt5

from mt5_bootstrap import mt5_bootstrap  # helper to bind to a specific terminal

# =========
# Config
# =========
SYMBOL              = "XAUUSD"  # base symbol; we will resolve broker suffixes
SIGNAL_JSON         = f"{SYMBOL}_signal.json"
JUSTCHART_PY        = "justchart.py"

# Execution guardrails
MAX_SPREAD_POINTS   = 300
DEVIATION_POINTS    = 80
VOLUME_LOTS         = 0.10
MAGIC               = 40615

# Risk/Reward threshold (must be met on LIVE price)
MIN_RR              = 1.6

# Timeouts
JUSTCHART_TIMEOUT_S = 600

# Wait fallback if signal JSON lacks/has invalid interval
WAIT_TF_FALLBACK    = "M15"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Force path here if you like; otherwise set in shell
os.environ["MT5_PATH"] = r"C:\MT5_B\terminal64.exe"

# =========
# Utilities
# =========
def now_utc():
    return datetime.now(timezone.utc).isoformat()

def tf_payload_to_mt5(interval_payload: str):
    s = (interval_payload or "").strip().lower()
    return {
        "15m": mt5.TIMEFRAME_M15,
        "1h":  mt5.TIMEFRAME_H1,
        "4h":  mt5.TIMEFRAME_H4,
        "1d":  mt5.TIMEFRAME_D1,
    }.get(s, None)

def tf_payload_seconds(interval_payload: str) -> int:
    s = (interval_payload or "").strip().lower()
    return {"15m": 900, "1h": 3600, "4h": 14400, "1d": 86400}.get(s, 900)

def tf_mql_to_seconds(tf_str: str) -> int:
    s = (tf_str or "").upper()
    if s.startswith("M"): return int(s[1:]) * 60
    if s.startswith("H"): return int(s[1:]) * 3600
    if s.startswith("D"): return 86400
    return 900

def last_closed_bar_time(symbol: str, tf_const):
    rates = mt5.copy_rates_from_pos(symbol, tf_const, 0, 3)
    if rates is None or len(rates) < 2:
        return None
    return int(rates[-2]["time"])

def wait_next_candle_or_timeout(symbol: str, tf_const, max_wait_sec: int | None = None, poll_sec: int = 2):
    start = time.time()
    if max_wait_sec is None:
        max_wait_sec = 1800  # 30 minutes

    prev = last_closed_bar_time(symbol, tf_const)
    if prev is None:
        time.sleep(10)
        return False

    last_heartbeat = -1
    while True:
        time.sleep(poll_sec)
        cur = last_closed_bar_time(symbol, tf_const)
        if cur and cur != prev:
            return True

        elapsed_m = int((time.time() - start) // 60)
        if elapsed_m > last_heartbeat:
            last_heartbeat = elapsed_m
            print(f"[{now_utc()}] Waiting for next candle… elapsed={elapsed_m}m")

        if (time.time() - start) >= max_wait_sec:
            print(f"[{now_utc()}] No new candle in {int(max_wait_sec/60)}m — proceeding.")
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
        print(f"[{now_utc()}] {pyfile} exit={rc}")
        if out: print("----- stdout -----"); print(out.strip()); print("------------------")
        if err: print("----- stderr -----"); print(err.strip()); print("------------------")
        return (rc, False, out, err)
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
        return (-9, True, "", "timeout")

# =========
# MT5 helpers
# =========
def resolve_symbol(base: str) -> str:
    """
    Ensure we use the broker's actual tradable symbol (e.g., XAUUSD.r).
    Requires that the symbol is visible in Market Watch (right-click → Show All).
    """
    s = mt5.symbol_info(base)
    if s and (s.visible or mt5.symbol_select(base, True)):
        return base
    cands = mt5.symbols_get()
    if not cands:
        raise RuntimeError("No symbols available from terminal. Is the account connected?")
    for sym in cands:
        name = sym.name
        if name.upper().startswith(base.upper()):
            if sym.visible or mt5.symbol_select(name, True):
                return name
    raise RuntimeError(f"No visible symbol matching '{base}'. Add it in Market Watch or check broker suffix.")

def positions_open_for_symbol(symbol: str) -> int:
    pos = mt5.positions_get(symbol=symbol)
    return 0 if pos is None else len(pos)

def wait_until_no_positions(symbol: str):
    while positions_open_for_symbol(symbol) > 0:
        time.sleep(5)

def place_market_order(symbol: str, side: str, sl: float, tp: float):
    info = mt5.symbol_info(symbol)
    if info is None:
        raise RuntimeError("mt5.symbol_info() returned None")
    point  = info.point
    digits = info.digits
    tick   = mt5.symbol_info_tick(symbol)
    if tick is None:
        raise RuntimeError("mt5.symbol_info_tick() returned None (symbol not ticking/visible)")

    spread_points = int(abs(tick.ask - tick.bid) / point)
    if spread_points > MAX_SPREAD_POINTS:
        raise RuntimeError(f"Spread too wide: {spread_points} > {MAX_SPREAD_POINTS}")

    price = tick.ask if side == "long" else tick.bid
    req = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": float(VOLUME_LOTS),
        "type":   mt5.ORDER_TYPE_BUY if side == "long" else mt5.ORDER_TYPE_SELL,
        "price":  round(price, digits),
        "sl":     round(float(sl), digits),
        "tp":     round(float(tp), digits),
        "deviation": DEVIATION_POINTS,
        "magic":  MAGIC,
        "comment": f"auto:{symbol}",
        "type_filling": mt5.ORDER_FILLING_IOC
    }
    res = mt5.order_send(req)
    if res is None:
        raise RuntimeError(f"order_send() returned None: {mt5.last_error()}")
    if res.retcode != mt5.TRADE_RETCODE_DONE:
        raise RuntimeError(f"order_send() failed: retcode={res.retcode}, comment={res.comment}")
    return res.order

def risk_reward_ok(symbol: str, side: str, sl: float, tp: float, min_rr: float):
    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        return (False, None, {"err": "no_tick", "hint": "symbol not visible or wrong suffix"})
    if side == "long":
        price = tick.ask
        risk = price - float(sl)
        reward = float(tp) - price
    else:
        price = tick.bid
        risk = float(sl) - price
        reward = price - float(tp)
    if risk <= 0 or reward <= 0:
        return (False, None, {"bid": tick.bid, "ask": tick.ask, "risk": risk, "reward": reward})
    rr = reward / risk
    return (rr >= min_rr, rr, {"bid": tick.bid, "ask": tick.ask, "risk": risk, "reward": reward})

# =========
# Main loop
# =========
def main():
    print(f"[{now_utc()}] Orchestrator (signal) starting for {SYMBOL}")

    # Bind to MT5_B terminal
    mt5_bootstrap(SYMBOL, force_path=r"C:\MT5_B\terminal64.exe")

    # Resolve actual tradable symbol (handles broker suffixes)
    TRADE_SYMBOL = resolve_symbol(SYMBOL)
    print(f"[{now_utc()}] Using symbol: {TRADE_SYMBOL}")

    while True:
        try:
            if positions_open_for_symbol(TRADE_SYMBOL) > 0:
                print(f"[{now_utc()}] Position already open, waiting to close…")
                wait_until_no_positions(TRADE_SYMBOL)

            # 1) Generate signal (chart-only)
            rc, tmo, _, _ = run_script(JUSTCHART_PY, timeout=JUSTCHART_TIMEOUT_S)
            if tmo:
                print(f"[{now_utc()}] WARN: {JUSTCHART_PY} timed out. Waiting a bit and retrying…")
                time.sleep(30); continue
            if rc != 0:
                print(f"[{now_utc()}] WARN: {JUSTCHART_PY} failed (rc={rc}). Waiting 30s and retrying…")
                time.sleep(30); continue

            # 2) Read signal JSON
            sig_path = os.path.join(BASE_DIR, SIGNAL_JSON)
            if not os.path.exists(sig_path):
                print(f"[{now_utc()}] WARN: {SIGNAL_JSON} not found. Waiting 30s and retrying…")
                time.sleep(30); continue

            with open(sig_path, "r", encoding="utf-8") as f:
                sig = json.load(f)

            # Expect: 'side' in {'buy','sell','neutral'}; 'entry','sl','tp' (list/number)
            side_raw = (sig.get("side") or "neutral").strip().lower()
            if side_raw not in {"buy","sell","neutral"}:
                side_raw = "neutral"
            side = {"buy":"long", "sell":"short", "neutral":"neutral"}[side_raw]

            entry = sig.get("entry")
            sl    = sig.get("sl")
            tps   = sig.get("tp")
            if isinstance(tps, (int, float, str)):
                try:
                    tps = [float(tps)]
                except Exception:
                    tps = []
            elif isinstance(tps, list):
                tps = [float(x) for x in tps if x is not None]
            else:
                tps = []

            interval_payload = (sig.get("interval") or "").strip().lower()
            tf_const = tf_payload_to_mt5(interval_payload)
            if tf_const is None:
                print(f"[{now_utc()}] WARN: Invalid/missing interval in signal ('{interval_payload}'); "
                      f"falling back to {WAIT_TF_FALLBACK}.")
                tf_const = {
                    "M1": mt5.TIMEFRAME_M1, "M5": mt5.TIMEFRAME_M5, "M15": mt5.TIMEFRAME_M15, "M30": mt5.TIMEFRAME_M30,
                    "H1": mt5.TIMEFRAME_H1, "H4": mt5.TIMEFRAME_H4, "D1": mt5.TIMEFRAME_D1
                }.get(WAIT_TF_FALLBACK, mt5.TIMEFRAME_M15)

            print(f"[{now_utc()}] Signal => side={side} entry={entry} sl={sl} tp1={tps[0] if tps else None} interval={interval_payload or WAIT_TF_FALLBACK} symbol={TRADE_SYMBOL}")

            # 3) Decide what to do with the signal
            if side == "neutral":
                print(f"[{now_utc()}] Neutral signal => waiting next candle…")
                wait_next_candle_or_timeout(TRADE_SYMBOL, tf_const); continue

            if sl is None or not tps:
                print(f"[{now_utc()}] Signal missing SL or TP; waiting next candle…")
                wait_next_candle_or_timeout(TRADE_SYMBOL, tf_const); continue

            # 4) Enforce RR >= MIN_RR on LIVE price BEFORE entry
            ok, rr, extra = risk_reward_ok(TRADE_SYMBOL, side, float(sl), float(tps[0]), MIN_RR)
            if not ok:
                rr_str = f"{rr:.2f}" if isinstance(rr, (int, float)) else "n/a"
                print(f"[{now_utc()}] RR check failed (RR={rr_str} < {MIN_RR}). "
                      f"live_bid={extra.get('bid')} live_ask={extra.get('ask')} risk={extra.get('risk')} reward={extra.get('reward')} "
                      f"→ waiting next candle…")
                wait_next_candle_or_timeout(TRADE_SYMBOL, tf_const); continue

            # 5) Execute order with SL & TP1
            ticket = place_market_order(TRADE_SYMBOL, side=side, sl=float(sl), tp=float(tps[0]))
            print(f"[{now_utc()}] Order sent, ticket={ticket}. Waiting for position to close…")

            # 6) Wait until the position is closed
            wait_until_no_positions(TRADE_SYMBOL)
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
