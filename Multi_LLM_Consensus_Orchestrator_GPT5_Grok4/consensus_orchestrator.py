#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
consensus_orchestrator.py — Run 4 bots in parallel and trade on weighted consensus.
(Updated: integrates mt5_bootstrap to bind this process to a specific MT5 terminal)

Bots:
  1) newsextractor_signal.py  -> prints "buy|sell|neutral"   (news-only vote)  [WEIGHT=3]
  2) tech_signal.py           -> prints final JSON           (side, entry, sl, tp[]) [WEIGHT=1]
  3) justchart_gpt5.py        -> prints final JSON           (side, entry, sl, tp[]) [WEIGHT=1]
  4) justchart_grok4.py       -> prints final JSON           (side, entry, sl, tp[]) [WEIGHT=1]

Rule:
  - Weighted votes: Bot1=3, each tech bot=1 (total max=6).
  - Need >= DECISION_THRESHOLD (default 4) on one side AND strictly more than the other side.
  - When entering, pick the agreeing technical bot (2/3/4) with the **largest RR**
    computed from live price and use its SL + TP1 for the order.
  - If below threshold, wait next closed candle and retry.

Install:
  pip install pandas numpy MetaTrader5 tzdata

Usage examples:
  python consensus_orchestrator.py --symbol XAUUSD --timeframe M15 --mt5-path "C:\\Program Files\\MetaTrader 5\\terminal64.exe"
  python consensus_orchestrator.py --symbol XAUUSD --timeframe M15 --no-fallback-attach

Env (optional for MT5 login):
  - MT5_LOGIN, MT5_PASSWORD, MT5_SERVER
"""

import os, sys, json, time, re, platform, subprocess, signal, argparse
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
import MetaTrader5 as mt5

# ---- Bring in your bootstrap ----
from mt5_bootstrap import mt5_bootstrap

# ===================
# Defaults (can be overridden by CLI)
# ===================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---- Bot paths (edit to match your filenames) ----
BOT1_FILE = "newsextractor_signal.py"   # prints: buy|sell|neutral
BOT2_FILE = "tech_signal.py"            # Gemini (MACD+RSI)
BOT3_FILE = "justchart_gpt5.py"         # GPT-5 (SuperTrend+EMA pack)
BOT4_FILE = "justchart_grok4.py"        # your Grok-4 variant

# ---- Trading guardrails ----
MIN_RR                 = 1     # require reward >= 1.6 * risk (from live price)
MAX_SPREAD_POINTS      = 300
DEVIATION_POINTS       = 80
VOLUME_LOTS            = 0.10
MAGIC                  = 55103

# ---- Voting weights (defaults) ----
BOT1_WEIGHT        = 2   # news bot weight
TECH_WEIGHT        = 1   # each technical bot weight (2/3/4)
DECISION_THRESHOLD = 3   # need at least 4 votes (out of max 6)

# ---- Misc ----
BOT_TIMEOUT_S          = 600       # per-bot timeout
POLL_SEC               = 2
HEARTBEAT_MINUTES_LOG  = True  # print heartbeat while waiting for next candle


# ===================
# CLI
# ===================
def parse_args():
    p = argparse.ArgumentParser(description="Consensus orchestrator with MT5 bootstrap")
    p.add_argument("--symbol", default="XAUUSD")
    p.add_argument("--timeframe", default="M15", help="M1/M5/M15/M30/H1/H4/D1")
    p.add_argument("--news-days", type=int, default=3)
    p.add_argument("--news-limit", type=int, default=40)

    # MT5 bootstrap controls
    p.add_argument("--mt5-path", default=os.getenv("MT5_PATH"), help="Full path to terminal64.exe (optional)")
    p.add_argument("--mt5-attempts", type=int, default=4)
    p.add_argument("--mt5-wait-sec", type=float, default=2.5)
    p.add_argument("--no-fallback-attach", action="store_true",
                   help="Disable fallback attach to active terminal if path init fails")

    # Optional: override bot filenames from CLI
    p.add_argument("--bot1", default=BOT1_FILE)
    p.add_argument("--bot2", default=BOT2_FILE)
    p.add_argument("--bot3", default=BOT3_FILE)
    p.add_argument("--bot4", default=BOT4_FILE)

    # Trading guardrails
    p.add_argument("--min-rr", type=float, default=MIN_RR)
    p.add_argument("--max-spread-points", type=int, default=MAX_SPREAD_POINTS)
    p.add_argument("--deviation-points", type=int, default=DEVIATION_POINTS)
    p.add_argument("--volume-lots", type=float, default=VOLUME_LOTS)
    p.add_argument("--magic", type=int, default=MAGIC)

    # Voting weights / threshold
    p.add_argument("--bot1-weight", type=int, default=BOT1_WEIGHT)
    p.add_argument("--tech-weight", type=int, default=TECH_WEIGHT)
    p.add_argument("--decision-threshold", type=int, default=DECISION_THRESHOLD)

    return p.parse_args()


# ===================
# Helpers
# ===================
def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()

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

def timeframe_seconds(tf_str: str) -> int:
    s = tf_str.upper()
    if s.startswith("M"): return int(s[1:]) * 60
    if s.startswith("H"): return int(s[1:]) * 3600
    if s.startswith("D"): return 86400
    return 900  # default 15m

def positions_open_for_symbol(symbol: str):
    pos = mt5.positions_get(symbol=symbol)
    return 0 if pos is None else len(pos)

def wait_until_no_positions(symbol: str):
    while positions_open_for_symbol(symbol) > 0:
        time.sleep(5)

def last_closed_bar_time(symbol: str, tf_const):
    rates = mt5.copy_rates_from_pos(symbol, tf_const, 0, 3)
    if rates is None or len(rates) < 2: return None
    return int(rates[-2]["time"])

def wait_next_candle_or_timeout(symbol: str, tf_const, timeframe_str: str,
                                max_wait_sec: int | None = None,
                                poll_sec: int = POLL_SEC) -> bool:
    start = time.time()
    if max_wait_sec is None:
        max_wait_sec = max(2 * timeframe_seconds(timeframe_str), 1800)  # >= 30 min

    prev = last_closed_bar_time(symbol, tf_const)
    if prev is None:
        time.sleep(10)
        return False

    last_heartbeat = 0
    while True:
        time.sleep(poll_sec)
        cur = last_closed_bar_time(symbol, tf_const)
        if cur and cur != prev:
            return True

        now = time.time()
        if HEARTBEAT_MINUTES_LOG:
            mins = int((now - start) // 60)
            if mins > last_heartbeat:
                last_heartbeat = mins
                print(f"[{now_utc()}] Waiting for next {timeframe_str} candle… elapsed={mins}m")

        if (now - start) >= max_wait_sec:
            print(f"[{now_utc()}] No new {timeframe_str} candle in {int(max_wait_sec/60)}m — proceeding anyway.")
            return False

def safe_kill(p):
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

def run_bot(pyfile: str, args: list[str] | None = None, timeout: int = BOT_TIMEOUT_S) -> tuple[int, bool, str, str]:
    """Run a bot and return (rc, timed_out, stdout, stderr)."""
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
        return (rc, False, out or "", err or "")
    except subprocess.TimeoutExpired:
        print(f"[{now_utc()}] TIMEOUT: {pyfile} exceeded {timeout}s. Terminating…")
        safe_kill(p)
        return (-9, True, "", f"Timeout after {timeout}s")

# -------------------
# Parsing bot outputs
# -------------------
def parse_bot1(stdout: str) -> str:
    """Returns 'long'/'short'/'neutral' from BOT 1 news word."""
    w = (stdout or "").strip().lower()
    if "buy" in w:   return "long"
    if "sell" in w:  return "short"
    return "neutral"

_JSON_BLOCK_RE = re.compile(r"\{[\s\S]*\}")
def extract_last_json(s: str) -> dict | None:
    """Find the last JSON object in stdout."""
    matches = list(_JSON_BLOCK_RE.finditer(s or ""))
    if not matches:
        return None
    block = matches[-1].group(0)
    # remove trailing commas
    block = re.sub(r",\s*([}\]])", r"\1", block)
    try:
        return json.loads(block)
    except Exception:
        return None

def parse_tech_bot(stdout: str) -> dict | None:
    """
    Parse technical bot stdout → dict:
      { side: 'buy'/'sell'/'neutral', entry: float|None, sl: float|None, tps: [float,...] }
    """
    data = extract_last_json(stdout)
    if not data:
        return None
    plan = data.get("plan", data) if isinstance(data, dict) else data
    if not isinstance(plan, dict):
        return None

    d = { (k.lower() if isinstance(k,str) else k): v for k,v in plan.items() }

    def pick(*keys, default=None):
        for k in keys:
            if k in d and d[k] is not None:
                return d[k]
        return default

    side_raw = pick("side","position","direction","signal","action","trend","decision")
    side = "neutral"
    if isinstance(side_raw, str):
        s = side_raw.strip().lower()
        if s in ("long","buy"): side = "long"
        elif s in ("short","sell"): side = "short"
        elif s in ("neutral","flat","none"): side = "neutral"

    entry = pick("entry","entry_price","price","entrypoint")
    sl    = pick("sl","stop","stop_loss","stoploss")
    tps   = pick("tps","tp","targets","take_profits","take_profit", default=[])
    if isinstance(tps,(int,float)): tps=[tps]
    if not isinstance(tps,list): tps=[]

    def _to_float(x):
        try:    return float(x)
        except: return None

    entry_f = _to_float(entry)
    sl_f    = _to_float(sl)
    tps_f   = [ _to_float(x) for x in tps if _to_float(x) is not None ]

    return {"side": side, "entry": entry_f, "sl": sl_f, "tps": tps_f}

# -------------------
# RR + execution
# -------------------
def live_rr(symbol: str, side: str, sl: float, tp: float) -> tuple[float | None, float | None]:
    """Return (rr, price_used) computed from live price only."""
    tick = mt5.symbol_info_tick(symbol)
    if not tick:
        return (None, None)
    if side == "long":
        price = tick.ask
        risk = price - float(sl)
        reward = float(tp) - price
    else:
        price = tick.bid
        risk = float(sl) - price
        reward = price - float(tp)
    if risk <= 0 or reward <= 0:
        return (None, price)
    return (reward / risk, price)

def place_market_order(symbol: str, side: str, sl: float, tp: float,
                       max_spread_pts: int, deviation_pts: int,
                       volume_lots: float, magic: int):
    info = mt5.symbol_info(symbol)
    if info is None:
        raise RuntimeError("mt5.symbol_info() returned None")
    point  = info.point
    digits = info.digits
    tick   = mt5.symbol_info_tick(symbol)
    if tick is None:
        raise RuntimeError("mt5.symbol_info_tick() returned None")

    spread_points = int(abs(tick.ask - tick.bid) / point)
    if spread_points > max_spread_pts:
        raise RuntimeError(f"Spread too wide: {spread_points} > {max_spread_pts}")

    price = tick.ask if side == "long" else tick.bid
    req = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": float(volume_lots),
        "type":   mt5.ORDER_TYPE_BUY if side == "long" else mt5.ORDER_TYPE_SELL,
        "price":  round(price, digits),
        "sl":     round(float(sl), digits),
        "tp":     round(float(tp), digits),
        "deviation": deviation_pts,
        "magic":  magic,
        "comment": f"consensus:{symbol}",
        "type_filling": mt5.ORDER_FILLING_IOC
    }
    res = mt5.order_send(req)
    if res is None:
        raise RuntimeError(f"order_send() returned None: {mt5.last_error()}")
    if res.retcode != mt5.TRADE_RETCODE_DONE:
        raise RuntimeError(f"order_send() failed: retcode={res.retcode}, comment={res.comment}")
    return res.order


# ===================
# MT5 resilience helpers
# ===================
def ensure_mt5_alive(symbol: str, tf_const, args):
    """
    Quick health check; if terminal detached or API lost, re-bootstrap.
    """
    try:
        if mt5.terminal_info() is None or mt5.symbol_info_tick(symbol) is None:
            raise RuntimeError("MT5 not responding")
        # also verify we can read last closed bar
        _ = last_closed_bar_time(symbol, tf_const)
        return
    except Exception:
        print(f"[{now_utc()}] [warn] MT5 session seems down. Re-initializing via bootstrap…")
        try:
            mt5.shutdown()
        except Exception:
            pass
        mt5_bootstrap(
            symbol=symbol,
            attempts=args.mt5_attempts,
            wait_sec=args.mt5_wait_sec,
            force_path=args.mt5_path,
            allow_fallback_attach=(not args.no_fallback_attach)
        )


# ===================
# Main loop
# ===================
def main():
    args = parse_args()

    symbol = args.symbol.upper()
    timeframe_str = args.timeframe.upper()

    # Bind this process to the intended MT5 terminal (robust across terminals)
    print(f"[{now_utc()}] Bootstrapping MT5 for {symbol} …")
    mt5_bootstrap(
        symbol=symbol,
        attempts=args.mt5_attempts,
        wait_sec=args.mt5_wait_sec,
        force_path=args.mt5_path,
        allow_fallback_attach=(not args.no_fallback_attach)
    )
    tf_const = tf_to_mt5(timeframe_str)

    NEWS_ARGS = ["--symbol", symbol, "--days", str(args.news_days), "--limit", str(args.news_limit)]

    # Apply runtime guardrails from CLI
    global MIN_RR, MAX_SPREAD_POINTS, DEVIATION_POINTS, VOLUME_LOTS, MAGIC
    MIN_RR = float(args.min_rr)
    MAX_SPREAD_POINTS = int(args.max_spread_points)
    DEVIATION_POINTS = int(args.deviation_points)
    VOLUME_LOTS = float(args.volume_lots)
    MAGIC = int(args.magic)

    # Apply voting weights / threshold
    global BOT1_WEIGHT, TECH_WEIGHT, DECISION_THRESHOLD
    BOT1_WEIGHT        = int(args.bot1_weight)
    TECH_WEIGHT        = int(args.tech_weight)
    DECISION_THRESHOLD = int(args.decision_threshold)

    print(f"[{now_utc()}] Consensus orchestrator starting for {symbol} @ {timeframe_str}")

    try:
        while True:
            try:
                # Ensure MT5 session is up (re-bootstrap if needed)
                ensure_mt5_alive(symbol, tf_const, args)

                # if a position is already open, wait for it to close
                if positions_open_for_symbol(symbol) > 0:
                    print(f"[{now_utc()}] Position already open, waiting to close…")
                    wait_until_no_positions(symbol)

                # ---- Run all 4 bots in parallel ----
                tasks = []
                with ThreadPoolExecutor(max_workers=4) as ex:
                    tasks.append(("bot1", ex.submit(run_bot, args.bot1, NEWS_ARGS, BOT_TIMEOUT_S)))
                    tasks.append(("bot2", ex.submit(run_bot, args.bot2, [], BOT_TIMEOUT_S)))
                    tasks.append(("bot3", ex.submit(run_bot, args.bot3, [], BOT_TIMEOUT_S)))
                    tasks.append(("bot4", ex.submit(run_bot, args.bot4, [], BOT_TIMEOUT_S)))

                    results = {}
                    for name, fut in tasks:
                        rc, tmo, out, err = fut.result()
                        results[name] = {"rc": rc, "timeout": tmo, "out": out, "err": err}

                # ---- Parse outputs ----
                # Bot1: vote only
                b1_side = "neutral"
                if results["bot1"]["rc"] == 0 and not results["bot1"]["timeout"]:
                    b1_side = parse_bot1(results["bot1"]["out"])
                print(f"[{now_utc()}] BOT1 (news) => {b1_side}")

                # Bots 2/3/4: technical JSONs
                tech = {}
                for bn in ("bot2","bot3","bot4"):
                    if results[bn]["rc"] == 0 and not results[bn]["timeout"]:
                        plan = parse_tech_bot(results[bn]["out"])
                        if plan:
                            tech[bn] = plan
                            s = plan["side"]
                            e = plan["entry"]; sl = plan["sl"]; tp1 = plan["tps"][0] if plan["tps"] else None
                            print(f"[{now_utc()}] {bn.upper()} => side={s} entry={e} sl={sl} tp1={tp1}")
                        else:
                            print(f"[{now_utc()}] {bn.upper()} => parse failed")
                    else:
                        print(f"[{now_utc()}] {bn.upper()} => failed rc={results[bn]['rc']} timeout={results[bn]['timeout']}")

                # ---- Weighted vote tally ----
                votes = {"long": 0, "short": 0}

                # Bot1 carries BOT1_WEIGHT votes if not neutral
                if b1_side in ("long", "short"):
                    votes[b1_side] += BOT1_WEIGHT

                # Tech bots (2/3/4) each carry TECH_WEIGHT votes if not neutral
                for _, plan in tech.items():
                    side = plan.get("side")
                    if side in ("long", "short"):
                        votes[side] += TECH_WEIGHT

                print(f"[{now_utc()}] Weighted votes: {votes} "
                      f"(threshold={DECISION_THRESHOLD}, bot1={BOT1_WEIGHT}, tech={TECH_WEIGHT})")

                # ---- Decision: need >= DECISION_THRESHOLD on one side AND strictly greater than the other ----
                side_decision = None
                if votes["long"] >= DECISION_THRESHOLD and votes["long"] > votes["short"]:
                    side_decision = "long"
                elif votes["short"] >= DECISION_THRESHOLD and votes["short"] > votes["long"]:
                    side_decision = "short"

                if not side_decision:
                    print(f"[{now_utc()}] Consensus not reached (<{DECISION_THRESHOLD}). Waiting next {timeframe_str} candle…")
                    wait_next_candle_or_timeout(symbol, tf_const, timeframe_str)
                    continue

                # ---- Pick best RR among agreeing TECH bots (2/3/4) ----
                best = None
                for bn, plan in tech.items():
                    if plan["side"] != side_decision:
                        continue
                    sl  = plan.get("sl")
                    tps = plan.get("tps") or []
                    if sl is None or not tps:
                        continue
                    rr, price_used = live_rr(symbol, side_decision, float(sl), float(tps[0]))
                    if rr is None:
                        continue
                    if best is None or rr > best["rr"]:
                        best = {"bot": bn, "sl": float(sl), "tp": float(tps[0]), "rr": rr, "price": price_used}

                if best is None:
                    print(f"[{now_utc()}] No eligible TP/SL among agreeing tech bots; waiting next candle…")
                    wait_next_candle_or_timeout(symbol, tf_const, timeframe_str)
                    continue

                if best["rr"] < MIN_RR:
                    print(f"[{now_utc()}] RR too low from best bot {best['bot']} (RR={best['rr']:.2f} < {MIN_RR}). Waiting next candle…")
                    wait_next_candle_or_timeout(symbol, tf_const, timeframe_str)
                    continue

                # ---- Execute trade with chosen SL/TP ----
                print(f"[{now_utc()}] CONSENSUS={side_decision.upper()} (≥{DECISION_THRESHOLD}). Using {best['bot'].upper()} SL/TP (RR={best['rr']:.2f}).")
                ticket = place_market_order(
                    symbol, side_decision, sl=best["sl"], tp=best["tp"],
                    max_spread_pts=MAX_SPREAD_POINTS,
                    deviation_pts=DEVIATION_POINTS,
                    volume_lots=VOLUME_LOTS,
                    magic=MAGIC
                )
                print(f"[{now_utc()}] Order sent, ticket={ticket}. Waiting for position to close…")
                wait_until_no_positions(symbol)
                print(f"[{now_utc()}] Position closed. Re-evaluating…")

            except KeyboardInterrupt:
                print("\n[info] Interrupted by user.")
                break
            except Exception as e:
                print(f"[error] {e}")
                # If MT5 got detached mid-loop, try re-bootstrap once before sleeping
                try:
                    ensure_mt5_alive(symbol, tf_const, args)
                except Exception:
                    pass
                time.sleep(10)

    finally:
        try:
            mt5.shutdown()
        except Exception:
            pass
        print(f"[{now_utc()}] Orchestrator stopped.")

if __name__ == "__main__":
    main()
