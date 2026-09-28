# %%capture

import os, json, time, warnings, numpy as np, pandas as pd, yfinance as yf
from datetime import datetime, timezone, timedelta
from openai import OpenAI
import MetaTrader5 as mt5
from zoneinfo import ZoneInfo
import mplfinance as mpf
import matplotlib.pyplot as plt

# ===================
# Config
# ===================
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
SYMBOL          = "XAUUSD"
NEWS_JSON_IN    = os.path.join(BASE_DIR, "XAUUSD_news_relevant.json")
OUT_PLAN_JSON   = os.path.join(BASE_DIR, "XAUUSD_trade_plan.json")
full_payload_path = os.path.join(BASE_DIR, "xauusd_llm_payload.json")
RAW_CHART_JSON  = os.path.join(BASE_DIR, "XAUUSD_chart_tehran.json")

# Choose one: "o3-2025-04-16", "gpt-4.1", "gpt-4o", "gpt-4o-mini"
MODEL           = "gpt-4o"
INTERVAL        = "1h"
TICK_SIZE       = 0.01
N_CANDIDATES    = 3         # how many candidate plans to generate and score
SELF_REVIEW     = True      # run the self-check pass

# NEW: Toggle whether to send indicators/derived fields to the LLM
SEND_INDICATORS_TO_LLM = False  # True = include indicators; False = send raw candles only

TEHRAN_TZ = ZoneInfo("Asia/Tehran")
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY", "")

# ===================
# Helpers
# ===================
def require_api_key():
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY env var not set.\n"
            "Windows (PowerShell): setx OPENAI_API_KEY \"sk-...\" (reopen terminal)\n"
            "Linux/macOS: export OPENAI_API_KEY=\"sk-...\" (add to ~/.bashrc or ~/.zshrc)"
        )

def now_iso():
    return datetime.now(timezone.utc).isoformat()

def safe_float(x, default=np.nan):
    try: return float(x)
    except Exception: return default

def ema(series, span): 
    return series.ewm(span=span, adjust=False).mean()

def rsi(close, length=14):
    delta = close.diff()
    up    = delta.clip(lower=0)
    down  = -1*delta.clip(upper=0)
    roll_up = up.ewm(alpha=1/length, adjust=False).mean()
    roll_dn = down.ewm(alpha=1/length, adjust=False).mean()
    rs = roll_up / (roll_dn.replace(0, np.nan))
    return 100 - (100 / (1 + rs))

def macd(close, fast=12, slow=26, signal=9):
    m = ema(close, fast) - ema(close, slow)
    s = ema(m, signal)
    return m, s, m - s

def atr(df, length=14):
    high, low, close = df['High'], df['Low'], df['Close']
    prev_close = close.shift(1)
    tr = pd.concat([(high-low).abs(), (high-prev_close).abs(), (low-prev_close).abs()], axis=1).max(axis=1)
    return tr.rolling(length).mean()

def snap(x, tick=TICK_SIZE):
    # Snap to tick grid (0.01 for XAUUSD)
    x = float(x)
    steps = round(x / tick)
    return round(steps * tick, 2)

# ===================
# MT5 Fetch (closed candles only)
# ===================
def fetch_xauusd_mt5(period_days: int = 30, interval: str = "1h") -> pd.DataFrame:
    """
    Fetch XAU/USD candles from MetaTrader 5.
    - Parses MT5 'time' as UTC.
    - Keeps only closed candles (drops the most recent if still forming).
    - Returns a DataFrame with a UTC index.
    """
    tf_map = {"1h": mt5.TIMEFRAME_H1, "4h": mt5.TIMEFRAME_H4, "1d": mt5.TIMEFRAME_D1}
    bars_per_day = {"1h": 24, "4h": 6, "1d": 1}
    tf_seconds   = {"1h": 3600, "4h": 14400, "1d": 86400}

    if interval not in tf_map:
        raise ValueError(f"Invalid interval: {interval}")

    if not mt5.initialize():
        raise RuntimeError(f"MT5 initialize() failed: {mt5.last_error()}")

    try:
        if not mt5.symbol_select("XAUUSD", True):
            raise RuntimeError("Failed to select symbol XAUUSD in MT5.")

        # Fetch a little extra so we can safely drop a forming bar if present
        bars_needed = period_days * bars_per_day[interval] + 2
        rates = mt5.copy_rates_from_pos("XAUUSD", tf_map[interval], 0, bars_needed)
        if rates is None or len(rates) == 0:
            raise RuntimeError("No data retrieved from MT5 for XAUUSD.")
    finally:
        mt5.shutdown()

    df = pd.DataFrame(rates)
    # Treat MT5 bar times as UTC
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df = df.set_index("time").sort_index()

    # Keep only closed bars
    now_utc = pd.Timestamp.now(tz="UTC")
    last_open = df.index[-1]
    if now_utc < last_open + pd.Timedelta(seconds=tf_seconds[interval]):
        df = df.iloc[:-1]

    # Standardize columns/attrs
    df = df.rename(columns=str.capitalize)[["Open", "High", "Low", "Close"]]
    df["Ticker"] = "MT5:XAUUSD"
    df.attrs["interval"] = interval
    df.attrs["period"] = f"{period_days}d"

    # Optional: round to cents
    df = df.round(2)

    print(f"✅ MT5: XAU/USD | {interval} | rows={len(df)} | Last closed: {df.index[-1].isoformat()}")
    return df

# ===================
# Plot last 50 candles (non-GUI)
# ===================
def plot_chart(df, outfile=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df_plot = df[["Open","High","Low","Close"]].copy()
    # mplfinance prefers tz-naive index; strip timezone
    if df_plot.index.tz is not None:
        df_plot.index = df_plot.index.tz_convert("UTC").tz_localize(None)
    else:
        df_plot.index = df_plot.index

    if outfile is None:
        outfile = os.path.join(
            BASE_DIR, f"xauusd_{df.attrs.get('interval','1h')}_{len(df_plot)}.png"
        )

    mpf.plot(
        df_plot.tail(50),                # only last 50 candles requested
        type="candle",
        style="yahoo",
        volume=False,
        mav=(20, 50),
        figratio=(16, 9),
        figscale=1.2,
        tight_layout=True,
        savefig=dict(fname=outfile, dpi=160, bbox_inches="tight")
    )
    plt.close("all")
    print(f"📸 Saved chart: {outfile}")

# ===================
# Save raw OHLC JSON (Tehran timezone)
# ===================
def save_raw_chart_as_json(df_utc: pd.DataFrame, out_path: str, tz=TEHRAN_TZ):
    """
    Save raw OHLC as JSON with timestamps in Asia/Tehran ISO-8601.
    This runs BEFORE any other processing/LLM.
    """
    if df_utc.empty:
        raise ValueError("No data to save.")

    df_local = df_utc.copy()
    if df_local.index.tz is None:
        df_local.index = df_local.index.tz_localize("UTC")
    df_local = df_local.tz_convert(tz)

    rows = []
    for ts, r in df_local.iterrows():
        rows.append({
            "time_local": ts.isoformat(),        # Asia/Tehran
            "open": float(r["Open"]),
            "high": float(r["High"]),
            "low":  float(r["Low"]),
            "close":float(r["Close"]),
        })

    payload = {
        "symbol": df_utc.get("Ticker", pd.Series(["XAUUSD"])).iloc[-1] if "Ticker" in df_utc.columns else "XAUUSD",
        "interval": df_utc.attrs.get("interval", "1h"),
        "period": df_utc.attrs.get("period", None),
        "timezone": "Asia/Tehran",
        "saved_at_utc": now_iso(),
        "rows": rows
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"📦 Raw chart saved (Tehran TZ): {out_path}")

# ===================
# Feature build for LLM (indicators computed LOCALLY regardless of toggle)
# ===================
def build_chart_json(df: pd.DataFrame, lookback=300):
    if not isinstance(df, pd.DataFrame) or df.shape[0] < 50:
        raise ValueError("Insufficient OHLC data to build chart JSON (need ≥50 rows).")

    df = df.copy().dropna().tail(lookback)

    # indicators (LOCAL ONLY; we'll decide later whether to send them to LLM)
    df["EMA20"]  = ema(df["Close"], 20)
    df["EMA50"]  = ema(df["Close"], 50)
    df["EMA200"] = ema(df["Close"], 200)
    df["RSI14"]  = rsi(df["Close"], 14)
    m, s, h      = macd(df["Close"])
    df["MACD"], df["MACDsig"], df["MACDhist"] = m, s, h
    df["ATR14"]  = atr(df, 14)

    latest = df.iloc[-1]
    e20, e50, e200 = float(latest["EMA20"]), float(latest["EMA50"]), float(latest["EMA200"])
    macd_line, macd_signal = float(latest["MACD"]), float(latest["MACDsig"])
    rsi14, close = float(latest["RSI14"]), float(latest["Close"])

    if e20 >= e50 and e50 >= e200:
        trend = "up"
    elif e20 <= e50 and e50 <= e200:
        trend = "down"
    else:
        trend = "mixed"

    momentum  = "bullish" if macd_line > macd_signal else "bearish"
    rsi_state = "overbought" if rsi14 >= 70 else "oversold" if rsi14 <= 30 else "neutral"

    hi_20 = float(df["High"].tail(20).max()); lo_20 = float(df["Low"].tail(20).min())
    hi_50 = float(df["High"].tail(50).max()); lo_50 = float(df["Low"].tail(50).min())
    atr14 = float(df["ATR14"].iloc[-1])

    # compact candles (epoch UTC, plus ISO in Tehran for reference)
    candles = []
    candles_local_iso = []
    for ts, row in df.tail(120).iterrows():
        ts_utc = pd.Timestamp(ts)
        if ts_utc.tzinfo is None: ts_utc = ts_utc.tz_localize("UTC")
        epoch_utc = int(ts_utc.timestamp())
        candles.append([
            epoch_utc,
            round(float(row["Open"]), 2),
            round(float(row["High"]), 2),
            round(float(row["Low"]), 2),
            round(float(row["Close"]), 2),
            None
        ])
        candles_local_iso.append(ts_utc.tz_convert(TEHRAN_TZ).isoformat())

    return {
        "symbol": "XAUUSD",
        "base": df.get("Ticker", pd.Series(["XAUUSD"])).iloc[-1] if "Ticker" in df.columns else "XAUUSD",
        "interval": (df.attrs.get("interval") if isinstance(getattr(df, "attrs", {}), dict) else None) or "1h",
        "asof": int(datetime.now(timezone.utc).timestamp()),
        "tz_local": "Asia/Tehran",
        "last": {
            "close": round(close, 2),
            "ema20": round(e20, 2),
            "ema50": round(e50, 2),
            "ema200": round(e200, 2),
            "rsi14": round(rsi14, 2),
            "macd": round(macd_line, 3),
            "macd_signal": round(macd_signal, 3),
            "macd_hist": round(float(df["MACDhist"].iloc[-1]), 3),
            "atr14": round(atr14, 2),
            "tick_size": TICK_SIZE
        },
        "regime": {"trend": trend, "momentum": momentum, "rsi_state": rsi_state},
        "levels": {"hi_20": round(hi_20, 2), "lo_20": round(lo_20, 2), "hi_50": round(hi_50, 2), "lo_50": round(lo_50, 2)},
        "candles": candles,                 # epoch UTC for LLM (if allowed)
        "candles_local_iso": candles_local_iso
    }

def load_and_compact_news(path, topk=10):
    rows = json.load(open(path, "r", encoding="utf-8"))
    def rank_row(r):
        t = r.get("published_ts_utc") or 0
        age_h = max(1e-6, (time.time() - t)/3600.0)
        fresh = 1/(1+age_h)
        conf  = abs(float(r.get("score", 0.5)) - 0.5) * 2
        urg   = float(r.get("urgency", 0.0))
        srcq  = float(r.get("source_score", 0.7))
        return 0.42*fresh + 0.23*urg + 0.25*conf + 0.10*srcq
    rows = [r for r in rows if r.get("label") in {"buy","sell","neutral"} and r.get("score") is not None]
    rows.sort(key=rank_row, reverse=True)
    rows = rows[:topk]
    return [{
        "id": r.get("id"),
        "t": (r.get("title") or "")[:180],
        "src": r.get("source"),
        "ts": r.get("published_at"),
        "label": r.get("label"),
        "score": round(float(r.get("score", 0.5)), 3),
        "reason": (r.get("reason") or "")[:220]
    } for r in rows]

# ===================
# LLM Tools & Plumbing
# ===================
def is_o3(model: str) -> bool:
    return model.lower().startswith("o3")

def tools_for_chat():
    return [{
        "type": "function",
        "function": {
            "name": "submit_trade_plan",
            "description": "Return a concrete trade plan for XAUUSD with position, reliability_pct, entry, sl, and tp.",
            "parameters": {
                "type": "object",
                "properties": {
                    "position": {"type":"string", "enum":["long","short","neutral"]},
                    "horizon":  {"type":"string", "enum":[INTERVAL]},
                    "reliability_pct": {"type":"integer", "minimum":0, "maximum":100},
                    "entry":    {"type":"number"},
                    "sl":       {"type":"number"},
                    "tp": {
                        "oneOf": [
                            {"type":"number"},
                            {"type":"array", "minItems":1, "maxItems":3, "items":{"type":"number"}}
                        ]
                    },
                    "rationale":{"type":"string","maxLength":600}
                },
                "required":["position","horizon","reliability_pct","entry","sl","tp","rationale"]
            }
        }
    }]

def tools_for_responses():
    return [{
        "type": "function",
        "name": "submit_trade_plan",
        "description": "Return a concrete trade plan for XAUUSD with position, reliability_pct, entry, sl, and tp.",
        "parameters": {
            "type": "object",
            "properties": {
                "position": {"type":"string", "enum":["long","short","neutral"]},
                "horizon":  {"type":"string", "enum":[INTERVAL]},
                "reliability_pct": {"type":"integer", "minimum":0, "maximum":100},
                "entry":    {"type":"number"},
                "sl":       {"type":"number"},
                "tp": {
                    "oneOf": [
                        {"type":"number"},
                        {"type":"array", "minItems":1, "maxItems":3, "items":{"type":"number"}}
                    ]
                },
                "rationale":{"type":"string","maxLength":600}
            },
            "required":["position","horizon","reliability_pct","entry","sl","tp","rationale"]
        }
    }]

def parse_o3_tool_args(resp_obj, tool_name: str):
    """
    Walk the Responses API return to find tool/function call arguments.
    """
    def walk(o):
        if isinstance(o, dict):
            t = o.get("type") or o.get("item_type")
            n = o.get("name")
            if t in ("tool_call","function_call","tool_use") and n == tool_name and "arguments" in o:
                return o["arguments"]
            for v in o.values():
                res = walk(v)
                if res is not None: return res
        elif isinstance(o, list):
            for it in o:
                res = walk(it)
                if res is not None: return res
        return None

    try:
        raw = json.loads(resp_obj.model_dump_json())
    except Exception:
        try:
            raw = json.loads(resp_obj.json())
        except Exception:
            raw = resp_obj
    return walk(raw)

# ===================
# Prompt (Upgraded)
# ===================
SYSTEM = (
  "You are a disciplined macro/commodities analyst trading XAUUSD on the given timeframe. "
  "Use ONLY the data provided. Do not invent numbers or news. "
  "Output a single trade plan via the function call. If constraints cannot be met, return 'neutral'. "
  "Rules & constraints:\n"
  f"• Horizon must equal the provided interval ({INTERVAL}).\n"
  "• Use chart.last.close as anchor; entry within ±0.5×ATR14 unless explicitly justified.\n"
  "• SL must be on the correct side of entry (long: sl < entry; short: sl > entry) and ~0.8–1.8×ATR14 away.\n"
  "• TP1 must target ≥1.5× ATR14 reward from entry; up to 3 TPs.\n"
  "• Never use pips; use the same units as chart.\n"
  "• Prefer 'neutral' if news and technicals conflict.\n"
  f"• Round all prices to {TICK_SIZE:.2f}."
)

USER = (
  "Given compact NEWS (already scored) and CHART JSON (with indicators and levels), "
  "produce ONE trade plan via submit_trade_plan with strictly numeric prices.\n"
  "Checklist you MUST satisfy before you call the function:\n"
  "1) horizon == chart.interval\n"
  "2) entry is close to last_close (±0.5×ATR14 unless justified)\n"
  "3) SL on the correct side; distance ~0.8–1.8×ATR14\n"
  "4) TP1 risk:reward ≥1.5 relative to SL distance\n"
  "5) If RSI14>70 label as overbought; <30 oversold; reflect in rationale\n"
  "6) If NEWS label contradicts technical regime, reduce reliability_pct or choose neutral\n"
  "7) All numbers are rounded to tick_size and are realistic vs levels.hi_20/lo_20, hi_50/lo_50\n"
  "Return only the function call."
)

CHECK = (
  "Check this plan against the rules: horizon match; entry within ±0.5×ATR; "
  "SL correct side and 0.8–1.8×ATR; TP1 R:R≥1.5; numbers rounded; neutral if conflict. "
  "Answer with APPROVE or REJECT plus a short reason."
)

# ===================
# Prompt variants (indicator-aware)
# ===================
SYSTEM_WITH_IND = SYSTEM
USER_WITH_IND   = USER
CHECK_WITH_IND  = CHECK

SYSTEM_NO_IND = (
  "You are a disciplined macro/commodities analyst trading XAUUSD on the given timeframe. "
  "Use ONLY the data provided (raw OHLC candles + news). Do not invent numbers or news. "
  "Output a single trade plan via the function call. If constraints cannot be met, return 'neutral'. "
  "Rules & constraints:\n"
  f"• Horizon must equal the provided interval ({INTERVAL}).\n"
  "• Use chart.last.close as anchor; keep entry close to last_close (within a typical recent bar range unless justified).\n"
  "• SL must be on the correct side of entry (long: sl < entry; short: sl > entry) and roughly ~1× a typical recent bar range away.\n"
  "• TP1 must target ≥1.5× the risk distance; up to 3 TPs.\n"
  "• Never use pips; use the same units as chart.\n"
  "• Prefer 'neutral' if news and price action conflict.\n"
  f"• Round all prices to {TICK_SIZE:.2f}."
)

USER_NO_IND = (
  "Given compact NEWS and CHART JSON (raw OHLC candles only; NO indicators or derived levels), "
  "produce ONE trade plan via submit_trade_plan with strictly numeric prices.\n"
  "Checklist you MUST satisfy before you call the function:\n"
  "1) horizon == chart.interval\n"
  "2) entry is close to last_close (within a typical recent bar range unless justified)\n"
  "3) SL on the correct side; distance ≈ typical recent bar range\n"
  "4) TP1 risk:reward ≥1.5 relative to SL distance\n"
  "5) Reduce reliability_pct or choose neutral if NEWS conflicts with price action\n"
  "6) Numbers are rounded to tick_size and are realistic vs recent candle highs/lows\n"
  "Return only the function call."
)

CHECK_NO_IND = (
  "Check this plan against the rules: horizon match; entry near last_close (within a typical recent bar range); "
  "SL correct side and ≈ 1× recent bar range; TP1 R:R ≥ 1.5; numbers rounded; neutral if conflict. "
  "Answer with APPROVE or REJECT plus a short reason."
)

# ===================
# Candidate scoring & validation
# ===================
def rr(entry, sl, tp1):
    risk = abs(entry - sl)
    reward = abs(tp1 - entry)
    return (reward / risk) if risk > 0 else 0.0

def score_plan(plan, last_close, atr):
    # Penalize far-from-anchor entries and weak R:R
    entry = float(plan["entry"]); sl=float(plan["sl"]); tps = [float(x) for x in plan["tp"]]
    rr1   = rr(entry, sl, tps[0]) if tps else 0.0
    anchor_penalty = min(3.0, abs(entry - last_close) / max(1e-6, 0.5*atr))
    rr_bonus = min(2.0, rr1/2.0)  # cap bonus
    rel = plan.get("reliability_pct", 0)/100.0
    # Higher score = better
    return rr_bonus + 0.5*rel - 0.3*anchor_penalty

def validate_and_fix(plan, last_close, atr, levels):
    # Snap to tick grid
    plan["entry"] = snap(plan["entry"])
    plan["sl"]    = snap(plan["sl"])
    plan["tp"]    = [snap(t) for t in (plan.get("tp") or [])]

    entry, sl = plan["entry"], plan["sl"]
    long_side  = plan["position"] == "long"
    short_side = plan["position"] == "short"

    # Ensure SL on correct side
    if long_side and not (sl < entry):
        # default fix: set SL to 1.2×ATR below
        plan["sl"] = snap(entry - 1.2*atr)
    if short_side and not (sl > entry):
        plan["sl"] = snap(entry + 1.2*atr)

    # ATR distance band
    entry, sl = plan["entry"], plan["sl"]
    dist = abs(entry - sl)
    if not (0.8*atr <= dist <= 1.8*atr):
        dist = min(max(dist, 0.8*atr), 1.8*atr)
        plan["sl"] = snap(entry - dist) if long_side else snap(entry + dist)

    # TP1 R:R ≥ 1.5
    if plan["tp"]:
        tp1 = plan["tp"][0]
        risk = abs(entry - plan["sl"])
        reward = abs(tp1 - entry)
        if risk <= 0 or (reward / risk) < 1.5:
            delta = snap(1.6 * risk)
            plan["tp"][0] = snap(entry + delta) if long_side else snap(entry - delta)

        # Sort TPs and unique
        plan["tp"] = sorted(set(plan["tp"]), reverse=long_side)

    # Keep entry near last_close unless rationale dictates; soft clamp if way off (> 0.5*ATR)
    if abs(plan["entry"] - last_close) > 0.5*atr:
        plan["entry"] = snap(last_close)

        # Recompute SL and TPs after snapping entry
        long_side  = plan["position"] == "long"
        short_side = plan["position"] == "short"
        plan["sl"] = snap(plan["entry"] - 1.2*atr) if long_side else snap(plan["entry"] + 1.2*atr)
        risk = abs(plan["entry"] - plan["sl"])
        if plan["tp"]:
            plan["tp"][0] = snap(plan["entry"] + 1.6*risk) if long_side else snap(plan["entry"] - 1.6*risk)

    return plan

def pick_best(candidates, last_close, atr):
    scored = [(score_plan(p,last_close,atr), p) for p in candidates]
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[0][1]

# ===================
# Self-review helper (pass the checker text explicitly)
# ===================
def self_review(plan, check_msg):
    review_payload = [
        {"role":"system","content":"You are a strict reviewer of trading plans."},
        {"role":"user","content":check_msg},
        {"role":"user","content":"PLAN:\n"+json.dumps(plan, ensure_ascii=False)}
    ]
    if is_o3(MODEL):
        review = client.responses.create(model=MODEL, input=review_payload, reasoning={"effort":"low"})
        text = getattr(review, "output_text", None) or review.model_dump_json()
    else:
        review = client.chat.completions.create(model=MODEL, messages=review_payload, temperature=0)
        text = review.choices[0].message.content
    return (text or "").upper()

# ===================
# Main
# ===================
warnings.filterwarnings("ignore")
require_api_key()
client = OpenAI()

print("Fetching XAU/USD chart…")
ohlc = fetch_xauusd_mt5(period_days=30, interval=INTERVAL)

# Plot last 50 candles
plot_chart(ohlc.tail(50))

# Save raw chart JSON (Tehran TZ)
save_raw_chart_as_json(ohlc, RAW_CHART_JSON)

# Build features (includes indicators locally)
chart_json = build_chart_json(ohlc)

print("Loading relevant news…")
news_compact = load_and_compact_news(NEWS_JSON_IN, topk=10)

# ===================
# Build prompt payload (conditioned on SEND_INDICATORS_TO_LLM)
# ===================
if SEND_INDICATORS_TO_LLM:
    chart_payload = {
        "symbol":  chart_json["symbol"],
        "base":    chart_json["base"],
        "interval": chart_json["interval"],
        "asof":    chart_json["asof"],
        "last":    chart_json["last"],       # includes ema/rsi/macd/atr
        "regime":  chart_json["regime"],     # derived
        "levels":  chart_json["levels"],     # derived
        "candles": chart_json["candles"],
        "tick_size": chart_json["last"]["tick_size"]
    }
    sys_msg   = SYSTEM_WITH_IND
    user_msg  = USER_WITH_IND
    CHECK_MSG = CHECK_WITH_IND
else:
    # STRICT minimal payload (no indicators, no derived fields)
    chart_payload = {
        "symbol":  chart_json["symbol"],
        "base":    chart_json["base"],
        "interval": chart_json["interval"],
        "asof":    chart_json["asof"],
        "last":    {
            "close": chart_json["last"]["close"],
            "tick_size": chart_json["last"]["tick_size"]
        },
        "candles": chart_json["candles"],
        "tick_size": chart_json["last"]["tick_size"]
    }
    sys_msg   = SYSTEM_NO_IND
    user_msg  = USER_NO_IND
    CHECK_MSG = CHECK_NO_IND

payload = [
    {"role":"system","content": sys_msg},
    {"role":"user","content":  user_msg},
    {"role":"user","content": "NEWS:\n"  + json.dumps(news_compact, ensure_ascii=False)},
    {"role":"user","content": "CHART:\n" + json.dumps(chart_payload, ensure_ascii=False)}
]

# Save full payload for auditability
with open(full_payload_path, "w", encoding="utf-8") as f:
    json.dump(payload, f, ensure_ascii=False, indent=2)
print(f"Full LLM payload saved to: {full_payload_path}")

# -------------------
# Call the model (N candidates -> score -> pick best)
# -------------------
def call_model_once():
    if is_o3(MODEL):
        resp = client.responses.create(
            model=MODEL,
            input=payload,
            tools=tools_for_responses(),
            tool_choice={"type":"function","name":"submit_trade_plan"},
            reasoning={"effort": "high"}
        )
        args_str = parse_o3_tool_args(resp, "submit_trade_plan")
        if not args_str:
            # Best-effort fallback: try to extract JSON
            try:
                text = getattr(resp, "output_text", None)
                if not text:
                    text = json.dumps(json.loads(resp.model_dump_json()))
                import re
                m = re.search(r"\{.*\}", text, re.S)
                args_str = m.group(0) if m else None
            except Exception:
                args_str = None
        if not args_str:
            raise RuntimeError("Model did not return a submit_trade_plan tool call.")
        return json.loads(args_str)
    else:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=payload,
            tools=tools_for_chat(),
            tool_choice={"type":"function","function":{"name":"submit_trade_plan"}},
            temperature=0
        )
        tc = resp.choices[0].message.tool_calls
        if not tc:
            raise RuntimeError("Model did not return a tool call.")
        return json.loads(tc[0].function.arguments)

candidates = []
last_close = float(chart_json["last"]["close"])
atr14      = float(chart_json["last"]["atr14"])

for i in range(N_CANDIDATES):
    raw_plan = call_model_once()

    # Normalize types
    def _round2(x):
        try: return round(float(x), 2)
        except: return x

    if isinstance(raw_plan.get("tp"), (int, float, str)):
        tps = [_round2(raw_plan["tp"])]
    else:
        tps = [_round2(t) for t in (raw_plan.get("tp") or [])]

    plan = {
        "position": raw_plan.get("position", "neutral"),
        "horizon":  raw_plan.get("horizon", INTERVAL),
        "reliability_pct": int(raw_plan.get("reliability_pct", 40)),
        "entry":   _round2(raw_plan.get("entry", last_close)),
        "sl":      _round2(raw_plan.get("sl", last_close - 1.2*atr14)),
        "tp":      tps[:3],
        "rationale": (raw_plan.get("rationale") or "")[:600]
    }

    # Hard validator & fixes (uses local ATR/levels; never sent if toggle is False)
    plan = validate_and_fix(plan, last_close=last_close, atr=atr14, levels=chart_json["levels"])

    # Optional: self-check
    if SELF_REVIEW:
        verdict = self_review(plan, CHECK_MSG)
        if "REJECT" in verdict:
            # Conservative degrade: go neutral and reduce reliability
            plan["position"] = "neutral"
            plan["reliability_pct"] = min(plan.get("reliability_pct", 40), 35)
            plan["rationale"] = (plan.get("rationale","") + " | Reviewer flagged constraint violation; switching to neutral.")[:600]

    candidates.append(plan)

# Pick best candidate by score
final_plan = pick_best(candidates, last_close=last_close, atr=atr14)

# Enrich & persist
final_plan["entry"] = snap(final_plan["entry"])
final_plan["sl"]    = snap(final_plan["sl"])
final_plan["tp"]    = [snap(t) for t in final_plan["tp"]]
final_plan["generated_at"] = now_iso()
final_plan["symbol"] = SYMBOL
final_plan["last_close"] = round(last_close, 2)
final_plan["context"] = {
    "trend": chart_json["regime"]["trend"],
    "rsi14": round(float(chart_json["last"]["rsi14"]), 2),
    "atr14": round(float(chart_json["last"]["atr14"]), 2),
    "levels": chart_json["levels"]
}

with open(OUT_PLAN_JSON, "w", encoding="utf-8") as f:
    json.dump(final_plan, f, ensure_ascii=False, indent=2)

print("Saved trade plan:", OUT_PLAN_JSON)
print(json.dumps(final_plan, indent=2))
