#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# %%capture
import os, json, time, warnings, numpy as np, pandas as pd
from datetime import datetime, timezone, timedelta
from openai import OpenAI  # OpenAI SDK pointed to OpenRouter base_url
import MetaTrader5 as mt5
from zoneinfo import ZoneInfo
import mplfinance as mpf
import matplotlib.pyplot as plt
import argparse

# ===================
# Config (defaults; CLI can override)
# ===================
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
SYMBOL          = "XAUUSD"
NEWS_JSON_IN    = os.path.join(BASE_DIR, "XAUUSD_news_relevant.json")
OUT_PLAN_JSON   = os.path.join(BASE_DIR, "XAUUSD_trade_plan.json")
full_payload_path = os.path.join(BASE_DIR, "xauusd_llm_payload.json")
RAW_CHART_JSON  = os.path.join(BASE_DIR, "XAUUSD_chart_tehran.json")

# Model alias (short names allowed) — will be mapped to OpenRouter slugs below
# Allowed examples: "gpt-4o", "gpt-4o-mini", "gpt-4.1", "o3-2025-04-16",
# or direct slugs like "openai/gpt-4o", "openai/o3", or "openrouter/auto"
MODEL           = "gpt-4o"
INTERVAL        = "15m"
os.environ.setdefault("OPENROUTER_API_KEY", "")

TICK_SIZE       = 0.01
N_CANDIDATES    = 3   # how many candidate plans to generate and score
SELF_REVIEW     = False  # run the self-check pass

# Toggle whether to send indicators/derived fields to the LLM (final pass)
SEND_INDICATORS_TO_LLM = False   # True = include indicators; False = send raw candles only

TEHRAN_TZ = ZoneInfo("Asia/Tehran")

# ---- OpenRouter setup (do NOT hardcode keys) ----
# export/setx OPENROUTER_API_KEY="sk-or-..."
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
def require_api_key():
    if not os.getenv("OPENROUTER_API_KEY"):
        raise RuntimeError(
            "OPENROUTER_API_KEY env var not set.\n"
            "Windows (PowerShell):  setx OPENROUTER_API_KEY \"sk-or-...\"  (then reopen terminal)\n"
            "Linux/macOS:           export OPENROUTER_API_KEY=\"sk-or-...\"  (also add to ~/.bashrc or ~/.zshrc)"
        )

# Optional OpenRouter attribution headers (appear on openrouter.ai rankings). Set via env if you want.
_DEFAULT_HEADERS = {}
if os.getenv("OPENROUTER_HTTP_REFERER"):
    _DEFAULT_HEADERS["HTTP-Referer"] = os.environ["OPENROUTER_HTTP_REFERER"]
if os.getenv("OPENROUTER_X_TITLE"):
    _DEFAULT_HEADERS["X-Title"] = os.environ["OPENROUTER_X_TITLE"]

def now_iso():
    return datetime.now(timezone.utc).isoformat()

def safe_float(x, default=np.nan):
    try: return float(x)
    except Exception: return default

def ema(series, span): return series.ewm(span=span, adjust=False).mean()

def rsi(close, length=14):
    delta = close.diff()
    up = delta.clip(lower=0)
    down = -1*delta.clip(upper=0)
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
def fetch_xauusd_mt5(period_days: int = 30, interval: str = "15m") -> pd.DataFrame:
    """
    Fetch XAU/USD candles from MetaTrader 5.
    - Parses MT5 'time' as UTC.
    - Keeps only closed candles (drops the most recent if still forming).
    - Returns a DataFrame with a UTC index.
    """
    tf_map = {
        "15m": mt5.TIMEFRAME_M15,
        "1h":  mt5.TIMEFRAME_H1,
        "4h":  mt5.TIMEFRAME_H4,
        "1d":  mt5.TIMEFRAME_D1,
    }
    bars_per_day = {"15m": 96, "1h": 24, "4h": 6, "1d": 1}
    tf_seconds_map = {"15m": 900, "1h": 3600, "4h": 14400, "1d": 86400}
    if interval not in tf_map:
        raise ValueError(f"Invalid interval: {interval}")

    if not mt5.initialize():
        raise RuntimeError(f"MT5 initialize() failed: {mt5.last_error()}")
    try:
        if not mt5.symbol_select("XAUUSD", True):
            # If your broker uses a suffix (e.g., XAUUSD.r), try to auto-detect:
            symbols = [s.name for s in mt5.symbols_get() or []]
            alt = next((s for s in symbols if s.upper().startswith("XAUUSD")), None)
            if not alt or not mt5.symbol_select(alt, True):
                raise RuntimeError("Failed to select symbol XAUUSD in MT5.")
            sym = alt
        else:
            sym = "XAUUSD"

        # Fetch a little extra so we can safely drop a forming bar if present
        bars_needed = period_days * bars_per_day[interval] + 2
        rates = mt5.copy_rates_from_pos(sym, tf_map[interval], 0, bars_needed)
        if rates is None or len(rates) == 0:
            raise RuntimeError(f"No data retrieved from MT5 for {sym}.")
    finally:
        mt5.shutdown()

    df = pd.DataFrame(rates)
    # Treat MT5 bar times as UTC
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df = df.set_index("time").sort_index()

    # Keep only closed bars
    now_utc = pd.Timestamp.now(tz="UTC")
    last_open = df.index[-1]
    if now_utc < last_open + pd.Timedelta(seconds=tf_seconds_map[interval]):
        df = df.iloc[:-1]

    # Standardize columns/attrs
    df = df.rename(columns=str.capitalize)[["Open", "High", "Low", "Close"]]
    df["Ticker"] = f"MT5:{sym}"
    df.attrs["interval"] = interval
    df.attrs["period"] = f"{period_days}d"
    df = df.round(2)
    print(f"✅ MT5: {sym} | {interval} | rows={len(df)} | Last closed: {df.index[-1].isoformat()}")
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
        outfile = os.path.join(BASE_DIR, f"xauusd_{df.attrs.get('interval','1h')}_{len(df_plot)}.png")

    mpf.plot(
        df_plot.tail(50),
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
    """Save raw OHLC as JSON with timestamps in Asia/Tehran ISO-8601. This runs BEFORE any other processing/LLM."""
    if df_utc.empty:
        raise ValueError("No data to save.")
    df_local = df_utc.copy()
    if df_local.index.tz is None:
        df_local.index = df_local.index.tz_localize("UTC")
    df_local = df_local.tz_convert(tz)

    rows = []
    for ts, r in df_local.iterrows():
        rows.append({
            "time_local": ts.isoformat(),  # Asia/Tehran
            "open":  float(r["Open"]),
            "high":  float(r["High"]),
            "low":   float(r["Low"]),
            "close": float(r["Close"]),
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
    df["EMA20"] = ema(df["Close"], 20)
    df["EMA50"] = ema(df["Close"], 50)
    df["EMA200"] = ema(df["Close"], 200)
    df["RSI14"] = rsi(df["Close"], 14)
    m, s, h = macd(df["Close"])
    df["MACD"], df["MACDsig"], df["MACDhist"] = m, s, h
    df["ATR14"] = atr(df, 14)

    latest = df.iloc[-1]
    e20, e50, e200 = float(latest["EMA20"]), float(latest["EMA50"]), float(latest["EMA200"])
    macd_line, macd_signal = float(latest["MACD"]), float(latest["MACDsig"])
    rsi14, close = float(latest["RSI14"]), float(latest["Close"])

    if e20 >= e50 and e50 >= e200: trend = "up"
    elif e20 <= e50 and e50 <= e200: trend = "down"
    else: trend = "mixed"

    momentum = "bullish" if macd_line > macd_signal else "bearish"
    rsi_state = "overbought" if rsi14 >= 70 else "oversold" if rsi14 <= 30 else "neutral"

    hi_20 = float(df["High"].tail(20).max()); lo_20 = float(df["Low"].tail(20).min())
    hi_50 = float(df["High"].tail(50).max()); lo_50 = float(df["Low"].tail(50).min())
    atr14 = float(df["ATR14"].iloc[-1])

    # compact candles (epoch UTC, plus ISO in Tehran for reference)
    candles = []
    candles_local_iso = []
    for ts, row in df.tail(120).iterrows():
        ts_utc = pd.Timestamp(ts)
        if ts_utc.tzinfo is None:
            ts_utc = ts_utc.tz_localize("UTC")
        epoch_utc = int(ts_utc.timestamp())
        candles.append([
            epoch_utc,
            round(float(row["Open"]), 2),
            round(float(row["High"]), 2),
            round(float(row["Low"]),  2),
            round(float(row["Close"]),2),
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
        "candles": candles,  # epoch UTC for LLM (if allowed)
        "candles_local_iso": candles_local_iso
    }

def compute_atr14_minimal(df: pd.DataFrame) -> float:
    high, low, close = df["High"], df["Low"], df["Close"]
    prev_close = close.shift(1)
    tr = pd.concat([(high - low).abs(),
                    (high - prev_close).abs(),
                    (low - prev_close).abs()], axis=1).max(axis=1)
    return float(round(tr.rolling(14).mean().iloc[-1], 2))

def build_chart_payload_minimal(df: pd.DataFrame, n=120):
    last = float(df.iloc[-1]["Close"])
    atr14 = compute_atr14_minimal(df)
    candles = []
    for ts, row in df.tail(n).iterrows():
        ts_utc = pd.Timestamp(ts)
        if ts_utc.tzinfo is None:
            ts_utc = ts_utc.tz_localize("UTC")
        epoch_utc = int(ts_utc.timestamp())
        candles.append([
            epoch_utc,
            float(row["Open"]),
            float(row["High"]),
            float(row["Low"]),
            float(row["Close"]),
            None
        ])
    return {
        "symbol": "XAUUSD",
        "base": df.get("Ticker", pd.Series(["XAUUSD"])).iloc[-1] if "Ticker" in df.columns else "XAUUSD",
        "interval": (df.attrs.get("interval") if isinstance(getattr(df, "attrs", {}), dict) else None) or "15m",
        "asof": int(datetime.now(timezone.utc).timestamp()),
        "last_close": last,
        "atr14": atr14,
        "tick_size": TICK_SIZE,
        "candles": candles
    }

def load_and_compact_news(path, topk=10):
    rows = json.load(open(path, "r", encoding="utf-8"))
    def rank_row(r):
        t = r.get("published_ts_utc") or 0
        age_h = max(1e-6, (time.time() - t)/3600.0)
        fresh = 1/(1+age_h)
        conf = abs(float(r.get("score", 0.5)) - 0.5) * 2
        urg = float(r.get("urgency", 0.0))
        srcq = float(r.get("source_score", 0.7))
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
def tools_for_tradeplan():
    return [{
        "type": "function",
        "function": {
            "name": "submit_trade_plan",
            "description": "Return a concrete trade plan for XAUUSD with position, reliability_pct, entry, sl, and tp.",
            "parameters": {
                "type": "object",
                "properties": {
                    "position": {"type":"string", "enum":["long","short","neutral"]},
                    "horizon": {"type":"string", "enum":[INTERVAL]},
                    "reliability_pct": {"type":"integer", "minimum":0, "maximum":100},
                    "entry": {"type":"number"},
                    "sl": {"type":"number"},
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

# -------- Chart-only tool (same spirit as justchart.py) --------
def tools_for_chart_only(allow_neutral: bool = False):
    enums = ["buy","sell"] if not allow_neutral else ["buy","sell","neutral"]
    return [{
        "type": "function",
        "function": {
            "name": "submit_signal",
            "description": "Return BUY/SELL with entry, SL, and TP(s) based ONLY on the provided chart.",
            "parameters": {
                "type": "object",
                "properties": {
                    "side": {"type":"string", "enum": enums},
                    "entry": {"type":"number"},
                    "sl": {"type":"number"},
                    "tp": {
                        "oneOf": [
                            {"type":"number"},
                            {"type":"array","minItems":1,"maxItems":3,"items":{"type":"number"}}
                        ]
                    },
                    "confidence_pct": {"type":"integer","minimum":0,"maximum":100},
                    "rationale": {"type":"string","maxLength":500}
                },
                "required": ["side","entry","sl","tp","confidence_pct","rationale"]
            }
        }
    }]

# ===================
# Prompts
# ===================
SYSTEM = (
  "You are my personal stock market genius and a disciplined macro/commodities analyst trading XAUUSD on the given timeframe. "
  "Use ONLY the data provided. Do not invent numbers or news. "
  "Output a single trade plan via the function call. If constraints cannot be met, return 'neutral'. "
  "Rules & constraints:\n"
  f"• Horizon must equal the provided interval ({INTERVAL}).\n"
  "• Use chart.last.close as anchor; entry within ±0.5×ATR14 unless explicitly justified.\n"
  "• SL must be on the correct side of entry (long: sl < entry; short: sl > entry) and ~0.8–1.8×ATR14 away.\n"
  "• TP1 must target ≥1.5× ATR14 reward from entry.\n"
  "• Never use pips; use the same units as chart.\n"
  "• Prefer 'neutral' if news and technicals conflict.\n"
  f"• Round all prices to {TICK_SIZE:.2f}."
)

USER_BASE = (
  "Given compact NEWS (already scored) and CHART JSON, and the preliminary CHART_ONLY_SIGNAL, "
  "produce ONE FINAL trade plan via submit_trade_plan with strictly numeric prices.\n"
  "Checklist you MUST satisfy before you call the function:\n"
  "1) horizon == chart.interval\n"
  "2) entry is close to last_close (±0.5×ATR14 unless justified)\n"
  "3) SL on the correct side; distance ~0.8–1.8×ATR14\n"
  "4) TP1 risk:reward ≥1.5 relative to SL distance\n"
  "5) If RSI14>70 label as overbought; <30 oversold; reflect in rationale\n"
  "6) If NEWS label contradicts technical regime or CHART_ONLY_SIGNAL, reduce reliability_pct or choose neutral\n"
  "7) All numbers are rounded to tick_size and are realistic vs levels.hi_20/lo_20, hi_50/lo_50\n"
  "Return only the function call."
)

CHECK = (
    "Check this plan against the rules: horizon match; entry within ±0.5×ATR; "
    "SL correct side and 0.8–1.8×ATR; TP1 R:R≥1.5; numbers rounded; neutral if conflict. "
    "Answer with APPROVE or REJECT plus a short reason."
)

SYSTEM_WITH_IND   = SYSTEM
USER_WITH_IND     = USER_BASE
CHECK_WITH_IND    = CHECK

SYSTEM_NO_IND = (
  "You are my personal stock market genius and a disciplined macro/commodities analyst trading XAUUSD on the given timeframe. "
  "Use ONLY the data provided (raw OHLC candles + news + chart-only preliminary signal). Do not invent numbers or news. "
  "Output a single trade plan via the function call. If constraints cannot be met, return 'neutral'. "
  "Rules & constraints:\n"
  f"• Horizon must equal the provided interval ({INTERVAL}).\n"
  "• Use chart.last_close as anchor; keep entry close to last_close (within a typical recent bar range unless justified).\n"
  "• SL must be on the correct side of entry (long: sl < entry; short: sl > entry) and roughly ~1× a typical recent bar range away.\n"
  "• TP1 must target ≥1.5× the risk distance.\n"
  "• Never use pips; use the same units as chart.\n"
  "• Prefer 'neutral' if news and price action conflict or conflict with chart-only signal.\n"
  f"• Round all prices to {TICK_SIZE:.2f}."
)
USER_NO_IND = (
    "Given compact NEWS, CHART JSON (raw OHLC candles only; NO indicators or derived levels), "
    "and the preliminary CHART_ONLY_SIGNAL, produce ONE FINAL trade plan via submit_trade_plan with strictly numeric prices.\n"
    "Checklist you MUST satisfy before you call the function:\n"
    "1) horizon == chart.interval\n"
    "2) entry is close to last_close (within a typical recent bar range unless justified)\n"
    "3) SL on the correct side; distance ≈ typical recent bar range\n"
    "4) TP1 risk:reward ≥1.5 relative to SL distance\n"
    "5) Reduce reliability_pct or choose neutral if NEWS conflicts with price action or chart-only signal\n"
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
    rr1 = rr(entry, sl, tps[0]) if tps else 0.0
    anchor_penalty = min(3.0, abs(entry - last_close) / max(1e-6, 0.5*atr))
    rr_bonus = min(2.0, rr1/2.0)  # cap bonus
    rel = plan.get("reliability_pct", 0)/100.0
    return rr_bonus + 0.5*rel - 0.3*anchor_penalty

def validate_and_fix(plan, last_close, atr, levels):
    # Snap to tick grid
    plan["entry"] = snap(plan["entry"])
    plan["sl"] = snap(plan["sl"])
    plan["tp"] = [snap(t) for t in (plan.get("tp") or [])]

    entry, sl = plan["entry"], plan["sl"]
    long_side = plan["position"] == "long"
    short_side = plan["position"] == "short"

    # Ensure SL on correct side
    if long_side and not (sl < entry):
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
    long_side = plan["position"] == "long"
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
# Self-review helper (OpenRouter via chat.completions)
# ===================
def self_review(client, model_slug, plan, check_msg):
    review_payload = [
        {"role":"system","content":"You are a strict reviewer of trading plans."},
        {"role":"user","content":check_msg},
        {"role":"user","content":"PLAN:\n"+json.dumps(plan, ensure_ascii=False)}
    ]

    # Add reasoning effort for o-/gpt-5 series
    extra_body = None
    if model_slug.startswith(("openai/o1","openai/o3","openai/o4","openai/gpt-5")):
        extra_body = {"reasoning": {"effort":"high"}}

    resp = client.chat.completions.create(
        model=model_slug,
        messages=review_payload,
        temperature=0,
        extra_headers=_DEFAULT_HEADERS if _DEFAULT_HEADERS else None,
        **({"extra_body": extra_body} if extra_body else {})
    )
    text = resp.choices[0].message.content or ""
    return text.upper()

# ===================
# Model mapping & client
# ===================
def to_openrouter_model(name: str) -> str:
    n = (name or "").strip().lower()
    alias = {
        "gpt-4o": "openai/gpt-4o",
        "gpt-4o-mini": "openai/gpt-4o-mini",
        "gpt-4.1": "openai/gpt-4.1",
        "o3": "openai/o3",
        "o3-2025-04-16": "openai/o3",
        "o3-mini": "openai/o3-mini",
        "o4-mini": "openai/o4-mini",
        "openrouter/auto": "openrouter/auto",
    }
    # If it's already an author/slug or in alias, return mapped
    if n in alias: return alias[n]
    if "/" in n:   return name  # already a slug
    return n  # fallback to given name (not recommended)

# ===================
# Chart-only first pass (new)
# ===================
CHART_ONLY_SYSTEM = (
    "You are a disciplined technical trader. Analyze ONLY the provided OHLC candles (no news). "
    "Horizon: next 3 candles on the given interval. "
    "Use chart.last_close as anchor; prefer entries near it unless a clear breakout/pullback justifies otherwise. "
    "Size SL ~0.8–1.8×ATR14 from entry on the correct side. "
    "TP1/Risk must be strictly > 1.5 (not ≥). Use the same units as chart."
)
CHART_ONLY_USER_TMPL = (
    "CHART JSON:\n{chart_json}\n\n"
    "Return exactly one function call to submit_signal with fields: side, entry, sl, tp (number or up to 3 numbers), confidence_pct, rationale.\n"
    "Round prices to tick_size if you can. Enforce TP1/Risk > 1.5."
)

def get_chart_only_signal(client, model_slug: str, df_ohlc: pd.DataFrame, interval: str, send_minimal=True, allow_neutral=False):
    # Build payload (minimal like justchart.py)
    if send_minimal:
        chart_payload = build_chart_payload_minimal(df_ohlc, n=120)
    else:
        # or reuse richer chart_json if you prefer to include indicators here
        cj = build_chart_json(df_ohlc)
        chart_payload = {
            "symbol": cj["symbol"], "base": cj["base"], "interval": cj["interval"], "asof": cj["asof"],
            "last_close": cj["last"]["close"], "atr14": cj["last"]["atr14"], "tick_size": cj["last"]["tick_size"],
            "candles": cj["candles"]
        }

    messages = [
        {"role":"system","content": CHART_ONLY_SYSTEM},
        {"role":"user","content": CHART_ONLY_USER_TMPL.format(chart_json=json.dumps(chart_payload, ensure_ascii=False))}
    ]
    resp = client.chat.completions.create(
        model=model_slug,
        messages=messages,
        tools=tools_for_chart_only(allow_neutral=allow_neutral),
        tool_choice={"type":"function","function":{"name":"submit_signal"}},
        temperature=0,
        extra_headers=_DEFAULT_HEADERS if _DEFAULT_HEADERS else None,
    )
    tc = resp.choices[0].message.tool_calls
    if not tc:
        raise RuntimeError("Chart-only model did not return a tool call.")
    raw = json.loads(tc[0].function.arguments)

    # Normalize to a compact dict
    tps = raw.get("tp")
    if isinstance(tps, (int, float, str)):
        tps = [float(tps)]
    elif isinstance(tps, list):
        tps = [float(x) for x in tps if x is not None]
    else:
        tps = []

    chart_only = {
        "side": (raw.get("side") or "neutral").lower(),
        "entry": float(raw.get("entry", chart_payload["last_close"])),
        "sl": float(raw.get("sl", chart_payload["last_close"])),
        "tp": tps[:3],
        "confidence_pct": int(max(0, min(100, raw.get("confidence_pct", 0)))),
        "rationale": (raw.get("rationale") or "")[:500]
    }
    return chart_only, chart_payload

# ===================
# Main
# ===================
def main():
    # declare globals **before** any use (even in argparse defaults)
    global SYMBOL, INTERVAL, MODEL, N_CANDIDATES, SEND_INDICATORS_TO_LLM

    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default=SYMBOL)
    parser.add_argument(
        "--interval",
        default=INTERVAL,
        help="15m | 1h | 4h | 1d (also accepts MT5-style: M15 | H1 | H4 | D1)"
    )
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--candidates", type=int, default=N_CANDIDATES)
    parser.add_argument("--send-indicators", action="store_true", help="Include indicators in final LLM payload")
    args = parser.parse_args()

    # normalize MT5-style intervals (e.g., M15 -> 15m)
    def _norm_interval(s: str) -> str:
        if not s:
            return "15m"
        t = s.strip().lower()
        aliases = {
            "m1":"1m", "m5":"5m", "m15":"15m", "m30":"30m",
            "h1":"1h", "h4":"4h",
            "d1":"1d", "1d":"1d"
        }
        if t in aliases:
            return aliases[t]
        # already like 15m / 1h / 4h / 1d?
        if t.endswith(("m","h","d")):
            return t
        # fallback
        return "15m"

    # commit CLI values to globals (post-normalization)
    SYMBOL  = args.symbol
    INTERVAL = _norm_interval(args.interval)
    MODEL   = args.model
    N_CANDIDATES = args.candidates
    SEND_INDICATORS_TO_LLM = args.send_indicators or SEND_INDICATORS_TO_LLM

    warnings.filterwarnings("ignore")
    require_api_key()

    # Create OpenRouter client (OpenAI SDK compatible)
    client = OpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=os.environ["OPENROUTER_API_KEY"],
        default_headers=_DEFAULT_HEADERS if _DEFAULT_HEADERS else None,
    )

    # Resolve model to an OpenRouter slug
    MODEL_SLUG = to_openrouter_model(MODEL)

    print(f"Fetching {SYMBOL} chart on {INTERVAL} …")
    ohlc = fetch_xauusd_mt5(period_days=30, interval=INTERVAL)

    # Plot last 50 candles
    plot_chart(ohlc.tail(50))

    # Save raw chart JSON (Tehran TZ)
    save_raw_chart_as_json(ohlc, RAW_CHART_JSON)

    # Build features (includes indicators locally)
    chart_json = build_chart_json(ohlc)

    print("Loading relevant news…")
    news_compact = load_and_compact_news(NEWS_JSON_IN, topk=10)

    # ==================
    # CHART-ONLY FIRST PASS (NEW)
    # ==================
    chart_only_signal, minimal_chart_payload = get_chart_only_signal(
        client=client,
        model_slug=MODEL_SLUG,
        df_ohlc=ohlc,
        interval=INTERVAL,
        send_minimal=True,
        allow_neutral=False  # keep decisive for first pass
    )
    # We'll pass this to the final pass for confirmation/adjustment alongside NEWS.

    # ==================
    # Build prompt payload for FINAL PASS (conditioned on SEND_INDICATORS_TO_LLM)
    # ==================
    if SEND_INDICATORS_TO_LLM:
        chart_payload = {
            "symbol": chart_json["symbol"],
            "base": chart_json["base"],
            "interval": chart_json["interval"],
            "asof": chart_json["asof"],
            "last": chart_json["last"],      # includes ema/rsi/macd/atr
            "regime": chart_json["regime"],  # derived
            "levels": chart_json["levels"],  # derived
            "candles": chart_json["candles"],
            "tick_size": chart_json["last"]["tick_size"]
        }
        sys_msg   = SYSTEM_WITH_IND
        user_msg  = USER_WITH_IND
        CHECK_MSG = CHECK_WITH_IND
    else:
        # STRICT minimal payload (no indicators, no derived fields)
        chart_payload = {
            "symbol": chart_json["symbol"],
            "base": chart_json["base"],
            "interval": chart_json["interval"],
            "asof": chart_json["asof"],
            "last": {
                "close": chart_json["last"]["close"],
                "tick_size": chart_json["last"]["tick_size"]
            },
            "candles": chart_json["candles"],
            "tick_size": chart_json["last"]["tick_size"]
        }
        sys_msg   = SYSTEM_NO_IND
        user_msg  = USER_NO_IND
        CHECK_MSG = CHECK_NO_IND

    # Final-pass payload: include CHART_ONLY_SIGNAL explicitly
    payload = [
        {"role":"system","content": sys_msg},
        {"role":"user","content":  user_msg},
        {"role":"user","content": "NEWS:\n" + json.dumps(news_compact, ensure_ascii=False)},
        {"role":"user","content": "CHART:\n" + json.dumps(chart_payload, ensure_ascii=False)},
        {"role":"user","content": "CHART_ONLY_SIGNAL:\n" + json.dumps(chart_only_signal, ensure_ascii=False)},
    ]

    # Save full payload for auditability
    with open(full_payload_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"Full LLM payload saved to: {full_payload_path}")

    # -------------------
    # Call the model (N candidates -> score -> pick best) via OpenRouter
    # -------------------
    def call_model_once():
        # Add reasoning effort for o-/gpt-5 series
        extra_body = None
        if MODEL_SLUG.startswith(("openai/o1","openai/o3","openai/o4","openai/gpt-5")):
            extra_body = {"reasoning": {"effort":"high"}}

        resp = client.chat.completions.create(
            model=MODEL_SLUG,
            messages=payload,
            tools=tools_for_tradeplan(),
            tool_choice={"type":"function","function":{"name":"submit_trade_plan"}},
            temperature=0,
            extra_headers=_DEFAULT_HEADERS if _DEFAULT_HEADERS else None,
            **({"extra_body": extra_body} if extra_body else {})
        )
        tc = resp.choices[0].message.tool_calls
        if not tc:
            raise RuntimeError("Model did not return a tool call.")
        return json.loads(tc[0].function.arguments)

    candidates = []
    last_close = float(chart_json["last"]["close"])
    atr14 = float(chart_json["last"]["atr14"])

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
            "horizon": raw_plan.get("horizon", INTERVAL),
            "reliability_pct": int(raw_plan.get("reliability_pct", 40)),
            "entry": _round2(raw_plan.get("entry", last_close)),
            "sl": _round2(raw_plan.get("sl", last_close - 1.2*atr14)),
            "tp": tps[:3],
            "rationale": (raw_plan.get("rationale") or "")[:600]
        }

        # Hard validator & fixes (uses local ATR/levels; never sent if toggle is False)
        plan = validate_and_fix(plan, last_close=last_close, atr=atr14, levels=chart_json["levels"])

        # Optional: self-check
        if SELF_REVIEW:
            verdict = self_review(client, MODEL_SLUG, plan, CHECK_MSG)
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
        "levels": chart_json["levels"],
        "chart_only_signal": {k: v for k, v in chart_only_signal.items() if k in {"side","entry","sl","tp","confidence_pct"}}
    }

    with open(OUT_PLAN_JSON, "w", encoding="utf-8") as f:
        json.dump(final_plan, f, ensure_ascii=False, indent=2)

    print("Saved trade plan:", OUT_PLAN_JSON)
    print(json.dumps(final_plan, indent=2))


if __name__ == "__main__":
    main()
