#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
justchart.py — MT5 -> (closed bars) -> Tehran JSON + PNG -> LLM BUY/SELL + ENTRY/SL/TP (chart-only)
Enforces: TP1 / Risk must be strictly > MIN_RR (strictly greater, not ≥).

Run:
  python justchart.py

Env:
  - OPENROUTER_API_KEY   (required)
  - Optional: OPENROUTER_HTTP_REFERER, OPENROUTER_X_TITLE

Install:
  pip install pandas numpy MetaTrader5 openai tzdata mplfinance matplotlib
"""

import os, json, time, warnings, numpy as np, pandas as pd
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import MetaTrader5 as mt5

# ===================
# Config
# ===================
BASE_DIR         = os.path.dirname(os.path.abspath(__file__))
SYMBOL           = "XAUUSD"
INTERVAL         = "15m"              # ["15m","1h","4h","1d"]
PERIOD_DAYS      = 30
CANDLES_FOR_LLM  = 120
TICK_SIZE        = 0.01
ALLOW_NEUTRAL    = False              # if True, tool schema allows neutral
TEHRAN_TZ        = ZoneInfo("Asia/Tehran")

RAW_CHART_JSON   = os.path.join(BASE_DIR, "XAUUSD_chart_tehran.json")
PNG_OUTFILE      = os.path.join(BASE_DIR, f"xauusd_{INTERVAL}_last50.png")
OUT_SIGNAL_JSON  = os.path.join(BASE_DIR, "XAUUSD_signal.json")

# ---- Risk/Reward constraints ----
MIN_RR  = 1.5    # TP1 / Risk must be > MIN_RR (strict)
RR_BUMP = 0.10   # margin so after snapping we still have strictly greater

# ---- OpenRouter setup (do NOT hardcode keys) ----
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
MODEL               = "google/gemini-2.5-pro"   # or "openrouter/auto", "openai/gpt-4o-mini", etc.

_DEFAULT_HEADERS = {}
if os.getenv("OPENROUTER_HTTP_REFERER"):
    _DEFAULT_HEADERS["HTTP-Referer"] = os.environ["OPENROUTER_HTTP_REFERER"]
if os.getenv("OPENROUTER_X_TITLE"):
    _DEFAULT_HEADERS["X-Title"] = os.environ["OPENROUTER_X_TITLE"]

def require_api_key():
    if not os.getenv("OPENROUTER_API_KEY"):
        raise RuntimeError(
            "OPENROUTER_API_KEY env var not set.\n"
            "Windows (PowerShell):  setx OPENROUTER_API_KEY \"sk-or-...\"  (then reopen terminal)\n"
            "Linux/macOS:           export OPENROUTER_API_KEY=\"sk-or-...\"  (add to shell rc)"
        )

def now_iso():
    return datetime.now(timezone.utc).isoformat()

def snap(x, tick=TICK_SIZE):
    x = float(x)
    steps = round(x / tick)
    # keep rounding consistent with price precision of XAUUSD
    return round(steps * tick, 2)

# ===================
# MT5 Fetch (closed candles only)
# ===================
def fetch_xauusd_mt5(period_days: int = PERIOD_DAYS, interval: str = INTERVAL) -> pd.DataFrame:
    """
    Fetch XAUUSD candles from MT5.
    - index in UTC
    - drops any forming (last) candle
    """
    tf_map = {
        "15m": mt5.TIMEFRAME_M15,
        "1h":  mt5.TIMEFRAME_H1,
        "4h":  mt5.TIMEFRAME_H4,
        "1d":  mt5.TIMEFRAME_D1,
    }
    bars_per_day = {"15m": 96, "1h": 24, "4h": 6, "1d": 1}
    tf_seconds   = {"15m": 900, "1h": 3600, "4h": 14400, "1d": 86400}

    if interval not in tf_map:
        raise ValueError(f"Invalid interval: {interval}")

    if not mt5.initialize():
        raise RuntimeError(f"MT5 initialize() failed: {mt5.last_error()}")
    try:
        # ensure base or suffixed symbol is visible
        if not mt5.symbol_select(SYMBOL, True):
            symbols = [s.name for s in (mt5.symbols_get() or [])]
            alt = next((s for s in symbols if s.upper().startswith("XAUUSD")), None)
            if not alt or not mt5.symbol_select(alt, True):
                raise RuntimeError(f"Failed to select symbol {SYMBOL} in MT5.")
            sym = alt
        else:
            sym = SYMBOL

        bars_needed = period_days * bars_per_day[interval] + 2
        rates = mt5.copy_rates_from_pos(sym, tf_map[interval], 0, bars_needed)
        if rates is None or len(rates) == 0:
            raise RuntimeError(f"No data retrieved from MT5 for {sym}.")
    finally:
        mt5.shutdown()

    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df = df.set_index("time").sort_index()

    # Keep only closed bars (drop last if still forming)
    now_utc = pd.Timestamp.now(tz="UTC")
    last_open = df.index[-1]
    tf_sec = tf_seconds[interval]
    if now_utc < last_open + pd.Timedelta(seconds=tf_sec):
        df = df.iloc[:-1]

    df = df.rename(columns=str.capitalize)[["Open", "High", "Low", "Close"]]
    df["Ticker"] = f"MT5:{sym}"
    df.attrs["interval"] = interval
    df.attrs["period"] = f"{period_days}d"
    df = df.round(2)
    print(f"✅ MT5: {sym} | {interval} | rows={len(df)} | Last closed: {df.index[-1].isoformat()}")
    return df

# ===================
# Save raw OHLC JSON (Tehran timezone)
# ===================
def save_raw_chart_as_json(df_utc: pd.DataFrame, out_path: str, tz=TEHRAN_TZ):
    """Save raw OHLC as JSON with timestamps in Asia/Tehran ISO-8601."""
    if df_utc.empty:
        raise ValueError("No data to save.")
    df_local = df_utc.copy()
    if df_local.index.tz is None:
        df_local.index = df_local.index.tz_localize("UTC")
    df_local = df_local.tz_convert(tz)

    rows = []
    for ts, r in df_local.iterrows():
        rows.append({
            "time_local": ts.isoformat(),
            "open":  float(r["Open"]),
            "high":  float(r["High"]),
            "low":   float(r["Low"]),
            "close": float(r["Close"]),
        })

    payload = {
        "symbol": df_utc.get("Ticker", pd.Series(["XAUUSD"])).iloc[-1] if "Ticker" in df_utc.columns else "XAUUSD",
        "interval": df_utc.attrs.get("interval", "15m"),
        "period": df_utc.attrs.get("period", None),
        "timezone": "Asia/Tehran",
        "saved_at_utc": now_iso(),
        "rows": rows
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"📦 Raw chart saved (Tehran TZ): {out_path}")

# ===================
# Save PNG Candlestick (last 50)
# ===================
def save_chart_png(df_utc: pd.DataFrame, outfile: str = PNG_OUTFILE):
    """
    Save a PNG candlestick snapshot (last 50 closed candles) with MA(20,50).
    Uses a non-GUI backend so it works on servers too.
    """
    if df_utc.empty:
        raise ValueError("No data to plot.")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mplfinance as mpf

    df_plot = df_utc[["Open","High","Low","Close"]].copy()

    # mplfinance prefers tz-naive index; strip timezone (keep UTC clock values)
    if df_plot.index.tz is not None:
        df_plot.index = df_plot.index.tz_convert("UTC").tz_localize(None)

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
    print(f"📸 Chart PNG saved: {outfile}")

# ===================
# Minimal chart payload + ATR14 for LLM
# ===================
def compute_atr14(df: pd.DataFrame) -> float:
    high, low, close = df["High"], df["Low"], df["Close"]
    prev_close = close.shift(1)
    tr = pd.concat([(high - low).abs(),
                    (high - prev_close).abs(),
                    (low - prev_close).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean().iloc[-1]
    return float(round(atr, 2))

def build_chart_payload(df: pd.DataFrame, n=CANDLES_FOR_LLM):
    if df.empty:
        raise ValueError("No OHLC data.")

    last = float(df.iloc[-1]["Close"])
    atr14 = compute_atr14(df)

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
        "atr14": atr14,           # LOCAL feature to guide SL/TP sizing
        "tick_size": TICK_SIZE,
        "candles": candles
    }

# ===================
# LLM tools & messages
# ===================
def to_openrouter_model(name: str) -> str:
    n = (name or "").strip().lower()
    alias = {
        "gpt-4o": "openai/gpt-4o",
        "gpt-4o-mini": "openai/gpt-4o-mini",
        "gpt-4.1": "openai/gpt-4.1",
        "o3": "openai/o3",
        "openrouter/auto": "openrouter/auto",
    }
    if n in alias: return alias[n]
    if "/" in n:   return name
    return n

def tools_for_signal_with_levels(allow_neutral: bool):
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

SYSTEM = (
    "You are a disciplined technical trader. Analyze ONLY the provided OHLC candles (no news). "
    "Horizon: next 3 candles on the given interval. "
    "You must pick a side (BUY or SELL){neutral_clause}. "
    "Use chart.last_close as anchor; prefer entries near it unless a clear breakout/pullback justifies otherwise. "
    "Size SL ~0.8–1.8×ATR14 from entry on the correct side. "
    f"TP1 / Risk must be strictly > {MIN_RR} (not ≥). Use the same price units as chart, not pips."
)
USER = (
    "CHART JSON:\n{chart_json}\n\n"
    "Return exactly one function call to submit_signal with fields: side, entry, sl, tp (number or up to 3 numbers), confidence_pct, rationale.\n"
    f"Round prices to tick_size if you can. Enforce TP1/Risk > {MIN_RR}."
)

def build_messages(chart_payload, allow_neutral: bool):
    sys = SYSTEM.format(
        neutral_clause="; choose NEUTRAL only if allowed and there is no clear edge" if allow_neutral else " and avoid neutral"
    )
    usr = USER.format(chart_json=json.dumps(chart_payload, ensure_ascii=False))
    return [
        {"role":"system","content": sys},
        {"role":"user","content": usr},
    ]

# ===================
# Post-process: validate & fix (R:R > MIN_RR strictly)
# ===================
def _to_float_list(maybe_list_or_scalar):
    """
    Safely coerce a scalar or list to a list[float].
    Accepts comma-separated strings like "3901.50, 3908.00".
    """
    if maybe_list_or_scalar is None:
        return []
    if isinstance(maybe_list_or_scalar, (int, float)):
        return [float(maybe_list_or_scalar)]
    if isinstance(maybe_list_or_scalar, str):
        parts = [p.strip() for p in maybe_list_or_scalar.split(",") if p.strip()]
        out = []
        for p in parts:
            try:
                out.append(float(p))
            except Exception:
                pass
        return out
    if isinstance(maybe_list_or_scalar, list):
        out = []
        for x in maybe_list_or_scalar:
            try:
                out.append(float(x))
            except Exception:
                pass
        return out
    return []

def validate_and_fix(plan: dict, last_close: float, atr14: float, tick=TICK_SIZE) -> dict:
    # Normalize TP(s)
    tps = _to_float_list(plan.get("tp"))

    # Snap
    entry = snap(plan.get("entry", last_close), tick)
    sl    = snap(plan.get("sl", entry), tick)
    tps   = [snap(x, tick) for x in tps][:3]

    side = (plan.get("side") or "neutral").lower()
    long_side  = side == "buy"
    short_side = side == "sell"

    # Ensure SL on correct side
    if long_side and not (sl < entry):
        sl = snap(entry - 1.2*atr14, tick)
    if short_side and not (sl > entry):
        sl = snap(entry + 1.2*atr14, tick)

    # Keep SL distance in 0.8–1.8×ATR14
    dist = abs(entry - sl)
    lo, hi = 0.8*atr14, 1.8*atr14
    if dist < lo or dist > hi:
        dist = min(max(dist, lo), hi)
        sl = snap(entry - dist, tick) if long_side else snap(entry + dist, tick)
    risk = abs(entry - sl)

    # Ensure at least one TP and TP1 R:R > MIN_RR strictly
    min_mult = MIN_RR + RR_BUMP
    if not tps:
        tp1 = entry + min_mult*risk if long_side else entry - min_mult*risk
        tps = [snap(tp1, tick)]
    else:
        rr1 = abs(tps[0] - entry) / risk if risk > 0 else 0.0
        if rr1 <= MIN_RR:
            tps[0] = snap(entry + min_mult*risk, tick) if long_side else snap(entry - min_mult*risk, tick)

    # Sort TPs directionally & unique
    tps = sorted(set(tps), reverse=long_side)

    # Keep entry near last_close unless way justified (soft clamp if > 0.5×ATR away)
    if abs(entry - last_close) > 0.5*atr14:
        entry = snap(last_close, tick)
        sl = snap(entry - 1.2*atr14, tick) if long_side else snap(entry + 1.2*atr14, tick)
        risk = abs(entry - sl)
        tps[0] = snap(entry + min_mult*risk, tick) if long_side else snap(entry - min_mult*risk, tick)

    plan["entry"] = entry
    plan["sl"]    = sl
    plan["tp"]    = tps
    return plan

# ===================
# Main
# ===================
def main():
    warnings.filterwarnings("ignore")
    require_api_key()

    # 1) Fetch chart (closed bars)
    df = fetch_xauusd_mt5(period_days=PERIOD_DAYS, interval=INTERVAL)

    # 2) Save raw chart JSON (Tehran TZ)
    save_raw_chart_as_json(df, RAW_CHART_JSON, tz=TEHRAN_TZ)

    # 3) Save PNG snapshot (last 50 candles)
    save_chart_png(df, PNG_OUTFILE)

    # 4) Build payload (raw OHLC + local ATR14)
    chart_payload = build_chart_payload(df, n=CANDLES_FOR_LLM)
    last_close = float(chart_payload["last_close"])
    atr14 = float(chart_payload["atr14"])

    # 5) Build messages & tool spec
    messages  = build_messages(chart_payload, ALLOW_NEUTRAL)
    tool_spec = tools_for_signal_with_levels(ALLOW_NEUTRAL)
    model_slug = to_openrouter_model(MODEL)

    # -- OpenRouter client (robust) -------------------------------------------
    from openai import OpenAI
    client = OpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=os.environ["OPENROUTER_API_KEY"],
        default_headers=_DEFAULT_HEADERS if _DEFAULT_HEADERS else None,
        timeout=60.0,
    )

    def _safe_chat_with_tools(model: str, messages: list, tools: list, tool_choice: dict, max_retries: int = 3):
        """
        Robust wrapper:
          - uses with_raw_response to get the raw http response
          - retries 429/5xx with backoff
          - if body isn't JSON, writes it to openrouter_last_response.txt and raises
        """
        backoff = 2.0
        last_exc = None
        for attempt in range(1, max_retries + 1):
            try:
                raw = client.chat.completions.with_raw_response.create(
                    model=model,
                    messages=messages,
                    tools=tools,
                    tool_choice=tool_choice,
                    temperature=0,
                    extra_headers=(_DEFAULT_HEADERS if _DEFAULT_HEADERS else None),
                )
                status = raw.http_response.status_code
                body   = raw.http_response.text
                ctype  = raw.http_response.headers.get("content-type", "")

                if "application/json" not in ctype.lower():
                    dump_path = os.path.join(os.getcwd(), "openrouter_last_response.txt")
                    with open(dump_path, "w", encoding="utf-8", errors="ignore") as f:
                        f.write(f"HTTP {status}\n")
                        for k, v in raw.http_response.headers.items():
                            f.write(f"{k}: {v}\n")
                        f.write("\n")
                        f.write(body)
                    raise RuntimeError(
                        f"OpenRouter returned non-JSON (HTTP {status}). "
                        f"Saved raw body to {dump_path}"
                    )

                # Let SDK parse the JSON into the structured response
                data = raw.parse()
                return data

            except Exception as e:
                last_exc = e
                msg = str(e)
                # Retry on common transient codes
                transient = any(code in msg for code in ["429", "502", "503", "504"])
                if attempt < max_retries and transient:
                    time.sleep(backoff)
                    backoff *= 1.8
                    continue
                raise

        raise last_exc  # should not reach

    # 6) Call the model robustly
    resp = _safe_chat_with_tools(
        model=model_slug,
        messages=messages,
        tools=tool_spec,
        tool_choice={"type":"function","function":{"name":"submit_signal"}},
        max_retries=3,
    )

    # 7) Extract tool call & arguments
    tc = resp.choices[0].message.tool_calls
    if not tc:
        raise RuntimeError("Model did not return a tool call.")
    try:
        raw_args = tc[0].function.arguments
        raw = json.loads(raw_args)
    except Exception:
        # As a fallback, try to coerce minimal valid payload
        raise RuntimeError(f"Tool call arguments are not valid JSON: {tc[0].function.arguments}")

    # 8) Validate/fix & enrich
    plan = {
        "side": (raw.get("side") or "neutral").lower(),
        "entry": raw.get("entry", last_close),
        "sl": raw.get("sl", last_close),
        "tp": raw.get("tp"),
        "confidence_pct": int(max(0, min(100, raw.get("confidence_pct", 0)))),
        "rationale": (raw.get("rationale") or "")[:500]
    }
    plan = validate_and_fix(plan, last_close=last_close, atr14=atr14, tick=TICK_SIZE)

    # 9) Persist
    out = {
        "symbol": SYMBOL,
        "interval": INTERVAL,
        "generated_at": now_iso(),
        "last_close": round(last_close, 2),
        "atr14": atr14,
        "tick_size": TICK_SIZE,
        "png": PNG_OUTFILE,
        "raw_json": RAW_CHART_JSON,
        **plan
    }
    with open(OUT_SIGNAL_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print("Saved signal to:", OUT_SIGNAL_JSON)
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
