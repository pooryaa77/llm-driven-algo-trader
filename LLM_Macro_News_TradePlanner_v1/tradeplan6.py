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

# Examples:
#   "openai/gpt-4o", "openai/gpt-4o-mini", "openrouter/auto", "anthropic/claude-3.5-sonnet"
# Backwards-compat short aliases ('gpt-4o', 'gpt-4o-mini', 'gpt-4.1', 'gpt-4.1-mini') are auto-mapped.
MODEL           = "openai/gpt-4o"
INTERVAL        = "1h"
TICK_SIZE       = 0.01
N_CANDIDATES    = 3         # how many candidate plans to generate and score
SELF_REVIEW     = True      # run the self-check pass

# Toggle whether to send indicators/derived fields to the LLM
SEND_INDICATORS_TO_LLM = False  # True = include indicators; False = send raw candles only
os.environ.setdefault("OPENROUTER_API_KEY", "")
TEHRAN_TZ = ZoneInfo("Asia/Tehran")

# ===================
# OpenRouter client
# ===================
def require_api_key():
    if not os.getenv("OPENROUTER_API_KEY"):
        raise RuntimeError(
            "OPENROUTER_API_KEY env var not set.\n"
            "Windows (PowerShell): setx OPENROUTER_API_KEY \"sk-or-...\" (reopen terminal)\n"
            "Linux/macOS: export OPENROUTER_API_KEY=\"sk-or-...\" (add to ~/.bashrc or ~/.zshrc)"
        )

def model_slug(name: str) -> str:
    """
    Map common short aliases to OpenRouter slugs. If already a vendor/model slug, pass through.
    Unknown 'o3' aliases fall back to openrouter/auto.
    """
    n = (name or "").strip()
    lower = n.lower()
    mapping = {
        "gpt-4o": "openai/gpt-4o",
        "gpt-4o-mini": "openai/gpt-4o-mini",
        "gpt-4.1": "openai/gpt-4.1",
        "gpt-4.1-mini": "openai/gpt-4.1-mini",
    }
    if lower in mapping: return mapping[lower]
    if "/" in n:         return n  # looks like a proper slug already
    if lower.startswith("o3"):
        print("⚠️  'o3' models are not available via OpenRouter. Falling back to 'openrouter/auto'.")
        return "openrouter/auto"
    return n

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
