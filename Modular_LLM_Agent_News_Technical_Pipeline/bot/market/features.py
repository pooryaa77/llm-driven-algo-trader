import pandas as pd
from ..utils.time_utils import now_iso
from zoneinfo import ZoneInfo

TEHRAN_TZ = ZoneInfo("Asia/Tehran")

def ema(series, span): return series.ewm(span=span, adjust=False).mean()

def rsi(close, length=14):
    delta=close.diff(); up=delta.clip(lower=0); down=-1*delta.clip(upper=0)
    roll_up=up.ewm(alpha=1/length, adjust=False).mean()
    roll_dn=down.ewm(alpha=1/length, adjust=False).mean()
    rs=roll_up/(roll_dn.replace(0,pd.NA))
    return 100-(100/(1+rs))

def macd(close, fast=12, slow=26, signal=9):
    m=ema(close, fast)-ema(close, slow)
    s=ema(m, signal)
    return m, s, m - s

def atr(df, length=14):
    h,l,c=df['High'],df['Low'],df['Close']
    prev=c.shift(1)
    tr=pd.concat([(h-l).abs(), (h-prev).abs(), (l-prev).abs()], axis=1).max(axis=1)
    return tr.rolling(length).mean()

def save_raw_chart_as_json(df_utc: pd.DataFrame, out_path, tz=TEHRAN_TZ):
    if df_utc.empty: raise ValueError("No data to save.")
    df_local=df_utc.copy()
    if df_local.index.tz is None: df_local.index=df_local.index.tz_localize("UTC")
    df_local=df_local.tz_convert(tz)
    rows=[{"time_local": ts.isoformat(), "open": float(r.Open), "high": float(r.High), "low": float(r.Low), "close": float(r.Close)} for ts,r in df_local.iterrows()]
    payload={
        "symbol": df_utc["Ticker"].iloc[-1] if "Ticker" in df_utc.columns else "XAUUSD",
        "interval": df_utc.attrs.get("interval","1h"),
        "period": df_utc.attrs.get("period",None),
        "timezone": "Asia/Tehran",
        "saved_at_utc": now_iso(),
        "rows": rows
    }
    import json, pathlib; pathlib.Path(out_path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

def build_chart_json(df: pd.DataFrame, tick_size: float = 0.01, lookback=300) -> dict:
    df=df.copy().dropna().tail(lookback)
    df["EMA20"]=ema(df["Close"],20); df["EMA50"]=ema(df["Close"],50); df["EMA200"]=ema(df["Close"],200)
    df["RSI14"]=rsi(df["Close"],14)
    m,s,h=macd(df["Close"]); df["MACD"],df["MACDsig"],df["MACDhist"]=m,s,h
    df["ATR14"]=atr(df,14)

    latest=df.iloc[-1]
    e20,e50,e200=float(latest["EMA20"]),float(latest["EMA50"]),float(latest["EMA200"])
    macd_line,macd_signal=float(latest["MACD"]),float(latest["MACDsig"])
    rsi14,close=float(latest["RSI14"]),float(latest["Close"])
    trend="up" if (e20>=e50 and e50>=e200) else "down" if (e20<=e50 and e50<=e200) else "mixed"
    momentum="bullish" if macd_line>macd_signal else "bearish"
    rsi_state="overbought" if rsi14>=70 else "oversold" if rsi14<=30 else "neutral"
    hi_20=float(df["High"].tail(20).max()); lo_20=float(df["Low"].tail(20).min())
    hi_50=float(df["High"].tail(50).max()); lo_50=float(df["Low"].tail(50).min())
    atr14=float(df["ATR14"].iloc[-1])

    candles=[]; candles_local_iso=[]
    from datetime import datetime, timezone
    from zoneinfo import ZoneInfo
    tz=ZoneInfo("Asia/Tehran")
    for ts,row in df.tail(120).iterrows():
        ts_utc=pd.Timestamp(ts); 
        if ts_utc.tzinfo is None: ts_utc=ts_utc.tz_localize("UTC")
        candles.append([int(ts_utc.timestamp()), round(float(row["Open"]),2), round(float(row["High"]),2),
                        round(float(row["Low"]),2), round(float(row["Close"]),2), None])
        candles_local_iso.append(ts_utc.tz_convert(tz).isoformat())

    return {
        "symbol": "XAUUSD",
        "base": df.get("Ticker", pd.Series(["XAUUSD"])).iloc[-1] if "Ticker" in df.columns else "XAUUSD",
        "interval": (df.attrs.get("interval") if isinstance(getattr(df,"attrs",{}),dict) else None) or "1h",
        "asof": int(pd.Timestamp.utcnow().timestamp()),
        "tz_local":"Asia/Tehran",
        "last":{"close":round(close,2),"ema20":round(e20,2),"ema50":round(e50,2),"ema200":round(e200,2),
                "rsi14":round(rsi14,2),"macd":round(macd_line,3),"macd_signal":round(macd_signal,3),
                "macd_hist":round(float(df["MACDhist"].iloc[-1]),3),"atr14":round(atr14,2),"tick_size":tick_size},
        "regime":{"trend":trend,"momentum":momentum,"rsi_state":rsi_state},
        "levels":{"hi_20":round(hi_20,2),"lo_20":round(lo_20,2),"hi_50":round(hi_50,2),"lo_50":round(lo_50,2)},
        "candles":candles, "candles_local_iso":candles_local_iso
    }
