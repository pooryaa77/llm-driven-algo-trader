#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
News Extractor + LLM Scoring (OpenRouter-ready, XAUUSD by default)
Local/terminal version — saves files next to this script.

Usage (defaults shown):
  python news_xauusd_openrouter.py --symbol XAUUSD --days 3 --limit 40 --newsapi

Environment:
  - OPENROUTER_API_KEY   (required for LLM scoring via OpenRouter)
  - NEWSAPI_KEY          (required if you use --newsapi)
  - OPENROUTER_REFERRER  (optional; e.g. https://chat.hooshidar.tech)
  - OPENROUTER_TITLE     (optional; e.g. "XAUUSD News Scorer")

Install once:
  python3 -m pip install feedparser requests pandas langid rapidfuzz tldextract openai
"""

import argparse
import html
import hashlib
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import quote_plus, urlparse

import feedparser
import langid
import pandas as pd
import requests
import tldextract
from rapidfuzz import fuzz
from openai import OpenAI


# -------------------
# Paths & Globals
# -------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("OPENROUTER_API_KEY", "")

# NOTE: Do NOT hardcode keys. Use environment variables listed above.


# -------------------
# Helpers
# -------------------
def _strip_code_fences(s: str) -> str:
    if not s: return s
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.IGNORECASE|re.DOTALL)
    return s

def _sanitize_json(s: str) -> str:
    if not s: return s
    s = _strip_code_fences(s)
    s = s.replace("\u201c", '"').replace("\u201d", '"').replace("\u2018", "'").replace("\u2019", "'")
    s = re.sub(r",\s*([}\]])", r"\1", s)  # trailing commas
    return s

def _extract_braced_json(s: str) -> str:
    if not s: return s
    left = s.find("{"); right = s.rfind("}")
    return s[left:right+1] if (left >= 0 and right > left) else s

def expand_keywords(symbol: str):
    s = symbol.upper().strip()
    kws = {s}
    if len(s) == 6 and s.isalpha():
        kws.add(f"{s[:3]}/{s[3:]}")
    aliases = {
        "XAUUSD": ["gold", "gold price", "spot gold", "bullion"],
        "BTCUSD": ["bitcoin", "btc", "crypto"],
        "ETHUSD": ["ethereum", "eth", "crypto"],
        "EURUSD": ["eur/usd", "euro dollar", "forex"],
        "USDJPY": ["usd/jpy", "yen", "forex"],
    }
    kws.update(aliases.get(s, []))
    return sorted(kws)


def iso(dt):
    if not dt:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def to_epoch_utc(dt):
    if not dt:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.astimezone(timezone.utc).timestamp())


def strip_html(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return html.unescape(text)


def normalize_url(u: str) -> str:
    try:
        p = urlparse(u)
        host = p.netloc.lower()
        host = host[4:] if host.startswith("www.") else host
        path = re.sub(r"/+$", "", p.path)
        return f"{host}{path}".lower()
    except Exception:
        return u


def stable_id(url: str) -> str:
    return hashlib.sha1(normalize_url(url).encode("utf-8")).hexdigest() if url else None


def guess_language(text: str) -> str:
    if not text or not text.strip():
        return "und"
    try:
        lang, _ = langid.classify(text[:3000])
        return lang
    except Exception:
        return "und"


def get_domain(url: str) -> str:
    try:
        ext = tldextract.extract(url)
        return ".".join([p for p in [ext.domain, ext.suffix] if p])
    except Exception:
        return ""


# Paywall/domain tiers (tune as you wish)
PAYWALL_DOMAINS = {
    "wsj.com", "ft.com", "bloomberg.com", "economist.com", "businessinsider.com", "nytimes.com"
}
SOURCE_PRIORS = {
    # high-tier wires
    "reuters": 0.98, "bloomberg": 0.97, "ap news": 0.93, "associated press": 0.93,
    "financial times": 0.96, "ft": 0.96, "wsj": 0.95,
    # finance outlets
    "cnbc": 0.90, "marketwatch": 0.88, "seeking alpha": 0.82, "barron's": 0.90,
    "kitco news": 0.86, "investing.com": 0.84,
    # tech/business general
    "the verge": 0.70, "techcrunch": 0.70,
}


def source_score(name: str, domain: str) -> float:
    n = (name or "").strip().lower()
    d = (domain or "").strip().lower()
    for k, v in SOURCE_PRIORS.items():
        if k in n:
            return v
    if d in PAYWALL_DOMAINS:
        return 0.90
    if d.endswith("gov") or d.endswith(".gov"):
        return 0.85
    return 0.70


# Topic + entities + stance hints (lite heuristics)
MACRO_TERMS = {"cpi", "pce", "inflation", "jobs", "nonfarm", "payrolls", "fomc", "fed", "powell", "dot plot",
               "rate", "hike", "cut", "yields", "treasury", "10-year", "10 year", "bond", "usd", "dxy", "dollar"}
GEO_TERMS = {"war", "conflict", "attack", "sanction", "geopolit", "israel", "ukraine", "taiwan",
             "houthi", "strait", "gaza", "iran", "russia", "china"}
GOLD_TERMS = {"gold", "bullion", "xau", "comex", "etf", "spot", "miners", "goldman", "kitco"}

ENTITY_RE = re.compile(
    r"\b(XAU|XAUUSD|USD|DXY|UST10Y|10Y|10-YEAR|CPI|PCE|FOMC|FED|YIELD|OIL|WTI|S&P|SPX|VIX)\b",
    re.I
)


def infer_topic(title_snip: str):
    t = title_snip.lower()
    if any(w in t for w in GOLD_TERMS):
        return "gold"
    if any(w in t for w in GEO_TERMS):
        return "geopolitics"
    if any(w in t for w in MACRO_TERMS):
        return "macro"
    return "other"


def extract_entities(text: str):
    return sorted(set(m.group(0).upper() for m in ENTITY_RE.finditer(text or "")))


def stance_hint(title_snip: str):
    t = (title_snip or "").lower()
    bull = any(p in t for p in [
        "yield fall", "yields fall", "yields drop", "yields lower",
        "dollar weak", "usd weak", "risk-off", "safe haven bid",
        "rate cut", "disinflation", "inflation cools", "cpi cools"
    ])
    bear = any(p in t for p in [
        "yield rise", "yields rise", "yields jump",
        "dollar strength", "usd strength", "hawkish",
        "rate hike", "hot inflation", "cpi heats up"
    ])
    if bull and not bear:
        return "bullish"
    if bear and not bull:
        return "bearish"
    return "neutral/unclear"


def urgency_score(ts_iso: str, src_score: float) -> float:
    try:
        dt = datetime.fromisoformat(ts_iso.replace("Z", "+00:00"))
        age_hours = (datetime.now(timezone.utc) - dt.astimezone(timezone.utc)).total_seconds() / 3600.0
    except Exception:
        age_hours = 1e6
    # fresher + better source = higher urgency
    return max(0.0, 1.0 / (1.0 + age_hours)) * (0.5 + 0.5 * src_score)


# -------------------
# HTTP with retry
# -------------------
def http_get(url, params=None, headers=None, timeout=20, retries=3, backoff=1.5):
    last = None
    for i in range(retries):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=timeout)
            r.raise_for_status()
            return r
        except Exception as e:
            last = e
            time.sleep(backoff ** i)
    raise last


# -------------------
# Sources
# -------------------
def fetch_google_news(symbol: str, keywords, days: int, limit: int):
    time_hint = f" when:{days}d" if days else ""
    query_terms = " OR ".join([f'"{k}"' if " " in k else k for k in keywords])
    q = f"({query_terms}){time_hint}"
    url = "https://news.google.com/rss/search?" f"q={quote_plus(q)}&hl=en&gl=US&ceid=US:en"
    feed = feedparser.parse(url)

    items = []
    for e in feed.entries[:limit]:
        pub = None
        if hasattr(e, "published"):
            try:
                pub = parsedate_to_datetime(e.published)
            except Exception:
                pub = None

        source_name = "Google News"
        try:
            if isinstance(getattr(e, "source", None), dict):
                source_name = e.source.get("title") or source_name
        except Exception:
            pass

        url_e = getattr(e, "link", "")
        title = getattr(e, "title", "")
        snippet = strip_html(getattr(e, "summary", ""))

        domain = get_domain(url_e)
        sc = source_score(source_name, domain)
        ts_iso = iso(pub)

        item = {
            "id": stable_id(url_e),
            "source": source_name,
            "source_type": "rss_google_news",
            "source_score": sc,
            "symbol": symbol.upper(),
            "title": title,
            "url": url_e,
            "domain": domain,
            "published_at": ts_iso,
            "published_ts_utc": to_epoch_utc(pub),
            "snippet": snippet,
            "language": guess_language((title or "") + " " + (snippet or "")),
            "paywall": domain in PAYWALL_DOMAINS,
            "fulltext_available": False,  # not fetching body here
        }
        text = f"{title}. {snippet}"
        item["topic"] = infer_topic(text)
        item["entities"] = extract_entities(text)
        item["urgency"] = urgency_score(ts_iso, sc) if ts_iso else 0.0
        items.append(item)
    return items


def fetch_newsapi(symbol: str, keywords, days: int, limit: int, api_key: str | None):
    if not api_key:
        return []
    q = " OR ".join([f'"{k}"' if " " in k else k for k in keywords])
    start = (datetime.utcnow() - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    params = {
        "q": q,
        "from": start,
        "language": "en",
        "pageSize": min(limit, 100),
        "sortBy": "publishedAt",
    }
    r = http_get(
        "https://newsapi.org/v2/everything",
        params=params,
        headers={"X-Api-Key": api_key},
        timeout=20,
        retries=3,
    )
    data = r.json()
    items = []
    for a in data.get("articles", []):
        pub = None
        try:
            pub = datetime.fromisoformat((a.get("publishedAt") or "").replace("Z", "+00:00"))
        except Exception:
            pass

        url_e = a.get("url") or ""
        title = a.get("title") or ""
        desc = a.get("description") or ""
        snippet = strip_html(desc)
        source_name = (a.get("source") or {}).get("name", "NewsAPI")
        domain = get_domain(url_e)
        sc = source_score(source_name, domain)
        ts_iso = iso(pub)

        item = {
            "id": stable_id(url_e),
            "source": source_name,
            "source_type": "newsapi",
            "source_score": sc,
            "symbol": symbol.upper(),
            "title": title,
            "url": url_e,
            "domain": domain,
            "published_at": ts_iso,
            "published_ts_utc": to_epoch_utc(pub),
            "snippet": snippet,
            "language": guess_language(f"{title}. {snippet}"),
            "paywall": domain in PAYWALL_DOMAINS,
            "fulltext_available": False,
        }
        text = f"{title}. {snippet}"
        item["topic"] = infer_topic(text)
        item["entities"] = extract_entities(text)
        item["urgency"] = urgency_score(ts_iso, sc) if ts_iso else 0.0
        items.append(item)
    return items


# -------------------
# Dedupe & clustering
# -------------------
def dedupe_by_url(items):
    seen, out = set(), []
    for it in items:
        key = normalize_url(it.get("url", ""))
        if key and key not in seen:
            seen.add(key)
            out.append(it)
    return out


def cluster_by_title(items, sim_threshold=90):
    """Merge near-duplicate headlines using RapidFuzz token_set_ratio.
       Keep representative with higher (source_score, published_ts_utc)."""
    clusters = []
    used = [False] * len(items)

    def rep_choice(a, b):
        key_a = (round(a.get("source_score", 0), 3), a.get("published_ts_utc") or 0)
        key_b = (round(b.get("source_score", 0), 3), b.get("published_ts_utc") or 0)
        return a if key_a >= key_b else b

    for i, it in enumerate(items):
        if used[i]:
            continue
        used[i] = True
        rep = it
        members = [i]
        ti = (it.get("title") or "").lower()
        for j in range(i + 1, len(items)):
            if used[j]:
                continue
            tj = (items[j].get("title") or "").lower()
            if not ti or not tj:
                continue
            if fuzz.token_set_ratio(ti, tj) >= sim_threshold:
                used[j] = True
                members.append(j)
                rep = rep_choice(rep, items[j])
        clusters.append((rep, members))
    out = []
    for cidx, (rep, members) in enumerate(clusters):
        rep = rep.copy()
        rep["cluster_id"] = f"c{cidx}"
        out.append(rep)
    return out


def sort_items(items):
    # fresher first; if tie, by urgency then source_score
    return sorted(
        items,
        key=lambda it: (
            -(it.get("published_ts_utc") or 0),
            -(it.get("urgency") or 0.0),
            -(it.get("source_score") or 0.0),
        ),
    )


def topk_per_topic(items, k_total=40):
    if not items:
        return []
    by_topic = {}
    for it in items:
        by_topic.setdefault(it.get("topic", "other"), []).append(it)
    topics = list(by_topic.keys())
    base = max(1, k_total // max(1, len(topics)))
    selected = []
    for t in topics:
        selected.extend(sort_items(by_topic[t])[:base])
    if len(selected) < k_total:
        remaining = [it for it in sort_items(items) if it not in selected]
        selected.extend(remaining[: (k_total - len(selected))])
    return selected[:k_total]


# -------------------
# Orchestrator
# -------------------
def get_symbol_news(symbol: str, days: int = 7, limit: int = 50,
                    use_newsapi: bool = False, newsapi_key: str | None = None):
    keywords = expand_keywords(symbol)
    out = []
    out.extend(fetch_google_news(symbol, keywords, days, limit))
    if use_newsapi:
        key = newsapi_key or os.getenv("NEWSAPI_KEY")
        out.extend(fetch_newsapi(symbol, keywords, days, limit, key))

    out = dedupe_by_url(out)
    out = cluster_by_title(out, sim_threshold=90)
    out = topk_per_topic(out, k_total=limit)
    return out


def to_dataframe(items):
    if not items:
        return pd.DataFrame(columns=[
            "published_at", "source", "source_type", "symbol", "title", "url", "snippet"
        ])
    df = pd.DataFrame(items)
    cols = [
        "published_at", "published_ts_utc", "urgency", "source", "source_score", "source_type",
        "symbol", "title", "url", "domain", "language", "paywall", "fulltext_available",
        "topic", "entities", "snippet", "id", "cluster_id"
    ]
    return df[[c for c in cols if c in df.columns]]


def to_llm_compact(items):
    compact = []
    for it in items:
        t = it.get("title", "")
        s = it.get("snippet", "")
        text = f"{t}. {s}".strip()
        compact.append({
            "id": it.get("id"),
            "t": t[:180],
            "src": it.get("source"),
            "ts": it.get("published_at"),
            "topic": it.get("topic"),
            "entities": it.get("entities", []),
            "stance_hint": stance_hint(text),
            "url": it.get("url"),
        })
    return compact


# -------------------
# LLM Scoring (OpenRouter)
# -------------------
SYSTEM_PROMPT = "You are a decisive macro/commodities analyst. Be concise. If you cannot use a tool call, reply in valid JSON only."
USER_INSTRUCTIONS = (
    "For each article, either SCORE it for XAUUSD, or mark it IRRELEVANT.\n"
    "- Use 0..1 where 0= bearish, 1= bullish, 0.5= neutral.\n"
    "- Consider: policy/rates/Fed, USD & yields (DXY, UST10Y), supply/demand, safe-haven flows, "
    "gold-specific news (ETFs, miners, bullion, COMEX), and geopolitical shocks.\n"
    "- Mark as 'irrelevant' anything not affecting gold in the next 1–3 days: sports 'won gold', "
    "jewelry/watches, lifestyle, recipes, generic clickbait, unrelated obits, etc.\n"
    "- If uncertain AND no finance/macro/geopolitics or gold-market link is present, choose 'irrelevant'.\n"
    "- Prefer English; if not in English and you cannot infer impact, mark 'irrelevant'.\n"
    "Return arguments for function submit_scores.return a JSON object only."
)

TOOLS = [{
    "type": "function",
    "function": {
        "name": "submit_scores",
        "description": "Return a 0..1 score per URL for XAUUSD sentiment.",
        "parameters": {
            "type": "object",
            "properties": {
                "scores": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "url": {"type": "string", "format": "uri"},
                            "score": {"type": "number", "minimum": 0, "maximum": 1},
                            "label": {"type": "string", "enum": ["sell", "neutral", "buy", "irrelevant"]},
                            "reason": {"type": "string", "maxLength": 220}
                        },
                        "required": ["url", "score", "label", "reason"],
                        "additionalProperties": False
                    }
                }
            },
            "required": ["scores"],
            "additionalProperties": False
        }
    }
}]


def _parse_scores_from_message_content(text: str):
    """
    Fallback parser if model doesn't return tool_calls.
    Expects the assistant to return a JSON object like:
      {"scores":[{"url": "...", "score": 0.6, "label": "buy", "reason": "..."}, ...]}
    """
    if not text:
        raise RuntimeError("Empty assistant message; cannot parse scores.")
    try:
        data = json.loads(text)
        if not isinstance(data, dict) or "scores" not in data:
            raise ValueError("JSON does not contain 'scores'.")
        return data["scores"]
    except Exception as e:
        raise RuntimeError(f"Could not parse JSON scores from message content: {e}")

def _or_create_with_json_fallback(client, **kwargs):
    try:
        return client.chat.completions.create(**kwargs)
    except Exception as e:
        msg = str(e).lower()
        # OpenRouter/OpenAI providers sometimes require "json" in messages or reject response_format
        if "response_format" in msg and "json" in msg:
            # retry without response_format
            kwargs.pop("response_format", None)
            return client.chat.completions.create(**kwargs)
        raise

def score_batch_openrouter(client: OpenAI, model: str, batch):
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_INSTRUCTIONS},
        {"role": "user", "content": json.dumps(batch, ensure_ascii=False)},
    ]

    extra_headers = {}
    ref = os.getenv("OPENROUTER_REFERRER")
    ttl = os.getenv("OPENROUTER_TITLE")
    if ref: extra_headers["HTTP-Referer"] = ref
    if ttl: extra_headers["X-Title"] = ttl

    # small retry loop
    for attempt in range(2):
        resp = _or_create_with_json_fallback(
            client,
            model=model,
            messages=msgs,
            tools=TOOLS,
            tool_choice={"type": "function", "function": {"name": "submit_scores"}},
            temperature=0,
            response_format={"type": "json_object"},  # this will be stripped if provider complains
            extra_headers=extra_headers or None,
        )

        choice = resp.choices[0].message
        tc = getattr(choice, "tool_calls", None)

        if tc and len(tc) > 0 and getattr(tc[0], "function", None):
            arg_str = tc[0].function.arguments
            try:
                return json.loads(arg_str)["scores"]
            except Exception as e1:
                try:
                    cleaned = _sanitize_json(_extract_braced_json(arg_str))
                    return json.loads(cleaned)["scores"]
                except Exception as e2:
                    # try assistant content as fallback
                    content = (choice.content or "").strip()
                    try:
                        return _parse_scores_from_message_content(content)
                    except Exception as e3:
                        if attempt == 0:
                            continue  # one more round-trip
                        raise RuntimeError(
                            f"Tool-call parse failed: {e1}; sanitize failed: {e2}; content failed: {e3}"
                        )

        # No tool call → try content
        content = (choice.content or "").strip()
        try:
            return _parse_scores_from_message_content(content)
        except Exception:
            if attempt == 0:
                continue
            raise

# -------------------
# Main
# -------------------
def main():
    parser = argparse.ArgumentParser(description="News + LLM scoring for a symbol via OpenRouter (default XAUUSD).")
    parser.add_argument("--symbol", default="XAUUSD", help="Ticker/symbol (default: XAUUSD)")
    parser.add_argument("--days", type=int, default=3, help="Lookback days (default: 3)")
    parser.add_argument("--limit", type=int, default=40, help="Max articles after clustering (default: 40)")
    parser.add_argument("--newsapi", action="store_true", help="Also use NewsAPI (requires NEWSAPI_KEY env var)")
    # Use OpenRouter model names, e.g.:
    #   openai/gpt-4o-mini, openai/gpt-4.1-mini,
    #   anthropic/claude-3.5-sonnet, google/gemini-1.5-pro, etc.
    parser.add_argument("--model", default="openai/gpt-4o-mini",
                        help="OpenRouter model (default: openai/gpt-4o-mini)")
    args = parser.parse_args()

    symbol = args.symbol.upper()
    days = args.days
    limit = args.limit
    use_newsapi = args.newsapi
    model = args.model

    print(f"Fetching news for {symbol} …")
    items = get_symbol_news(symbol, days=days, limit=limit,
                            use_newsapi=use_newsapi, newsapi_key=os.getenv("NEWSAPI_KEY"))

    print(f"Fetched {len(items)} clustered articles for {symbol} (last {days} days).")
    for it in sort_items(items)[:min(5, len(items))]:
        print(f"- {it.get('published_at')} | {it.get('source')} | {it.get('title')}")

    # Save enriched (pre-score)
    enriched_json_path = os.path.join(BASE_DIR, f"{symbol}_news_enriched.json")
    with open(enriched_json_path, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)
    print(f"Saved: {enriched_json_path}")

    # ---- LLM Scoring via OpenRouter ----
    openrouter_key = os.getenv("OPENROUTER_API_KEY")
    if not openrouter_key:
        print("\n[!] OPENROUTER_API_KEY not found in environment. Skipping scoring step.")
        print("    Set it and re-run to produce *_scored.json / .csv and relevant-only file.")
        return 0

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=openrouter_key,
    )

    compact = to_llm_compact(items)
    if not compact:
        print("No items to score. Exiting.")
        return 0

    print("\nScoring with OpenRouter …")
    BATCH_SIZE = 10
    all_scores = []
    for i in range(0, len(compact), BATCH_SIZE):
        batch = compact[i:i + BATCH_SIZE]
        scores = score_batch_openrouter(client, model, batch)
        all_scores.extend(scores)

    # Merge & save scored
    df_items = pd.DataFrame(items)
    df_scores = pd.DataFrame(all_scores)
    df_out = df_items.merge(df_scores, on="url", how="left")

    out_json = os.path.join(BASE_DIR, f"{symbol}_news_scored.json")
    out_csv = os.path.join(BASE_DIR, f"{symbol}_news_scored.csv")
    df_out.to_json(out_json, orient="records", force_ascii=False, indent=2)
    df_out.to_csv(out_csv, index=False)
    print(f"Saved: {out_json}")
    print(f"Saved: {out_csv}")

    # Print Top-5 samples
    if "score" in df_out.columns:
        print("\nTop 5 BUY signals:")
        try:
            top_buy = df_out.sort_values("score", ascending=False)[
                ["score", "label", "title", "source", "published_at"]
            ].head(5)
            for _, r in top_buy.iterrows():
                print(f"  + {r['score']:.2f} | {r['label']} | {r['source']} | {r['published_at']} | {r['title']}")
        except Exception:
            pass

        print("\nTop 5 SELL signals:")
        try:
            top_sell = df_out.sort_values("score", ascending=True)[
                ["score", "label", "title", "source", "published_at"]
            ].head(5)
            for _, r in top_sell.iterrows():
                print(f"  - {r['score']:.2f} | {r['label']} | {r['source']} | {r['published_at']} | {r['title']}")
        except Exception:
            pass

    # Filter out irrelevants and save relevant-only JSON
    relevant_json = os.path.join(BASE_DIR, f"{symbol}_news_relevant.json")
    try:
        df_rel = df_out.copy()
        if "label" in df_rel.columns:
            before = len(df_rel)
            df_rel = df_rel[df_rel["label"].ne("irrelevant")].copy()
            after = len(df_rel)
            print(f"\nRemoved {before - after} irrelevant articles, kept {after}.")
        df_rel.to_json(relevant_json, orient="records", force_ascii=False, indent=2)
        print(f"Saved relevant-only file: {relevant_json}")
    except Exception as e:
        print(f"[warn] Could not produce relevant-only file: {e}")

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.")
        sys.exit(130)
