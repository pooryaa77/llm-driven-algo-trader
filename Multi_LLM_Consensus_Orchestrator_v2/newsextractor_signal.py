import os
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
newsextractor_signal.py — Print ONE word from news: buy | neutral | sell

Changes in this version:
- 50/50 decision: mean(score) > 0.5 -> buy; < 0.5 -> sell; == 0.5 -> neutral
- Hardcoded API keys (replace placeholders below)

Install:
  pip install feedparser requests langid pandas rapidfuzz tldextract openai

Run:
  python newsextractor_signal.py --symbol XAUUSD --days 2 --limit 30 --model openai/gpt-4o-mini
  # add --newsapi to also use NewsAPI (only if you put a key below)
"""

import argparse, html, hashlib, json, os, re, sys, time
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import quote_plus, urlparse

import feedparser, langid, pandas as pd, requests, tldextract
from rapidfuzz import fuzz
from openai import OpenAI

# ===================
# HARD-CODED KEYS (REPLACE THESE)
# ===================
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")

NEWSAPI_KEY        = ""


# ===================
# Helpers
# ===================
def iso(dt):
    if not dt: return None
    if dt.tzinfo is None: dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()

def to_epoch_utc(dt):
    if not dt: return None
    if dt.tzinfo is None: dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.astimezone(timezone.utc).timestamp())

def strip_html(text: str) -> str:
    if not text: return ""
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
    if not text or not text.strip(): return "und"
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

PAYWALL_DOMAINS = {"wsj.com","ft.com","bloomberg.com","economist.com","businessinsider.com","nytimes.com"}
SOURCE_PRIORS = {
    "reuters": 0.98, "bloomberg": 0.97, "ap news": 0.93, "associated press": 0.93,
    "financial times": 0.96, "ft": 0.96, "wsj": 0.95, "cnbc": 0.90,
    "marketwatch": 0.88, "seeking alpha": 0.82, "barron's": 0.90,
    "kitco news": 0.86, "investing.com": 0.84,
}
MACRO_TERMS = {"cpi","pce","inflation","jobs","nonfarm","payrolls","fomc","fed","powell","rate","hike","cut","yields","treasury","bond","usd","dxy","dollar"}
GEO_TERMS  = {"war","conflict","attack","sanction","geopolit","israel","ukraine","taiwan","houthi","strait","gaza","iran","russia","china"}
GOLD_TERMS = {"gold","bullion","xau","comex","etf","spot","miners","kitco"}

def source_score(name: str, domain: str) -> float:
    n = (name or "").strip().lower()
    for k, v in SOURCE_PRIORS.items():
        if k in n: return v
    if domain in PAYWALL_DOMAINS: return 0.90
    if domain.endswith(".gov") or domain.endswith("gov"): return 0.85
    return 0.70

def infer_topic(title_snip: str):
    t = (title_snip or "").lower()
    if any(w in t for w in GOLD_TERMS): return "gold"
    if any(w in t for w in GEO_TERMS):  return "geopolitics"
    if any(w in t for w in MACRO_TERMS):return "macro"
    return "other"

def urgency_score(ts_iso: str, src_score: float) -> float:
    try:
        dt = datetime.fromisoformat(ts_iso.replace("Z","+00:00"))
        age_h = (datetime.now(timezone.utc) - dt.astimezone(timezone.utc)).total_seconds()/3600.0
    except Exception:
        age_h = 1e6
    return max(0.0, 1.0/(1.0+age_h)) * (0.5 + 0.5*src_score)

def expand_keywords(symbol: str):
    s = symbol.upper().strip()
    kws = {s}
    if len(s) == 6 and s.isalpha(): kws.add(f"{s[:3]}/{s[3:]}")
    aliases = {
        "XAUUSD": ["gold","gold price","spot gold","bullion"],
        "BTCUSD": ["bitcoin","btc","crypto"],
        "ETHUSD": ["ethereum","eth","crypto"],
        "EURUSD": ["eur/usd","euro dollar","forex"],
        "USDJPY": ["usd/jpy","yen","forex"],
    }
    kws.update(aliases.get(s, []))
    return sorted(kws)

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

# ===================
# Sources
# ===================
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
            try: pub = parsedate_to_datetime(e.published)
            except Exception: pub = None

        source_name = "Google News"
        try:
            if isinstance(getattr(e, "source", None), dict):
                source_name = e.source.get("title") or source_name
        except Exception:
            pass

        url_e  = getattr(e, "link", "")
        title  = getattr(e, "title", "")
        snippet= strip_html(getattr(e, "summary", ""))

        domain = get_domain(url_e)
        sc = source_score(source_name, domain)
        ts_iso = iso(pub)

        text = f"{title}. {snippet}"
        items.append({
            "id": stable_id(url_e),
            "source": source_name,
            "source_score": sc,
            "symbol": symbol.upper(),
            "title": title,
            "url": url_e,
            "domain": domain,
            "published_at": ts_iso,
            "published_ts_utc": to_epoch_utc(pub),
            "snippet": snippet,
            "language": guess_language(f"{title} {snippet}"),
            "topic": infer_topic(text),
            "urgency": urgency_score(ts_iso, sc) if ts_iso else 0.0,
        })
    return items

def fetch_newsapi(symbol: str, keywords, days: int, limit: int, api_key: str | None):
    if not api_key: return []
    q = " OR ".join([f'"{k}"' if " " in k else k for k in keywords])
    start = (datetime.utcnow() - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    params = {"q": q, "from": start, "language": "en", "pageSize": min(limit, 100), "sortBy": "publishedAt"}
    r = http_get("https://newsapi.org/v2/everything", params=params, headers={"X-Api-Key": api_key}, timeout=20, retries=3)
    data = r.json()

    items = []
    for a in data.get("articles", []):
        try:
            pub = datetime.fromisoformat((a.get("publishedAt") or "").replace("Z","+00:00"))
        except Exception:
            pub = None
        url_e = a.get("url") or ""
        title = a.get("title") or ""
        desc  = a.get("description") or ""
        snippet = strip_html(desc)
        source_name = (a.get("source") or {}).get("name", "NewsAPI")
        domain = get_domain(url_e)
        sc = source_score(source_name, domain)
        ts_iso = iso(pub)
        text = f"{title}. {snippet}"
        items.append({
            "id": stable_id(url_e),
            "source": source_name,
            "source_score": sc,
            "symbol": symbol.upper(),
            "title": title,
            "url": url_e,
            "domain": domain,
            "published_at": ts_iso,
            "published_ts_utc": to_epoch_utc(pub),
            "snippet": snippet,
            "language": guess_language(f"{title}. {snippet}"),
            "topic": infer_topic(text),
            "urgency": urgency_score(ts_iso, sc) if ts_iso else 0.0,
        })
    return items

def dedupe_by_url(items):
    seen, out = set(), []
    for it in items:
        key = normalize_url(it.get("url",""))
        if key and key not in seen:
            seen.add(key)
            out.append(it)
    return out

def cluster_by_title(items, sim_threshold=90):
    clusters, used = [], [False]*len(items)
    def rep_choice(a, b):
        key_a = (round(a.get("source_score",0),3), a.get("published_ts_utc") or 0)
        key_b = (round(b.get("source_score",0),3), b.get("published_ts_utc") or 0)
        return a if key_a >= key_b else b
    for i, it in enumerate(items):
        if used[i]: continue
        used[i] = True
        rep, ti = it, (it.get("title") or "").lower()
        for j in range(i+1, len(items)):
            if used[j]: continue
            tj = (items[j].get("title") or "").lower()
            if not ti or not tj: continue
            if fuzz.token_set_ratio(ti, tj) >= sim_threshold:
                used[j] = True
                rep = rep_choice(rep, items[j])
        clusters.append(rep.copy())
    return clusters

def topk(items, k):
    items = sorted(items, key=lambda it: (-(it.get("published_ts_utc") or 0), -(it.get("urgency") or 0.0), -(it.get("source_score") or 0.0)))
    return items[:k]

def get_symbol_news(symbol: str, days: int, limit: int, use_newsapi: bool):
    kw = expand_keywords(symbol)
    out = fetch_google_news(symbol, kw, days, limit)
    if use_newsapi:
        out += fetch_newsapi(symbol, kw, days, limit, NEWSAPI_KEY or None)
    out = dedupe_by_url(out)
    out = cluster_by_title(out, sim_threshold=90)
    out = topk(out, limit)
    return out

def to_llm_compact(items):
    compact = []
    for it in items:
        t = it.get("title","")
        s = it.get("snippet","")
        compact.append({
            "url": it.get("url"),
            "t": t[:180],
            "src": it.get("source"),
            "ts": it.get("published_at"),
            "topic": it.get("topic"),
        })
    return compact

# ===================
# LLM scoring (OpenRouter)
# ===================
SYSTEM_PROMPT = (
    "You are a decisive macro/commodities analyst. Be concise. "
    "Return only the function call or a JSON object."
)
USER_INSTRUCTIONS = (
    "For each article, SCORE it for XAUUSD (gold) or mark IRRELEVANT.\n"
    "- score in [0,1]: 0=bearish, 1=bullish, 0.5=neutral.\n"
    "- Consider USD & yields, Fed policy, inflation, safe-haven flows, gold-specific data.\n"
    "- If it cannot affect gold within 1–3 days, label 'irrelevant'.\n"
    "Return arguments for function submit_scores. "
    "If you cannot call the tool, return {\"scores\":[...] }."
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
                            "url":   {"type": "string", "format": "uri"},
                            "score": {"type": "number", "minimum": 0, "maximum": 1},
                            "label": {"type": "string", "enum": ["sell","neutral","buy","irrelevant"]},
                            "reason":{"type": "string", "maxLength": 200}
                        },
                        "required": ["url","score","label","reason"],
                        "additionalProperties": False
                    }
                }
            },
            "required": ["scores"],
            "additionalProperties": False
        }
    }
}]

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
    s = re.sub(r",\s*([}\]])", r"\1", s)
    return s

def _extract_braced_json(s: str) -> str:
    if not s: return s
    left = s.find("{"); right = s.rfind("}")
    return s[left:right+1] if (left >= 0 and right > left) else s

def _or_create_with_json_fallback(client, **kwargs):
    try:
        return client.chat.completions.create(**kwargs)
    except Exception as e:
        msg = str(e).lower()
        if "response_format" in msg and "json" in msg:
            kwargs.pop("response_format", None)
            return client.chat.completions.create(**kwargs)
        raise

def score_batch_openrouter(client: OpenAI, model: str, batch):
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_INSTRUCTIONS},
        {"role": "user", "content": json.dumps(batch, ensure_ascii=False)},
    ]
    resp = _or_create_with_json_fallback(
        client,
        model=model,
        messages=msgs,
        tools=TOOLS,
        tool_choice={"type": "function", "function": {"name": "submit_scores"}},
        temperature=0,
        response_format={"type": "json_object"},
    )
    choice = resp.choices[0].message
    tc = getattr(choice, "tool_calls", None)
    if tc and len(tc) > 0 and getattr(tc[0], "function", None):
        arg_str = tc[0].function.arguments or ""
        try:
            return json.loads(arg_str)["scores"]
        except Exception:
            cleaned = _sanitize_json(_extract_braced_json(arg_str))
            return json.loads(cleaned)["scores"]
    # fallback: parse content
    content = (choice.content or "").strip()
    data = json.loads(_sanitize_json(_extract_braced_json(content)))
    return data["scores"]

# ===================
# Decide (50/50)
# ===================
def decide_word(scores):
    """
    50/50 rule:
      mean > 0.5 -> buy
      mean < 0.5 -> sell
      mean == 0.5 -> neutral
    """
    df = pd.DataFrame(scores)
    if df.empty:
        return "neutral"
    if "label" in df.columns:
        df = df[df["label"] != "irrelevant"].copy()
    if df.empty:
        return "neutral"

    df = df[pd.to_numeric(df["score"], errors="coerce").notna()]
    if df.empty:
        return "neutral"

    mean_score = float(df["score"].mean())

    if mean_score > 0.5:
        return "buy"
    elif mean_score < 0.5:
        return "sell"
    else:
        return "neutral"

# ===================
# Main
# ===================
def main():
    p = argparse.ArgumentParser(description="Print one word from news sentiment: buy|neutral|sell (50/50)")
    p.add_argument("--symbol", default="XAUUSD")
    p.add_argument("--days", type=int, default=3)
    p.add_argument("--limit", type=int, default=40)
    p.add_argument("--newsapi", action="store_true")
    p.add_argument("--model", default="openai/gpt-4o-mini")
    args = p.parse_args()

    if not OPENROUTER_API_KEY:
        print("neutral")
        return 0

    items = get_symbol_news(args.symbol.upper(), days=args.days, limit=args.limit, use_newsapi=args.newsapi)
    compact = to_llm_compact(items)
    if not compact:
        print("neutral")
        return 0

    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=OPENROUTER_API_KEY)

    BATCH = 10
    all_scores = []
    for i in range(0, len(compact), BATCH):
        chunk = compact[i:i+BATCH]
        try:
            sc = score_batch_openrouter(client, args.model, chunk)
            all_scores.extend(sc)
        except Exception:
            continue

    word = decide_word(all_scores)

    # If you *need* the misspelling "nutrual", uncomment this:
    # if word == "neutral": word = "nutrual"

    print(word)
    return 0

if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("neutral")
        sys.exit(130)
