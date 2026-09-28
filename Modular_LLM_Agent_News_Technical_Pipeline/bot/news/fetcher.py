import html, hashlib, os, re, time, requests, feedparser, langid, tldextract
from urllib.parse import quote_plus, urlparse
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from rapidfuzz import fuzz
import pandas as pd
from typing import List, Dict
from ..schemas import NewsItem, CompactNewsItem

PAYWALL_DOMAINS = {"wsj.com","ft.com","bloomberg.com","economist.com","businessinsider.com","nytimes.com"}
SOURCE_PRIORS = {
    "reuters":0.98,"bloomberg":0.97,"ap news":0.93,"associated press":0.93,"financial times":0.96,"ft":0.96,"wsj":0.95,
    "cnbc":0.90,"marketwatch":0.88,"seeking alpha":0.82,"barron's":0.90,"kitco news":0.86,"investing.com":0.84
}
MACRO_TERMS={"cpi","pce","inflation","jobs","nonfarm","payrolls","fomc","fed","powell","dot plot","rate","hike","cut","yields","treasury","10-year","10 year","bond","usd","dxy","dollar"}
GEO_TERMS={"war","conflict","attack","sanction","geopolit","israel","ukraine","taiwan","houthi","strait","gaza","iran","russia","china"}
GOLD_TERMS={"gold","bullion","xau","comex","etf","spot","miners","goldman","kitco"}

def strip_html(text: str) -> str:
    if not text: return ""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return html.unescape(text)

def get_domain(url: str) -> str:
    try:
        ext=tldextract.extract(url)
        return ".".join([p for p in [ext.domain, ext.suffix] if p])
    except Exception:
        return ""

def normalize_url(u: str) -> str:
    try:
        p=urlparse(u); host=p.netloc.lower(); host=host[4:] if host.startswith("www.") else host
        path=re.sub(r"/+$","",p.path)
        return f"{host}{path}".lower()
    except Exception:
        return u

def stable_id(url: str) -> str | None:
    return hashlib.sha1(normalize_url(url).encode("utf-8")).hexdigest() if url else None

def guess_language(text: str) -> str:
    if not text or not text.strip(): return "und"
    try:
        lang,_=langid.classify(text[:3000]); return lang
    except Exception:
        return "und"

def source_score(name: str, domain: str) -> float:
    n=(name or "").strip().lower(); d=(domain or "").strip().lower()
    for k,v in SOURCE_PRIORS.items():
        if k in n: return v
    if d in PAYWALL_DOMAINS: return 0.90
    if d.endswith("gov") or d.endswith(".gov"): return 0.85
    return 0.70

def infer_topic(text: str) -> str:
    t=(text or "").lower()
    if any(w in t for w in GOLD_TERMS): return "gold"
    if any(w in t for w in GEO_TERMS): return "geopolitics"
    if any(w in t for w in MACRO_TERMS): return "macro"
    return "other"

def urgency_score(ts_iso: str, src_score: float) -> float:
    try:
        dt=datetime.fromisoformat(ts_iso.replace("Z","+00:00"))
        age_h=(datetime.now(timezone.utc)-dt.astimezone(timezone.utc)).total_seconds()/3600.0
    except Exception:
        age_h=1e6
    return max(0.0,1.0/(1.0+age_h))*(0.5+0.5*src_score)

def expand_keywords(symbol: str) -> list[str]:
    s=symbol.upper().strip()
    kws={s}
    if len(s)==6 and s.isalpha(): kws.add(f"{s[:3]}/{s[3:]}")
    aliases={"XAUUSD":["gold","gold price","spot gold","bullion"],"BTCUSD":["bitcoin","btc","crypto"],
             "ETHUSD":["ethereum","eth","crypto"],"EURUSD":["eur/usd","euro dollar","forex"],"USDJPY":["usd/jpy","yen","forex"]}
    kws.update(aliases.get(s,[]))
    return sorted(kws)

class NewsFetcher:
    def http_get(self, url, params=None, headers=None, timeout=20, retries=3, backoff=1.5):
        last=None
        for i in range(retries):
            try:
                r=requests.get(url, params=params, headers=headers, timeout=timeout)
                r.raise_for_status(); return r
            except Exception as e:
                last=e; time.sleep(backoff**i)
        raise last

    def fetch_google_news(self, symbol: str, keywords: list[str], days: int, limit: int) -> list[dict]:
        q_terms=" OR ".join([f'\"{k}\"' if " " in k else k for k in keywords])
        q=f"({q_terms})" + (f" when:{days}d" if days else "")
        url="https://news.google.com/rss/search?" + f"q={quote_plus(q)}&hl=en&gl=US&ceid=US:en"
        feed=feedparser.parse(url)
        items=[]
        for e in feed.entries[:limit]:
            pub=None
            if hasattr(e,"published"):
                try: pub=parsedate_to_datetime(e.published)
                except Exception: pub=None
            src="Google News"; 
            try:
                if isinstance(getattr(e,"source",None),dict):
                    src=e.source.get("title") or src
            except Exception: pass
            url_e=getattr(e,"link",""); title=getattr(e,"title",""); snippet=strip_html(getattr(e,"summary",""))
            domain=get_domain(url_e); sc=source_score(src,domain)
            ts_iso=pub.astimezone(timezone.utc).isoformat() if pub else None
            text=f"{title}. {snippet}"
            items.append({
                "id":stable_id(url_e), "source":src, "source_type":"rss_google_news", "source_score":sc,
                "symbol":symbol.upper(), "title":title, "url":url_e, "domain":domain,
                "published_at":ts_iso, "published_ts_utc":int(pub.timestamp()) if pub else None,
                "snippet":snippet, "language":guess_language(f"{title} {snippet}"),
                "paywall":domain in PAYWALL_DOMAINS, "fulltext_available":False,
                "topic":infer_topic(text), "entities":[], "urgency":urgency_score(ts_iso, sc) if ts_iso else 0.0
            })
        return items

    def fetch_newsapi(self, symbol: str, keywords: list[str], days: int, limit: int, api_key: str | None):
        if not api_key: return []
        q=" OR ".join([f'\"{k}\"' if " " in k else k for k in keywords])
        start=(datetime.utcnow()-timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
        params={"q":q,"from":start,"language":"en","pageSize":min(limit,100),"sortBy":"publishedAt"}
        r=self.http_get("https://newsapi.org/v2/everything", params=params, headers={"X-Api-Key": api_key})
        data=r.json()
        out=[]
        for a in data.get("articles",[]):
            pub=None
            try: pub=datetime.fromisoformat((a.get("publishedAt") or "").replace("Z","+00:00"))
            except Exception: pass
            url_e=a.get("url") or ""; title=a.get("title") or ""; desc=a.get("description") or ""; snippet=strip_html(desc)
            src=(a.get("source") or {}).get("name","NewsAPI")
            domain=get_domain(url_e); sc=source_score(src,domain); ts_iso=pub.astimezone(timezone.utc).isoformat() if pub else None
            text=f"{title}. {snippet}"
            out.append({
                "id":stable_id(url_e),"source":src,"source_type":"newsapi","source_score":sc,"symbol":symbol.upper(),
                "title":title,"url":url_e,"domain":domain,"published_at":ts_iso,"published_ts_utc":int(pub.timestamp()) if pub else None,
                "snippet":snippet,"language":guess_language(f"{title}. {snippet}"),"paywall":domain in PAYWALL_DOMAINS,"fulltext_available":False,
                "topic":infer_topic(text),"entities":[], "urgency":urgency_score(ts_iso, sc) if ts_iso else 0.0
            })
        return out

    def dedupe_by_url(self, items: list[dict]) -> list[dict]:
        seen=set(); out=[]
        for it in items:
            key=normalize_url(it.get("url",""))
            if key and key not in seen: seen.add(key); out.append(it)
        return out

    def cluster_by_title(self, items: list[dict], sim_threshold=90) -> list[dict]:
        clusters=[]; used=[False]*len(items)
        def better(a,b):
            key_a=(round(a.get("source_score",0),3), a.get("published_ts_utc") or 0)
            key_b=(round(b.get("source_score",0),3), b.get("published_ts_utc") or 0)
            return a if key_a>=key_b else b
        for i,it in enumerate(items):
            if used[i]: continue
            used[i]=True; rep=it; ti=(it.get("title") or "").lower()
            for j in range(i+1,len(items)):
                if used[j]: continue
                tj=(items[j].get("title") or "").lower()
                if ti and tj and fuzz.token_set_ratio(ti,tj) >= sim_threshold:
                    used[j]=True; rep=better(rep, items[j])
            rep=rep.copy(); rep["cluster_id"]=f"c{len(clusters)}"; clusters.append(rep)
        return clusters

    def sort_items(self, items: list[dict]) -> list[dict]:
        return sorted(items, key=lambda it: (-(it.get("published_ts_utc") or 0), -(it.get("urgency") or 0.0), -(it.get("source_score") or 0.0)))

    def topk_per_topic(self, items: list[dict], k_total=40) -> list[dict]:
        if not items: return []
        by_topic={}
        for it in items: by_topic.setdefault(it.get("topic","other"), []).append(it)
        topics=list(by_topic.keys()); base=max(1, k_total//max(1,len(topics)))
        sel=[]
        for t in topics: sel.extend(self.sort_items(by_topic[t])[:base])
        if len(sel)<k_total:
            remain=[it for it in self.sort_items(items) if it not in sel]
            sel.extend(remain[:(k_total-len(sel))])
        return sel[:k_total]

    def get_symbol_news(self, symbol: str, days: int, limit: int, use_newsapi: bool, newsapi_key: str | None):
        kws=expand_keywords(symbol)
        items=[]
        items.extend(self.fetch_google_news(symbol, kws, days, limit))
        if use_newsapi: items.extend(self.fetch_newsapi(symbol, kws, days, limit, newsapi_key))
        items=self.dedupe_by_url(items)
        items=self.cluster_by_title(items, sim_threshold=90)
        return self.topk_per_topic(items, k_total=limit)

    def to_llm_compact(self, items: list[dict]) -> list[dict]:
        out=[]
        for it in items:
            t=it.get("title",""); s=it.get("snippet",""); text=f"{t}. {s}".strip()
            out.append({"id":it.get("id"),"t":t[:180],"src":it.get("source"),"ts":it.get("published_at"),
                        "topic":it.get("topic"),"entities":it.get("entities",[]),"stance_hint":None,"url":it.get("url")})
        return out
