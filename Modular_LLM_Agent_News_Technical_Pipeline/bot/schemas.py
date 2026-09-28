from dataclasses import dataclass, field, asdict
from typing import List, Optional, Any

# ---- News ----
@dataclass
class NewsItem:
    id: Optional[str]
    source: str
    source_type: str
    source_score: float
    symbol: str
    title: str
    url: str
    domain: str
    published_at: Optional[str]
    published_ts_utc: Optional[int]
    snippet: str
    language: str
    paywall: bool
    fulltext_available: bool
    topic: str
    entities: List[str] = field(default_factory=list)
    urgency: float = 0.0
    cluster_id: Optional[str] = None

@dataclass
class CompactNewsItem:
    id: Optional[str]
    t: str
    src: str
    ts: Optional[str]
    topic: Optional[str]
    entities: List[str]
    stance_hint: Optional[str] = None
    url: Optional[str] = None

@dataclass
class ScoredNewsItem(NewsItem):
    score: Optional[float] = None
    label: Optional[str] = None
    reason: Optional[str] = None

# ---- Chart ----
@dataclass
class ChartRow:
    time_local: str
    open: float
    high: float
    low: float
    close: float

@dataclass
class ChartJson:
    symbol: str
    base: str
    interval: str
    asof: int
    tz_local: str
    last: dict
    regime: dict | None
    levels: dict | None
    candles: list
    candles_local_iso: list | None = None

# ---- Trade plan ----
@dataclass
class TradePlan:
    position: str
    horizon: str
    reliability_pct: int
    entry: float
    sl: float
    tp: list[float]
    rationale: str
    generated_at: Optional[str] = None
    symbol: Optional[str] = None
    last_close: Optional[float] = None
    context: Optional[dict[str, Any]] = None

def to_dict(obj): return asdict(obj)
