from dataclasses import dataclass
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT  # save JSONs alongside scripts by default

def env_bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    if v is None: return default
    return str(v).strip().lower() in {"1","true","yes","y","on"}

def env_float(name: str, default: float) -> float:
    try: return float(os.getenv(name, default))
    except Exception: return default

def env_int(name: str, default: int) -> int:
    try: return int(os.getenv(name, default))
    except Exception: return default

@dataclass
class AppConfig:
    symbol: str = os.getenv("SYMBOL", "XAUUSD")
    interval: str = os.getenv("INTERVAL", "1h")
    tick_size: float = 0.01
    fixed_lots: float = env_float("FIXED_LOTS", 0.10)

    # Outputs
    news_enriched: Path = DATA_DIR / "XAUUSD_news_enriched.json"
    news_scored:   Path = DATA_DIR / "XAUUSD_news_scored.json"
    news_relevant: Path = DATA_DIR / "XAUUSD_news_relevant.json"
    chart_tehran:  Path = DATA_DIR / "XAUUSD_chart_tehran.json"
    trade_plan:    Path = DATA_DIR / "XAUUSD_trade_plan.json"
    payload_dump:  Path = DATA_DIR / "xauusd_llm_payload.json"

@dataclass
class LLMConfig:
    base_url: str = "https://openrouter.ai/api/v1"
    model: str = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
    api_key: str | None = os.getenv("OPENROUTER_API_KEY")
    send_indicators: bool = env_bool("SEND_INDICATORS_TO_LLM", False)
    self_review: bool = env_bool("SELF_REVIEW", True)
    n_candidates: int = env_int("N_CANDIDATES", 3)

@dataclass
class NewsConfig:
    days: int = env_int("NEWS_DAYS", 3)
    limit: int = env_int("NEWS_LIMIT", 40)
    use_newsapi: bool = env_bool("USE_NEWSAPI", False)
    newsapi_key: str | None = os.getenv("NEWSAPI_KEY")

@dataclass
class MT5Config:
    deviation: int = env_int("MT5_DEVIATION", 50)
    magic: int = env_int("MT5_MAGIC", 24091501)

def load_config():
    return AppConfig(), LLMConfig(), NewsConfig(), MT5Config()
