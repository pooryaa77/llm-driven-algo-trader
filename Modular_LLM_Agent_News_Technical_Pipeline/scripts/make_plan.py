#!/usr/bin/env python3
import json
from bot.config import load_config
from bot.utils.io import save_json
from bot.llm.openrouter_client import OpenRouterClient
from bot.market.mt5_client import MT5Client
from bot.market.features import build_chart_json, save_raw_chart_as_json
from bot.market.chart_plot import save_last50_png
from bot.news.fetcher import NewsFetcher
from bot.planner.trade_planner import TradePlanner

def main():
    app, llm_cfg, news_cfg, _ = load_config()

    # OHLC
    mt5 = MT5Client()
    ohlc = mt5.get_ohlc(app.symbol, app.interval, days=30)
    save_raw_chart_as_json(ohlc, app.chart_tehran)
    try: save_last50_png(ohlc, str(app.trade_plan.parent), ohlc.attrs.get("interval","1h"))
    except Exception: pass
    chart_json = build_chart_json(ohlc, tick_size=app.tick_size)

    # News (relevant)
    try:
        news_relevant = json.loads(app.news_relevant.read_text(encoding="utf-8"))
    except Exception:
        news_relevant = json.loads(app.news_enriched.read_text(encoding="utf-8"))
    fetcher = NewsFetcher()
    compact_news = fetcher.to_llm_compact(news_relevant)[:10]

    # Planner
    llm = OpenRouterClient(api_key=llm_cfg.api_key, base_url=llm_cfg.base_url)
    planner = TradePlanner(llm, llm_cfg.model, app.interval, app.tick_size,
                           send_indicators=llm_cfg.send_indicators,
                           self_review=llm_cfg.self_review,
                           n_candidates=llm_cfg.n_candidates)
    plan = planner.make_plan(chart_json, compact_news)
    save_json(app.trade_plan, plan)
    print(json.dumps(plan, indent=2, ensure_ascii=False))

if __name__=="__main__":
    main()
