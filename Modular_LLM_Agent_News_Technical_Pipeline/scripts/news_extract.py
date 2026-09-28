#!/usr/bin/env python3
import argparse, json
from bot.config import load_config
from bot.news.fetcher import NewsFetcher
from bot.news.scorer import NewsScorer
from bot.llm.openrouter_client import OpenRouterClient
from bot.utils.io import save_json
from bot.utils.logging import get_logger

log=get_logger("news_extract")

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--symbol", default=None)
    parser.add_argument("--days", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--newsapi", action="store_true")
    args=parser.parse_args()

    app, llm_cfg, news_cfg, _ = load_config()
    if args.symbol: app.symbol=args.symbol
    if args.days is not None: news_cfg.days=args.days
    if args.limit is not None: news_cfg.limit=args.limit
    if args.newsapi: news_cfg.use_newsapi=True

    fetcher=NewsFetcher()
    items=fetcher.get_symbol_news(app.symbol, news_cfg.days, news_cfg.limit, news_cfg.use_newsapi, news_cfg.newsapi_key)
    save_json(app.news_enriched, items)

    if llm_cfg.api_key:
        compact=fetcher.to_llm_compact(items)
        llm=OpenRouterClient(api_key=llm_cfg.api_key, base_url=llm_cfg.base_url)
        scorer=NewsScorer(llm, llm_cfg.model)
        scores=scorer.score(compact)
        import pandas as pd
        df_i=pd.DataFrame(items); df_s=pd.DataFrame(scores)
        df=df_i.merge(df_s, on="url", how="left")
        save_json(app.news_scored, json.loads(df.to_json(orient="records")))
        if "label" in df.columns: df=df[df["label"].ne("irrelevant")].copy()
        save_json(app.news_relevant, json.loads(df.to_json(orient="records")))
        log.info(f"Saved relevant-only: {app.news_relevant}")
    else:
        log.warning("OPENROUTER_API_KEY not set; skipping scoring. 'news_relevant' mirrors enriched.")
        save_json(app.news_relevant, items)

if __name__=="__main__":
    main()
