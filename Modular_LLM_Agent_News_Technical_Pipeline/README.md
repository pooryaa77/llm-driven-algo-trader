# Modular LLM Agentic Trading Bot with News & Technical Pipeline

> **Category:** LLM-Based Algorithmic Trading Bot  
> **Target Asset / Timeframe:** Commodities & Forex / Multi-Timeframe  
> **Execution Engine:** MetaTrader 5 (MT5) / Python API  

---

## 1. Strategy Overview
Enterprise modular agentic trading bot utilizing Large Language Models via OpenRouter API. Features independent micro-modules for news extraction, sentiment scoring, technical feature computation, automated chart rendering, structured LLM trade planning, and MT5 execution.

## 2. Mathematical & Technical Foundation
1) News Engine: Scrapes real-time financial headlines and scores macroeconomic sentiment.
2) Market Feature Engine: Computes RSI, EMAs, ATR, and renders clean headless charts via Matplotlib.
3) LLM Trade Planner: Submits multimodal context (news + technicals + chart image) to frontier LLMs via structured tool schemas (function calling) to generate deterministic trade plans with entry, stop loss, and multiple take profit targets.

## 3. Entry & Exit Rules
BUY/SELL: Triggered only when LLM planner outputs high confidence score (>7/10) with verified technical and fundamental confluence.
EXIT: Dynamic invalidation stop loss or staged profit taking.

## 4. Risk Management & Position Sizing
Structured JSON schema validates risk per trade, maximum leverage, and invalidation levels before submitting orders to MT5 executor.

## 5. File Architecture
bot/config.py, bot/schemas.py, bot/llm/openrouter_client.py, bot/llm/prompts.py, bot/llm/tool_schemas.py, bot/market/chart_plot.py, bot/market/features.py, bot/market/mt5_client.py, bot/news/fetcher.py, bot/news/scorer.py, bot/planner/trade_planner.py, bot/utils/*, scripts/make_plan.py, scripts/news_extract.py.

---
*Security Note: All API keys, passwords, and sensitive credentials have been fully sanitized and externalized to environment variables (`MT5_LOGIN`, `MT5_PASSWORD`, `OPENROUTER_API_KEY`).*
