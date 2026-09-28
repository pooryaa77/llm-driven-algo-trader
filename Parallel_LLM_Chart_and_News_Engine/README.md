# Parallel Dual-Pipeline LLM Chart & News Engine

> **Category:** LLM-Based Algorithmic Trading Bot  
> **Target Asset / Timeframe:** XAUUSD & Forex / Multi-Timeframe  
> **Execution Engine:** MetaTrader 5 (MT5) / Python API  

---

## 1. Strategy Overview
High-performance trading engine that concurrently analyzes live technical charts and streaming financial news through parallel LLM workers.

## 2. Mathematical & Technical Foundation
Runs two concurrent asynchronous pipelines: one monitoring real-time chart setups and the other digesting breaking economic news releases.

## 3. Entry & Exit Rules
Confluence entry when news sentiment validates technical chart pattern breakouts.

## 4. Risk Management & Position Sizing
Rejects technical entries immediately preceding high-impact news (e.g. FOMC, NFP, CPI).

## 5. File Architecture
autotrade_openrouter.py, autotrade_openrouter2.py, newextractor2.py, newextractor3.py, news.py, tradeplan6.py, tradeplan7.py, mt5_bootstrap.py.py.

---
*Security Note: All API keys, passwords, and sensitive credentials have been fully sanitized and externalized to environment variables (`MT5_LOGIN`, `MT5_PASSWORD`, `OPENROUTER_API_KEY`).*
