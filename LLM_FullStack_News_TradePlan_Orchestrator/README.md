# LLM Full-Stack News & Multi-Timeframe Trade Plan Orchestrator

> **Category:** LLM-Based Algorithmic Trading Bot  
> **Target Asset / Timeframe:** XAUUSD & Major FX / Multi-Timeframe  
> **Execution Engine:** MetaTrader 5 (MT5) / Python API  

---

## 1. Strategy Overview
Comprehensive full-stack LLM trading orchestrator combining multi-version news scrapers (v2, v3) with advanced TradePlan versions (v6, v7) and dual execution engines.

## 2. Mathematical & Technical Foundation
Multi-stage pipeline: 1) News scraping & macroeconomic categorization, 2) Technical chart synthesis, 3) Advanced prompt chains (TradePlan 7) with multi-scenario risk bounds, 4) MetaTrader 5 order dispatch.

## 3. Entry & Exit Rules
Triggered on high-probability LLM plan generation with strict risk-to-reward ratios (min 1:2).

## 4. Risk Management & Position Sizing
Full risk management guardrails: maximum spread check, slippage limits, and automated trade state tracking.

## 5. File Architecture
autotrade_openrouter.py, autotrade_openrouter2.py, newextractor2.py, newextractor3.py, tradeplan6.py, tradeplan7.py.

---
*Security Note: All API keys, passwords, and sensitive credentials have been fully sanitized and externalized to environment variables (`MT5_LOGIN`, `MT5_PASSWORD`, `OPENROUTER_API_KEY`).*
