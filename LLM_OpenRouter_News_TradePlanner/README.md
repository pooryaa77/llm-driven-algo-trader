# LLM OpenRouter News & Multi-Scenario Trade Planner

> **Category:** LLM-Based Algorithmic Trading Bot  
> **Target Asset / Timeframe:** Gold & Commodities / Multi-Timeframe  
> **Execution Engine:** MetaTrader 5 (MT5) / Python API  

---

## 1. Strategy Overview
Intermediate LLM trading architecture integrating OpenRouter API to test multi-model inference and scenario-based trade planning.

## 2. Mathematical & Technical Foundation
Uses OpenRouter endpoint to query diverse LLMs for macroeconomic sentiment classification and multi-scenario trade setup formulation.

## 3. Entry & Exit Rules
Scenario-based triggers: Bullish breakout, Bearish rejection, or Neutral wait.

## 4. Risk Management & Position Sizing
Configurable risk per plan, automated order placement.

## 5. File Architecture
autotrade_openrouter.py, newextractor2.py, tradeplan6.py.

---
*Security Note: All API keys, passwords, and sensitive credentials have been fully sanitized and externalized to environment variables (`MT5_LOGIN`, `MT5_PASSWORD`, `OPENROUTER_API_KEY`).*
