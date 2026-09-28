# Multimodal Chart Vision Trading Bot (OpenAI GPT-5)

> **Category:** LLM-Based Algorithmic Trading Bot  
> **Target Asset / Timeframe:** XAUUSD (Gold) / Technical Charts  
> **Execution Engine:** MetaTrader 5 (MT5) / Python API  

---

## 1. Strategy Overview
Dedicated multimodal chart analysis bot powered by OpenAI GPT-5 via OpenRouter API.

## 2. Mathematical & Technical Foundation
Queries GPT-5 with rendered candlestick charts to identify liquidity sweeps, order blocks, and key breakout levels.

## 3. Entry & Exit Rules
BUY/SELL on GPT-5 visual confirmation with structured JSON signal output.

## 4. Risk Management & Position Sizing
Spread and slippage checks, automated MT5 order placement.

## 5. File Architecture
autotrade_justchart_GPT5.py, justchart.py, mt5_bootstrap.py.

---
*Security Note: All API keys, passwords, and sensitive credentials have been fully sanitized and externalized to environment variables (`MT5_LOGIN`, `MT5_PASSWORD`, `OPENROUTER_API_KEY`).*
