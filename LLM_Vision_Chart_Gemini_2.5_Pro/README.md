# Multimodal Chart Vision Trading Bot (Google Gemini 2.5 Pro)

> **Category:** LLM-Based Algorithmic Trading Bot  
> **Target Asset / Timeframe:** XAUUSD (Gold) / Technical Charts  
> **Execution Engine:** MetaTrader 5 (MT5) / Python API  

---

## 1. Strategy Overview
Dedicated multimodal chart analysis bot powered by Google's Gemini 2.5 Pro model via OpenRouter API.

## 2. Mathematical & Technical Foundation
Feeds high-resolution chart images into Gemini 2.5 Pro to leverage its large context window and advanced spatial reasoning for technical pattern identification.

## 3. Entry & Exit Rules
BUY/SELL based on Gemini 2.5 Pro's structured visual analysis output.

## 4. Risk Management & Position Sizing
Visual pivot-based stop loss and dynamic lot calculation.

## 5. File Architecture
autotrade_justchart_GEMINI.py, justchart.py, mt5_bootstrap.py.

---
*Security Note: All API keys, passwords, and sensitive credentials have been fully sanitized and externalized to environment variables (`MT5_LOGIN`, `MT5_PASSWORD`, `OPENROUTER_API_KEY`).*
