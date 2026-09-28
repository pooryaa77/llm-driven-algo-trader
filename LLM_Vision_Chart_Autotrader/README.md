# Pure LLM Vision Chart Autotrader

> **Category:** LLM-Based Algorithmic Trading Bot  
> **Target Asset / Timeframe:** XAUUSD (Gold) / Technical Charts  
> **Execution Engine:** MetaTrader 5 (MT5) / Python API  

---

## 1. Strategy Overview
Specialized vision-only LLM autotrader that captures technical market charts and queries multimodal models for direct visual pattern trading.

## 2. Mathematical & Technical Foundation
Captures candlestick charts with moving averages and technical indicators, serializes images, and prompts vision models to identify support/resistance bounces and candlestick patterns.

## 3. Entry & Exit Rules
BUY/SELL based strictly on visual chart interpretation and pattern confirmation.

## 4. Risk Management & Position Sizing
Stop loss placed below visually identified swing pivots.

## 5. File Architecture
autotrade_justchart.py, justchart.py.

---
*Security Note: All API keys, passwords, and sensitive credentials have been fully sanitized and externalized to environment variables (`MT5_LOGIN`, `MT5_PASSWORD`, `OPENROUTER_API_KEY`).*
