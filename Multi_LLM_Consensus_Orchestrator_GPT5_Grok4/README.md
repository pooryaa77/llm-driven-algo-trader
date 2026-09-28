# Multi-LLM Consensus Orchestrator (GPT-5 & Grok-4 Ensemble)

> **Category:** LLM-Based Algorithmic Trading Bot  
> **Target Asset / Timeframe:** XAUUSD (Gold) / Multi-Timeframe  
> **Execution Engine:** MetaTrader 5 (MT5) / Python API  

---

## 1. Strategy Overview
Ensemble trading orchestrator combining visual chart reasoning from OpenAI GPT-5 and xAI Grok-4 with automated news sentiment extraction and quantitative technical signals.

## 2. Mathematical & Technical Foundation
Polls independent signal agents in parallel:
- justchart_gpt5.py: Multimodal GPT-5 analyzes price action patterns and candlestick structures on chart images.
- justchart_grok4.py: Multimodal Grok-4 provides independent technical validation.
- newsextractor_signal.py: NLP news sentiment evaluation.
- tech_signal.py: Quantitative mathematical indicators.
consensus_orchestrator.py synthesizes all signals and computes a consensus score.

## 3. Entry & Exit Rules
BUY/SELL: Executed only when a supermajority consensus is reached across both vision models and fundamental news sentiment.
EXIT: Consensus reversal or ATR trailing stop.

## 4. Risk Management & Position Sizing
Multi-agent ensemble voting dramatically reduces single-model hallucinations and false breakout traps.

## 5. File Architecture
consensus_orchestrator.py, justchart_gpt5.py, justchart_grok4.py, newsextractor_signal.py, tech_signal.py, mt5_bootstrap.py.

---
*Security Note: All API keys, passwords, and sensitive credentials have been fully sanitized and externalized to environment variables (`MT5_LOGIN`, `MT5_PASSWORD`, `OPENROUTER_API_KEY`).*
