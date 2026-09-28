# Multi-LLM Consensus Orchestrator Iteration v2

> **Category:** LLM-Based Algorithmic Trading Bot  
> **Target Asset / Timeframe:** XAUUSD (Gold) / Multi-Timeframe  
> **Execution Engine:** MetaTrader 5 (MT5) / Python API  

---

## 1. Strategy Overview
Second generation Multi-LLM consensus framework with optimized model temperature, refined prompt structures, and weighted voting coefficients.

## 2. Mathematical & Technical Foundation
Refined consensus weights granting higher authority to visual technical analysis during London/NY market overlaps and higher fundamental news weighting during macroeconomic data releases.

## 3. Entry & Exit Rules
Weighted consensus threshold trigger with automated order sizing on MetaTrader 5.

## 4. Risk Management & Position Sizing
Dynamic risk allocation scaling inversely with consensus disagreement.

## 5. File Architecture
consensus_orchestrator.py, justchart_gpt5.py, justchart_grok4.py, newsextractor_signal.py, tech_signal.py, mt5_bootstrap.py.

---
*Security Note: All API keys, passwords, and sensitive credentials have been fully sanitized and externalized to environment variables (`MT5_LOGIN`, `MT5_PASSWORD`, `OPENROUTER_API_KEY`).*
