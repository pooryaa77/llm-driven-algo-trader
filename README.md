# LLM-Driven Algorithmic Trading Systems & Multi-Agent Market Consensus

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3776AB.svg?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![MetaTrader 5](https://img.shields.io/badge/Platform-MetaTrader%205-FF8000.svg?style=flat&logo=metatrader&logoColor=white)](https://www.metatrader5.com/)
[![OpenRouter](https://img.shields.io/badge/API-OpenRouter-6366F1.svg?style=flat)](https://openrouter.ai/)
[![OpenAI GPT-5](https://img.shields.io/badge/Model-OpenAI%20GPT--5-412991.svg?style=flat&logo=openai&logoColor=white)](https://openai.com/)
[![xAI Grok-4](https://img.shields.io/badge/Model-xAI%20Grok--4-000000.svg?style=flat)](https://x.ai/)
[![Google Gemini](https://img.shields.io/badge/Model-Google%20Gemini%202.5%20Pro-4285F4.svg?style=flat&logo=google&logoColor=white)](https://ai.google.dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **Autonomous multi-agent algorithmic trading suite integrating multimodal LLM price-action vision, real-time macroeconomic news sentiment extraction, and ensemble consensus decision-making with automated MetaTrader 5 execution.**

---

## 📌 Executive Overview

Traditional algorithmic trading systems typically rely solely on retrospective mathematical indicators or static price action rules. **`llm-driven-algo-trader`** introduces a next-generation quantitative paradigm: **Multimodal Agentic Market Synthesis**.

By pairing real-time computer vision (analyzing rendered candlestick structures, liquidity sweeps, and moving average ribbons) with natural language processing (extracting breaking geopolitical news, central bank speeches, and economic indicators), the system models market dynamics with human-like contextual reasoning backed by machine precision.

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    subgraph Market_Data ["Live Market Data Feeds"]
        M1[MetaTrader 5 Tick & Bar Data]
        N1[Financial RSS & Economic Calendars]
    end

    subgraph Perception_Engines ["Multi-Modal Perception Engines"]
        CR[Headless Chart Renderer Matplotlib]
        NE[NLP News Extractor & Classifier]
    end

    subgraph LLM_Reasoning ["Frontier Model Inference via OpenRouter"]
        G5[OpenAI GPT-5 Vision Agent]
        GK[xAI Grok-4 Vision Agent]
        GM[Google Gemini 2.5 Pro Vision Agent]
        NS[Macro News Sentiment Scorer]
        TS[Quantitative Technical Signal Engine]
    end

    subgraph Consensus_Core ["Ensemble Consensus Core"]
        CO[Multi-LLM Consensus Orchestrator]
        TP[Structured Trade Planner JSON Tool Schemas]
    end

    subgraph Execution ["Execution & Risk Safeguards"]
        RG[Risk Manager: Dynamic Lot Sizing & Spread Filter]
        MT[MetaTrader 5 Auto-Execution Engine]
        TR[Dynamic ATR Trailing Stop & Freerisk Breakeven]
    end

    M1 --> CR
    N1 --> NE

    CR --> G5
    CR --> GK
    CR --> GM
    NE --> NS
    M1 --> TS

    G5 --> CO
    GK --> CO
    GM --> CO
    NS --> CO
    TS --> CO

    CO -->|Supermajority Agreement| TP
    TP --> RG
    RG --> MT
    MT --> TR
```

---

## ⚡ Core Capabilities

### 1. Multimodal Vision Chart Reasoning
- Renders high-resolution, headless technical charts (candlesticks, multi-period moving average bands, Bollinger volatility envelopes, and ATR buffers) in memory.
- Submits serialized chart images to frontier vision models (**OpenAI GPT-5**, **xAI Grok-4**, and **Google Gemini 2.5 Pro**) to identify:
  - Liquidity sweeps and fair value gaps (FVG)
  - Key support/resistance pivot rejections
  - Breakout confirmations vs. false liquidity grabs

### 2. Real-Time Macro News & Sentiment Pipeline
- Automated web scraping and RSS ingestion of breaking financial events, central bank announcements (FOMC, ECB, BOJ), Non-Farm Payrolls (NFP), and CPI inflation metrics.
- Computes weighted directional sentiment scores (-1.0 to +1.0) and market volatility impact ratings.

### 3. Multi-LLM Ensemble Consensus Orchestrator
- Implements an asynchronous voting mechanism that eliminates single-model hallucinations:
  - **Vision Model Supermajority:** Agreement required between distinct model architectures (e.g. GPT-5 and Grok-4).
  - **Fundamental Alignment:** Technical trade setups are rejected if contradictory breaking macroeconomic news creates event risk.
  - **Quantitative Filter Validation:** Price must satisfy mathematical boundary and momentum criteria.

### 4. Deterministic Structured Tool-Calling
- Employs strict Pydantic and JSON function schemas for trade plan generation:
  - `action`: `BUY`, `SELL`, or `HOLD`
  - `entry_price`: Execution trigger price
  - `stop_loss`: Invalidation price anchored to visual structural pivots
  - `take_profit_levels`: Tiered multi-target scaling
  - `confidence_score`: 1–10 certainty metric
  - `reasoning`: Auditable trade justification

### 5. Automated MetaTrader 5 Execution Lifecycle
- Direct Python integration with MetaTrader 5 terminal:
  - Slippage and spread protection (aborting orders during illiquid spread widening)
  - Dynamic lot sizing based on account equity and stop loss distance
  - Automated ticket trailing stops and freerisk partial profit-taking

---

## 📂 Repository Directory Catalog

This repository hosts 12 specialized bot suites representing the progressive evolution from single-agent prototypes to enterprise multi-model consensus networks:

| Directory | Architecture | Key Models / Tools | Primary Assets |
| :--- | :--- | :--- | :--- |
| **`Modular_LLM_Agent_News_Technical_Pipeline/`** | Micro-modular agentic architecture | OpenRouter, Pydantic, Matplotlib | Commodities & FX |
| **`Multi_LLM_Consensus_Orchestrator_GPT5_Grok4/`** | Multi-model consensus voting engine | GPT-5 Vision + Grok-4 + News NLP | XAUUSD (Gold) |
| **`Multi_LLM_Consensus_Orchestrator_v2/`** | Weighted voting consensus (v2) | GPT-5 + Grok-4 + Tech Signals | XAUUSD (Gold) |
| **`LLM_Vision_Chart_GPT5/`** | Pure chart vision trading bot | OpenAI GPT-5 via OpenRouter | XAUUSD (Gold) |
| **`LLM_Vision_Chart_Grok4/`** | Pure chart vision trading bot | xAI Grok-4 via OpenRouter | XAUUSD (Gold) |
| **`LLM_Vision_Chart_Gemini_2.5_Pro/`** | Pure chart vision trading bot | Google Gemini 2.5 Pro | XAUUSD (Gold) |
| **`LLM_Vision_Chart_Autotrader/`** | Vision-only price action trader | Multimodal LLMs | XAUUSD (Gold) |
| **`Parallel_LLM_Chart_and_News_Engine/`** | Concurrency-optimized dual pipeline | Parallel Async LLM workers | XAUUSD & FX |
| **`LLM_FullStack_News_TradePlan_Orchestrator/`** | Full-stack news & trade planner | TradePlan v6 & v7, Scrapers | Multi-Asset |
| **`LLM_NewsExtractor_TradePlan_AutoTrader/`** | News extraction & automated planner | NLP Scrapers + MT5 AutoTrader | Gold & FX |
| **`LLM_OpenRouter_News_TradePlanner/`** | OpenRouter inference harness | Multi-model scenario planner | Global Markets |
| **`LLM_Macro_News_TradePlanner_v1/`** | Foundational prototype | TradePlan v5/v6 prompt chains | Global Markets |

*Each folder contains its own self-contained [`strategy_explanation.txt`](./Modular_LLM_Agent_News_Technical_Pipeline/strategy_explanation.txt) and [`README.md`](./Modular_LLM_Agent_News_Technical_Pipeline/README.md) detailing script-level roles.*

---

## 🛡️ Risk Management & Guardrails

- **Equity-Fractional Lot Sizing:** Risk per signal is strictly bounded to a configurable percentage of account equity (default: 0.5% – 1.0% per trade).
- **Freerisk Breakeven Automation:** Upon reaching the 1R profit target milestone, the system partially closes 50% volume and moves the Stop Loss to entry price + spread buffer.
- **Dynamic ATR Trailing Ratchet:** Trailing stops actively ratchet behind favorable price advances.
- **Spread & Deviation Filters:** Signals are rejected if the live bid-ask spread exceeds safety limits (default: 300 points).
- **No Hardcoded Secrets:** All credentials, logins, and API tokens are dynamically resolved from environment variables.

---

## 🚀 Getting Started

### 1. Prerequisites
- Python 3.10, 3.11, or 3.12
- MetaTrader 5 Terminal (Desktop installed on Windows)
- OpenRouter API Key ([https://openrouter.ai/](https://openrouter.ai/))

### 2. Installation

Clone the repository and install dependencies:
```bash
git clone https://github.com/pooryaa77/llm-driven-algo-trader.git
cd llm-driven-algo-trader
pip install -r requirements.txt
```

### 3. Environment Configuration

Copy the template environment configuration file:
```bash
cp .env.example .env
```

Populate `.env` with your credentials:
```ini
# OpenRouter API Key (provides access to GPT-5, Grok-4, Gemini 2.5 Pro)
OPENROUTER_API_KEY=your_openrouter_api_key_here

# MetaTrader 5 Credentials
MT5_LOGIN=your_account_number
MT5_PASSWORD=your_account_password
MT5_SERVER=your_broker_server_name
MT5_PATH=C:\Program Files\MetaTrader 5\terminal64.exe

# Risk Parameters
RISK_PERCENT=1.0
MAX_SPREAD_POINTS=300
DEVIATION_POINTS=80
```

### 4. Running a Bot

To run the flagship **Multi-LLM Consensus Orchestrator**:
```bash
cd Multi_LLM_Consensus_Orchestrator_GPT5_Grok4
python consensus_orchestrator.py
```

To run the **Modular Agentic Pipeline**:
```bash
cd Modular_LLM_Agent_News_Technical_Pipeline
python scripts/make_plan.py
```

To run a standalone **Multimodal Vision Bot** (e.g. GPT-5):
```bash
cd LLM_Vision_Chart_GPT5
python autotrade_justchart_GPT5.py
```

---

## 🛠️ Technology Stack

- **Execution Engine:** MetaTrader 5 Python API
- **AI / LLM Providers:** OpenRouter API (OpenAI GPT-5, xAI Grok-4, Google Gemini 2.5 Pro, Anthropic Claude)
- **Data & Numerical Processing:** NumPy, Pandas, SciPy
- **Computer Vision & Charting:** Matplotlib (headless rendering, Agg backend)
- **Networking & Scraping:** Requests, aiohttp, BeautifulSoup4
- **Schema Validation:** Pydantic v2

---

## 📄 License & Disclaimer

Distributed under the **MIT License**. See `LICENSE` for more information.

> [!WARNING]
> **Disclaimer:** This software is intended for research, academic, and portfolio demonstration purposes. Algorithmic trading in financial markets involves substantial risk of financial loss. Ensure thorough testing in demo environments prior to live capital deployment.
