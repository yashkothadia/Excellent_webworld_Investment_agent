# 🤖 Multi-Agent Investment Research Assistant

A production-ready multi-agent system built with **LangGraph**, **ChatGroq (LLaMA 3.3 70B)**, **Tavily Search**, and **DuckDuckGo** fallback.

---

## Architecture

```
                    ┌─────────────────────────────────────────────┐
                    │         LANGGRAPH PIPELINE (Sequential)      │
                    └─────────────────────────────────────────────┘
                              │
              ┌───────────────▼────────────────┐
              │   🔍 Market Research Agent      │  ← Tavily / DDG
              │   • Company overview            │
              │   • Business model              │
              │   • Industry trends             │
              └───────────────┬────────────────┘
                              │  (enriches shared state)
              ┌───────────────▼────────────────┐
              │   💹 Financial Analysis Agent   │  ← Tavily / DDG
              │   • Revenue & profitability     │
              │   • Key metrics (P/E, EPS…)     │
              │   • Valuation & cash flow       │
              └───────────────┬────────────────┘
                              │
              ┌───────────────▼────────────────┐
              │   ⚠️  Risk Assessment Agent     │  ← Tavily / DDG
              │   • Business & operational risk │
              │   • Regulatory & legal risk     │
              │   • Macro & geopolitical risk   │
              └───────────────┬────────────────┘
                              │
              ┌───────────────▼────────────────┐
              │   📰 News & Sentiment Agent ⭐  │  ← Tavily / DDG
              │   • Recent news highlights      │
              │   • Analyst sentiment           │
              │   • Upcoming catalysts          │
              └───────────────┬────────────────┘
                              │
              ┌───────────────▼────────────────┐
              │   📊 Report Generation Agent   │  ← ChatGroq LLM
              │   • Synthesizes all agents      │
              │   • Bull / Base / Bear cases    │
              │   • Investment recommendation   │
              └────────────────────────────────┘
```

---

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure API Keys
```bash
cp .env.example .env
# Edit .env and add your keys
```

**Keys needed:**
- `GROQ_API_KEY` — Get free at https://console.groq.com
- `TAVILY_API_KEY` — Optional, get at https://tavily.com (DuckDuckGo used as fallback)

---

## Usage

### CLI
```bash
python main.py Tesla
python main.py "Apple Inc"
python main.py NVIDIA
```

### Streamlit Web UI
```bash
streamlit run app.py
```

---

## Output Structure

The final report includes:
1. **Executive Summary** with Investment Rating + Price Target
2. **Company Overview**
3. **Financial Summary** (with metrics table)
4. **Growth Opportunities**
5. **Risk Analysis** (with severity matrix)
6. **News & Sentiment Analysis** ⭐ Bonus
7. **Investment Recommendation** (Bull / Base / Bear cases)

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Agent Orchestration | LangGraph |
| LLM | ChatGroq — LLaMA 3.3 70B Versatile |
| Primary Search | Tavily Search API |
| Fallback Search | DuckDuckGo (duckduckgo-search) |
| Web UI | Streamlit |
| Shared State | LangGraph TypedDict State |

---

## Bonus Features ⭐
- **News analysis** — Dedicated agent scans recent headlines
- **Sentiment analysis** — Analyst & retail sentiment scoring
- **Multi-source verification** — 3-4 search queries per agent, 15+ sources total
- **Fallback system** — DuckDuckGo auto-activates if Tavily fails
- **Streamlit UI** — Live agent status dashboard with download
