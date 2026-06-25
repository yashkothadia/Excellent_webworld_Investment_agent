"""
Multi-Agent Investment Research Assistant
Built with LangGraph + ChatGroq + Tavily (DuckDuckGo fallback)
"""

import os
import json
import time
from datetime import datetime
from typing import TypedDict, Annotated, List, Optional
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.tools import DuckDuckGoSearchRun
from langgraph.graph import StateGraph, END

load_dotenv()

# ─────────────────────────────────────────────
#  LLM + Search Setup
# ─────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.3,
    api_key=GROQ_API_KEY,
)


def web_search(query: str, max_results: int = 5) -> str:
    """Tavily with DuckDuckGo fallback."""
    # Try Tavily first
    if TAVILY_API_KEY:
        try:
            tool = TavilySearchResults(max_results=max_results, tavily_api_key=TAVILY_API_KEY)
            results = tool.invoke(query)
            if results:
                snippets = [f"[{r.get('url','')}] {r.get('content','')}" for r in results]
                return "\n\n".join(snippets)
        except Exception as e:
            print(f"  ⚠ Tavily failed ({e}), falling back to DuckDuckGo…")

    # DuckDuckGo fallback
    try:
        ddg = DuckDuckGoSearchRun()
        result = ddg.run(query)
        return result or "No results found."
    except Exception as e:
        return f"Search unavailable: {e}"


# ─────────────────────────────────────────────
#  Shared State
# ─────────────────────────────────────────────
class InvestmentState(TypedDict):
    company: str
    market_research: str
    financial_analysis: str
    risk_assessment: str
    news_sentiment: str
    final_report: str
    search_sources: List[str]
    errors: List[str]
    current_step: str


# ─────────────────────────────────────────────
#  Helper: call LLM with retry
# ─────────────────────────────────────────────
def call_llm(messages: list, retries: int = 3) -> str:
    for attempt in range(retries):
        try:
            response = llm.invoke(messages)
            return response.content
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
            else:
                return f"LLM error after {retries} attempts: {e}"


# ─────────────────────────────────────────────
#  Agent 1 – Market Research
# ─────────────────────────────────────────────
def market_research_agent(state: InvestmentState) -> InvestmentState:
    company = state["company"]
    print(f"\n{'='*60}")
    print(f"🔍  MARKET RESEARCH AGENT → {company}")
    print("="*60)

    # Multi-source search
    queries = [
        f"{company} company overview business model 2024 2025",
        f"{company} market share industry position competitors",
        f"{company} industry trends sector analysis",
    ]

    raw_data, sources = [], []
    for q in queries:
        print(f"  Searching: {q[:60]}…")
        result = web_search(q, max_results=4)
        raw_data.append(f"Query: {q}\n{result}")
        # Extract URLs
        for line in result.split("\n"):
            if line.startswith("[http"):
                url = line.split("]")[0].lstrip("[")
                if url not in sources:
                    sources.append(url)

    combined = "\n\n---\n\n".join(raw_data)

    prompt = f"""You are a Market Research Analyst. Using the search data below, produce a structured Market Research Report for **{company}**.

SEARCH DATA:
{combined}

Write the report with these sections:
## Company Overview
(Business description, founding, headquarters, CEO, core products/services)

## Business Model
(How the company makes money, key revenue streams)

## Market Position & Competitive Landscape
(Market share, main competitors, competitive advantages)

## Industry Trends
(Key sector trends affecting {company}, industry growth outlook)

## Recent Developments
(Notable news, product launches, partnerships in 2024-2025)

Be factual, concise, and cite specific data points where available."""

    analysis = call_llm([
        SystemMessage(content="You are an expert market research analyst providing investment-grade research."),
        HumanMessage(content=prompt),
    ])

    state["market_research"] = analysis
    state["search_sources"].extend(sources[:10])
    state["current_step"] = "market_research_done"
    print("  ✅ Market research complete.")
    return state


# ─────────────────────────────────────────────
#  Agent 2 – Financial Analysis
# ─────────────────────────────────────────────
def financial_analysis_agent(state: InvestmentState) -> InvestmentState:
    company = state["company"]
    print(f"\n{'='*60}")
    print(f"💹  FINANCIAL ANALYSIS AGENT → {company}")
    print("="*60)

    queries = [
        f"{company} revenue profit earnings 2023 2024 annual results",
        f"{company} EPS P/E ratio valuation stock price market cap 2025",
        f"{company} balance sheet debt cash flow financial health",
        f"{company} revenue growth forecast analyst targets 2025",
    ]

    raw_data, sources = [], []
    for q in queries:
        print(f"  Searching: {q[:60]}…")
        result = web_search(q, max_results=4)
        raw_data.append(f"Query: {q}\n{result}")
        for line in result.split("\n"):
            if line.startswith("[http"):
                url = line.split("]")[0].lstrip("[")
                if url not in sources:
                    sources.append(url)

    combined = "\n\n---\n\n".join(raw_data)

    prompt = f"""You are a Financial Analyst. Using the search data below, produce a detailed Financial Analysis for **{company}**.

SEARCH DATA:
{combined}

Write the analysis with these sections:
## Revenue & Profitability
(Annual revenue, YoY growth, gross margin, operating margin, net income)

## Key Financial Metrics
(EPS, P/E ratio, P/S ratio, EV/EBITDA, market capitalization)

## Balance Sheet Strength
(Cash & equivalents, total debt, debt-to-equity, current ratio)

## Cash Flow Analysis
(Operating cash flow, free cash flow, capital expenditure)

## Valuation Assessment
(Current valuation vs peers, historical multiples, analyst price targets)

## Growth Trajectory
(Revenue CAGR, earnings growth forecast, segment performance)

Include specific numbers. If exact figures aren't available, provide ranges or estimates with clear labeling."""

    analysis = call_llm([
        SystemMessage(content="You are an expert financial analyst providing institutional-grade financial research."),
        HumanMessage(content=prompt),
    ])

    state["financial_analysis"] = analysis
    state["search_sources"].extend(sources[:10])
    state["current_step"] = "financial_analysis_done"
    print("  ✅ Financial analysis complete.")
    return state


# ─────────────────────────────────────────────
#  Agent 3 – Risk Assessment
# ─────────────────────────────────────────────
def risk_assessment_agent(state: InvestmentState) -> InvestmentState:
    company = state["company"]
    print(f"\n{'='*60}")
    print(f"⚠️   RISK ASSESSMENT AGENT → {company}")
    print("="*60)

    queries = [
        f"{company} risks challenges problems 2024 2025",
        f"{company} regulatory legal issues investigations",
        f"{company} competition threats market risks",
        f"{company} supply chain geopolitical macroeconomic risks",
    ]

    raw_data, sources = [], []
    for q in queries:
        print(f"  Searching: {q[:60]}…")
        result = web_search(q, max_results=4)
        raw_data.append(f"Query: {q}\n{result}")
        for line in result.split("\n"):
            if line.startswith("[http"):
                url = line.split("]")[0].lstrip("[")
                if url not in sources:
                    sources.append(url)

    combined = "\n\n---\n\n".join(raw_data)
    market_ctx = state.get("market_research", "")[:800]
    financial_ctx = state.get("financial_analysis", "")[:800]

    prompt = f"""You are a Risk Assessment Specialist. Using the search data and prior agent outputs, produce a Risk Assessment for **{company}**.

SEARCH DATA:
{combined}

MARKET CONTEXT (summary):
{market_ctx}

FINANCIAL CONTEXT (summary):
{financial_ctx}

Write the assessment with these sections:
## Business & Operational Risks
(Execution risk, management, supply chain, operational dependencies)

## Financial Risks
(Debt levels, liquidity, valuation risk, earnings volatility)

## Market & Competitive Risks
(Competitive pressure, market saturation, pricing power erosion)

## Regulatory & Legal Risks
(Pending investigations, regulatory changes, compliance costs)

## Macroeconomic & Geopolitical Risks
(Interest rates, currency, trade policy, recession sensitivity)

## ESG Risks
(Environmental, governance, social controversies)

## Risk Matrix Summary
(Rate each category: High / Medium / Low with brief justification)"""

    analysis = call_llm([
        SystemMessage(content="You are an expert risk analyst providing institutional-grade risk assessments."),
        HumanMessage(content=prompt),
    ])

    state["risk_assessment"] = analysis
    state["search_sources"].extend(sources[:10])
    state["current_step"] = "risk_assessment_done"
    print("  ✅ Risk assessment complete.")
    return state


# ─────────────────────────────────────────────
#  Agent 4 – News & Sentiment (Bonus)
# ─────────────────────────────────────────────
def news_sentiment_agent(state: InvestmentState) -> InvestmentState:
    company = state["company"]
    print(f"\n{'='*60}")
    print(f"📰  NEWS & SENTIMENT AGENT → {company}")
    print("="*60)

    queries = [
        f"{company} latest news June 2025",
        f"{company} investor sentiment analyst opinion buy sell hold",
        f"{company} stock performance recent months 2025",
    ]

    raw_data, sources = [], []
    for q in queries:
        print(f"  Searching: {q[:60]}…")
        result = web_search(q, max_results=4)
        raw_data.append(f"Query: {q}\n{result}")
        for line in result.split("\n"):
            if line.startswith("[http"):
                url = line.split("]")[0].lstrip("[")
                if url not in sources:
                    sources.append(url)

    combined = "\n\n---\n\n".join(raw_data)

    prompt = f"""You are a News and Sentiment Analyst. Analyze recent news and market sentiment for **{company}**.

SEARCH DATA:
{combined}

Write the analysis with these sections:
## Recent News Highlights
(Top 5-7 most significant recent news stories with brief summaries)

## Media Sentiment Analysis
(Overall tone: Positive / Neutral / Negative — with reasoning)

## Analyst Community Sentiment
(Consensus rating, % Buy/Hold/Sell, average price target if available)

## Social & Retail Investor Sentiment
(General retail/social media perception if data available)

## Catalysts & Upcoming Events
(Earnings dates, product launches, regulatory decisions, conferences)

## Sentiment Score
(Rate overall sentiment: Bullish / Neutral / Bearish with justification)"""

    analysis = call_llm([
        SystemMessage(content="You are an expert news and sentiment analyst for equity research."),
        HumanMessage(content=prompt),
    ])

    state["news_sentiment"] = analysis
    state["search_sources"].extend(sources[:10])
    state["current_step"] = "news_sentiment_done"
    print("  ✅ News & sentiment analysis complete.")
    return state


# ─────────────────────────────────────────────
#  Agent 5 – Report Generation
# ─────────────────────────────────────────────
def report_generation_agent(state: InvestmentState) -> InvestmentState:
    company = state["company"]
    print(f"\n{'='*60}")
    print(f"📊  REPORT GENERATION AGENT → {company}")
    print("="*60)

    sources_list = "\n".join([f"  • {s}" for s in list(dict.fromkeys(state["search_sources"]))[:15]])
    date_str = datetime.now().strftime("%B %d, %Y")

    prompt = f"""You are a Senior Investment Analyst. Synthesize all research below into a professional Investment Research Report for **{company}**.

━━━━━━━━━━━━━━━━━━━━━━
MARKET RESEARCH:
{state['market_research']}

━━━━━━━━━━━━━━━━━━━━━━
FINANCIAL ANALYSIS:
{state['financial_analysis']}

━━━━━━━━━━━━━━━━━━━━━━
RISK ASSESSMENT:
{state['risk_assessment']}

━━━━━━━━━━━━━━━━━━━━━━
NEWS & SENTIMENT:
{state['news_sentiment']}

━━━━━━━━━━━━━━━━━━━━━━

Produce a comprehensive, investment-grade report using EXACTLY this structure:

# {company.upper()} — INVESTMENT RESEARCH REPORT
**Date:** {date_str}  |  **Prepared by:** Multi-Agent AI Research System  |  **Report Type:** Equity Analysis

---

## EXECUTIVE SUMMARY
(3-4 sentences: what {company} does, current situation, and your investment stance)

**Investment Rating:** [STRONG BUY / BUY / HOLD / SELL / STRONG SELL]
**12-Month Price Target:** [Estimate with reasoning]
**Risk Level:** [Low / Medium / High / Very High]

---

## 1. COMPANY OVERVIEW
(Comprehensive business description synthesized from market research)

---

## 2. FINANCIAL SUMMARY
(Key financial metrics, revenue, profitability, balance sheet highlights — use tables where helpful)

| Metric | Value | YoY Change |
|--------|-------|------------|
| Revenue | ... | ... |
| Net Income | ... | ... |
| EPS | ... | ... |
| Market Cap | ... | ... |
| P/E Ratio | ... | ... |

---

## 3. GROWTH OPPORTUNITIES
(Detailed growth drivers, expansion opportunities, new markets, products, technologies)

---

## 4. RISK ANALYSIS
(Comprehensive risks with severity ratings — synthesize from risk assessment)

---

## 5. NEWS & SENTIMENT ANALYSIS ⭐ BONUS
(Recent developments and market sentiment)

---

## 6. INVESTMENT RECOMMENDATION
(Detailed investment thesis — bull case, base case, bear case)

### Bull Case 🟢
(Best scenario with catalysts)

### Base Case 🟡
(Most likely scenario)

### Bear Case 🔴
(Downside scenario with risks)

### Final Verdict
(Clear, actionable recommendation with rationale)

---

## DISCLAIMER
*This report is generated by an AI research system for informational purposes only and does not constitute financial advice. Past performance is not indicative of future results. Always consult a qualified financial advisor before making investment decisions.*

---
*Sources: {len(state['search_sources'])} web sources consulted | Report generated: {date_str}*"""

    report = call_llm([
        SystemMessage(content="You are a senior equity research analyst at a top-tier investment bank. Produce clear, structured, professional investment reports."),
        HumanMessage(content=prompt),
    ])

    state["final_report"] = report
    state["current_step"] = "complete"
    print("  ✅ Final report generated.")
    return state


# ─────────────────────────────────────────────
#  Build LangGraph
# ─────────────────────────────────────────────
def build_graph() -> StateGraph:
    graph = StateGraph(InvestmentState)

    # Add nodes
    graph.add_node("market_research",    market_research_agent)
    graph.add_node("financial_analysis", financial_analysis_agent)
    graph.add_node("risk_assessment",    risk_assessment_agent)
    graph.add_node("news_sentiment",     news_sentiment_agent)
    graph.add_node("report_generation",  report_generation_agent)

    # Sequential flow
    graph.set_entry_point("market_research")
    graph.add_edge("market_research",    "financial_analysis")
    graph.add_edge("financial_analysis", "risk_assessment")
    graph.add_edge("risk_assessment",    "news_sentiment")
    graph.add_edge("news_sentiment",     "report_generation")
    graph.add_edge("report_generation",  END)

    return graph.compile()


# ─────────────────────────────────────────────
#  Main Runner
# ─────────────────────────────────────────────
def run_investment_research(company: str) -> dict:
    print(f"\n{'#'*60}")
    print(f"  MULTI-AGENT INVESTMENT RESEARCH SYSTEM")
    print(f"  Company: {company}")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'#'*60}")

    # Validate keys
    if not GROQ_API_KEY:
        print("⚠ WARNING: GROQ_API_KEY not set in environment.")
    if not TAVILY_API_KEY:
        print("ℹ  TAVILY_API_KEY not set — using DuckDuckGo for all searches.")

    initial_state: InvestmentState = {
        "company": company,
        "market_research": "",
        "financial_analysis": "",
        "risk_assessment": "",
        "news_sentiment": "",
        "final_report": "",
        "search_sources": [],
        "errors": [],
        "current_step": "starting",
    }

    app = build_graph()
    final_state = app.invoke(initial_state)

    print(f"\n{'#'*60}")
    print(f"  RESEARCH COMPLETE — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'#'*60}\n")

    return final_state


if __name__ == "__main__":
    import sys
    company = sys.argv[1] if len(sys.argv) > 1 else "Tesla"
    result = run_investment_research(company)

    # Save report
    report_path = f"reports/{company.replace(' ', '_')}_report.md"
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w") as f:
        f.write(result["final_report"])
    print(f"📄 Report saved to: {report_path}")
    print("\n" + "="*60)
    print(result["final_report"][:3000] + "\n… [truncated — see full report file]")
