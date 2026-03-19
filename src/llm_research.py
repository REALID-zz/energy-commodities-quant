"""
LLM-powered research tools for energy & commodity markets.
Covers: sentiment extraction, named-entity recognition, report summarization,
and structured data extraction from unstructured text (news, filings, reports).

Designed to work with OpenAI-compatible APIs (GPT, local models, etc.).
"""

import json
import os
from dataclasses import dataclass, field

import pandas as pd


@dataclass
class LLMConfig:
    model: str = "gpt-4o"
    temperature: float = 0.1
    max_tokens: int = 2048
    api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    base_url: str = field(default_factory=lambda: os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"))


SENTIMENT_PROMPT = """You are an energy market analyst. Analyze the following text and return a JSON object with:
- "sentiment": float from -1.0 (very bearish) to 1.0 (very bullish)
- "confidence": float from 0.0 to 1.0
- "commodities_mentioned": list of commodity names (e.g. "WTI Crude", "Natural Gas")
- "key_drivers": list of max 3 key price drivers mentioned
- "supply_demand_impact": "supply_increase" | "supply_decrease" | "demand_increase" | "demand_decrease" | "neutral"

Text:
{text}

Return ONLY valid JSON, no other text."""


NER_PROMPT = """Extract all energy/commodity-related entities from this text. Return JSON with:
- "companies": list of company names
- "locations": list of geographic locations (countries, regions, ports, basins)
- "commodities": list of commodity names
- "infrastructure": list of infrastructure (pipelines, refineries, terminals, ports)
- "events": list of market events (sanctions, OPEC meetings, storms, outages)

Text:
{text}

Return ONLY valid JSON."""


REPORT_SUMMARY_PROMPT = """Summarize this energy/commodity market report for a portfolio manager. Format:
- "headline": one-sentence summary (max 20 words)
- "bull_case": list of max 3 bullish factors
- "bear_case": list of max 3 bearish factors
- "trade_ideas": list of max 2 actionable trade ideas
- "data_points": list of key numbers/statistics mentioned

Report:
{text}

Return ONLY valid JSON."""


DATA_EXTRACTION_PROMPT = """Extract structured data from this text about energy/commodity markets. Return JSON with:
- "prices": list of {{"commodity": str, "price": float, "unit": str, "date": str}}
- "volumes": list of {{"commodity": str, "volume": float, "unit": str, "context": str}}
- "forecasts": list of {{"source": str, "commodity": str, "forecast_price": float, "timeframe": str}}
- "inventory_changes": list of {{"commodity": str, "change": float, "unit": str, "period": str}}

Text:
{text}

Return ONLY valid JSON."""


def _call_llm(prompt: str, config: LLMConfig | None = None) -> dict:
    """Call LLM API and parse JSON response. Falls back to mock if no API key."""
    if config is None:
        config = LLMConfig()

    if not config.api_key:
        return _mock_response(prompt)

    try:
        import openai
        client = openai.OpenAI(api_key=config.api_key, base_url=config.base_url)
        response = client.chat.completions.create(
            model=config.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=config.temperature,
            max_tokens=config.max_tokens,
        )
        content = response.choices[0].message.content.strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[1].rsplit("```", 1)[0]
        return json.loads(content)
    except Exception as e:
        print(f"LLM call failed: {e}")
        return _mock_response(prompt)


def _mock_response(prompt: str) -> dict:
    """Return mock response for demo/testing without API access."""
    if "sentiment" in prompt.lower():
        return {
            "sentiment": 0.35,
            "confidence": 0.72,
            "commodities_mentioned": ["WTI Crude", "Brent Crude"],
            "key_drivers": ["OPEC production cuts", "China demand recovery", "US inventory draw"],
            "supply_demand_impact": "supply_decrease",
        }
    if "entities" in prompt.lower() or "extract all" in prompt.lower():
        return {
            "companies": ["Saudi Aramco", "ExxonMobil"],
            "locations": ["Cushing, OK", "Rotterdam", "Fujairah"],
            "commodities": ["WTI Crude", "Brent Crude", "RBOB Gasoline"],
            "infrastructure": ["Keystone Pipeline", "SPR"],
            "events": ["OPEC+ meeting", "Hurricane season"],
        }
    if "summarize" in prompt.lower():
        return {
            "headline": "Oil rallies on OPEC cuts despite demand concerns",
            "bull_case": ["OPEC production discipline", "Low US inventories", "China stimulus"],
            "bear_case": ["Global recession risk", "EV adoption", "US shale growth"],
            "trade_ideas": ["Long WTI Cal spread Q3/Q4", "Short nat gas summer strip"],
            "data_points": ["Brent $82.50/bbl", "US crude stocks -3.2M bbl", "OPEC output 27.1M bpd"],
        }
    return {
        "prices": [{"commodity": "WTI Crude", "price": 78.50, "unit": "USD/bbl", "date": "2025-12-01"}],
        "volumes": [{"commodity": "LNG", "volume": 12.5, "unit": "Mt", "context": "monthly exports"}],
        "forecasts": [{"source": "Goldman Sachs", "commodity": "Brent", "forecast_price": 85.0, "timeframe": "Q2 2026"}],
        "inventory_changes": [{"commodity": "Crude Oil", "change": -3.2, "unit": "million barrels", "period": "weekly"}],
    }


def analyze_sentiment(text: str, config: LLMConfig | None = None) -> dict:
    prompt = SENTIMENT_PROMPT.format(text=text)
    return _call_llm(prompt, config)


def extract_entities(text: str, config: LLMConfig | None = None) -> dict:
    prompt = NER_PROMPT.format(text=text)
    return _call_llm(prompt, config)


def summarize_report(text: str, config: LLMConfig | None = None) -> dict:
    prompt = REPORT_SUMMARY_PROMPT.format(text=text)
    return _call_llm(prompt, config)


def extract_structured_data(text: str, config: LLMConfig | None = None) -> dict:
    prompt = DATA_EXTRACTION_PROMPT.format(text=text)
    return _call_llm(prompt, config)


def batch_sentiment(texts: list[str], config: LLMConfig | None = None) -> pd.DataFrame:
    """Run sentiment analysis on a list of texts, return DataFrame."""
    results = []
    for i, text in enumerate(texts):
        result = analyze_sentiment(text, config)
        result["text_index"] = i
        result["text_preview"] = text[:100]
        results.append(result)
    return pd.DataFrame(results)
