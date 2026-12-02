"""LLM as a sentiment *sensor*, not a stock picker.

The model reads the morning's news and returns numeric scores — market,
sector and per-ticker sentiment, how confident it is, and whether the news
is fresh (since yesterday's close) or stale. Those numbers become inputs to
the quant model (fetchers/quant.py), which learns from real outcomes how
much each signal is actually worth.
"""

import json
import re

from config import GEMINI_API_KEY
from fetchers.analyzer import MODEL, _call_with_retries, _log_failure

SENTIMENT_PROMPT = """You are a news-sentiment scoring engine for a quantitative trading model. You do NOT make trades or predictions. You only measure what today's news says, as numbers.

Score sentiment as it affects each asset's price TODAY, on a scale from -1.0 (strongly negative) to +1.0 (strongly positive). 0 means neutral or no relevant news.

Rules:
- Only score a ticker if today's news is actually about it (or directly about its business: a supplier, competitor, regulator decision). Do NOT score tickers just because they are large or popular.
- "confidence" (0.0-1.0): how clear and material the news is. A rumor or vague commentary is low; an earnings beat, guidance cut, FDA decision or M&A deal is high.
- "fresh": true if the news broke after yesterday's US market close (so not yet in the closing price); false if it is old news being repeated.
- Sector keys are the SPDR ETFs: XLK, XLF, XLE, XLV, XLI, XLY, XLP, XLU, XLRE, XLB, XLC. Only include sectors with real news.
- Only use tickers from this list: {tickers}

TODAY'S NEWS:
{news}

ANALYST NOTES ON THE NEWS:
{analysis}

Respond with ONLY a JSON object, no other text:
{{"market": {{"score": <float>, "confidence": <float>}},
  "sectors": {{"<ETF>": {{"score": <float>, "confidence": <float>}}}},
  "tickers": {{"<TICKER>": {{"score": <float>, "confidence": <float>, "fresh": <true|false>}}}}}}
"""


def _clamp(x, lo, hi):
    try:
        return max(lo, min(hi, float(x)))
    except (TypeError, ValueError):
        return 0.0


def score_sentiment(articles, analysis_text, tickers):
    """Return {"market": {...}, "sectors": {...}, "tickers": {...}} with
    clamped numeric scores, or None if the call fails (the quant model then
    still records price features for the day, with sentiment marked missing).
    """
    if not GEMINI_API_KEY or not tickers:
        return None

    news = "\n".join(
        f"- {a.get('title', '')}: {(a.get('summary') or (a.get('text') or '')[:400]).strip()}"
        for a in articles
    )
    allowed = set(tickers)
    try:
        response = _call_with_retries(
            "score_sentiment",
            model=MODEL,
            reasoning_effort="medium",
            messages=[{"role": "user", "content": SENTIMENT_PROMPT.format(
                tickers=", ".join(sorted(allowed)),
                news=news[:30000],
                analysis=(analysis_text or "")[:20000],
            )}],
            max_tokens=16000,
        )
        raw = response.choices[0].message.content or ""
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        data = json.loads(match.group(0)) if match else None
        if not isinstance(data, dict):
            raise ValueError(f"no JSON in sentiment response: {raw[:200]!r}")
    except Exception as e:
        print(f"  Sentiment scoring failed: {e}")
        _log_failure("score_sentiment", e)
        return None

    def clean(d, with_fresh=False):
        d = d if isinstance(d, dict) else {}
        out = {"score": _clamp(d.get("score"), -1, 1), "confidence": _clamp(d.get("confidence"), 0, 1)}
        if with_fresh:
            out["fresh"] = bool(d.get("fresh"))
        return out

    return {
        "model": response.model or MODEL,
        "market": clean(data.get("market")),
        "sectors": {k.upper(): clean(v) for k, v in (data.get("sectors") or {}).items()},
        "tickers": {
            k.upper(): clean(v, with_fresh=True)
            for k, v in (data.get("tickers") or {}).items()
            if k.upper() in allowed
        },
    }
