"""LLM as a sentiment *sensor*, not a stock picker.

1. fetch_ticker_news(): per-company headlines from Google News RSS, with
   publish timestamps. "Fresh" = published after the last US market close,
   measured from the timestamp, not guessed by the LLM. Quote/price pages
   and duplicates are dropped.
2. score_sentiment(): one LLM call scores each company's fresh headlines
   (plus the general market news for market/sector mood) as numbers. The LLM
   is told it is a measuring instrument, not a forecaster.

Those numbers are inputs to the quant model's sentiment overlay
(fetchers/quant.py), which learns from real outcomes what they're worth.
"""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, time as dtime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import quote_plus
from zoneinfo import ZoneInfo

import feedparser

from config import GEMINI_API_KEY
from fetchers.analyzer import MODEL, _call_with_retries, _log_failure

NEWS_URL = "https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
MAX_HEADLINES = 5
_JUNK = re.compile(
    r"stock price|quote|price target history|stock forecast|price prediction|"
    r"should you buy|stock (?:chart|history)|dividend history|historical prices",
    re.IGNORECASE,
)


def last_close_utc(session_date):
    """16:00 New York time on session_date, as an aware UTC datetime."""
    ny = datetime.combine(session_date, dtime(16, 0), tzinfo=ZoneInfo("America/New_York"))
    return ny.astimezone(timezone.utc)


def _norm(title):
    title = title.rsplit(" - ", 1)[0]  # drop " - Publisher"
    return re.sub(r"[^a-z0-9 ]", "", title.lower()).strip()


def _fetch_one(ticker, name, since):
    try:
        feed = feedparser.parse(NEWS_URL.format(q=quote_plus(f'"{name}" stock when:3d')))
    except Exception:
        return ticker, []
    seen, out = set(), []
    for e in feed.entries:
        try:
            published = parsedate_to_datetime(e.get("published", ""))
        except (TypeError, ValueError):
            continue
        title = e.get("title", "")
        key = _norm(title)
        if published < since or not key or key in seen or _JUNK.search(title):
            continue
        seen.add(key)
        out.append(title.rsplit(" - ", 1)[0].strip())
    return ticker, out


def fetch_ticker_news(universe, since):
    """{ticker: [fresh headlines]} for every ticker with news since `since`.
    universe: {ticker: (company name, sector)}."""
    with ThreadPoolExecutor(max_workers=6) as ex:
        results = ex.map(lambda kv: _fetch_one(kv[0], kv[1][0], since), universe.items())
    return {t: heads for t, heads in results if heads}


SENTIMENT_PROMPT = """You are a news-sentiment measuring instrument for a quantitative model. You do NOT forecast prices or recommend trades. You only measure what the news says.

For each company below you get headlines published since yesterday's US market close. Score how positive or negative that news is for the company's stock, from -1.0 (clearly bad: guidance cut, failed trial, fraud probe, big miss) to +1.0 (clearly good: beat-and-raise, major contract, approval, buyout offer). 0 = neutral, mixed, or just commentary/opinion pieces.
"confidence" (0.0-1.0) = how material and unambiguous the news is. Opinion pieces, listicles ("3 stocks to buy"), and recaps of old moves are LOW (<0.3) even if their tone is strong. Hard corporate events are HIGH.

Also score overall US market mood and any sector with real news, from the general news. Sector keys are SPDR ETFs: XLK, XLF, XLE, XLV, XLI, XLY, XLP, XLU, XLRE, XLB, XLC.

COMPANY HEADLINES (since last close):
{company_news}

GENERAL MARKET NEWS:
{general_news}

Respond with ONLY a JSON object, no other text:
{{"market": {{"score": <float>, "confidence": <float>}},
  "sectors": {{"<ETF>": {{"score": <float>, "confidence": <float>}}}},
  "tickers": {{"<TICKER>": {{"score": <float>, "confidence": <float>}}}}}}
"""


def _clamp(x, lo, hi):
    try:
        return max(lo, min(hi, float(x)))
    except (TypeError, ValueError):
        return 0.0


def score_sentiment(general_articles, ticker_news):
    """-> {"model", "market", "sectors", "tickers": {t: {score, confidence,
    fresh_n}}} or None if the LLM call fails. Tickers with fresh news the
    LLM didn't score get score 0 (but keep their fresh_n count)."""
    if not GEMINI_API_KEY:
        return None
    company_news = "\n".join(
        f"{t}: " + " | ".join(h[:160] for h in heads[:MAX_HEADLINES])
        for t, heads in sorted(ticker_news.items())
    ) or "(none)"
    general = "\n".join(
        f"- {a.get('title', '')}: {(a.get('summary') or (a.get('text') or '')[:300]).strip()}"
        for a in general_articles
    )
    try:
        response = _call_with_retries(
            "score_sentiment",
            model=MODEL,
            reasoning_effort="medium",
            messages=[{"role": "user", "content": SENTIMENT_PROMPT.format(
                company_news=company_news[:40000], general_news=general[:20000])}],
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

    def clean(d):
        d = d if isinstance(d, dict) else {}
        return {"score": _clamp(d.get("score"), -1, 1), "confidence": _clamp(d.get("confidence"), 0, 1)}

    scored = {k.upper(): clean(v) for k, v in (data.get("tickers") or {}).items()}
    return {
        "model": response.model or MODEL,
        "market": clean(data.get("market")),
        "sectors": {k.upper(): clean(v) for k, v in (data.get("sectors") or {}).items()},
        "tickers": {
            t: {**scored.get(t, {"score": 0.0, "confidence": 0.0}), "fresh_n": len(heads)}
            for t, heads in ticker_news.items()
        },
    }
