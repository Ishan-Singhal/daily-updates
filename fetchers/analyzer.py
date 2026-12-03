"""AI-powered market insight analyzer using Gemini 3.8 Flash (free tier)."""

import json
import os
import re
import time
from datetime import datetime

from openai import OpenAI
from config import GEMINI_API_KEY
from fetchers.memory import DATA_DIR, get_learning_context, save_predictions

MODEL = "gemini-3.8-flash"
# Tried once more if MODEL still fails after all retries (e.g. 503 "high
# demand" or a free-tier 429 quota, which are per-model).
FALLBACK_MODEL = "gemini-3.6-flash"
# A second, different model checks MODEL's trade ideas before they're saved
# and can veto (downgrade to Watch) weak ones. Vetoed calls are still
# shadow-graded so the scorecard shows whether the vetoes actually help.
# Splitting the work across two models also splits the free-tier quota
# (each model has its own 5/min, 20/day).
REVIEWER_MODEL = "gemini-3.6-flash"
RETRY_ATTEMPTS = 3
RETRY_BACKOFF_SECONDS = 15  # doubles each attempt: 15s, 30s — 503 "high demand" spikes outlast a 5s wait
FAILURE_LOG = os.path.join(DATA_DIR, "generation_failures.log")

_client = None


def _get_client():
    global _client
    if _client is None:
        _client = OpenAI(
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key=GEMINI_API_KEY,
            # Without these a hung call waits 600s and the SDK silently
            # retries twice more on top of our own retry loop.
            timeout=180,
            max_retries=0,
        )
    return _client


def _log_failure(step, error):
    """Persist AI-call failures so silent outages (e.g. a dead GEMINI_API_KEY)
    are visible after the fact, not just lost in a print() nobody reads."""
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(FAILURE_LOG, "a") as f:
        f.write(f"{datetime.now().isoformat()}  [{step}]  {error}\n")


def _call_with_retries(step, fallback=FALLBACK_MODEL, **kwargs):
    """Call the AI with retries on transient failures, then once on the
    fallback model. Raises the last exception if every attempt fails."""
    try:
        return _call_model_with_retries(step, **kwargs)
    except Exception as e:
        if not fallback or kwargs.get("model") == fallback:
            raise
        print(f"  [{step}] {kwargs.get('model')} failed ({e}); falling back to {fallback}")
        return _call_model_with_retries(f"{step}:fallback", **{**kwargs, "model": fallback})


def _call_model_with_retries(step, **kwargs):
    client = _get_client()
    last_error = None
    for attempt in range(1, RETRY_ATTEMPTS + 1):
        try:
            response = client.chat.completions.create(**kwargs)
            if response.choices[0].finish_reason == "length":
                # Response got cut off mid-output (e.g. max_tokens too small
                # for this model's reasoning-token overhead) — visible but
                # not treated as a hard failure, since partial output may
                # still parse fine.
                msg = f"response truncated (finish_reason=length, max_tokens={kwargs.get('max_tokens')})"
                print(f"  [{step}] warning: {msg}")
                _log_failure(step, msg)
            return response
        except Exception as e:
            last_error = e
            print(f"  [{step}] attempt {attempt}/{RETRY_ATTEMPTS} failed: {e}")
            if "PerDay" in str(e):
                break  # daily quota is gone; retrying just burns time
            if attempt < RETRY_ATTEMPTS:
                time.sleep(RETRY_BACKOFF_SECONDS * 2 ** (attempt - 1))
    _log_failure(step, last_error)
    raise last_error


ANALYSIS_PROMPT = """You are a world-class market strategist at a top hedge fund, writing the morning intelligence brief that portfolio managers read before the opening bell.

{learning_context}

For EACH news item below, provide deep analysis in this exact format:

**[HEADLINE]**
WHAT: [1-2 sentences - the actual substance. Not "JPMorgan said something about rates" but "JPMorgan's chief economist warned the Fed may not cut rates until Q1 2027 due to sticky services inflation at 4.2%"]
WHY IT MATTERS: [2-3 sentences - the second and third order effects. Connect the dots between this news and specific market mechanics. Example: "This kills the rate-cut narrative that's been supporting tech multiples at 28x forward earnings. If the 10Y reprices to 4.5%, the fair value on QQQ drops ~8%"]
TRADE SIGNAL: [Bullish/Bearish/Neutral] for [specific sectors, stocks, or asset classes]
CONFIDENCE: [High/Medium/Low] - [why this confidence level — is this priced in already? Is there ambiguity?]
WATCH: [1-3 specific ticker symbols to monitor today because of this news]

---

Rules:
- Be SPECIFIC. Not "tech stocks may fall" but "NVDA and AMD face 5-8% downside risk if 10Y breaks 4.5%"
- Explain the MECHANISM. Why does this news cause that price action? What's the transmission channel?
- Flag if the news is ALREADY PRICED IN. A headline from 2 days ago reprinted today has zero alpha.
- If two headlines are about the same event, consolidate them into one deeper analysis.
- Skip irrelevant noise (local news, human interest stories, entertainment).

Here are the news items to analyze:

{articles}
"""

WATCHLIST_PROMPT = """You are the head of trading at a top fund. Based on ALL of today's intelligence below, generate the morning action plan.

{learning_context}

Format your response EXACTLY like this:

TOP PLAYS TODAY:
1. [TICKER] - [Buy/Sell/Short/Watch] at $[entry] - expected move [+/-X.X]% by close (target $[price], stop $[price]) - [2 sentences: the specific catalyst driving this trade today and why it isn't already priced in]
2. [TICKER] - [action] at $[entry] - expected move [+/-X.X]% by close (target $[price], stop $[price]) - [reasoning]
3. [TICKER] - [action] at $[entry] - expected move [+/-X.X]% by close (target $[price], stop $[price]) - [reasoning]
4. [TICKER] - [action] at $[entry] - expected move [+/-X.X]% by close (target $[price], stop $[price]) - [reasoning]
5. [TICKER] - [action] at $[entry] - expected move [+/-X.X]% by close (target $[price], stop $[price]) - [reasoning]

SECTOR ROTATION PLAYS:
  OVERWEIGHT: [2-3 sectors] - [specific reason tied to today's news/data]
  UNDERWEIGHT: [1-2 sectors] - [specific reason]

RISK LEVEL TODAY: [Low/Medium/High/Extreme]
KEY RISK: [The single biggest thing that could blow up today's thesis — be specific]

CONTRARIAN TAKE: [One non-consensus view worth considering — what is the market getting wrong today?]

Rules:
- Every trade idea needs a SPECIFIC CATALYST happening TODAY, not "long-term growth story"
- Use REAL prices: only pick tickers that appear in the LIVE PRICE TABLE, and use its "last" price as the entry. Never quote a price from memory.
- Size the expected move to the stock: the table's ATR% is its typical full-day range. An expected move bigger than about half its ATR% needs an exceptional catalyst. Put the stop roughly half an ATR% against you, and the target at entry x (1 + expected move).
- Use the table's context: a big pre-market gap means the news is already partly priced in; a stock far above its 20-day average or at its 52-week high has less room on good news.
- If your track record shows you've been wrong on a sector/ticker, acknowledge it and adjust
- Don't just chase momentum — identify where the market is mispricing the news

How you are graded (calibrate to this):
- Each Buy/Short and each OVERWEIGHT/UNDERWEIGHT sector is scored on TODAY's regular session: open price to close price. Moves within ±0.1% are ignored.
- Stocks close above their open on slightly more than half of sessions, so a Short needs a stronger, more specific catalyst than a Buy. Do not lean bearish just because headlines sound negative — bad news that is already known before the open is usually priced in at the open.
- "Watch" is never scored. When you have no real edge on a name, mark it Watch rather than forcing a direction. Fewer, higher-conviction directional calls beat five coin flips.
- Only list a sector under OVERWEIGHT/UNDERWEIGHT if you'd actually bet on its ETF today.

Here is today's complete market intelligence:
{context}
"""


REVIEW_PROMPT = """You are the risk manager supervising a junior trader's morning plan. You did not write this plan. Your job is to VETO calls that are likely to lose, not to rubber-stamp them.

{learning_context}

Each directional call is scored on TODAY's session only: open price to close price, moves within ±0.1% ignored. Stocks close above their open on slightly more than half of sessions.

VETO a call if ANY of these is true:
- Its catalyst does not actually appear in today's market intelligence below (invented or stale news).
- The catalyst was already public before the open, so it is likely priced in by the opening price.
- It repeats a ticker/sector/direction the track record shows has been losing, without a new reason.
- It is a Short/Bearish call without a specific, fresh negative catalyst (vague macro worry is not enough).
- The stated entry price is clearly inconsistent with the prices in the intelligence.
Otherwise KEEP it. Do not veto just to be cautious; an all-veto plan is useless.

THE PLAN:
{plan}

THE DIRECTIONAL CALLS TO JUDGE:
{calls}

TODAY'S MARKET INTELLIGENCE:
{context}

Respond with ONLY a JSON object, no other text:
{{"verdicts": [{{"id": "<id from the list>", "verdict": "keep" or "veto", "reason": "<one short sentence>"}}], "summary": "<one or two sentences on the plan's biggest weakness>"}}
"""


def analyze_news(articles):
    """Send articles to Gemini 3.8 Flash for deep market impact analysis."""
    if not GEMINI_API_KEY:
        return _fallback_analysis(articles)

    learning = get_learning_context()

    # Build article summaries for the prompt
    article_text = ""
    for i, a in enumerate(articles, 1):
        content = a.get("summary") or (a.get("text") or "")[:800]
        article_text += f"\n{i}. {a['title']}\n{content}\n"

    try:
        response = _call_with_retries(
            "analyze_news",
            model=MODEL,
            reasoning_effort="high",
            messages=[
                {"role": "user", "content": ANALYSIS_PROMPT.format(
                    articles=article_text,
                    learning_context=learning,
                )},
            ],
            max_tokens=36000,
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"  AI analysis failed after retries ({e}), using fallback")
        return _fallback_analysis(articles)


def generate_ai_watchlist(news_context, prices=None):
    """Generate AI-powered actionable watchlist and save predictions for grading."""
    if not GEMINI_API_KEY:
        return ""

    learning = get_learning_context()

    try:
        response = _call_with_retries(
            "generate_ai_watchlist",
            model=MODEL,
            reasoning_effort="high",
            messages=[
                {"role": "user", "content": WATCHLIST_PROMPT.format(
                    context=news_context,
                    learning_context=learning,
                )},
            ],
            max_tokens=30000,
        )
        watchlist_text = response.choices[0].message.content

        # Extract predictions, let the supervisor model veto weak ones, and
        # save them for grading.
        predictions = _extract_predictions(watchlist_text, prices or {})
        review_text = _review_predictions(predictions, watchlist_text, news_context, learning)
        if predictions["trade_ideas"] or predictions["sector_calls"] or predictions.get("vetoed_sector_calls"):
            save_predictions(predictions)

        return watchlist_text + review_text
    except Exception as e:
        print(f"  AI watchlist generation failed after retries: {e}")
        return (
            "⚠️ AI ACTION PLAN GENERATION FAILED — no new trade ideas were "
            f"recorded today.\nError: {e}\nCheck GEMINI_API_KEY and Gemini API status; "
            f"see {FAILURE_LOG} for the full history."
        )


def _review_predictions(predictions, watchlist_text, news_context, learning):
    """Have REVIEWER_MODEL veto weak directional calls in place: vetoed
    trades become Watch (keeping original_direction), vetoed sector calls
    move to vetoed_sector_calls. Fails open — if the review can't run, every
    call is kept. Returns a text section for the brief."""
    calls = {}
    for i, idea in enumerate(predictions["trade_ideas"], 1):
        if idea["direction"].lower() != "watch":
            calls[f"T{i}"] = ("trade", idea, f"{idea['ticker']} {idea['direction']}: {idea['raw']}")
    for i, call in enumerate(predictions["sector_calls"], 1):
        calls[f"S{i}"] = ("sector", call, f"{call['sector']} ({call['etf']}) {call['direction']}")
    if not calls:
        return ""

    call_list = "\n".join(f"{cid}. {desc}" for cid, (_, _, desc) in calls.items())
    try:
        response = _call_with_retries(
            "review_watchlist",
            fallback=MODEL,
            model=REVIEWER_MODEL,
            reasoning_effort="high",
            messages=[{"role": "user", "content": REVIEW_PROMPT.format(
                learning_context=learning,
                plan=watchlist_text,
                calls=call_list,
                context=news_context,
            )}],
            max_tokens=20000,
        )
        raw = response.choices[0].message.content or ""
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        review = json.loads(match.group(0)) if match else None
        if not isinstance(review, dict):
            raise ValueError(f"reviewer returned no JSON: {raw[:200]!r}")
    except Exception as e:
        print(f"  Supervisor review failed, keeping all calls: {e}")
        _log_failure("review_watchlist", e)
        return f"\n\n\U0001F6E1\uFE0F SUPERVISOR REVIEW: unavailable today ({type(e).__name__}); all calls kept."

    predictions["reviewed_by"] = response.model or REVIEWER_MODEL
    lines = [f"\n\n\U0001F6E1\uFE0F SUPERVISOR REVIEW ({predictions['reviewed_by']})"]
    vetoed_sectors = []
    for v in review.get("verdicts", []):
        entry = calls.get(str(v.get("id", "")).strip())
        if not entry or str(v.get("verdict", "")).lower() != "veto":
            continue
        kind, item, desc = entry
        reason = str(v.get("reason", "")).strip()
        item["review_note"] = reason
        if kind == "trade":
            item["original_direction"] = item["direction"]
            item["direction"] = "Watch"
            lines.append(f"  \u274C VETOED {item['ticker']} {item['original_direction']}: {reason}")
        else:
            vetoed_sectors.append(item)
            lines.append(f"  \u274C VETOED {item['sector']} {item['direction']}: {reason}")
    predictions["sector_calls"] = [c for c in predictions["sector_calls"] if c not in vetoed_sectors]
    predictions["vetoed_sector_calls"] = vetoed_sectors
    print(f"  Supervisor vetoed {len(lines) - 1} of {len(calls)} call(s)")
    if len(lines) == 1:
        lines.append("  All calls approved.")
    if review.get("summary"):
        lines.append(f"  Note: {review['summary']}")
    return "\n".join(lines)


def _extract_predictions(watchlist_text, prices=None):
    """Parse the AI's watchlist output into structured predictions."""
    prices = prices or {}
    predictions = {
        "trade_ideas": [],
        "sector_calls": [],
    }

    sector_etf_map = {
        "energy": "XLE", "tech": "XLK", "technology": "XLK",
        "financials": "XLF", "healthcare": "XLV",
        "consumer disc": "XLY", "consumer discretionary": "XLY",
        "consumer staples": "XLP", "industrials": "XLI",
        "utilities": "XLU", "real estate": "XLRE", "materials": "XLB",
        "communication": "XLC", "communications": "XLC",
    }

    lines = watchlist_text.split("\n")
    current_sector_direction = None  # Track OVERWEIGHT vs UNDERWEIGHT context
    # Longest names first so "consumer discretionary" wins over "consumer disc";
    # word boundaries so "tech" doesn't match "fintech"/"biotech".
    sector_patterns = [
        (sector, etf, re.compile(rf"\b{re.escape(sector)}\b"))
        for sector, etf in sorted(sector_etf_map.items(), key=lambda kv: -len(kv[0]))
    ]
    seen_etfs = set()

    for line in lines:
        line = line.strip()

        # Parse trade ideas: "1. TICKER - Buy/Sell/Short/Watch ..."
        trade_match = re.match(
            r'^\d+\.\s*\*?\*?([A-Z]{1,5})\*?\*?\s*[-–]\s*(Buy|Sell|Short|Watch|Long)',
            line, re.IGNORECASE
        )
        if trade_match:
            ticker = trade_match.group(1)
            direction = trade_match.group(2)
            idea = {"ticker": ticker, "direction": direction, "raw": line}
            move = re.search(r"expected move\D{0,5}?([+\-−]?\d+(?:\.\d+)?)\s*%", line, re.IGNORECASE)
            if move:
                idea["expected_move_pct"] = float(move.group(1).replace("−", "-"))
            entry = re.search(r"\bat\s*~?\$\s?([\d,]+(?:\.\d+)?)", line)
            if entry:
                idea["stated_entry"] = float(entry.group(1).replace(",", ""))
            if ticker in prices:
                # The real price when the call was made — lets us check the
                # model isn't inventing entry levels.
                idea["price_at_call"] = round(prices[ticker], 2)
            predictions["trade_ideas"].append(idea)

        # Track which section we're in (OVERWEIGHT or UNDERWEIGHT)
        if "OVERWEIGHT" in line.upper() and "UNDER" not in line.upper():
            current_sector_direction = "Bullish"
        elif "UNDERWEIGHT" in line.upper() or "AVOID" in line.upper():
            current_sector_direction = "Bearish"
        elif line.startswith("#") or "RISK LEVEL" in line.upper() or "CONTRARIAN" in line.upper():
            current_sector_direction = None

        # Parse sector mentions within OVERWEIGHT/UNDERWEIGHT context
        if current_sector_direction:
            # Only look at the sector list, not the reasoning after it —
            # otherwise "OVERWEIGHT: Utilities - surging energy demand"
            # also records a bogus Energy call.
            head = re.sub(r"^[\s*#•\-]*(OVER|UNDER)WEIGHT\**\s*:?\**", "", line, flags=re.IGNORECASE)
            head = re.split(r"\s[-–—]\s|:", head.lstrip(" *•-"), maxsplit=1)[0].lower()
            for sector, etf, pattern in sector_patterns:
                if etf in seen_etfs or not pattern.search(head):
                    continue
                seen_etfs.add(etf)
                predictions["sector_calls"].append({
                    "sector": sector.title(),
                    "etf": etf,
                    "direction": current_sector_direction,
                })

    return predictions


def _fallback_analysis(articles):
    """Keyword-based analysis when AI is unavailable."""
    lines = []
    for a in articles:
        title = a.get("title", "")
        text = (a.get("text") or a.get("summary") or "").lower()
        combined = (title + " " + text).lower()

        sentiment = "Neutral"
        bullish = ["surge", "soar", "rally", "beat", "upgrade", "buy", "growth", "record high", "deal"]
        bearish = ["crash", "plunge", "downgrade", "sell", "layoff", "miss", "warning", "cut", "tariff"]

        bull_count = sum(1 for w in bullish if w in combined)
        bear_count = sum(1 for w in bearish if w in combined)
        if bull_count > bear_count:
            sentiment = "Bullish"
        elif bear_count > bull_count:
            sentiment = "Bearish"

        sectors = []
        sector_map = {
            "tech": ["tech", "ai", "software", "chip", "semiconductor", "nvidia", "apple", "google"],
            "finance": ["bank", "fed", "rate", "jpmorgan", "goldman", "treasury", "yield"],
            "energy": ["oil", "gas", "opec", "crude", "energy"],
            "healthcare": ["pharma", "drug", "fda", "biotech"],
            "crypto": ["bitcoin", "crypto", "ethereum"],
            "defense": ["military", "defense", "war", "strike"],
        }
        for sector, keywords in sector_map.items():
            if any(kw in combined for kw in keywords):
                sectors.append(sector)

        sector_str = ", ".join(sectors) if sectors else "broad market"
        lines.append(f"  {title}")
        lines.append(f"    Signal: {sentiment} | Sectors: {sector_str}")
        lines.append("")

    return "\n".join(lines)
