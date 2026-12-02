"""
Daily Updates Agent (v2 - Learning Edition)
Powered by Gemini 3.8 Flash (free tier)

Features:
- AI-analyzed news with deep market impact analysis
- Actionable trade ideas with entry levels
- Learns from yesterday's mistakes via prediction grading
- Futures, crypto, sector rotation, earnings, weather
"""

import sys
import io
import json
import os
from datetime import datetime

# Fix Windows console encoding for emoji/unicode
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from fetchers.market import format_market_section
from fetchers.premarket import format_premarket_section
from fetchers.weather import format_weather_section
from fetchers.news import collect_all_news
from fetchers.tech_news import get_all_market_news
from fetchers.events import format_events_section
from fetchers.watchlist import format_watchlist_section
from fetchers.analyzer import analyze_news, generate_ai_watchlist
from fetchers.quotes import build_price_table, tickers_from_analysis
from fetchers.sentiment import score_sentiment
from fetchers.quant import run_quant
from fetchers.memory import format_grading_section
from fetchers.sender import send_daily_brief
from fetchers.dashboard import build_dashboard


def fetch_section(fn, fallback_label):
    """Safely fetch a section, returning error string on failure."""
    try:
        return fn()
    except Exception as e:
        return f"{fallback_label}\n  Error: {e}"


def build_full_report():
    """Build the complete AI-analyzed daily brief with learning feedback."""
    now = datetime.now()

    sections = [
        f"{'='*50}",
        f"  DAILY MARKET BRIEF - {now.strftime('%A, %B %d, %Y %I:%M %p')}",
        f"  Powered by Gemini 3.8 Flash",
        f"{'='*50}",
    ]

    # === SECTION 0: Grade yesterday's predictions ===
    print("  Grading yesterday's predictions...")
    grading = fetch_section(format_grading_section, "SCORECARD")
    if grading and grading.strip():
        sections.append("")
        sections.append(grading)

    # === SECTION 1: Market Data ===
    print("  Fetching futures & overnight data...")
    premarket = fetch_section(format_premarket_section, "FUTURES & OVERNIGHT")
    sections.append("")
    sections.append(premarket)

    print("  Fetching market indices...")
    market = fetch_section(format_market_section, "MARKETS")
    sections.append("")
    sections.append(market)

    print("  Fetching quantitative signals...")
    quant_watchlist = fetch_section(format_watchlist_section, "WATCHLIST")
    sections.append("")
    sections.append(quant_watchlist)

    # === SECTION 2: Collect ALL news ===
    print("  Collecting news from all sources...")
    all_news = {}
    try:
        all_news = collect_all_news()
    except Exception as e:
        print(f"  News collection error: {e}")

    print("  Collecting business deals & big moves...")
    biz_articles = []
    try:
        biz_articles = get_all_market_news()
    except Exception as e:
        print(f"  Business news error: {e}")

    # Combine and deduplicate
    all_articles = []
    for key, articles in all_news.items():
        all_articles.extend(articles)
    all_articles.extend(biz_articles)

    seen = set()
    unique_articles = []
    for a in all_articles:
        title = a.get("title", "").split(" - ")[0].strip()
        if title and title not in seen:
            seen.add(title)
            unique_articles.append(a)

    # === SECTION 3: AI Deep Analysis (Gemini 3.8 Flash) ===
    ai_analysis = ""
    print(f"  Gemini analyzing {len(unique_articles)} articles...")
    if unique_articles:
        ai_analysis = analyze_news(unique_articles[:15])
        sections.append("")
        sections.append(f"{'='*50}")
        sections.append("  \U0001F9E0 AI MARKET ANALYSIS (Gemini 3.8 Flash)")
        sections.append(f"{'='*50}")
        sections.append(ai_analysis)

    # === SECTION 4: AI Action Plan (with learning context) ===
    print("  Gemini generating trade ideas (learning from past calls)...")
    context_parts = [premarket, market, quant_watchlist]
    if ai_analysis:
        context_parts.append(ai_analysis)
    # Real prices for the universe + every ticker the analysis flagged, so
    # entry/target/stop levels come from data rather than the model's memory.
    price_features = {}
    try:
        price_table, price_features = build_price_table(tickers_from_analysis(ai_analysis))
        context_parts.append(price_table)
        print(f"  Price table built for {len(price_features)} tickers")
    except Exception as e:
        print(f"  Price table failed ({e}); AI will work without it")
    full_context = "\n\n".join(context_parts)

    ai_watchlist = generate_ai_watchlist(
        full_context, {t: f["last"] for t, f in price_features.items()})
    if ai_watchlist:
        sections.append("")
        sections.append(f"{'='*50}")
        sections.append("  \U0001F3AF AI ACTION PLAN (Gemini 3.8 Flash)")
        sections.append(f"{'='*50}")
        sections.append(ai_watchlist)

    # === SECTION 4b: Quant model (LLM as sentiment sensor + learned model) ===
    if price_features:
        print("  Scoring news sentiment & running quant model...")
        sentiment = score_sentiment(unique_articles[:30], ai_analysis, list(price_features))
        sections.append("")
        sections.append(run_quant(datetime.now().date(), price_features, sentiment))

    # === SECTION 5: Events & Weather ===
    print("  Fetching earnings & events...")
    sections.append("")
    sections.append(fetch_section(format_events_section, "EARNINGS & EVENTS"))

    print("  Fetching weather...")
    sections.append("")
    sections.append(fetch_section(format_weather_section, "WEATHER"))

    sections.append("")
    sections.append(f"{'='*50}")

    return "\n".join(sections)


def build_sms_message(full_report):
    """Extract the most actionable parts for SMS."""
    now = datetime.now()
    parts = [f"Daily Brief {now.strftime('%m/%d')}:\n"]

    # Include scorecard if present
    if "SCORECARD" in full_report and "Accuracy" in full_report:
        score_start = full_report.index("SCORECARD")
        score_lines = full_report[score_start:].split("\n")
        for line in score_lines[1:4]:
            if line.strip():
                parts.append(line)
        parts.append("")

    # Extract AI action plan
    if "AI ACTION PLAN" in full_report:
        action_start = full_report.index("AI ACTION PLAN")
        rest = full_report[action_start:]
        lines = rest.split("\n")
        action_lines = []
        for line in lines[2:]:
            if "=====" in line:
                break
            action_lines.append(line)
        parts.append("\n".join(action_lines[:20]))
    else:
        parts.append(fetch_section(format_premarket_section, "FUTURES"))

    parts.append(f"\n{fetch_section(format_weather_section, 'WEATHER')}")

    return "\n".join(parts)


def main():
    print(f"[{datetime.now()}] Building daily market brief (Gemini 3.8 Flash)...\n")

    full_report = build_full_report()

    # Preview mode: print full report without sending
    if "--preview" in sys.argv:
        print(full_report)
        return

    # Rebuild the trading-desk dashboard with the latest predictions/track record
    try:
        dashboard_path = build_dashboard()
        print(f"  Dashboard updated: {dashboard_path}")
    except Exception as e:
        print(f"  Dashboard build failed: {e}")

    # Always print full report to console/log
    print(full_report)

    # Send via iMessage (condensed), falling back to email (full report) if that fails
    print("\nSending daily brief...")
    sms_message = build_sms_message(full_report)
    save_brief(sms_message, full_report)
    send_daily_brief(sms_message, full_report)
    print("Done.")


BRIEFS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "briefs")


def save_brief(sms_message, full_report):
    """Write today's brief into the repo. The GitHub Actions run commits it,
    and the Mac's relay (scripts/relay_brief.py) pulls it and iMessages it —
    so all processing happens in the cloud and the Mac only delivers."""
    os.makedirs(BRIEFS_DIR, exist_ok=True)
    today = datetime.now().strftime("%Y-%m-%d")
    with open(os.path.join(BRIEFS_DIR, f"{today}.txt"), "w") as f:
        f.write(full_report)
    with open(os.path.join(BRIEFS_DIR, "latest.json"), "w") as f:
        json.dump({
            "date": today,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "sms": sms_message,
            "full": full_report,
        }, f, indent=2)


if __name__ == "__main__":
    main()
