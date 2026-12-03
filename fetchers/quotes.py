"""Real price data for the AI's trade plan and the quant model.

Before this, the LLM only saw prices for ~10 mega-caps and guessed the rest
from memory (median entry error ~23% vs ~2% for names it had data for).
One download (fetchers/factors.py) now feeds both the LLM's price table and
the quant model, so they see identical numbers.
"""

import re

import pandas as pd

from fetchers import factors as fx
from fetchers.quant import HORIZON

MAX_EXTRA_TICKERS = 25

# Words the analysis writes in caps that aren't tickers.
_NOT_TICKERS = {
    "WATCH", "WHAT", "WHY", "IT", "TRADE", "SIGNAL", "CONFIDENCE", "HIGH", "LOW",
    "MEDIUM", "NEUTRAL", "BULLISH", "BEARISH", "FOR", "AND", "THE", "ETF", "USD",
    "N", "A", "NA", "NONE", "IF", "ON", "OR", "TO", "US", "AI", "CEO", "FED",
}


def tickers_from_analysis(analysis_text):
    """Pull tickers out of the analysis's 'WATCH: NVDA, AMD' lines."""
    found = []
    for line in (analysis_text or "").splitlines():
        if "WATCH" not in line.upper():
            continue
        _, _, rest = line.partition(":")
        for tok in re.findall(r"\$?\b([A-Z]{1,5}(?:\.[A-Z])?)\b", rest):
            tok = tok.replace(".", "-")  # BRK.B -> BRK-B (Yahoo's spelling)
            if tok not in _NOT_TICKERS and tok not in found:
                found.append(tok)
    return found


def load_market_data(today, extra_tickers=()):
    """-> {"frame": features incl. today's live row, "today": today's rows
    (DataFrame by ticker), "table": price table text for the LLM,
    "last_session": date of the last completed session}.

    extra_tickers (names the news analysis flagged) are added to the LLM's
    table only; the quant model ignores them and keeps its fixed universe."""
    extras = [t for t in extra_tickers if t not in fx.UNIVERSE][:MAX_EXTRA_TICKERS]
    tickers = list(fx.UNIVERSE) + fx.SECTOR_ETFS + [fx.MARKET] + extras
    panel = fx.load_panel(tickers)
    live = fx.latest_prices(tickers)
    frame = fx.compute_features(panel, live, today, horizon=HORIZON)
    live_ts = pd.Timestamp(today)
    if live_ts in frame.index.get_level_values("date"):
        today_rows = frame.xs(live_ts, level="date")
    else:
        today_rows = frame.iloc[0:0].droplevel("date")
    return {
        "frame": frame,
        "today": today_rows,
        "table": fx.table_text(today_rows),
        "last_session": panel["Close"].index[-1].date(),
    }
