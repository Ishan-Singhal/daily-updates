"""Real price data for the AI's trade ideas.

Without this the model only saw prices for ~10 mega-caps and guessed the
rest from memory (median entry error ~23% vs ~2% for names it had data for).
This builds one compact table — latest price incl. pre-market, recent moves,
typical daily range, 52-week position — for a fixed universe plus every
ticker the news analysis flagged, so every call can be anchored to reality.
"""

import math
import re
from datetime import date

import yfinance as yf

from fetchers.watchlist import SCAN_STOCKS

SECTOR_ETFS = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLRE", "XLB", "XLC"]
MAX_TICKERS = 140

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
        for tok in re.findall(r"\$?\b([A-Z]{1,5})\b", rest):
            if tok not in _NOT_TICKERS and tok not in found:
                found.append(tok)
    return found


def _fmt_price(x):
    return f"{x:,.2f}" if x < 1000 else f"{x:,.0f}"


def build_price_table(extra_tickers=()):
    """Return (table_text, prices) where prices maps ticker -> latest price.
    Tickers yfinance can't resolve are silently dropped."""
    tickers = list(dict.fromkeys(list(extra_tickers) + SCAN_STOCKS + SECTOR_ETFS))[:MAX_TICKERS]

    daily = yf.download(tickers, period="1y", interval="1d", group_by="ticker",
                        progress=False, auto_adjust=False, threads=True)
    # Latest trade including pre-market, so the model sees the overnight gap.
    try:
        intraday = yf.download(tickers, period="5d", interval="30m", prepost=True,
                               group_by="ticker", progress=False, threads=True)
    except Exception:
        intraday = None

    rows, prices = [], {}
    for t in tickers:
        try:
            h = daily[t].dropna(subset=["Close"])
        except KeyError:
            continue
        # Drop today's bar if the session is underway: "prev_close" must be
        # the last COMPLETED session so gap/1d figures mean what they say.
        h = h[[d.date() < date.today() for d in h.index]]
        if len(h) < 21:
            continue
        close = h["Close"]
        prev_close = float(close.iloc[-1])
        last = prev_close
        if intraday is not None:
            try:
                ic = intraday[t]["Close"].dropna()
                if len(ic):
                    last = float(ic.iloc[-1])
            except KeyError:
                pass
        if not prev_close or math.isnan(last):
            continue

        # Typical daily range: 14-day average true range, as % of price.
        tr = (h["High"] - h["Low"]).combine(
            (h["High"] - close.shift()).abs(), max).combine(
            (h["Low"] - close.shift()).abs(), max)
        atr_pct = float(tr.tail(14).mean()) / prev_close * 100
        chg = lambda n: (prev_close / float(close.iloc[-1 - n]) - 1) * 100
        sma20 = float(close.tail(20).mean())
        hi, lo = float(h["High"].max()), float(h["Low"].min())
        pos_52w = (prev_close - lo) / (hi - lo) * 100 if hi > lo else 50
        vol_ratio = float(h["Volume"].iloc[-1]) / float(h["Volume"].tail(20).mean() or 1)

        prices[t] = last
        rows.append(
            f"{t:<5} {_fmt_price(last):>9} {(last / prev_close - 1) * 100:+6.1f}% "
            f"{chg(1):+6.1f}% {chg(5):+6.1f}% {chg(20):+6.1f}% "
            f"{(prev_close / sma20 - 1) * 100:+6.1f}% {atr_pct:5.1f}% {pos_52w:5.0f}% {vol_ratio:4.1f}x"
        )

    header = (
        "LIVE PRICE TABLE (yfinance; 'last' includes pre-market)\n"
        "TICKER    last    gap  1d     5d     20d   vs20dMA  ATR%  52wPos vol\n"
        "  gap = last vs yesterday's close; ATR% = typical daily range;\n"
        "  52wPos = 0% at 52-week low, 100% at high; vol = yesterday vs 20-day avg volume"
    )
    return header + "\n" + "\n".join(rows), prices
