"""Price-factor engine: one place that turns daily OHLCV into model features.

Used for BOTH the historical training set and the live morning row, so the
model is trained on exactly the features it is served (no train/serve skew).
Every feature for session t uses only information available before t's open,
plus t's opening price (live: the latest pre-market price as its proxy).

Factors are standard, well-documented short-horizon effects:
  - overnight gap, and its interaction with news (news-driven gaps tend to
    continue, no-news gaps tend to partially reverse; Chan 2003)
  - short-term reversal of 1-day and 1-week returns (Lehmann 1990;
    Jegadeesh 1990)
  - medium-term momentum (20d / 60d)
  - the overnight vs intraday "tug of war": stocks' intraday returns
    persist intraday, overnight returns persist overnight (Lou, Polk &
    Skouras 2019) — we trade open->close, so intraday persistence matters
  - closing-location value, volume surge, 52-week-range position, distance
    from 20-day average, volatility and beta
Returns are scaled by each stock's own volatility (ATR) so a 3% move in a
sleepy utility and in a meme stock aren't treated as the same thing.
"""

import math
from datetime import date

import numpy as np
import pandas as pd
import yfinance as yf

MARKET = "SPY"

# Fixed, liquid large-cap universe: {ticker: (search name, sector ETF)}.
# Kept FIXED on purpose — letting today's headlines decide which stocks are
# in the model would bias it toward newsy names (selection bias).
UNIVERSE = {
    # Tech
    "AAPL": ("Apple", "XLK"), "MSFT": ("Microsoft", "XLK"), "NVDA": ("Nvidia", "XLK"),
    "AVGO": ("Broadcom", "XLK"), "ORCL": ("Oracle", "XLK"), "CRM": ("Salesforce", "XLK"),
    "AMD": ("AMD", "XLK"), "SMCI": ("Super Micro Computer", "XLK"), "PLTR": ("Palantir", "XLK"),
    "SNOW": ("Snowflake", "XLK"), "NET": ("Cloudflare", "XLK"), "CRWD": ("CrowdStrike", "XLK"),
    "PANW": ("Palo Alto Networks", "XLK"), "DDOG": ("Datadog", "XLK"), "SHOP": ("Shopify", "XLK"),
    "ADBE": ("Adobe", "XLK"), "INTC": ("Intel", "XLK"), "QCOM": ("Qualcomm", "XLK"),
    "TXN": ("Texas Instruments", "XLK"), "MU": ("Micron", "XLK"), "AMAT": ("Applied Materials", "XLK"),
    "LRCX": ("Lam Research", "XLK"), "CSCO": ("Cisco", "XLK"), "IBM": ("IBM", "XLK"),
    "INTU": ("Intuit", "XLK"), "NOW": ("ServiceNow", "XLK"),
    # Communication
    "GOOGL": ("Alphabet", "XLC"), "META": ("Meta Platforms", "XLC"), "NFLX": ("Netflix", "XLC"),
    "DIS": ("Disney", "XLC"), "RBLX": ("Roblox", "XLC"), "CMCSA": ("Comcast", "XLC"),
    "T": ("AT&T", "XLC"), "VZ": ("Verizon", "XLC"),
    # Consumer discretionary
    "AMZN": ("Amazon", "XLY"), "TSLA": ("Tesla", "XLY"), "HD": ("Home Depot", "XLY"),
    "NKE": ("Nike", "XLY"), "MCD": ("McDonald's", "XLY"), "SBUX": ("Starbucks", "XLY"),
    "LOW": ("Lowe's", "XLY"), "UBER": ("Uber", "XLY"), "ABNB": ("Airbnb", "XLY"),
    "RIVN": ("Rivian", "XLY"), "LCID": ("Lucid", "XLY"), "NIO": ("NIO", "XLY"),
    "F": ("Ford Motor", "XLY"), "GM": ("General Motors", "XLY"), "TGT": ("Target", "XLP"),
    # Financials
    "JPM": ("JPMorgan", "XLF"), "GS": ("Goldman Sachs", "XLF"), "MS": ("Morgan Stanley", "XLF"),
    "BAC": ("Bank of America", "XLF"), "WFC": ("Wells Fargo", "XLF"), "C": ("Citigroup", "XLF"),
    "V": ("Visa", "XLF"), "MA": ("Mastercard", "XLF"), "AXP": ("American Express", "XLF"),
    "SCHW": ("Charles Schwab", "XLF"), "BLK": ("BlackRock", "XLF"), "BX": ("Blackstone", "XLF"),
    "PYPL": ("PayPal", "XLF"), "AFRM": ("Affirm", "XLF"), "SOFI": ("SoFi", "XLF"),
    "HOOD": ("Robinhood", "XLF"), "COIN": ("Coinbase", "XLF"), "MSTR": ("MicroStrategy", "XLF"),
    "MARA": ("MARA Holdings", "XLF"),
    # Health care
    "UNH": ("UnitedHealth", "XLV"), "LLY": ("Eli Lilly", "XLV"), "NVO": ("Novo Nordisk", "XLV"),
    "JNJ": ("Johnson & Johnson", "XLV"), "MRK": ("Merck", "XLV"), "PFE": ("Pfizer", "XLV"),
    "ABBV": ("AbbVie", "XLV"), "BMY": ("Bristol Myers Squibb", "XLV"), "MRNA": ("Moderna", "XLV"),
    "BNTX": ("BioNTech", "XLV"), "TMO": ("Thermo Fisher", "XLV"), "ABT": ("Abbott Laboratories", "XLV"),
    "DHR": ("Danaher", "XLV"), "AMGN": ("Amgen", "XLV"), "GILD": ("Gilead", "XLV"),
    "ISRG": ("Intuitive Surgical", "XLV"), "CVS": ("CVS Health", "XLV"),
    # Energy & materials
    "XOM": ("Exxon Mobil", "XLE"), "CVX": ("Chevron", "XLE"), "COP": ("ConocoPhillips", "XLE"),
    "OXY": ("Occidental Petroleum", "XLE"), "SLB": ("Schlumberger", "XLE"),
    "LIN": ("Linde", "XLB"), "FCX": ("Freeport-McMoRan", "XLB"), "NEM": ("Newmont", "XLB"),
    # Staples
    "WMT": ("Walmart", "XLP"), "COST": ("Costco", "XLP"), "KO": ("Coca-Cola", "XLP"),
    "PEP": ("PepsiCo", "XLP"), "PG": ("Procter & Gamble", "XLP"),
    # Industrials & utilities
    "BA": ("Boeing", "XLI"), "CAT": ("Caterpillar", "XLI"), "GE": ("GE Aerospace", "XLI"),
    "UPS": ("UPS", "XLI"), "HON": ("Honeywell", "XLI"), "LMT": ("Lockheed Martin", "XLI"),
    "RTX": ("RTX", "XLI"), "DE": ("Deere", "XLI"), "UNP": ("Union Pacific", "XLI"),
    "DAL": ("Delta Air Lines", "XLI"), "NEE": ("NextEra Energy", "XLU"), "DUK": ("Duke Energy", "XLU"),
}
SECTOR_ETFS = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLRE", "XLB", "XLC"]

# Model inputs. Each is ranked cross-sectionally per day before fitting.
FACTORS = [
    "gap_z",        # overnight / pre-market gap, in ATRs
    "r1_z",         # yesterday's return, in ATRs        (short-term reversal)
    "r5_z",         # last week's return                 (weekly reversal)
    "r20_z",        # last month's return                (momentum)
    "r60_z",        # last quarter's return              (momentum)
    "id1_z",        # yesterday's open->close return
    "id20",         # avg intraday return, 20d           (intraday persistence)
    "on20",         # avg overnight return, 20d          (tug of war)
    "ma20_z",       # distance from 20-day average
    "pos52",        # position in 52-week range
    "clv",          # where yesterday closed in its high-low range
    "volr",         # yesterday's volume vs 20d average (log)
    "atr",          # volatility level
    "beta",         # 60-day beta to SPY
]


def load_panel(tickers, period="3y"):
    """Daily OHLCV for tickers as {field: DataFrame(dates x tickers)},
    excluding today's bar (it may be a still-trading partial session)."""
    raw = yf.download(sorted(set(tickers)), period=period, interval="1d", group_by="column",
                      auto_adjust=False, progress=False, threads=True)
    keep = np.array([d.date() < date.today() for d in raw.index])
    panel = {f: raw[f].loc[keep].astype(float) for f in ("Open", "High", "Low", "Close", "Volume")}
    # Drop tickers with no usable history (delisted / bad symbols)
    good = panel["Close"].columns[panel["Close"].notna().sum() > 60]
    return {f: df[good] for f, df in panel.items()}


def latest_prices(tickers):
    """Latest trade per ticker including pre-market, or {} on failure."""
    try:
        intr = yf.download(sorted(set(tickers)), period="5d", interval="30m", prepost=True,
                           group_by="column", progress=False, threads=True)
        last = intr["Close"].ffill().iloc[-1]
        return {t: float(v) for t, v in last.items() if not math.isnan(v)}
    except Exception:
        return {}


def compute_features(panel, live_open=None, live_date=None, horizon=1):
    """Long DataFrame indexed (date, ticker) with raw display fields, the
    FACTORS, and — where already realised — the label: the return from
    session t's open to the close `horizon` sessions later, for the stock
    (fwd) and for SPY (mkt_fwd). If live_open is given, a row for live_date
    is appended using those prices as its opening price (labels NaN)."""
    O, H, L, C, V = (panel[f].copy() for f in ("Open", "High", "Low", "Close", "Volume"))
    if live_open:
        idx = pd.Timestamp(live_date)
        O.loc[idx] = pd.Series(live_open).reindex(O.columns)
        for df in (H, L, C, V):
            df.loc[idx] = np.nan

    pc = C.shift(1)
    tr = np.maximum(np.maximum(H - L, (H - pc).abs()), (L - pc).abs())
    atr = (tr.rolling(14, min_periods=10).mean() / C).shift(1)           # fraction of price
    gap = O / pc - 1
    ret = C / pc - 1
    intraday = C / O - 1
    overnight = O / pc - 1
    r1 = ret.shift(1)
    r5 = (C / C.shift(5) - 1).shift(1)
    r20 = (C / C.shift(20) - 1).shift(1)
    r60 = (C / C.shift(60) - 1).shift(1)
    ma20 = (C / C.rolling(20).mean() - 1).shift(1)
    hi = H.rolling(252, min_periods=120).max().shift(1)
    lo = L.rolling(252, min_periods=120).min().shift(1)
    pos52 = (pc - lo) / (hi - lo)
    volr = np.log((V / V.rolling(20).mean()).shift(1).clip(lower=0.05))
    clv = (((C - L) - (H - C)) / (H - L).replace(0, np.nan)).shift(1)
    m = ret[MARKET]
    cov = ret.mul(m, axis=0).rolling(60).mean() - ret.rolling(60).mean().mul(m.rolling(60).mean(), axis=0)
    beta = cov.div(m.rolling(60).var(ddof=0), axis=0).shift(1).clip(-0.5, 3)

    fwd = C.shift(-(horizon - 1)) / O - 1
    a = atr.replace(0, np.nan)
    cols = {
        # display (percent units)
        "last": O, "gap": gap * 100, "r1": r1 * 100, "r5": r5 * 100, "r20": r20 * 100,
        "ma20": ma20 * 100, "atr_pct": atr * 100, "pos52_pct": pos52 * 100,
        "vol_ratio": np.exp(volr),
        # factors
        "gap_z": gap / a, "r1_z": r1 / a, "r5_z": r5 / (a * math.sqrt(5)),
        "r20_z": r20 / (a * math.sqrt(20)), "r60_z": r60 / (a * math.sqrt(60)),
        "id1_z": intraday.shift(1) / a,
        "id20": intraday.rolling(20).mean().shift(1) / a,
        "on20": overnight.rolling(20).mean().shift(1) / a,
        "ma20_z": ma20 / a, "pos52": pos52, "clv": clv, "volr": volr, "atr": atr, "beta": beta,
        # labels (NaN on the live row and until `horizon` sessions have closed)
        "fwd": fwd * 100,
        "mkt_fwd": pd.DataFrame({t: fwd[MARKET] for t in C.columns}) * 100,
    }
    frame = pd.concat({k: v.stack(future_stack=True) for k, v in cols.items()}, axis=1)
    frame.index.names = ["date", "ticker"]
    return frame.dropna(subset=["atr", "gap"])


def table_text(today_rows):
    """Compact price table for the LLM from today's feature rows."""
    head = (
        "LIVE PRICE TABLE (yfinance; 'last' includes pre-market)\n"
        "TICKER    last    gap  1d     5d     20d   vs20dMA  ATR%  52wPos vol\n"
        "  gap = last vs yesterday's close; ATR% = typical daily range;\n"
        "  52wPos = 0% at 52-week low, 100% at high; vol = yesterday vs 20-day avg volume"
    )
    fmt_p = lambda x: f"{x:,.2f}" if x < 1000 else f"{x:,.0f}"
    rows = []
    for t, f in today_rows.iterrows():
        vals = [f[k] for k in ("last", "gap", "r1", "r5", "r20", "ma20", "atr_pct", "pos52_pct", "vol_ratio")]
        if any(pd.isna(v) for v in vals[:3]):
            continue
        vals = [0.0 if pd.isna(v) else v for v in vals]
        rows.append(f"{t:<5} {fmt_p(vals[0]):>9} {vals[1]:+6.1f}% {vals[2]:+6.1f}% {vals[3]:+6.1f}% "
                    f"{vals[4]:+6.1f}% {vals[5]:+6.1f}% {vals[6]:5.1f}% {vals[7]:5.0f}% {vals[8]:4.1f}x")
    return head + "\n" + "\n".join(rows)
