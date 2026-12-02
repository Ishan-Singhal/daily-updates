"""Self-correcting quant model: LLM sentiment + price features -> P(up today).

Each trading morning:
  1. Save today's features for every ticker in the price table: price data
     (gap, recent returns, distance from 20d MA, ATR, 52w position, volume)
     plus the LLM's sentiment scores (fresh/stale, confidence, sector,
     market).
  2. Label past days with what actually happened (open -> close of that
     session, the same window the LLM's calls are graded on).
  3. Retrain a small L2-regularised logistic regression on all labelled
     days, with older days down-weighted (half-life HALF_LIFE_DAYS), so the
     model keeps adapting as market regimes change — that's the
     self-correction: it re-learns every morning which signals have been
     working lately.
  4. Walk-forward test: for every past day, refit using ONLY earlier days and
     predict that day. That's an honest out-of-sample record, and it is
     computed for a price-only variant too, so you can see whether the LLM's
     sentiment adds anything at all.

Runs in SHADOW MODE: its picks appear in the brief but are not counted in
the main scorecard until the walk-forward record shows a real edge.
Pure numpy — no ML dependencies.
"""

import json
import math
import os
from datetime import date, timedelta

import numpy as np
import yfinance as yf

from fetchers.memory import DATA_DIR

QUANT_DIR = os.path.join(DATA_DIR, "quant")
FEATURES_DIR = os.path.join(QUANT_DIR, "features")
LABELS_FILE = os.path.join(QUANT_DIR, "labels.json")

MIN_TRAIN_DAYS = 15     # labelled trading days before the model makes calls
HALF_LIFE_DAYS = 40     # a day's weight halves every 40 trading days
L2 = 3.0                # regularisation: keeps weights small on little data
EVAL_WINDOW = 60        # walk-forward report covers the last N predicted days
TOP_K = 5               # picks per side
MIN_EDGE = 0.03         # only call it if |P(up) - 0.5| >= this
FLAT_PCT = 0.1          # same push threshold as the main scorecard

# Sector ETF for each stock in the scan universe, for the sector-sentiment
# feature. Sector ETFs map to themselves; unknown tickers get 0.
SECTOR_OF = {
    **{t: "XLK" for t in "AAPL MSFT NVDA AVGO ORCL CRM AMD SMCI PLTR SNOW NET CRWD PANW DDOG SHOP".split()},
    **{t: "XLC" for t in "GOOGL META ROKU RBLX DIS".split()},
    **{t: "XLY" for t in "AMZN TSLA RIVN LCID NIO HD TGT NKE".split()},
    **{t: "XLF" for t in "JPM GS MS BAC WFC C V MA AXP SCHW AFRM SOFI HOOD COIN MSTR MARA".split()},
    **{t: "XLV" for t in "UNH LLY NVO JNJ MRK PFE ABBV BMY MRNA BNTX".split()},
    **{t: "XLE" for t in "XOM CVX COP OXY SLB".split()},
    **{t: "XLP" for t in "WMT COST".split()},
    **{t: "XLI" for t in "BA CAT GE UPS".split()},
}

FEATURE_NAMES = [
    # sentiment (from the LLM)
    "sentiment x confidence", "fresh-news sentiment", "has news",
    "sector sentiment", "market sentiment",
    # price (from yfinance)
    "pre-market gap", "1d return", "5d return", "20d return",
    "vs 20d average", "ATR (volatility)", "52w position", "volume surge",
    "SPY pre-market gap",
]
N_SENTIMENT = 5  # first N features are sentiment; price-only variant drops them


# ---------------------------------------------------------------- storage

def _load(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def _save(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, separators=(",", ":"))


def save_features(day, price_features, sentiment):
    """Store one morning's inputs. Weekends are skipped (Monday's run has
    fresher data for the same session)."""
    if day.weekday() >= 5:
        return False
    sentiment = sentiment or {}
    tick_sent = sentiment.get("tickers", {})
    record = {
        "date": day.isoformat(),
        "sentiment_ok": bool(sentiment),
        "market": sentiment.get("market", {"score": 0, "confidence": 0}),
        "sectors": sentiment.get("sectors", {}),
        "tickers": {},
    }
    for t, f in price_features.items():
        s = tick_sent.get(t)
        record["tickers"][t] = {
            **{k: f[k] for k in ("gap", "r1", "r5", "r20", "ma20", "atr", "pos52", "vol")},
            "sent": s["score"] if s else 0.0,
            "conf": s["confidence"] if s else 0.0,
            "fresh": int(bool(s and s.get("fresh"))),
            "news": int(s is not None),
        }
    _save(os.path.join(FEATURES_DIR, f"{day.isoformat()}.json"), record)
    return True


def _feature_days():
    if not os.path.isdir(FEATURES_DIR):
        return []
    return sorted(f[:-5] for f in os.listdir(FEATURES_DIR) if f.endswith(".json"))


def update_labels(today):
    """Label every unlabelled feature day before today with that session's
    open->close % return per ticker. Days that weren't trading days (e.g.
    holidays) are marked skip."""
    labels = _load(LABELS_FILE, {})
    pending = [d for d in _feature_days() if d not in labels and d < today.isoformat()]
    if not pending:
        return labels

    tickers = sorted({t for d in pending
                      for t in _load(os.path.join(FEATURES_DIR, f"{d}.json"), {}).get("tickers", {})})
    hist = yf.download(tickers, start=pending[0], end=today.isoformat(),
                       group_by="ticker", progress=False, auto_adjust=False, threads=True)
    if hist.empty:
        return labels
    sessions = {ts.date().isoformat() for ts in hist.index}

    for d in pending:
        if d not in sessions:
            labels[d] = {"skip": True}  # market holiday
            continue
        rets = {}
        for t in tickers:
            try:
                o, c = hist[t].loc[d, "Open"], hist[t].loc[d, "Close"]
            except KeyError:
                continue
            o, c = float(np.ravel(o)[0]), float(np.ravel(c)[0])
            if o and not (math.isnan(o) or math.isnan(c)):
                rets[t] = round((c / o - 1) * 100, 4)
        labels[d] = {"ret": rets}
    _save(LABELS_FILE, labels)
    return labels


# ---------------------------------------------------------------- features

def _rows(day_record):
    """-> (tickers, X) for one day's stored features."""
    mkt = day_record.get("market", {})
    mkt_sent = mkt.get("score", 0) * mkt.get("confidence", 0)
    sectors = day_record.get("sectors", {})
    spy_gap = day_record["tickers"].get("SPY", {}).get("gap", 0.0)
    tickers, X = [], []
    for t, f in day_record["tickers"].items():
        sec = sectors.get(SECTOR_OF.get(t, t), {})
        tickers.append(t)
        X.append([
            f["sent"] * f["conf"],
            f["sent"] * f["conf"] * f["fresh"],
            f["news"],
            sec.get("score", 0) * sec.get("confidence", 0),
            mkt_sent,
            f["gap"], f["r1"], f["r5"], f["r20"], f["ma20"], f["atr"],
            f["pos52"] / 100 - 0.5,
            math.log(max(f["vol"], 0.05)),
            spy_gap,
        ])
    return tickers, np.array(X, dtype=float)


def _dataset(days, labels):
    """Stack labelled days -> (X, y, day_index). Flat moves are dropped."""
    Xs, ys, idx = [], [], []
    for i, d in enumerate(days):
        rec = _load(os.path.join(FEATURES_DIR, f"{d}.json"), None)
        rets = labels.get(d, {}).get("ret")
        if not rec or not rets:
            continue
        tickers, X = _rows(rec)
        for t, x in zip(tickers, X):
            r = rets.get(t)
            if r is None or abs(r) <= FLAT_PCT:
                continue
            Xs.append(x)
            ys.append(1.0 if r > 0 else 0.0)
            idx.append(i)
    if not Xs:
        return np.zeros((0, len(FEATURE_NAMES))), np.zeros(0), np.zeros(0, dtype=int)
    return np.array(Xs), np.array(ys), np.array(idx)


# ---------------------------------------------------------------- model

class Model:
    """Weighted, L2-regularised logistic regression fit by Newton's method."""

    def fit(self, X, y, w):
        wn = w / w.sum()
        self.mu = wn @ X
        self.sd = np.sqrt(wn @ (X - self.mu) ** 2) + 1e-9
        Z = self._z(X)
        n, k = Z.shape
        beta = np.zeros(k)
        reg = np.full(k, L2 / n * w.sum())
        reg[0] = 0.0  # don't shrink the intercept (the base rate of up days)
        for _ in range(30):
            p = 1 / (1 + np.exp(-Z @ beta))
            grad = Z.T @ (w * (y - p)) - reg * beta
            H = (Z * (w * p * (1 - p))[:, None]).T @ Z + np.diag(reg)
            step = np.linalg.solve(H, grad)
            beta += step
            if np.abs(step).max() < 1e-6:
                break
        self.beta = beta
        return self

    def _z(self, X):
        Z = np.clip((X - self.mu) / self.sd, -4, 4)
        return np.hstack([np.ones((len(Z), 1)), Z])

    def predict(self, X):
        return 1 / (1 + np.exp(-self._z(X) @ self.beta))


def _weights(day_idx, newest):
    return 0.5 ** ((newest - day_idx) / HALF_LIFE_DAYS)


def _fit(X, y, idx, cols):
    return Model().fit(X[:, cols], y, _weights(idx, idx.max()))


# ---------------------------------------------------------------- evaluation

def walk_forward(days, labels):
    """For each recent labelled day, train only on days before it and score
    its predictions. Returns per-variant stats."""
    X, y, idx = _dataset(days, labels)
    variants = {
        "with news sentiment": list(range(len(FEATURE_NAMES))),
        "price data only": list(range(N_SENTIMENT, len(FEATURE_NAMES))),
    }
    stats = {name: {"pick_hits": 0, "picks": 0, "all_hits": 0, "all": 0} for name in variants}
    stats["always long"] = {"all_hits": 0, "all": 0}

    labelled = sorted(set(idx.tolist()))
    test_days = [i for n, i in enumerate(labelled) if n >= MIN_TRAIN_DAYS][-EVAL_WINDOW:]
    for i in test_days:
        train, test = idx < i, idx == i
        if test.sum() == 0:
            continue
        stats["always long"]["all_hits"] += int(y[test].sum())
        stats["always long"]["all"] += int(test.sum())
        for name, cols in variants.items():
            m = _fit(X[train], y[train], idx[train], cols)
            p = m.predict(X[test][:, cols])
            yt = y[test]
            hit = (p > 0.5) == (yt == 1)
            s = stats[name]
            s["all_hits"] += int(hit.sum())
            s["all"] += len(p)
            edge = np.abs(p - 0.5)
            for side in (p > 0.5, p < 0.5):
                cand = np.where(side & (edge >= MIN_EDGE))[0]
                top = cand[np.argsort(-edge[cand])][:TOP_K]
                s["pick_hits"] += int(hit[top].sum())
                s["picks"] += len(top)
    stats["_days"] = len(test_days)
    return stats


# ---------------------------------------------------------------- daily entry point

def run_quant(today, price_features, sentiment):
    """Save today's features, relabel, retrain, predict. Returns the brief
    section text. Never raises into the brief."""
    try:
        saved = save_features(today, price_features, sentiment)
        labels = update_labels(today)
        days = [d for d in _feature_days() if "ret" in labels.get(d, {})]
        lines = ["\U0001F4D0 QUANT MODEL (shadow mode: not counted in the scorecard yet)"]
        if not sentiment:
            lines.append("  Sentiment scoring failed today; using price features only.")

        if len(days) < MIN_TRAIN_DAYS:
            lines.append(f"  Collecting data: {len(days)} of {MIN_TRAIN_DAYS} labelled trading days "
                         f"before it starts making calls.")
            return "\n".join(lines)

        X, y, idx = _dataset(days, labels)
        model = _fit(X, y, idx, list(range(len(FEATURE_NAMES))))

        if saved:
            rec = _load(os.path.join(FEATURES_DIR, f"{today.isoformat()}.json"), None)
            tickers, Xt = _rows(rec)
            p = model.predict(Xt)
            order = np.argsort(-np.abs(p - 0.5))
            longs = [(tickers[i], p[i]) for i in order if p[i] >= 0.5 + MIN_EDGE][:TOP_K]
            shorts = [(tickers[i], p[i]) for i in order if p[i] <= 0.5 - MIN_EDGE][:TOP_K]
            fmt = lambda xs: ", ".join(f"{t} {pr * 100:.0f}%" for t, pr in xs) or "none with enough edge"
            lines.append(f"  Likely UP today (P up):   {fmt(longs)}")
            lines.append(f"  Likely DOWN today (P up): {fmt(shorts)}")

        wf = walk_forward(days, labels)
        if wf["_days"]:
            pct = lambda h, n: f"{h / n * 100:.1f}% ({h}/{n})" if n else "n/a"
            lines.append(f"\n  Out-of-sample record, last {wf['_days']} trading days "
                         f"(each day predicted using only earlier data):")
            for name in ("with news sentiment", "price data only"):
                s = wf[name]
                lines.append(f"    {name:<20} top picks {pct(s['pick_hits'], s['picks'])}"
                             f" | every ticker {pct(s['all_hits'], s['all'])}")
            s = wf["always long"]
            lines.append(f"    {'always long':<20} every ticker {pct(s['all_hits'], s['all'])}")
            lines.append("  Sentiment is earning its keep only if the first row beats the second.")

        strongest = np.argsort(-np.abs(model.beta[1:]))[:4]
        lines.append("  Strongest signals it has learned: " + ", ".join(
            f"{FEATURE_NAMES[i]} {'+' if model.beta[i + 1] > 0 else '-'}" for i in strongest))
        return "\n".join(lines)
    except Exception as e:
        print(f"  Quant model failed: {e}")
        return f"\U0001F4D0 QUANT MODEL: failed today ({type(e).__name__}: {e})"
