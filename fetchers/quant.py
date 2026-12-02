"""Cross-sectional, market-neutral quant model.

What it predicts
  Not "will NVDA go up" — market direction is close to unpredictable day to
  day. It predicts each stock's open->close return RELATIVE to the market
  (beta-adjusted residual), scaled by the stock's own volatility, and ranks
  the universe on it. That's where short-horizon signals actually live.

How it's built (two stages)
  Stage 1 — price factors (fetchers/factors.py). Trained on ~3 years of
    history recomputed from yfinance every morning, so it starts with tens of
    thousands of examples instead of zero. Each factor is ranked across
    stocks per day (robust to outliers and to the overall market level).
    Weighted ridge regression, recent days weighted more (half-life
    HALF_LIFE_DAYS): it re-learns every morning which factors have been
    paying lately — the self-correcting part.
  Stage 2 — news sentiment overlay. Only exists from the day we started
    recording sentiment, so it is fit separately on what stage 1 couldn't
    explain (its residual), with heavy shrinkage, and only switches on after
    MIN_LIVE_DAYS of data. Features: fresh vs stale sentiment (freshness from
    article timestamps, not the LLM's opinion), news volume, and the
    gap x fresh-news interaction (news-driven gaps continue, no-news gaps
    revert).

How it's judged
  Walk-forward: every past day is predicted by a model fit ONLY on earlier
  days. Reported as a quant desk would: daily rank IC (+ t-stat), and the
  return of a dollar-neutral portfolio long the top 20% / short the bottom
  20%, before and after trading costs, with Sharpe. Compared against a
  plain 1-day-reversal baseline and (once live) stage 1 without sentiment.

Promotion
  Shadow mode until the walk-forward record clears PROMOTION thresholds;
  only then is its ranking handed to the LLM's trade plan.
Pure numpy/pandas.
"""

import json
import math
import os

import numpy as np
import pandas as pd

from fetchers.factors import FACTORS, UNIVERSE
from fetchers.memory import DATA_DIR

QUANT_DIR = os.path.join(DATA_DIR, "quant")
LIVE_DIR = os.path.join(QUANT_DIR, "live")

HORIZON = 1              # holding period in sessions: buy at today's open, exit at the
                         # close HORIZON sessions later. Walk-forward on 3y of data:
                         # same-day IC +0.015 (t 1.8) vs 5-day IC -0.012, so 1.
HALF_LIFE_DAYS = 180     # stage-1 recency weighting
PRIOR_STRENGTH = 1.0     # how hard weights are pulled toward the literature prior
WARMUP_DAYS = 200        # first walk-forward prediction needs this much history
REFIT_EVERY = 5          # walk-forward refits weekly (as you would in production)
QUANTILE = 0.2           # long top 20%, short bottom 20%
COST_PCT = 0.12          # per round trip of the L/S spread: 3bp/trade x 2 trades x 2 legs
TARGET_CLIP = 4.0        # winsorise vol-scaled residual returns at +/-4

# Expected sign of each factor, fixed IN ADVANCE from published research —
# not fitted to this data. The model starts from an equal-weighted blend of
# these and the data can only move it away gradually (PRIOR_STRENGTH), which
# is far more robust than letting 14 noisy weights float freely.
PRIOR_SIGNS = {
    "gap_z": -1,   # gaps without news partially reverse (Chan 2003; Berkman et al. 2012)
    "r1_z": -1,    # short-term reversal (Lehmann 1990)
    "r5_z": -1,    # weekly reversal (Lehmann 1990)
    "r20_z": -1,   # 1-month reversal (Jegadeesh 1990)
    "r60_z": +1,   # intermediate momentum (Jegadeesh & Titman 1993)
    "id1_z": +1,   # intraday returns persist intraday (Heston, Korajczyk & Sadka 2010)
    "id20": +1,    # "tug of war": intraday persistence (Lou, Polk & Skouras 2019)
    "on20": -1,    # "tug of war": past overnight returns -> weaker intraday (same)
    "ma20_z": 0,   # overlaps r20; left to the data
    "pos52": +1,   # 52-week-high effect (George & Hwang 2004)
    "clv": 0,      # no strong prior; left to the data
    "volr": 0,     # evidence mixed (Gervais et al. 2001 vs. attention reversal)
    "atr": -1,     # low-volatility anomaly (Ang, Hodrick, Xing & Zhang 2006)
    "beta": -1,    # betting against beta (Frazzini & Pedersen 2014)
}

STAGE2_FEATURES = ["fresh sentiment", "stale sentiment", "news volume",
                   "gap x fresh news", "sector sentiment"]
STAGE2_RIDGE = 0.5
STAGE2_HALF_LIFE = 60
MIN_LIVE_DAYS = 20

PROMOTION = {"ic_t": 2.5, "recent_ic": 0.0, "net_ls": 0.0}
RECENT_DAYS = 60

FACTOR_LABELS = {
    "gap_z": "overnight gap", "r1_z": "1-day return", "r5_z": "1-week return",
    "r20_z": "1-month return", "r60_z": "3-month return", "id1_z": "yesterday intraday",
    "id20": "intraday trend (20d)", "on20": "overnight trend (20d)", "ma20_z": "vs 20d average",
    "pos52": "52w range position", "clv": "close location", "volr": "volume surge",
    "atr": "volatility", "beta": "beta",
}


# ------------------------------------------------------------------ data prep

def _rank_standardise(df, cols):
    """Per-day cross-sectional rank -> uniform scaled to unit variance.
    Missing values become 0 (neutral)."""
    g = df[cols].groupby(level="date")
    u = (g.rank() - 0.5).div(g.transform("count")) - 0.5
    return (u * math.sqrt(12)).fillna(0.0)


def prepare(frame):
    """-> (X DataFrame of ranked factors, y Series target or NaN, meta)
    restricted to the stock universe (ETFs/SPY excluded)."""
    f = frame[frame.index.get_level_values("ticker").isin(UNIVERSE)].copy()
    X = _rank_standardise(f, FACTORS)
    resid = f["fwd"] - f["beta"].fillna(1.0) * f["mkt_fwd"]
    # Scale by expected volatility over the holding period (ATR x sqrt(h))
    y = (resid / (f["atr"] * 100 * math.sqrt(HORIZON))).clip(-TARGET_CLIP, TARGET_CLIP)
    y = y - y.groupby(level="date").transform("mean")
    meta = f[["fwd", "atr", "gap_z"]].assign(resid=resid)
    return X, y, meta


def _time_weights(dates, all_dates, half_life):
    pos = pd.Index(all_dates).get_indexer(dates)
    return 0.5 ** ((pos.max() - pos) / half_life)


def _ridge(X, y, w, lam, prior=None):
    """Weighted ridge, shrinking toward `prior` (default zero)."""
    k = X.shape[1]
    prior = np.zeros(k) if prior is None else prior
    pen = lam * w.sum()
    A = X.T @ (X * w[:, None]) + pen * np.eye(k)
    return np.linalg.solve(A, X.T @ (w * y) + pen * prior)


_SIGNS = np.array([PRIOR_SIGNS[f] for f in FACTORS], dtype=float)


def _fit_stage1(X, y, w):
    """Prior-anchored fit: scale the literature composite to the data, then
    let individual weights deviate from it under PRIOR_STRENGTH shrinkage."""
    comp = X @ _SIGNS
    scale = float((w * comp * y).sum() / max((w * comp * comp).sum(), 1e-12))
    return _ridge(X, y, w, PRIOR_STRENGTH, prior=scale * _SIGNS)


# ------------------------------------------------------------------ metrics

def _spearman(a, b):
    ra, rb = pd.Series(a).rank().values, pd.Series(b).rank().values
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def _day_stats(pred, meta_day):
    ic = _spearman(pred, meta_day["resid"].values)
    n = len(pred)
    k = max(1, int(n * QUANTILE))
    order = np.argsort(pred)
    # Beta-hedged (market-neutral) returns: what a long/short book that
    # hedges its market exposure actually earns.
    ret = meta_day["resid"].values
    spread = ret[order[-k:]].mean() - ret[order[:k]].mean()
    return ic, spread


def _summarise(rows):
    """rows: list of (ic, spread). -> dict of desk-style stats."""
    if not rows:
        return None
    # Each row is one day's portfolio held HORIZON sessions; consecutive
    # rows overlap, so t-stats/Sharpe are deflated by sqrt(HORIZON) and
    # returns/costs are expressed per day of holding.
    h = HORIZON
    ic = np.array([r[0] for r in rows], dtype=float)
    ic = ic[~np.isnan(ic)]
    sp = np.array([r[1] for r in rows], dtype=float)
    net = sp - COST_PCT
    ann = lambda x: x.mean() / x.std() * math.sqrt(252 / h) if x.std() > 0 else 0.0
    return {
        "days": len(rows),
        "ic": float(ic.mean()) if len(ic) else 0.0,
        "ic_t": float(ic.mean() / ic.std() * math.sqrt(len(ic) / h)) if len(ic) > 1 and ic.std() > 0 else 0.0,
        "ic_pos": float((ic > 0).mean()) if len(ic) else 0.0,
        "gross": float(sp.mean() / h), "net": float(net.mean() / h),
        "sharpe_gross": float(ann(sp)), "sharpe_net": float(ann(net)),
        "ls_hit": float((sp > 0).mean()),
    }


# ------------------------------------------------------------------ stage 1

def walk_forward_stage1(X, y, meta):
    """Out-of-sample predictions for every labelled day after warm-up.
    Returns (oos_pred Series, stats rows for model and reversal baseline)."""
    labelled = y.dropna()
    dates = sorted(labelled.index.get_level_values("date").unique())
    oos, model_rows, rev_rows = [], [], []
    beta = None
    for i in range(WARMUP_DAYS, len(dates)):
        d = dates[i]
        if beta is None or (i - WARMUP_DAYS) % REFIT_EVERY == 0:
            # Embargo: a day's label needs HORIZON sessions of future prices,
            # so only days whose label was fully known before day i are used.
            last_train = i - HORIZON
            train = labelled.loc[dates[0]:dates[last_train]]
            Xt = X.loc[train.index].values
            w = _time_weights(train.index.get_level_values("date"), dates[:last_train + 1], HALF_LIFE_DAYS)
            beta = _fit_stage1(Xt, train.values, w)
        day_idx = labelled.loc[[d]].index
        p = X.loc[day_idx].values @ beta
        oos.append(pd.Series(p, index=day_idx))
        m = meta.loc[day_idx]
        model_rows.append(_day_stats(p, m))
        rev_rows.append(_day_stats(-X.loc[day_idx, "r1_z"].values, m))
    oos = pd.concat(oos) if oos else pd.Series(dtype=float)
    return oos, model_rows, rev_rows


def fit_stage1(X, y):
    labelled = y.dropna()
    dates = sorted(labelled.index.get_level_values("date").unique())
    w = _time_weights(labelled.index.get_level_values("date"), dates, HALF_LIFE_DAYS)
    return _fit_stage1(X.loc[labelled.index].values, labelled.values, w)


# ------------------------------------------------------------------ stage 2 (sentiment)

def _load_live_records():
    if not os.path.isdir(LIVE_DIR):
        return {}
    out = {}
    for fn in sorted(os.listdir(LIVE_DIR)):
        if fn.endswith(".json"):
            with open(os.path.join(LIVE_DIR, fn)) as f:
                out[fn[:-5]] = json.load(f)
    return out


def _stage2_matrix(rec, tickers):
    """Stage-2 features for one day's tickers from its live record."""
    sec = rec.get("sectors", {})
    rows = []
    for t in tickers:
        s = rec.get("tickers", {}).get(t, {})
        score = s.get("s", 0.0)
        n = s.get("n", 0)
        g = rec.get("pre_gap_z", {}).get(t, 0.0) or 0.0
        sect = sec.get(UNIVERSE.get(t, ("", ""))[1], {})
        rows.append([
            score if n > 0 else 0.0,
            score if n == 0 else 0.0,
            math.log1p(n),
            max(-4.0, min(4.0, g)) * (1.0 if n > 0 else 0.0),
            sect.get("score", 0.0) * sect.get("confidence", 0.0),
        ])
    return np.array(rows, dtype=float)


def stage2(y, oos1, live_records):
    """Fit sentiment overlay on stage-1 residuals over live days. Returns
    (coef or None, stats comparing stage1 vs stage1+2 out of sample)."""
    days = [d for d in sorted(live_records) if live_records[d].get("sentiment_ok")]
    usable = []
    for d in days:
        ts = pd.Timestamp(d)
        if ts not in oos1.index.get_level_values("date"):
            continue
        idx = oos1.loc[[ts]].index
        tickers = idx.get_level_values("ticker")
        Z = _stage2_matrix(live_records[d], tickers)
        resid = (y.loc[idx] - oos1.loc[idx]).values
        usable.append((d, idx, Z, resid))
    if len(usable) < MIN_LIVE_DAYS:
        return None, len(usable), None, None

    def fit(chunk):
        Z = np.vstack([u[2] for u in chunk])
        r = np.concatenate([u[3] for u in chunk])
        pos = np.concatenate([[i] * len(u[3]) for i, u in enumerate(chunk)])
        w = 0.5 ** ((pos.max() - pos) / STAGE2_HALF_LIFE)
        return _ridge(Z, r, w, STAGE2_RIDGE)

    base_rows, combo_rows = [], []
    for k in range(MIN_LIVE_DAYS + HORIZON - 1, len(usable)):
        coef = fit(usable[:k - HORIZON + 1])  # embargo: labels must be complete
        d, idx, Z, _ = usable[k]
        p1 = oos1.loc[idx].values
        meta_day = _META.loc[idx]
        base_rows.append(_day_stats(p1, meta_day))
        combo_rows.append(_day_stats(p1 + Z @ coef, meta_day))
    base, combo = _summarise(base_rows), _summarise(combo_rows)
    if combo:
        # Paired test on the daily IC improvement: is sentiment's lift real?
        diff = np.array([c[0] - b[0] for b, c in zip(base_rows, combo_rows)], dtype=float)
        diff = diff[~np.isnan(diff)]
        combo["lift_t"] = (float(diff.mean() / diff.std() * math.sqrt(len(diff) / HORIZON))
                           if len(diff) > 1 and diff.std() > 0 else 0.0)
    return fit(usable), len(usable), base, combo


_META = None  # set in run_quant; stage2 needs realised returns


# ------------------------------------------------------------------ daily entry point

def format_ranking_for_llm(ranking):
    hold = "today, open to close" if HORIZON == 1 else f"over {HORIZON} sessions"
    fmt = lambda xs: ", ".join(f"{t} ({v:+.2f}%)" for t, v in xs)
    return (
        "QUANT MODEL RANKING (validated out of sample; expected return vs the market, "
        f"{hold}):\n"
        f"  Strongest: {fmt(ranking['long'])}\n"
        f"  Weakest:   {fmt(ranking['short'])}\n"
        "  Prefer Buys from the strongest list and Shorts from the weakest. If you go against "
        "the model on a name, say why in the reasoning."
    )


def save_live_record(today, frame_today, sentiment, ranking):
    os.makedirs(LIVE_DIR, exist_ok=True)
    sentiment = sentiment or {}
    rec = {
        "date": today.isoformat(),
        "sentiment_ok": bool(sentiment),
        "market": sentiment.get("market", {}),
        "sectors": sentiment.get("sectors", {}),
        "tickers": {
            t: {"s": round(v["score"] * v["confidence"], 4), "n": int(v.get("fresh_n", 0))}
            for t, v in sentiment.get("tickers", {}).items()
        },
        "pre_gap_z": {t: round(float(g), 4) for t, g in frame_today["gap_z"].items()
                      if t in UNIVERSE and not pd.isna(g)},
        "ranking": ranking,
    }
    with open(os.path.join(LIVE_DIR, f"{today.isoformat()}.json"), "w") as f:
        json.dump(rec, f, separators=(",", ":"))


def run_quant(today, frame, sentiment):
    """frame: factors.compute_features() output incl. today's live row.
    Returns (brief_text, ranking_for_llm_or_None). Never raises."""
    global _META
    try:
        X, y, meta = prepare(frame)
        _META = meta
        live_ts = pd.Timestamp(today)
        have_live = live_ts in X.index.get_level_values("date")

        oos1, model_rows, rev_rows = walk_forward_stage1(X, y, meta)
        coef1 = fit_stage1(X, y)

        # Sentiment overlay — today's record is saved first so it counts from today.
        live_records = _load_live_records()
        if have_live and today.weekday() < 5:
            live_records[today.isoformat()] = {}  # placeholder until saved below
        coef2, n_live, base2, combo2 = stage2(y, oos1, {k: v for k, v in live_records.items() if v})

        lines = ["\U0001F4D0 QUANT MODEL: market-neutral ranking of ~110 large caps"]
        ranking = None
        if have_live:
            day = X.loc[[live_ts]]
            tickers = day.index.get_level_values("ticker")
            pred = day.values @ coef1
            if coef2 is not None and sentiment:
                tmp = {"tickers": {t: {"s": v["score"] * v["confidence"], "n": v.get("fresh_n", 0)}
                                   for t, v in sentiment.get("tickers", {}).items()},
                       "sectors": sentiment.get("sectors", {}),
                       "pre_gap_z": frame.loc[live_ts]["gap_z"].to_dict()}
                pred = pred + _stage2_matrix(tmp, tickers) @ coef2
            atr_pct = frame.loc[live_ts].loc[tickers, "atr"].values * 100
            exp_pct = pred * atr_pct * math.sqrt(HORIZON)  # expected return vs market over the hold, %
            order = np.argsort(exp_pct)
            fmt = lambda i: f"{tickers[i]} {exp_pct[i]:+.2f}%"
            longs = [fmt(i) for i in order[::-1][:6]]
            shorts = [fmt(i) for i in order[:6]]
            ranking = {"long": [[tickers[i], round(float(exp_pct[i]), 3)] for i in order[::-1][:8]],
                       "short": [[tickers[i], round(float(exp_pct[i]), 3)] for i in order[:8]]}
            hold = "today (open to close)" if HORIZON == 1 else f"buying at today's open, holding {HORIZON} sessions"
            lines.append(f"  Expected return vs the market, {hold}:")
            lines.append(f"    Strongest: {', '.join(longs)}")
            lines.append(f"    Weakest:   {', '.join(shorts)}")
            if today.weekday() < 5:
                save_live_record(today, frame.loc[live_ts], sentiment, ranking)

        full = _summarise(model_rows)
        recent = _summarise(model_rows[-RECENT_DAYS:])
        rev = _summarise(rev_rows)
        price_ok = bool(full and recent and full["ic_t"] >= PROMOTION["ic_t"]
                        and recent["ic"] > PROMOTION["recent_ic"] and full["net"] > PROMOTION["net_ls"])
        # Or: sentiment overlay has proven a significant lift AND the combined
        # model is significant on its own live record.
        sentiment_ok = bool(combo2 and combo2.get("lift_t", 0) >= 2
                            and combo2["ic_t"] >= 2 and combo2["net"] > 0)
        promoted = price_ok or sentiment_ok

        if full:
            lines.append(f"\n  Track record, out of sample (each day predicted only from earlier data):")
            for name, s in ((f"all {full['days']} days", full), (f"last {recent['days']} days", recent),
                            ("1-day reversal only", rev)):
                lines.append(
                    f"    {name:<20} IC {s['ic']:+.3f} (t={s['ic_t']:+.1f}, >0 on {s['ic_pos'] * 100:.0f}% of days)"
                    f" | top-vs-bottom 20%: {s['gross']:+.3f}%/day gross, {s['net']:+.3f}%/day after costs,"
                    f" Sharpe {s['sharpe_net']:+.1f}")
            lines.append("    (IC = how well the ranking matches reality; around +0.02 with t > 2.5 is"
                         " a real, tradable edge. Costs assume 3bp per trade.)")

        if coef2 is None:
            lines.append(f"  News-sentiment add-on: collecting data ({n_live}/{MIN_LIVE_DAYS} trading days).")
        elif base2 and combo2:
            t = combo2.get("lift_t", 0.0)
            verdict = ("adds a real edge" if t >= 2 else "makes it worse" if t <= -2
                       else "no significant difference yet")
            lines.append(f"  News-sentiment add-on ({base2['days']} live days): IC {combo2['ic']:+.3f} with"
                         f" sentiment vs {base2['ic']:+.3f} without (lift t={t:+.1f}): {verdict}.")
            lines.append("    Sentiment weights: " + ", ".join(
                f"{n} {c:+.2f}" for n, c in zip(STAGE2_FEATURES, coef2)))

        top = np.argsort(-np.abs(coef1))[:5]
        lines.append("  What's driving it now: " + ", ".join(
            f"{FACTOR_LABELS[FACTORS[i]]} {'+' if coef1[i] > 0 else '-'}" for i in top))
        lines.append("  Status: " + ("PROMOTED: ranking is fed into the AI trade plan." if promoted else
                     f"SHADOW: not used by the AI plan until IC t-stat >= {PROMOTION['ic_t']},"
                     " recent IC > 0 and positive after-cost returns."))
        return "\n".join(lines), (ranking if promoted else None)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return f"\U0001F4D0 QUANT MODEL: failed today ({type(e).__name__}: {e})", None
