"""Prediction tracking and learning system.

Saves daily predictions, grades them against actual outcomes the next day,
and builds a track record the AI uses to improve future calls.
"""

import json
import os
from datetime import datetime, date, timedelta

import yfinance as yf

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
PREDICTIONS_FILE = os.path.join(DATA_DIR, "predictions.json")
TRACK_RECORD_FILE = os.path.join(DATA_DIR, "track_record.json")


def as_bool(value):
    """Older track_record entries stored `correct` as the strings "True"/"False"
    (numpy bools serialized via default=str). "False" is truthy in Python, so
    always read it through this."""
    return value is True or value == "True" or value == "true"


def _ensure_data_dir():
    os.makedirs(DATA_DIR, exist_ok=True)


def _load_json(path):
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return {}


def _save_json(path, data):
    _ensure_data_dir()
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)


def save_predictions(predictions):
    """Save today's AI predictions for grading tomorrow.

    Args:
        predictions: dict with keys like:
            {
                "date": "2026-04-07",
                "trade_ideas": [
                    {"ticker": "XLE", "direction": "Buy", "reason": "..."},
                    ...
                ],
                "sectors_favor": ["Energy", "Financials"],
                "sectors_avoid": ["Consumer Disc", "Healthcare"],
                "risk_level": "Extreme",
                "sector_calls": [
                    {"sector": "Energy", "etf": "XLE", "direction": "Bullish"},
                    ...
                ]
            }
    """
    all_preds = _load_json(PREDICTIONS_FILE)
    today = date.today().isoformat()
    predictions["date"] = today
    all_preds[today] = predictions
    _save_json(PREDICTIONS_FILE, all_preds)
    print(f"  Saved {len(predictions.get('trade_ideas', []))} predictions for grading tomorrow")


SECTOR_ETFS = {
    "energy": "XLE", "tech": "XLK", "technology": "XLK",
    "financials": "XLF", "healthcare": "XLV",
    "consumer disc": "XLY", "consumer discretionary": "XLY",
    "consumer staples": "XLP", "industrials": "XLI",
    "utilities": "XLU", "real estate": "XLRE", "materials": "XLB",
}

MAX_DAYS_TO_WAIT_FOR_GRADING = 10  # give up grading an idea (skip, don't block) after this many days


def _price_move_since(ticker, pred_date_str):
    """Return the open-to-close move of the trading session the call was made
    for: the first trading day on/after pred_date_str. The brief goes out
    before the open with "catalyst TODAY" ideas entered "at market open", so
    that session is what the call is actually betting on (not the next day).

    Returns (entry_open, session_date, exit_close, session_date, actual_pct)
    or None if that session hasn't closed yet.
    """
    import math

    pred_date = datetime.strptime(pred_date_str, "%Y-%m-%d").date()
    t = yf.Ticker(ticker)
    hist = t.history(start=pred_date.isoformat(), end=(pred_date + timedelta(days=21)).isoformat())
    if hist.empty:
        return None

    hist.index = hist.index.date
    # Exclude today: its daily bar may be a partial, still-trading session.
    trading_days = sorted(d for d in hist.index if pred_date <= d < date.today())
    if not trading_days:
        return None

    session = trading_days[0]
    entry_open = float(hist.loc[session]["Open"])
    exit_close = float(hist.loc[session]["Close"])

    if math.isnan(entry_open) or math.isnan(exit_close) or entry_open == 0:
        return None

    actual_pct = ((exit_close - entry_open) / entry_open) * 100
    return entry_open, session, exit_close, session, actual_pct


FLAT_THRESHOLD_PCT = 0.1  # moves this small are a push: neither right nor wrong


def grade_pending_predictions():
    """Grade every not-yet-graded prediction, exactly once each, anchored to
    the trading day the call was actually made (not to whatever day the
    grading code happens to run). Predictions that can't be resolved yet
    (not enough trading days have passed) are left pending for a future run;
    predictions stuck for more than MAX_DAYS_TO_WAIT_FOR_GRADING days are
    finalized with whichever ideas *could* be resolved, dropping the rest so
    a single bad ticker can't block a prediction from ever closing out.

    Returns: list of prediction_date strings that were newly graded this run.
    """
    all_preds = _load_json(PREDICTIONS_FILE)
    track = _load_json(TRACK_RECORD_FILE)
    today = date.today()
    newly_graded = []

    for pred_date_str, pred in sorted(all_preds.items()):
        if pred.get("graded"):
            continue
        try:
            pred_date = datetime.strptime(pred_date_str, "%Y-%m-%d").date()
        except ValueError:
            continue
        if pred_date >= today:
            continue  # can't grade same-day/future predictions yet

        days_old = (today - pred_date).days
        give_up = days_old > MAX_DAYS_TO_WAIT_FOR_GRADING
        still_pending = False

        result = {
            "prediction_date": pred_date_str,
            "graded_date": today.isoformat(),
            "trade_grades": [],
            "sector_grades": [],
            "total_correct": 0,
            "total_calls": 0,
            "pushes": 0,
            # Calls the supervisor model vetoed (downgraded to Watch). Graded
            # with their ORIGINAL direction but NOT counted in the totals, so
            # we can measure whether the supervisor's vetoes actually help.
            "vetoed_grades": [],
        }

        spy_cache = []

        def spy_move():
            if not spy_cache:
                try:
                    m = _price_move_since("SPY", pred_date_str)
                except Exception:
                    m = None
                spy_cache.append(m[4] if m else None)
            return spy_cache[0]

        def grade(symbol, direction):
            """Returns a (correct, actual_pct, session) tuple, "push", or None
            when the session hasn't resolved yet (flags still_pending)."""
            nonlocal still_pending
            try:
                move = _price_move_since(symbol, pred_date_str)
            except Exception:
                move = None
            if move is None:
                if not give_up:
                    still_pending = True
                return None
            _, _, _, session, actual_pct = move
            if abs(actual_pct) <= FLAT_THRESHOLD_PCT:
                return "push"
            predicted_up = direction in ["buy", "bullish", "long", "favor"]
            predicted_down = direction in ["sell", "short", "bearish", "avoid"]
            correct = bool((predicted_up and actual_pct > 0) or (predicted_down and actual_pct < 0))
            return correct, actual_pct, session

        def record(bucket, g, fields):
            if g is None:
                return
            if g == "push":
                if bucket != "vetoed_grades":
                    result["pushes"] += 1
                return
            correct, actual_pct, session = g
            if bucket != "vetoed_grades":
                result["total_calls"] += 1
                result["total_correct"] += correct
            entry = {
                **fields,
                "actual_move": f"{actual_pct:+.2f}%",
                "correct": correct,
                "graded_against": session.isoformat(),
            }
            # Relative to the market: did the call add anything beyond
            # riding the day's overall move? (Informational; doesn't change
            # `correct`, which stays plain direction.)
            spy = spy_move()
            if spy is not None:
                sign = 1 if fields.get("predicted") in ("buy", "bullish", "long", "favor") else -1
                entry["vs_spy"] = f"{actual_pct - spy:+.2f}%"
                entry["beat_spy"] = bool(sign * (actual_pct - spy) > 0)
            result[bucket].append(entry)

        for idea in pred.get("trade_ideas", []):
            ticker = idea.get("ticker", "")
            direction = idea.get("direction", "").lower()
            original = (idea.get("original_direction") or "").lower()
            if not ticker:
                continue
            if direction != "watch":
                fields = {"ticker": ticker, "predicted": direction}
                if idea.get("expected_move_pct") is not None:
                    fields["expected_move"] = f"{idea['expected_move_pct']:+.2f}%"
                record("trade_grades", grade(ticker, direction), fields)
            elif original and original != "watch":
                record("vetoed_grades", grade(ticker, original),
                       {"ticker": ticker, "predicted": original,
                        "veto_reason": idea.get("review_note", "")})

        graded_etfs = set()
        for bucket, calls in (("sector_grades", pred.get("sector_calls", [])),
                              ("vetoed_grades", pred.get("vetoed_sector_calls", []))):
            for call in calls:
                sector = call.get("sector", "").lower()
                direction = call.get("direction", "").lower()
                etf = SECTOR_ETFS.get(sector, call.get("etf", ""))
                # Old parser recorded e.g. "Consumer Disc" AND "Consumer
                # Discretionary" for one call — grade each ETF once.
                if not etf or etf in graded_etfs:
                    continue
                graded_etfs.add(etf)
                fields = {"sector": call.get("sector", sector), "etf": etf, "predicted": direction}
                if bucket == "vetoed_grades":
                    fields["veto_reason"] = call.get("review_note", "")
                record(bucket, grade(etf, direction), fields)

        if still_pending:
            continue  # not enough trading days have elapsed yet; try again next run

        result["accuracy"] = (
            round(result["total_correct"] / result["total_calls"] * 100, 1)
            if result["total_calls"] > 0 else None
        )

        track[pred_date_str] = result
        pred["graded"] = True
        newly_graded.append(pred_date_str)

    if newly_graded:
        _save_json(PREDICTIONS_FILE, all_preds)
        _save_json(TRACK_RECORD_FILE, track)

    return newly_graded


def get_learning_context(lookback_days=14):
    """Build a learning context string from recent track record.

    Returns a formatted string summarizing recent prediction accuracy,
    common mistakes, and patterns to adjust for.
    """
    track = _load_json(TRACK_RECORD_FILE)
    if not track:
        return ""

    # Get recent entries
    cutoff = (date.today() - timedelta(days=lookback_days)).isoformat()
    recent = {k: v for k, v in track.items() if k >= cutoff}
    if not recent:
        return ""

    # Aggregate stats
    total_correct = 0
    total_calls = 0
    sector_misses = {}  # Track which sectors we get wrong most
    ticker_misses = {}  # Track which tickers we get wrong most
    direction_bias = {"bullish_correct": 0, "bullish_total": 0,
                      "bearish_correct": 0, "bearish_total": 0}
    wrong_calls = []    # Recent wrong calls for learning

    for date_key, result in sorted(recent.items()):
        total_correct += result.get("total_correct", 0)
        total_calls += result.get("total_calls", 0)

        for grade in result.get("trade_grades", []) + result.get("sector_grades", []):
            direction = grade.get("predicted", "").lower()
            correct = as_bool(grade.get("correct"))

            if direction in ["buy", "bullish", "long"]:
                direction_bias["bullish_total"] += 1
                direction_bias["bullish_correct"] += correct
            elif direction in ["sell", "short", "bearish"]:
                direction_bias["bearish_total"] += 1
                direction_bias["bearish_correct"] += correct

            if correct:
                continue
            if "ticker" in grade:
                ticker = grade.get("ticker", "")
                ticker_misses[ticker] = ticker_misses.get(ticker, 0) + 1
                wrong_calls.append(
                    f"  - {date_key}: Called {direction.upper()} on {ticker}, "
                    f"actual was {grade.get('actual_move', '?')}"
                )
            else:
                sector = grade.get("sector", "")
                sector_misses[sector] = sector_misses.get(sector, 0) + 1
                wrong_calls.append(
                    f"  - {date_key}: Called {direction.upper()} on "
                    f"{sector} ({grade.get('etf', '')}), actual was {grade.get('actual_move', '?')}"
                )

    if total_calls == 0:
        return ""

    accuracy = round(total_correct / total_calls * 100, 1)
    rel = [as_bool(g["beat_spy"]) for r in recent.values()
           for g in r.get("trade_grades", []) + r.get("sector_grades", []) if "beat_spy" in g]

    # Build learning summary
    lines = [
        f"\n=== YOUR TRACK RECORD (last {lookback_days} days) ===",
        f"Overall accuracy: {accuracy}% ({total_correct}/{total_calls} correct)",
    ]
    if rel:
        lines.append(
            f"Beat the market (SPY) in the called direction: {round(sum(rel) / len(rel) * 100, 1)}% "
            f"({sum(rel)}/{len(rel)}). This is the real test of skill: a Buy that rose less than "
            "the market added nothing.")

    # Directional bias check
    if direction_bias["bullish_total"] > 0:
        bull_acc = round(direction_bias["bullish_correct"] / direction_bias["bullish_total"] * 100, 1)
        lines.append(f"Bullish call accuracy (trades + sectors): {bull_acc}% ({direction_bias['bullish_correct']}/{direction_bias['bullish_total']})")
    if direction_bias["bearish_total"] > 0:
        bear_acc = round(direction_bias["bearish_correct"] / direction_bias["bearish_total"] * 100, 1)
        lines.append(f"Bearish call accuracy (trades + sectors): {bear_acc}% ({direction_bias['bearish_correct']}/{direction_bias['bearish_total']})")

    # Sectors we keep getting wrong
    if sector_misses:
        worst_sectors = sorted(sector_misses.items(), key=lambda x: x[1], reverse=True)[:3]
        lines.append(f"\nSectors you've been WRONG on most: {', '.join(f'{s} ({c}x)' for s, c in worst_sectors)}")
        lines.append("  -> Be extra cautious with directional calls on these sectors")

    # Tickers we keep getting wrong
    if ticker_misses:
        worst_tickers = sorted(ticker_misses.items(), key=lambda x: x[1], reverse=True)[:3]
        lines.append(f"Tickers you've been WRONG on most: {', '.join(f'{t} ({c}x)' for t, c in worst_tickers)}")
        lines.append("  -> Reconsider your assumptions about these names")

    # Recent wrong calls for direct learning
    if wrong_calls:
        lines.append(f"\nRecent WRONG calls to learn from:")
        lines.extend(wrong_calls[-10:])  # Last 10 wrong calls

    lines.append("\nUse this track record to calibrate your confidence. If you've been wrong on a sector or ticker recently, either flip your bias or downgrade to 'Watch' instead of a directional call.")
    lines.append("=== END TRACK RECORD ===\n")

    return "\n".join(lines)


def supervisor_stats(lookback_days=30):
    """Compare graded calls the supervisor KEPT against the calls it VETOED
    (shadow-graded with their original direction). If vetoed calls score
    worse than kept ones, the supervisor is earning its keep.

    Only counts days where a review actually ran. Returns None if there's
    no reviewed day in the window yet.
    """
    track = _load_json(TRACK_RECORD_FILE)
    preds = _load_json(PREDICTIONS_FILE)
    cutoff = (date.today() - timedelta(days=lookback_days)).isoformat()
    kept = [0, 0]
    vetoed = [0, 0]
    days = 0
    for d, r in track.items():
        if d < cutoff or not preds.get(d, {}).get("reviewed_by"):
            continue
        days += 1
        for g in r.get("trade_grades", []) + r.get("sector_grades", []):
            kept[0] += as_bool(g.get("correct"))
            kept[1] += 1
        for g in r.get("vetoed_grades", []):
            vetoed[0] += as_bool(g.get("correct"))
            vetoed[1] += 1
    if not days:
        return None
    pct = lambda c, n: round(c / n * 100, 1) if n else None
    return {
        "days": days,
        "kept_correct": kept[0], "kept_total": kept[1], "kept_accuracy": pct(*kept),
        "vetoed_correct": vetoed[0], "vetoed_total": vetoed[1], "vetoed_accuracy": pct(*vetoed),
    }


def format_grading_section():
    """Format newly-resolved prediction grades for the daily brief.

    Grades every prediction that just became resolvable (each graded exactly
    once, ever) rather than re-scoring old calls against unrelated days.
    """
    newly_graded = grade_pending_predictions()
    if not newly_graded:
        return ""

    track = _load_json(TRACK_RECORD_FILE)
    lines = ["\U0001F4CA SCORECARD"]

    for pred_date_str in newly_graded:
        results = track.get(pred_date_str)
        if not results:
            continue

        lines.append(f"\n  Grading {pred_date_str}'s calls:")
        if results["accuracy"] is not None:
            emoji = "\u2705" if results["accuracy"] >= 60 else "\u26A0\uFE0F" if results["accuracy"] >= 40 else "\u274C"
            lines.append(f"  {emoji} Accuracy: {results['accuracy']}% ({results['total_correct']}/{results['total_calls']} correct)")

        for grade in results.get("trade_grades", []):
            icon = "\u2705" if grade["correct"] else "\u274C"
            vs = f" (vs SPY {grade['vs_spy']})" if grade.get("vs_spy") else ""
            lines.append(
                f"  {icon} {grade['ticker']}: called {grade['predicted'].upper()}, "
                f"moved {grade['actual_move']}{vs}"
            )

        for grade in results.get("sector_grades", []):
            icon = "\u2705" if grade["correct"] else "\u274C"
            lines.append(
                f"  {icon} {grade['sector']} ({grade['etf']}): called {grade['predicted'].upper()}, "
                f"moved {grade['actual_move']}"
            )

        for grade in results.get("vetoed_grades", []):
            # From the supervisor's point of view: a vetoed call that would
            # have LOST is a good veto.
            icon = "\U0001F6E1\uFE0F good veto" if not grade["correct"] else "\U0001F4B8 missed winner"
            name = grade.get("ticker") or f"{grade.get('sector')} ({grade.get('etf')})"
            lines.append(
                f"  {icon}: {name} {grade['predicted'].upper()} (vetoed), moved {grade['actual_move']}"
            )

    stats = supervisor_stats()
    if stats:
        kept = f"{stats['kept_accuracy']}% ({stats['kept_correct']}/{stats['kept_total']})" if stats["kept_total"] else "n/a"
        vetoed = f"{stats['vetoed_accuracy']}% ({stats['vetoed_correct']}/{stats['vetoed_total']})" if stats["vetoed_total"] else "n/a"
        lines.append(f"\n  Supervisor, last {stats['days']} reviewed days: kept calls {kept} vs vetoed calls {vetoed}")
        lines.append("  (the supervisor is helping if vetoed calls score LOWER than kept calls)")

    return "\n".join(lines)
