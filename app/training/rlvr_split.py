"""
rlvr_split.py

Who goes into train, validation and held-out, and over which dates.

The first datasets measured every return up to the day they were built, so training labels covered the same
months as the held-out window. Here every return covers exactly 12 months, and every training or validation
return ends before the held-out window starts.
"""

import random
from collections import defaultdict
from datetime import date
from typing import Dict, Iterable, List, Optional

from app.analysis.baseline_scoring import BUY_THRESHOLD, SELL_THRESHOLD

HORIZON_MONTHS = 12
HELDOUT_START = date(2025, 8, 24)  # as-of date of the original 117-example set's held-out window
# Yahoo keeps about four fiscal years, so two known years exist only from spring 2024. All three dates sit in one
# market year: more prompts, not more market conditions.
TRAIN_AS_OF = (date(2024, 4, 24), date(2024, 6, 24), date(2024, 8, 23))
HELDOUT_AS_OF = date(2025, 11, 24)

VAL_FRACTION = 0.1
UNSEEN_FRACTION = 0.3
SEED = 20261228


def label_end(as_of: date) -> date:
    """Last day of the return window (28 February when a leap day has no match)."""
    year = as_of.year + (as_of.month - 1 + HORIZON_MONTHS) // 12
    month = (as_of.month - 1 + HORIZON_MONTHS) % 12 + 1
    try:
        return as_of.replace(year=year, month=month)
    except ValueError:
        return as_of.replace(year=year, month=month, day=28)


def true_verdict(realized_return_pct: float) -> str:
    if realized_return_pct > BUY_THRESHOLD:
        return "Buy"
    return "Sell" if realized_return_pct < SELL_THRESHOLD else "Hold"


def assign_tickers(tickers: Iterable[str], excluded: Iterable[str]) -> Dict[str, str]:
    """ticker -> "train", "val" or "unseen". Excluded tickers (the 117 set's) get no role at all."""
    pool = sorted(set(tickers) - set(excluded))
    random.Random(SEED).shuffle(pool)
    n_val, n_unseen = round(len(pool) * VAL_FRACTION), round(len(pool) * UNSEEN_FRACTION)
    return {
        t: "val" if i < n_val else "unseen" if i < n_val + n_unseen else "train"
        for i, t in enumerate(pool)
    }


def check_no_overlap(train_rows: List[dict], heldout_rows: List[dict]) -> None:
    """Raises if any training return reaches into the held-out window."""
    if not train_rows or not heldout_rows:
        raise ValueError("train and held-out rows must both be non-empty")
    last_label = max(date.fromisoformat(r["label_end"]) for r in train_rows)
    first_heldout = min(date.fromisoformat(r["as_of_date"]) for r in heldout_rows)
    if last_label > first_heldout:
        raise ValueError(f"training returns run to {last_label}, past the held-out start {first_heldout}")


def balance_labels(rows: List[dict], seed: int = SEED, max_ratio: Optional[float] = 1.0) -> List[dict]:
    """Downsamples the bigger of Buy and Sell to max_ratio times the smaller; Hold is kept whole.

    Without this a policy can raise its reward by always answering Buy, which most of a rising market rewards.
    """
    groups = defaultdict(list)
    for row in rows:
        groups[true_verdict(row["realized_return_pct"])].append(row)
    if max_ratio is None or not groups["Buy"] or not groups["Sell"]:
        return list(rows)
    cap = round(min(len(groups["Buy"]), len(groups["Sell"])) * max_ratio)
    rng = random.Random(seed)
    kept = list(groups["Hold"])
    for verdict in ("Buy", "Sell"):
        group = groups[verdict]
        kept += group if len(group) <= cap else rng.sample(group, cap)
    rng.shuffle(kept)
    return kept
