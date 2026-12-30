"""
rlvr_metrics.py

Scores for held-out predictions, with the uncertainty that belongs next to them. A prediction row needs
ticker, as_of_date, realized_return_pct and verdict (None if the answer could not be read, scored as wrong).
"""

import math
import random
from collections import defaultdict
from typing import List

from app.training.rlvr_split import true_verdict

VERDICTS = ("Buy", "Hold", "Sell")


def is_correct(row: dict) -> bool:
    return row["verdict"] == true_verdict(row["realized_return_pct"])


def wilson_interval(correct: int, n: int, z: float = 1.96):
    if n == 0:
        return None
    p = correct / n
    center = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (center - spread) / (1 + z * z / n), (center + spread) / (1 + z * z / n)


def score(rows: List[dict]) -> dict:
    n, correct = len(rows), sum(map(is_correct, rows))
    truth = [true_verdict(r["realized_return_pct"]) for r in rows]
    recalls = [
        sum(is_correct(r) for r, t in zip(rows, truth) if t == v) / truth.count(v) for v in VERDICTS if v in truth
    ]
    predicted = {v: sum(r["verdict"] == v for r in rows) for v in VERDICTS}
    return {
        "n": n, "correct": correct, "accuracy": correct / n, "ci95": wilson_interval(correct, n),
        "always_buy": truth.count("Buy") / n,
        "balanced_accuracy": sum(recalls) / len(recalls),  # always one answer scores 1/3, whatever the market did
        "unreadable": sum(r["verdict"] is None for r in rows),
        # what the same answers would score if they were dealt to the companies at random
        "shuffled_accuracy": sum(predicted[v] * truth.count(v) for v in VERDICTS) / n**2,
        "predicted": predicted,
        "actual": {v: truth.count(v) for v in VERDICTS},
    }


def compare(rows: List[dict], baseline: List[dict], reps: int = 5000, seed: int = 0) -> dict:
    """Paired difference in accuracy on the same examples. "better" only if the whole interval is above zero.

    The bootstrap draws whole tickers, because two rows of one company are not independent."""
    def key(r):
        return r["ticker"], r["as_of_date"]

    base = {key(r): is_correct(r) for r in baseline}
    if len(base) != len(baseline) or {key(r) for r in rows} != set(base) or len(rows) != len(base):
        raise ValueError("both prediction sets must cover exactly the same examples")

    by_ticker = defaultdict(list)
    for r in rows:
        by_ticker[r["ticker"]].append(int(is_correct(r)) - int(base[key(r)]))
    clusters = [(sum(d), len(d)) for d in by_ticker.values()]
    rng = random.Random(seed)
    means = []
    for _ in range(reps):
        sample = rng.choices(clusters, k=len(clusters))
        means.append(sum(s for s, _ in sample) / sum(n for _, n in sample))
    means.sort()
    low, high = means[int(0.025 * reps)], means[int(0.975 * reps)]

    differences = [d for ds in by_ticker.values() for d in ds]
    gained, lost = differences.count(1), differences.count(-1)
    return {
        "difference": sum(differences) / len(differences), "ci95": (low, high), "gained": gained, "lost": lost,
        "mcnemar_p": _exact_binomial_p(gained, lost), "better": low > 0,
    }


def _exact_binomial_p(gained: int, lost: int) -> float:
    n = gained + lost
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(gained, lost) + 1)) / 2 ** n
    return min(1.0, 2 * tail)
