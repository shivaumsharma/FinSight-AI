"""
build_rlvr_dataset_v3.py

Rebuilds the RLVR prompts with fixed 12-month returns and no overlap between training and held-out dates
(rules in app/training/rlvr_split.py). Raw Yahoo data is cached on disk, so an interrupted run resumes.

    python scripts/build_rlvr_dataset_v3.py              # about 1,000 tickers
    python scripts/build_rlvr_dataset_v3.py --limit 20   # quick check

Writes train.jsonl, val.jsonl and heldout_large.jsonl to --out. The original 117-example set is not touched;
its tickers are left out of all three files.
"""

import argparse
import json
import logging
import pickle
import sys
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

import phase2_backtest as bt
from app.training import rlvr_split as split
from app.training.rlvr_context import PointInTimeUnavailable, build_point_in_time_context

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "scripts" / "rlvr_data"
DEFAULT_CACHE = ROOT / "scripts" / "rlvr_raw_cache"
HELDOUT_117 = DEFAULT_OUT / "heldout_117.jsonl"


def fetch(ticker, cache_dir):
    path = cache_dir / f"{ticker}.pkl"
    if path.exists():
        return True
    for _ in range(3):
        try:
            raw = bt._fetch_raw_ticker_data(ticker)
            if not raw["price_history"].empty and not raw["income"].empty:
                path.write_bytes(pickle.dumps(raw))
                return True
        except Exception as e:
            print(f"  [retry] {ticker}: {e}", file=sys.stderr)
    return False


def build_rows(job):
    """All rows for one ticker. Runs in a worker process."""
    ticker, category, as_of_dates, cache_dir, market = job
    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)
    from app.analysis.financial_analysis import FinancialAnalysisBuilder
    from app.training.rlvr_prompt import render_prompt

    raw = pickle.loads((Path(cache_dir) / f"{ticker}.pkl").read_bytes())
    rows, skipped = [], []
    for as_of in as_of_dates:
        end = split.label_end(as_of)
        try:
            ctx, realized = build_point_in_time_context(ticker, pd.Timestamp(as_of), pd.Timestamp(end), market, raw)
            builder = FinancialAnalysisBuilder()
            summary = builder.build(ctx.normalized_financials)
            summary.update(builder.interpret(summary))
            rows.append({
                "ticker": ticker, "category": category, "as_of_date": as_of.isoformat(), "label_end": end.isoformat(),
                "prompt": render_prompt(ticker, summary, ctx.valuation_results),
                "realized_return_pct": round(realized, 2),
            })
        except PointInTimeUnavailable as e:
            skipped.append(str(e).split(": ", 1)[-1])
        except Exception as e:
            skipped.append(f"{type(e).__name__}: {e}"[:80])
    return rows, skipped


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    if split.label_end(split.HELDOUT_AS_OF) > date.today():
        raise SystemExit(f"Held-out returns are not known until {split.label_end(split.HELDOUT_AS_OF)}")

    universe = json.loads((ROOT / "scripts" / "ticker_universe.json").read_text(encoding="utf-8"))
    frozen = [json.loads(line)["ticker"] for line in HELDOUT_117.read_text(encoding="utf-8").splitlines() if line]
    roles = split.assign_tickers(universe, frozen)
    tickers = sorted(roles)[: args.limit]

    args.cache.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.workers) as pool:
        ok = dict(zip(tickers, pool.map(lambda t: fetch(t, args.cache), tickers)))
    print(f"Fetched {sum(ok.values())}/{len(tickers)} tickers", file=sys.stderr)
    market = bt._tz_naive(bt.yf.Ticker(bt.MARKET_BENCHMARK).history(period="10y"))

    jobs = [
        (t, universe[t], [*(split.TRAIN_AS_OF if roles[t] != "unseen" else ()), split.HELDOUT_AS_OF], str(args.cache), market)
        for t in tickers if ok[t]
    ]
    files, skips = {"train": [], "val": [], "heldout_large": []}, Counter()
    with ProcessPoolExecutor(args.workers) as pool:
        for rows, skipped in pool.map(build_rows, jobs, chunksize=4):
            skips.update(skipped)
            for row in rows:
                if row["as_of_date"] == split.HELDOUT_AS_OF.isoformat():
                    files["heldout_large"].append({**row, "ticker_role": roles[row["ticker"]]})
                else:
                    files[roles[row["ticker"]]].append(row)

    split.check_no_overlap(files["train"] + files["val"], files["heldout_large"])
    for name, rows in files.items():
        (args.out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")
        print(f"{name}: {len(rows)} rows, {dict(Counter(split.true_verdict(r['realized_return_pct']) for r in rows))}")
    print("Skipped:", skips.most_common(6))


if __name__ == "__main__":
    main()
