"""
trace_summary.py

Averages latency, tokens and cost per report from the trace files app/core/tracing.py writes.

    python scripts/trace_summary.py                    # DATA_DIR/traces
    python scripts/trace_summary.py --dir some/traces
    python scripts/trace_summary.py --price 0.33 0.71  # what the same tokens would cost at these USD/M prices
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.tracing import TRACE_DIR


def load_reports(directory):
    """Finished reports only. Unreadable lines (a crash mid-write) are skipped."""
    reports = []
    for path in sorted(Path(directory).glob("traces_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("name") == "report" and row.get("ok"):
                reports.append(row)
    return reports


def summarize_reports(reports):
    """Means over reports. A cost is only averaged when every report has one."""
    if not reports:
        return None

    def mean(key, rows):
        values = [r[key] for r in rows]
        return None if None in values else statistics.fmean(values)

    steps = {}
    for r in reports:
        for s in r["steps"]:
            steps.setdefault(s["name"], []).append(s)
    keys = ("latency_seconds", "llm_calls", "input_tokens", "output_tokens", "cost_usd")
    return {
        "reports": len(reports),
        "models": sorted({m for r in reports for m in r["models"]}),
        "median_latency_seconds": statistics.median(r["latency_seconds"] for r in reports),
        **{key: mean(key, reports) for key in keys},
        "steps": {
            name: {"runs": len(rows), "failed": sum(not s["ok"] for s in rows), **{key: mean(key, rows) for key in keys}}
            for name, rows in steps.items()
        },
    }


def _money(value):
    return "unknown" if value is None else f"${value:.5f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default=str(TRACE_DIR))
    parser.add_argument("--price", nargs=2, type=float, metavar=("INPUT", "OUTPUT"))
    args = parser.parse_args()

    result = summarize_reports(load_reports(args.dir))
    if result is None:
        sys.exit(f"No finished reports in {args.dir}")

    print(f"Reports: {result['reports']}   Models: {', '.join(result['models']) or 'none'}")
    print(f"Latency: {result['latency_seconds']:.1f}s mean, {result['median_latency_seconds']:.1f}s median")
    print(f"Tokens:  {result['input_tokens']:.0f} in, {result['output_tokens']:.0f} out, {result['llm_calls']:.1f} LLM calls")
    print(f"Cost:    {_money(result['cost_usd'])} per report")
    if args.price:
        projected = (result["input_tokens"] * args.price[0] + result["output_tokens"] * args.price[1]) / 1_000_000
        print(f"Cost at ${args.price[0]}/${args.price[1]} per million tokens: {_money(projected)} per report")
    print(f"\n{'Step':<32}{'Runs':>5}{'Failed':>8}{'Latency':>10}{'Tokens in':>11}{'Tokens out':>12}{'Cost':>11}")
    for name, s in result["steps"].items():
        print(f"{name:<32}{s['runs']:>5}{s['failed']:>8}{s['latency_seconds']:>9.1f}s{s['input_tokens']:>11.0f}"
              f"{s['output_tokens']:>12.0f}{_money(s['cost_usd']):>11}")


if __name__ == "__main__":
    main()
