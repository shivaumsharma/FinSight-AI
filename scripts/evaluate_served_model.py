"""
evaluate_served_model.py

Scores a model behind any OpenAI-compatible server (vLLM) on a held-out set, and measures latency and
throughput while doing it.

    vllm serve Qwen/Qwen2.5-1.5B-Instruct --enable-lora --lora-modules best=<run folder>
    python scripts/evaluate_served_model.py --model Qwen/Qwen2.5-1.5B-Instruct --out base.json
    python scripts/evaluate_served_model.py --model best --out best.json --baseline base.json --concurrency 1 8 32

The first concurrency level is also the one whose answers are scored. Decoding is greedy.
"""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.training.rlvr_metrics import compare, score
from app.training.rlvr_prompt import parse_verdict
from app.training.rollout_log import as_chat

DEFAULT_DATASET = Path(__file__).resolve().parent / "rlvr_data" / "heldout_117.jsonl"


def percentile(values, q):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


def ask(url, model, row, max_tokens):
    started = time.perf_counter()
    response = requests.post(f"{url}/chat/completions", timeout=300, json={
        "model": model, "messages": as_chat(row["prompt"]), "temperature": 0, "max_tokens": max_tokens,
    })
    response.raise_for_status()
    body = response.json()
    text = body["choices"][0]["message"]["content"] or ""
    return {
        "ticker": row["ticker"], "as_of_date": row["as_of_date"], "realized_return_pct": row["realized_return_pct"],
        "ticker_role": row.get("ticker_role"), "verdict": parse_verdict(text), "text": text,
        "seconds": time.perf_counter() - started, "output_tokens": body["usage"]["completion_tokens"],
    }


def run_all(url, model, rows, concurrency, max_tokens):
    started = time.perf_counter()
    with ThreadPoolExecutor(concurrency) as pool:
        answers = list(pool.map(lambda row: ask(url, model, row, max_tokens), rows))
    elapsed = time.perf_counter() - started
    seconds = [a["seconds"] for a in answers]
    return answers, {
        "concurrency": concurrency, "requests": len(rows),
        "latency_p50": percentile(seconds, 0.5), "latency_p95": percentile(seconds, 0.95),
        "requests_per_second": len(rows) / elapsed,
        "output_tokens_per_second": sum(a["output_tokens"] for a in answers) / elapsed,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://localhost:8000/v1")
    p.add_argument("--model", required=True)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--baseline", type=Path, help="An earlier --out file on the same dataset, for a paired comparison")
    p.add_argument("--concurrency", type=int, nargs="+", default=[8])
    p.add_argument("--max-tokens", type=int, default=256)
    args = p.parse_args(argv)

    rows = [json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    run_all(args.url, args.model, rows[: args.concurrency[0]], args.concurrency[0], args.max_tokens)  # warm-up
    answers, serving = None, []
    for level in args.concurrency:
        result, timing = run_all(args.url, args.model, rows, level, args.max_tokens)
        answers = answers or result
        serving.append(timing)

    report = {"model": args.model, "dataset": args.dataset.name, "score": score(answers), "serving": serving}
    if args.baseline:
        base = json.loads(args.baseline.read_text(encoding="utf-8"))
        report["vs_baseline"] = {"baseline": base["model"], **compare(answers, base["answers"])}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({**report, "answers": answers}, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
