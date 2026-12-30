"""
summarize_grpo_runs.py

Turns finished run folders into the scaling table and the accuracy-vs-rollouts plot.

    python scripts/summarize_grpo_runs.py scripts/grpo_runs --plot docs/grpo_rollouts.png

Reads summary.json and rollout_summary.json from every folder, and eval_*.json when it is there.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def load_runs(root):
    runs = []
    for path in sorted(Path(root).glob("*/summary.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        rollouts = path.with_name("rollout_summary.json")
        if rollouts.exists():
            run["rollouts"] = {k: v for k, v in json.loads(rollouts.read_text(encoding="utf-8")).items() if k != "per_prompt"}
        run["evals"] = {p.stem[5:]: json.loads(p.read_text(encoding="utf-8"))["score"] for p in path.parent.glob("eval_*.json")}
        runs.append(run)
    return runs


def scaling_table(runs):
    """Runs named scale_*. Time per epoch is worked out from the measured rate, since these runs are short."""
    rows = sorted((r for r in runs if r["run_name"].startswith("scale_")), key=lambda r: r["gpus"])
    lines = ["| GPUs | Tokens per second | Speedup | Efficiency | Minutes per epoch | GPU use |", "|---:|---:|---:|---:|---:|---:|"]
    if not rows:
        return "\n".join(lines)
    first = rows[0]
    for r in rows:
        speedup = r["tokens_per_second"] / first["tokens_per_second"]
        use = "n/a" if r["gpu_utilisation"] is None else f"{r['gpu_utilisation']:.0f}%"
        lines.append(
            f"| {r['gpus']} | {r['tokens_per_second']:,.0f} | {speedup:.2f}x | {speedup * first['gpus'] / r['gpus']:.0%} "
            f"| {r['seconds'] / r['epochs'] / 60:.0f} | {use} |")
    return "\n".join(lines)


def rollout_points(runs, dataset):
    """rollouts per prompt -> [(accuracy, same answers shuffled, balanced accuracy, share of prompts with mixed rewards)]"""
    points = defaultdict(list)
    for r in runs:
        if r["run_name"].startswith("rollouts_") and dataset in r["evals"]:
            s = r["evals"][dataset]
            points[r["num_generations"]].append(
                (s["accuracy"], s["shuffled_accuracy"], s["balanced_accuracy"], r["rollouts"]["mixed_fraction"]))
    return dict(sorted(points.items()))


def plot(points, base, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.2))
    xs = list(points)
    for x, values in points.items():
        ax.scatter([x] * len(values), [100 * v[0] for v in values], color="#4269d0", alpha=0.45, s=28)
    means = [100 * sum(v[0] for v in vs) / len(vs) for vs in points.values()]
    ax.plot(xs, means, color="#4269d0", marker="o", label="GRPO (mean of seeds)")
    shuffled = [100 * sum(v[1] for v in vs) / len(vs) for vs in points.values()]
    ax.plot(xs, shuffled, color="#222222", marker="x", linestyle=":", label="The same answers, shuffled")
    low, high = base["ci95"]
    ax.axhspan(100 * low, 100 * high, color="#888888", alpha=0.15, label="Base model, 95% interval")
    ax.axhline(100 * base["accuracy"], color="#666666", linewidth=1)
    ax.axhline(100 * base["always_buy"], color="#d9730d", linewidth=1.2, linestyle="--", label="Always Buy")
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs, [str(x) for x in xs])
    ax.set_xlabel("Rollouts per prompt")
    ax.set_ylabel("Held-out accuracy (%)")
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", type=Path)
    p.add_argument("--dataset", default="heldout_large")
    p.add_argument("--base", type=Path, help="Base model's evaluate_served_model.py output on the same dataset")
    p.add_argument("--plot", type=Path)
    args = p.parse_args(argv)

    runs = load_runs(args.runs)
    print(scaling_table(runs))
    points = rollout_points(runs, args.dataset)
    print("\n| Rollouts | Seeds | Accuracy | Same answers shuffled | Balanced accuracy | Prompts with mixed rewards |\n|---:|---:|---:|---:|---:|---:|")
    for n, values in points.items():
        means = [sum(v[i] for v in values) / len(values) for i in range(4)]
        print(f"| {n} | {len(values)} | {means[0]:.1%} | {means[1]:.1%} | {means[2]:.1%} | {means[3]:.0%} |")
    print(f"\nTotal cost: ${sum(r['cost_usd'] for r in runs):.2f}")
    if args.plot and points and args.base:
        plot(points, json.loads(args.base.read_text(encoding="utf-8"))["score"], args.plot)


if __name__ == "__main__":
    main()
