"""
run_tracking.py

Live tracking for a training run: loss, reward, KL, tokens per second, GPU use and cost, to MLflow and to plain
files in the run's folder. Tracking problems are reported but never stop a run.

trl's own MLflow reporting is not used because some of its metric names contain characters MLflow rejects.
"""

import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

from transformers import TrainerCallback


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-. /]", "_", name)


def read_gpus():
    """[(utilisation %, memory MB)] for the GPUs this run can see; [] without an NVIDIA GPU."""
    command = ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        command.append(f"--id={visible}")
    try:
        out = subprocess.run(command, capture_output=True, text=True, timeout=10, check=True).stdout
        return [tuple(float(v) for v in line.split(",")) for line in out.strip().splitlines()]
    except (OSError, subprocess.SubprocessError, ValueError):
        return []


class GpuSampler(threading.Thread):
    def __init__(self, interval=5.0):
        super().__init__(daemon=True)
        self.samples, self._interval, self._done = [], interval, threading.Event()

    def run(self):
        while not self._done.is_set():
            gpus = read_gpus()
            if not gpus:
                return
            self.samples.append((sum(g[0] for g in gpus) / len(gpus), max(g[1] for g in gpus)))
            self._done.wait(self._interval)

    def stop(self):
        self._done.set()


class RunTracker(TrainerCallback):
    """price_per_gpu_hour is 0 on free machines, so the logged cost is what was really paid."""

    def __init__(self, output_dir, params, run_name, price_per_gpu_hour=0.0, use_mlflow=True, clock=time.monotonic):
        self.output_dir, self.params, self.run_name = Path(output_dir), params, run_name
        self.price, self.use_mlflow, self.clock = price_per_gpu_hour, use_mlflow, clock
        self.mlflow = None
        self.steps = []  # (time, cumulative tokens) per logged step

    def on_train_begin(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return
        self.gpus_used = max(args.world_size, 1)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "metrics.jsonl").write_text("", encoding="utf-8")
        self.gpu = GpuSampler()
        self.gpu.start()
        self.started = self.clock()
        self.steps = [(self.started, 0)]
        if not self.use_mlflow:
            return
        try:
            import mlflow
            mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT_NAME", "finsight-rlvr-grpo"))
            mlflow.start_run(run_name=self.run_name)
            mlflow.log_params({**self.params, "gpus": self.gpus_used})
            self.mlflow = mlflow
        except Exception as e:
            print(f"[warning] MLflow is off for this run, metrics.jsonl is still written: {e}", file=sys.stderr)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not state.is_world_process_zero or not self.steps or not logs:
            return
        row = {k: v for k, v in logs.items() if isinstance(v, (int, float))}
        now = self.clock()
        if "num_tokens" in row:
            last_time, last_tokens = self.steps[-1]
            row["system/tokens_per_second"] = (row["num_tokens"] - last_tokens) / max(now - last_time, 1e-9)
            self.steps.append((now, row["num_tokens"]))
        if self.gpu.samples:
            row["system/gpu_utilisation"], row["system/gpu_memory_mb"] = self.gpu.samples[-1]
        row["system/cost_usd"] = self._cost(now)
        with open(self.output_dir / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"step": state.global_step, **row}) + "\n")
        self._to_mlflow(lambda m: m.log_metrics({safe_name(k): float(v) for k, v in row.items()}, step=state.global_step))

    def on_train_end(self, args, state, control, **kwargs):
        if not state.is_world_process_zero or not self.steps:
            return
        self.gpu.stop()
        now = self.clock()
        summary = {
            "run_name": self.run_name, **self.params, "gpus": self.gpus_used, "steps": state.global_step,
            "epochs": state.epoch, "seconds": now - self.started, "cost_usd": self._cost(now),
            "tokens_per_second": self._steady_tokens_per_second(),
            "gpu_utilisation": _mean([s[0] for s in self.gpu.samples]),
            "peak_gpu_memory_mb": max((s[1] for s in self.gpu.samples), default=None),
        }
        (self.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        self._to_mlflow(lambda m: m.log_metrics(
            {f"summary/{k}": float(v) for k, v in summary.items() if k not in self.params and isinstance(v, (int, float))}))
        self._to_mlflow(lambda m: m.end_run())

    def _cost(self, now):
        return (now - self.started) / 3600 * self.price * self.gpus_used

    def _steady_tokens_per_second(self):
        # The first step pays for compiling and warming up, so it is left out when there are others.
        points = self.steps[1:] if len(self.steps) > 2 else self.steps
        elapsed = points[-1][0] - points[0][0]
        return (points[-1][1] - points[0][1]) / elapsed if elapsed > 0 else None

    def _to_mlflow(self, action):
        if self.mlflow is None:
            return
        try:
            action(self.mlflow)
        except Exception as e:
            print(f"[warning] MLflow logging failed (non-fatal): {e}", file=sys.stderr)


def _mean(values):
    return sum(values) / len(values) if values else None
