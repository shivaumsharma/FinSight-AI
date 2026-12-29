"""
kaggle_runs.py

Sends the GRPO runs to a free Kaggle machine (2 x T4) as a private notebook, and brings the results back.
Log in once with `kaggle auth login`. GPU and internet need a phone-verified Kaggle account.

    python scripts/kaggle_runs.py upload USER                       # private dataset with code and data
    python scripts/kaggle_runs.py start USER check                  # then: scaling, rollouts, serve
    python scripts/kaggle_runs.py start USER rollouts --name seed1 --env "SEEDS=1"
    python scripts/kaggle_runs.py start USER serve --after check seed1
    python scripts/kaggle_runs.py start USER rollouts serve --name a --env "PLAN=2:0 32:1"   # trains, then scores
    python scripts/kaggle_runs.py fetch USER check
"""

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATASET = "finsight-grpo-code"
# The reward shares its Buy and Sell cut-offs with the backtest, which is why the app code goes along.
FILES = [
    "app", ":!app/tests", "scripts/phase2_backtest.py", "scripts/train_grpo.py", "scripts/evaluate_served_model.py",
    "scripts/summarize_grpo_runs.py", "scripts/run_grpo_free.sh", "scripts/ds_zero3.json", "scripts/rlvr_data",
    "requirements-train.txt",
]

# Runs on Kaggle. A failed stage is recorded in status.json and the finished runs are still kept.
# Training stops early enough to leave time for "serve", because Kaggle may drop the output of a session it cuts off.
JOB = '''
import glob, json, os, shutil, subprocess, sys, time
STAGES, ENV, HOURS = {stages!r}, {env!r}, {hours!r}
STARTED = time.time()
OUT = "/kaggle/working"
REPO = "/tmp/repo"

# Kaggle unpacks the uploaded archive itself.
code = glob.glob("/kaggle/input/**/scripts/train_grpo.py", recursive=True)
if not code:
    sys.exit("code package not found: " + str(glob.glob("/kaggle/input/*/*")))
shutil.copytree(os.path.dirname(os.path.dirname(code[0])), REPO, dirs_exist_ok=True)
os.makedirs(OUT + "/grpo_runs", exist_ok=True)
for path in glob.glob("/kaggle/input/**/grpo_runs", recursive=True):
    shutil.copytree(path, OUT + "/grpo_runs", dirs_exist_ok=True)

env = dict(os.environ, RUNS=OUT + "/grpo_runs", PATH="/tmp/venv/bin:" + os.environ["PATH"], VIRTUAL_ENV="/tmp/venv",
           PYTHONPATH=REPO, MLFLOW_TRACKING_URI="sqlite:///" + OUT + "/mlflow.db", HF_HOME="/tmp/hf", **ENV)
for name in ("PYTHONHOME", "UV_SYSTEM_PYTHON"):  # Kaggle sets the second, which makes uv skip the venv
    env.pop(name, None)
status = {{}}

def run(name, command):
    started = time.time()
    print("=====", name, flush=True)
    code = subprocess.run(command, shell=True, cwd=REPO, env=env, executable="/bin/bash").returncode
    status[name] = {{"exit_code": code, "minutes": round((time.time() - started) / 60, 1)}}
    json.dump(status, open(OUT + "/status.json", "w"), indent=1)
    return code == 0

ok = run("install", "nvidia-smi && pip install -q uv && uv venv -q --python 3.12 /tmp/venv && "
         "uv pip install -q -r requirements-train.txt pandas numpy yfinance requests scikit-learn xgboost rapidfuzz python-dotenv && "
         "uv pip freeze | grep -iE '^(torch|trl|vllm|deepspeed|transformers|peft)==' | tee " + OUT + "/versions.txt")
for stage in STAGES:
    keep = 1.5 if "serve" in STAGES and stage != "serve" else 0.1  # hours
    left = int(STARTED + (HOURS - keep) * 3600 - time.time())
    if ok and left > 0:  # a failed or cut-off stage does not stop "serve" from scoring the finished runs
        run(stage, f"timeout -k 60 {{left}} bash scripts/run_grpo_free.sh {{stage}}")
print(json.dumps(status, indent=1))
'''


def kaggle(*args):
    subprocess.run(["kaggle", *args], check=True)


def bundle(path):
    """The committed files, with Linux line endings even when git on Windows converts them."""
    subprocess.run(["git", "-c", "core.autocrlf=false", "-c", "core.eol=lf", "archive", "--format=tar", "-o", str(path), "HEAD", *FILES],
                   cwd=REPO, check=True)


def upload(user, folder):
    bundle(folder / "bundle.tar")
    meta = {"title": DATASET, "id": f"{user}/{DATASET}", "licenses": [{"name": "other"}]}
    (folder / "dataset-metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    exists = subprocess.run(["kaggle", "datasets", "status", f"{user}/{DATASET}"], capture_output=True).returncode == 0
    if exists:
        kaggle("datasets", "version", "-p", str(folder), "-m", "update")
    else:
        kaggle("datasets", "create", "-p", str(folder))


def job(user, name, stages, env, after, hours=11.5):
    """(kernel metadata, script) for one Kaggle session."""
    slug = f"finsight-grpo-{name}"
    meta = {
        "id": f"{user}/{slug}", "title": slug, "code_file": "job.py", "language": "python", "kernel_type": "script",
        "is_private": "true", "enable_gpu": "true", "enable_internet": "true", "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [f"{user}/{DATASET}"], "competition_sources": [], "model_sources": [],
        "kernel_sources": [f"{user}/finsight-grpo-{a}" for a in after],
    }
    return meta, JOB.format(stages=stages, env=env, hours=hours)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["upload", "start", "fetch"])
    p.add_argument("user", help="Your Kaggle username")
    p.add_argument("stages", nargs="*", help="For start: check, scaling, rollouts, serve. For fetch: the job name")
    p.add_argument("--name", help="Job name; the first stage by default")
    p.add_argument("--env", nargs="*", default=[], help='Settings for run_grpo_free.sh, e.g. "SEEDS=0 1"')
    p.add_argument("--after", nargs="*", default=[], help="Jobs whose finished runs this one needs")
    p.add_argument("--hours", type=float, default=11.5, help="Stop the session after this long")
    args = p.parse_args(argv)
    if args.action != "upload" and not args.stages:
        p.error(f"{args.action} needs a stage or job name")
    if args.action == "fetch":
        target = REPO / "scripts" / "grpo_runs" / "kaggle" / args.stages[0]
        target.mkdir(parents=True, exist_ok=True)
        return kaggle("kernels", "output", f"{args.user}/finsight-grpo-{args.stages[0]}", "-p", str(target))

    folder = Path(tempfile.mkdtemp())
    try:
        if args.action == "upload":
            return upload(args.user, folder)
        env = dict(e.split("=", 1) for e in args.env)
        meta, script = job(args.user, args.name or args.stages[0], args.stages, env, args.after, args.hours)
        (folder / "kernel-metadata.json").write_text(json.dumps(meta), encoding="utf-8")
        (folder / "job.py").write_text(script, encoding="utf-8", newline="\n")
        kaggle("kernels", "push", "-p", str(folder), "--accelerator", "NvidiaTeslaT4", "--timeout", str(int(args.hours * 3600)))
    finally:
        shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    main()
