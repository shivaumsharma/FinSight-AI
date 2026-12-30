"""Tests for the many-rollout GRPO training code: data split, reward logging, scoring, tracking, and a real
two-step run on a tiny random model. No network; the tests that need trl skip where it is not installed."""

import importlib.util
import json
import os
import subprocess
import sys
import tarfile
import threading
from datetime import date
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import evaluate_served_model
import kaggle_runs
import summarize_grpo_runs
import train_grpo
from app.training import rlvr_metrics as metrics
from app.training import rlvr_split as split
from app.training.rlvr_prompt import parse_verdict, read_verdict
from app.training.rollout_log import LoggedReward, as_chat, completion_text, summarize_rollouts

DATA = Path(__file__).resolve().parents[2] / "scripts" / "rlvr_data"


def _row(ticker="A", ret=10.0, verdict="Buy", as_of="2024-04-24", **extra):
    return {"ticker": ticker, "as_of_date": as_of, "realized_return_pct": ret, "verdict": verdict, "prompt": "p", **extra}


# --- data split ---

def test_every_training_return_ends_before_the_heldout_window():
    assert max(split.label_end(d) for d in split.TRAIN_AS_OF) < split.HELDOUT_START <= split.HELDOUT_AS_OF


def test_label_end_is_twelve_months_later_even_from_a_leap_day():
    assert split.label_end(date(2024, 8, 23)) == date(2025, 8, 23)
    assert split.label_end(date(2024, 2, 29)) == date(2025, 2, 28)


def test_ticker_roles_are_stable_disjoint_and_skip_excluded_tickers():
    tickers = [f"T{i}" for i in range(100)]
    roles = split.assign_tickers(tickers, excluded=["T1", "T2"])
    assert roles == split.assign_tickers(reversed(tickers), excluded=["T2", "T1"])
    assert set(roles) == set(tickers) - {"T1", "T2"}
    assert set(roles.values()) == {"train", "val", "unseen"}


def test_overlapping_training_returns_are_rejected():
    heldout = [{"as_of_date": "2025-08-24"}]
    split.check_no_overlap([{"label_end": "2025-08-23"}], heldout)
    with pytest.raises(ValueError, match="past the held-out start"):
        split.check_no_overlap([{"label_end": "2026-08-01"}], heldout)
    with pytest.raises(ValueError, match="non-empty"):
        split.check_no_overlap([], heldout)


def test_balancing_evens_out_buy_and_sell_and_keeps_every_hold():
    rows = [_row(ret=20)] * 30 + [_row(ret=-20)] * 10 + [_row(ret=0)] * 4
    counts = [sum(split.true_verdict(r["realized_return_pct"]) == v for r in split.balance_labels(rows)) for v in ("Buy", "Sell", "Hold")]
    assert counts == [10, 10, 4]


def test_balancing_leaves_one_sided_data_alone():
    rows = [_row(ret=20)] * 3
    assert split.balance_labels(rows) == rows


@pytest.mark.skipif(not (DATA / "train.jsonl").exists(), reason="dataset not built")
def test_committed_datasets_do_not_overlap():
    def load(name):
        return [json.loads(line) for line in (DATA / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]

    train, val, large, old = load("train"), load("val"), load("heldout_large"), load("heldout_117")
    split.check_no_overlap(train + val, large)
    assert max(r["label_end"] for r in train + val) < split.HELDOUT_START.isoformat()
    tickers = [{r["ticker"] for r in rows} for rows in (train, val, old)]
    assert not (tickers[0] & tickers[1] or tickers[0] & tickers[2] or tickers[1] & tickers[2])
    assert not tickers[0] & {r["ticker"] for r in large if r["ticker_role"] == "unseen"}
    assert len(old) == 117


# --- reward logging ---

def _chat(text):
    return [{"role": "assistant", "content": text}]


def test_reward_reads_chat_and_plain_completions(tmp_path):
    reward = LoggedReward(tmp_path)
    got = reward([_chat("Verdict: Buy"), "Verdict: Sell", _chat("no idea"), _chat("")], realized_return_pct=[10] * 4,
                 ticker=["A"] * 4, as_of_date=["d"] * 4)
    assert got == [1.0, 0.0, 0.0, 0.0]
    assert completion_text([{"role": "assistant", "content": None}]) == ""


def test_rollouts_of_one_prompt_are_merged_across_ranks(tmp_path):
    for rank, text in enumerate(["Verdict: Buy", "Verdict: Sell"]):  # each rank alone sees no disagreement
        LoggedReward(tmp_path, rank)([_chat(text)] * 2, [10, 10], ["A", "A"], ["d", "d"])
    LoggedReward(tmp_path, 2)([_chat("Verdict: Buy")] * 2, [10, 10], ["B", "B"], ["d", "d"])
    summary = summarize_rollouts(tmp_path)
    assert (summary["prompts"], summary["mixed_fraction"], summary["mean_reward_variance"]) == (2, 0.5, 0.125)


def test_a_new_run_does_not_inherit_old_rollouts(tmp_path):
    LoggedReward(tmp_path)([_chat("Verdict: Buy")], [10], ["A"], ["d"])
    LoggedReward(tmp_path)
    assert summarize_rollouts(tmp_path) == {"prompts": 0}


# --- batch plan ---

@pytest.mark.parametrize("gpus,expected", [(1, (8, 16)), (2, (8, 8)), (4, (8, 4))])
def test_global_batch_is_the_same_on_any_number_of_gpus(gpus, expected):
    per_device, accumulation = train_grpo.batch_plan(8, 16, gpus, 8)
    assert (per_device, accumulation) == expected
    assert per_device * accumulation * gpus == 128


def test_batches_that_cannot_be_split_evenly_are_refused():
    with pytest.raises(ValueError, match="evenly"):
        train_grpo.batch_plan(1, 3, 2)
    with pytest.raises(ValueError, match="does not divide"):
        train_grpo.batch_plan(1, 8, 1, 3)
    assert train_grpo.batch_plan(1, 2, 2, 8) == (1, 1)  # never more than a GPU's share


def test_vllm_gets_stop_tokens_under_its_own_name():
    assert train_grpo.stop_kwargs([1, 2], vllm=False) == {"eos_token_id": [1, 2]}
    assert train_grpo.stop_kwargs([1, 2], vllm=True) == {"stop_token_ids": [1, 2]}
    assert train_grpo.stop_kwargs(1, vllm=True) == {"stop_token_ids": [1]}


# --- scoring ---

def test_score_reports_interval_always_buy_and_unreadable_answers():
    rows = [_row(ret=10)] * 3 + [_row(ret=-10)] + [_row(ret=10, verdict=None)]
    s = metrics.score(rows)
    assert (s["correct"], s["accuracy"], s["always_buy"], s["unreadable"]) == (3, 0.6, 0.8, 1)
    assert s["ci95"][0] < 0.6 < s["ci95"][1]


def test_shuffled_accuracy_is_what_the_answer_mix_scores_by_luck():
    rows = [_row(ret=10, verdict="Buy"), _row(ret=10, verdict="Sell"), _row(ret=-10, verdict="Buy"), _row(ret=-10, verdict="Sell")]
    s = metrics.score(rows)
    assert s["accuracy"] == s["shuffled_accuracy"] == 0.5
    assert metrics.score([_row(ret=10), _row(ret=-10, verdict="Sell")])["shuffled_accuracy"] == 0.5


def test_always_buy_gets_no_credit_in_balanced_accuracy():
    s = metrics.score([_row(ret=10)] * 90 + [_row(ret=-10)] * 5 + [_row(ret=0)] * 5)
    assert s["accuracy"] == 0.9 and s["balanced_accuracy"] == pytest.approx(1 / 3)


def test_wilson_interval_matches_known_values():
    low, high = metrics.wilson_interval(51, 117)  # the 43.6% SFT result
    assert (round(low, 3), round(high, 3)) == (0.349, 0.526)
    assert metrics.wilson_interval(0, 0) is None


def test_a_four_example_gain_on_117_is_not_called_better():
    base = [_row(f"T{i}", verdict="Buy" if i < 47 else "Sell") for i in range(117)]
    new = [_row(f"T{i}", verdict="Buy" if 6 <= i < 57 else "Sell") for i in range(117)]
    result = metrics.compare(new, base)
    assert (result["gained"], result["lost"]) == (10, 6)
    assert result["difference"] == pytest.approx(4 / 117) and not result["better"] and result["mcnemar_p"] > 0.05


def test_a_large_gain_is_called_better():
    base = [_row(f"T{i}", verdict="Sell") for i in range(100)]
    new = [_row(f"T{i}", verdict="Buy" if i < 40 else "Sell") for i in range(100)]
    assert metrics.compare(new, base)["better"]


def test_comparing_different_examples_is_refused():
    with pytest.raises(ValueError, match="same examples"):
        metrics.compare([_row("A")], [_row("B")])


# --- serving ---

@pytest.fixture
def fake_server():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            text = "Verdict: Buy" if body["model"] == "best" else "Verdict: Sell"
            payload = json.dumps({"choices": [{"message": {"content": text}}], "usage": {"completion_tokens": 5}}).encode()
            self.send_response(500 if body["model"] == "broken" else 200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()


def test_served_model_is_scored_timed_and_compared(tmp_path, fake_server):
    data = tmp_path / "d.jsonl"
    data.write_text("".join(json.dumps(_row(f"T{i}")) + "\n" for i in range(20)), encoding="utf-8")
    common = ["--url", fake_server, "--dataset", str(data)]
    evaluate_served_model.main([*common, "--model", "base", "--out", str(tmp_path / "base.json")])
    evaluate_served_model.main([*common, "--model", "best", "--out", str(tmp_path / "best.json"),
                                "--baseline", str(tmp_path / "base.json"), "--concurrency", "4", "1"])
    report = json.loads((tmp_path / "best.json").read_text(encoding="utf-8"))
    assert report["score"]["accuracy"] == 1.0 and report["vs_baseline"]["better"]
    assert [s["concurrency"] for s in report["serving"]] == [4, 1]
    assert 0 < report["serving"][0]["latency_p50"] <= report["serving"][0]["latency_p95"]


@pytest.mark.parametrize("text, scored, trained_on", [
    ("Verdict: Buy", "Buy", "Buy"),
    ("**Verdict:** Hold", "Hold", None),
    ("**Verdict: Sell**", "Sell", "Sell"),
    ("Verdict: **Buy**. Later: Verdict: Sell", "Sell", "Sell"),
    ("Verdict: No clear verdict. I would buy", None, None),
    ("I would recommend **Sell**", None, None),
    ("", None, None),
    (None, None, None),
])
def test_scoring_reads_bold_verdicts_and_the_reward_stays_strict(text, scored, trained_on):
    assert (read_verdict(text), parse_verdict(text)) == (scored, trained_on)


def test_rescore_reads_saved_answers_again_and_keeps_the_timings(tmp_path):
    def save(name, text):
        answers = [{**_row(f"T{i}", verdict=None), "text": text} for i in range(10)]
        (tmp_path / name).write_text(json.dumps({"model": name, "dataset": "d", "score": {}, "serving": [{"x": 1}], "answers": answers}), encoding="utf-8")
        return tmp_path / name

    base, run = save("base", "Verdict: Sell"), save("run", "**Verdict:** Buy")
    evaluate_served_model.main(["--rescore", str(base)])
    evaluate_served_model.main(["--rescore", str(run), "--baseline", str(base)])
    report = json.loads(run.read_text(encoding="utf-8"))
    assert (report["score"]["accuracy"], report["off_format"], report["serving"]) == (1.0, 10, [{"x": 1}])
    assert report["vs_baseline"]["difference"] == 1.0
    with pytest.raises(SystemExit):
        evaluate_served_model.main(["--model", "m"])


def test_a_failing_server_stops_the_evaluation_instead_of_scoring_zero(tmp_path, fake_server):
    data = tmp_path / "d.jsonl"
    data.write_text(json.dumps(_row()) + "\n", encoding="utf-8")
    with pytest.raises(Exception, match="500"):
        evaluate_served_model.main(["--url", fake_server, "--dataset", str(data), "--model", "broken", "--out", str(tmp_path / "x.json")])
    assert not (tmp_path / "x.json").exists()


# --- summary ---

def _write_run(root, name, **extra):
    folder = root / name
    folder.mkdir()
    run = {"run_name": name, "gpus": 1, "tokens_per_second": 1000, "seconds": 60, "epochs": 0.1, "gpu_utilisation": 90,
           "cost_usd": 0.0, "num_generations": 16, **extra}
    (folder / "summary.json").write_text(json.dumps(run), encoding="utf-8")
    (folder / "rollout_summary.json").write_text(json.dumps({"mixed_fraction": 0.3, "per_prompt": []}), encoding="utf-8")
    return folder


def test_scaling_table_and_rollout_points(tmp_path):
    _write_run(tmp_path, "scale_1gpu")
    _write_run(tmp_path, "scale_2gpu", gpus=2, tokens_per_second=1600, seconds=40)
    run = _write_run(tmp_path, "rollouts_16_s0")
    (run / "eval_heldout_large.json").write_text(json.dumps({"score": metrics.score([_row()])}), encoding="utf-8")
    runs = summarize_grpo_runs.load_runs(tmp_path)
    assert "| 2 | 1,600 | 1.60x | 80% | 7 | 90% |" in summarize_grpo_runs.scaling_table(runs)
    assert summarize_grpo_runs.rollout_points(runs, "heldout_large") == {16: [(1.0, 1.0, 1.0, 0.3)]}


def test_kaggle_job_is_private_and_valid_python():
    meta, script = kaggle_runs.job("me", "seed1", ["rollouts"], {"SEEDS": "1"}, after=["check"])
    assert meta["is_private"] == "true" and meta["machine_shape"] == "NvidiaTeslaT4"
    assert meta["kernel_sources"] == ["me/finsight-grpo-check"]
    compile(script, "job.py", "exec")
    assert "STAGES, ENV, HOURS = ['rollouts'], {'SEEDS': '1'}, 11.5" in script


@pytest.mark.skipif(sys.platform == "win32", reason="needs bash")
def test_sweep_plan_runs_every_pair_even_if_one_fails(tmp_path):
    fake = tmp_path / "torchrun"
    fake.write_text('#!/bin/bash\necho "$@" >> "$RUNS/calls"\n[[ "$*" != *rollouts_32_s0* ]]\n', newline="\n")
    fake.chmod(0o755)
    script = Path(kaggle_runs.__file__).with_name("run_grpo_free.sh")
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "RUNS": str(tmp_path), "PLAN": "32:0 2:1"}
    result = subprocess.run(["bash", str(script), "rollouts"], env=env, capture_output=True)
    calls = (tmp_path / "calls").read_text().splitlines()
    assert result.returncode == 1
    assert ["--num-generations 32 --seed 0" in calls[0], "--num-generations 2 --seed 1" in calls[1], len(calls)] == [True, True, 2]


def test_kaggle_bundle_has_linux_line_endings(tmp_path):
    try:
        kaggle_runs.bundle(tmp_path / "b.tar")
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("needs a git checkout")
    with tarfile.open(tmp_path / "b.tar") as tar:
        assert b"\r" not in tar.extractfile("scripts/run_grpo_free.sh").read()


# --- tracking and training, with the real trainer ---

needs_trl = pytest.mark.skipif(importlib.util.find_spec("trl") is None or importlib.util.find_spec("peft") is None,
                               reason="needs requirements-train.txt")


@needs_trl
def test_tracker_survives_a_broken_mlflow_and_prices_every_gpu(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from app.training import run_tracking

    monkeypatch.setattr(run_tracking, "read_gpus", lambda: [])
    monkeypatch.setitem(sys.modules, "mlflow", None)
    now = iter([0.0, 100.0, 200.0, 3600.0])
    tracker = run_tracking.RunTracker(tmp_path, {}, "r", price_per_gpu_hour=2.0, clock=lambda: next(now))
    args, state = SimpleNamespace(world_size=4), SimpleNamespace(is_world_process_zero=True, global_step=1, epoch=1.0)
    tracker.on_train_begin(args, state, None)
    tracker.on_log(args, state, None, logs={"num_tokens": 1000, "a:b": 1.0})
    tracker.on_log(args, state, None, logs={"num_tokens": 6000})
    tracker.on_train_end(args, state, None)
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["cost_usd"] == 8.0 and summary["tokens_per_second"] == 50.0  # the first step is left out
    assert run_tracking.safe_name("profiling/Time taken: x") == "profiling/Time taken_ x"


@pytest.fixture
def tiny_model(tmp_path):
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    words = ["<pad>", "<eos>", "<unk>", "user", "assistant", "Verdict:", "Buy", "Sell", "Hold", "p"]
    raw = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>")
    tokenizer.chat_template = (
        "{% for m in messages %}{{ m['role'] + ' ' + m['content'] + ' ' }}{% endfor %}"
        "{% if add_generation_prompt %}{{ 'assistant ' }}{% endif %}")
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=len(words), hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
        num_key_value_heads=1, eos_token_id=1, pad_token_id=0, bos_token_id=None))
    folder = tmp_path / "tiny"
    model.save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    return folder


@needs_trl
def test_two_real_grpo_steps_on_a_tiny_model(tmp_path, tiny_model, monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    data = tmp_path / "train.jsonl"
    rows = [_row(f"T{i}", ret=20 if i % 2 else -20) for i in range(8)]
    data.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    out = tmp_path / "run"
    train_grpo.main([
        "--model", str(tiny_model), "--dataset", str(data), "--output-dir", str(out), "--num-generations", "4",
        "--prompts-per-step", "2", "--per-device-train-batch-size", "4", "--max-steps", "2",
        "--max-completion-length", "4", "--no-mlflow"])

    assert (out / "adapter_model.safetensors").exists()
    logged = [json.loads(line) for line in (out / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {"loss", "reward", "kl", "system/tokens_per_second", "system/cost_usd"} <= set(logged[0])
    rollouts = json.loads((out / "rollout_summary.json").read_text(encoding="utf-8"))
    assert rollouts["prompts"] == 4 and all(p["rollouts"] == 4 for p in rollouts["per_prompt"])


def test_prompts_are_sent_as_chat_messages(tmp_path):
    data = tmp_path / "d.jsonl"
    data.write_text(json.dumps(_row()) + "\n", encoding="utf-8")
    assert train_grpo.load_rows(data, balance=False, seed=0)[0]["prompt"] == as_chat("p")
