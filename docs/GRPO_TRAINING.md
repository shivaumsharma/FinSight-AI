# GRPO training on free GPUs

A research track, separate from the reports the app writes. It fine-tunes Qwen2.5 to call Buy, Hold or Sell and rewards it when the stock's next 12 months agree.

**Status (2026-12-30):** all runs are done with the 1.5B model on two free GPUs. More rollouts fixed the sparse reward, but the model did not learn to pick stocks. Numbers: [EVALUATION.md, section 11](../EVALUATION.md#11-verdict-model-fine-tune-grpo-and-sft). A 7B run and a 4 GPU row have not been done.

## What was wrong with the earlier runs

| Problem | Fix |
|---|---|
| 2 rollouts per prompt, so most prompts gave no signal | Up to 32 rollouts, generated with vLLM |
| Training returns ran up to the build date and covered the held-out months | Every return covers 12 months; training returns end before the held-out window |
| Training used bare text while evaluation used the chat format | Both use the chat format |
| 140 training prompts, two thirds of them Buy | 1,084 prompts, sampled to equal Buy and Sell |
| 117 test examples can only show gaps of about 12 points | A second held-out set of 911 companies |

The overlap matters: 62 of the 117 held-out rows are companies that were also trained on, and copying the training label for the company is right on 50 of those 62. The earlier 41.0% and 43.6% results were trained that way, so they should not be read as clean held-out scores.

With the 1.5B model, prompts with mixed rewards went from 28% at 2 rollouts to 80% at 16 and 90% at 32. That is far more than the 29% and 34% predicted from an earlier probe of the 7B model, which varies its answers less, so the 7B model may gain less from extra rollouts.

## Setup

- **LoRA** (rank 16), not a full fine-tune: about a thousand examples would overfit all the weights, and it is what the earlier runs used.
- **DeepSpeed ZeRO-3** across GPUs, gradient checkpointing, bf16 or fp16 depending on the GPU. The global batch is the same on 1, 2 or 4 GPUs.
- **vLLM** on the same GPUs for rollouts and for serving.
- **MLflow** for loss, reward, KL, tokens per second, GPU use and cost, with a copy in each run folder.

## Free machines

| Machine | What it covers |
|---|---|
| Kaggle, 2 x T4, no card needed | Everything below with the 1.5B model, on 1 and 2 GPUs |
| Modal, $30 of credit a month, needs a card on file | About 11 A100 hours a month: the 7B model and the 4 GPU row. Set the workspace budget to $30 so nothing is charged |

The 1.5B model has to be compared with its own base. Only a 7B run can be compared with the 40.2% and 43.6% results.

## Run it

```bash
pip install -r requirements-train.txt
bash scripts/run_grpo_free.sh check      # two steps on all GPUs
bash scripts/run_grpo_free.sh scaling    # 1 vs 2 GPUs
bash scripts/run_grpo_free.sh rollouts   # 2, 8, 16 and 32 rollouts, three seeds each
bash scripts/run_grpo_free.sh serve      # vLLM: accuracy, latency and throughput
python scripts/summarize_grpo_runs.py scripts/grpo_runs --base scripts/grpo_runs/base_heldout_large.json --plot docs/grpo_rollouts.png
```

On Kaggle, from this machine (needs `kaggle auth login` once):

```bash
python scripts/kaggle_runs.py upload USER
python scripts/kaggle_runs.py start USER check
python scripts/kaggle_runs.py fetch USER check
```

Kaggle runs two GPU sessions at a time. These two train everything after the pilot and score it, with this machine off:

```bash
python scripts/kaggle_runs.py start USER pilot serve --name pilot --env "PREFIX=pilot_" "SETS=val"
python scripts/kaggle_runs.py start USER rollouts serve --name sweep-a --env "PLAN=2:0 8:0 32:0 8:2 32:2" --after pilot --hours 11.8
python scripts/kaggle_runs.py start USER rollouts serve --name sweep-b --env "PLAN=2:1 8:1 16:1 32:1 2:2 16:2" --hours 11.8
```

The dataset and notebooks it makes are private, and a session ends by itself when its job is done.

Finished runs are skipped, so a session that ends early can be continued. These vLLM and DeepSpeed steps need Linux; start with `check`. The whole set took 25 GPU hours on Kaggle.

## Rules for reading the result

- Pick the best checkpoint on `val.jsonl`, never on a held-out set.
- Compare with the base model on the same examples (`--baseline`). Call it better only if the whole 95% interval is above zero.
- Always show the score of answering Buy every time next to it.
- Compare accuracy with `shuffled_accuracy`, the score of the same answers dealt out at random. If they match, the model only changed its mix of answers.

## Data

`scripts/rlvr_data/`, rebuilt with `python scripts/build_rlvr_dataset_v3.py`:

| File | Rows | Buy / Hold / Sell | As-of dates |
|---|---:|---|---|
| `train.jsonl` | 1,445 (1,084 after balancing) | 809 / 188 / 448 | April, June and August 2024 |
| `val.jsonl` | 240 | 120 / 37 / 83 | same dates, other companies |
| `heldout_large.jsonl` | 911, one per company | 550 / 120 / 241 | 24 November 2025 |
| `heldout_117.jsonl` | 117, unchanged | 70 / 9 / 38 | 2023 to August 2025 |

Always answering Buy scores 60.4% on the large held-out set and 59.8% on the 117. Of the 911 companies, 270 never appear in training or validation. Copying a company's training label is right on 207 of 501 large held-out rows, below always Buy (304), so the old shortcut is gone.

None of the 117 set's companies are in the new training data, but 39 of its rows start before August 2025, so their 12 months overlap the training months. The large set has no such overlap and is the main test.

Limits: Yahoo only keeps about four fiscal years, so all training dates fall between April and August 2024, one market year. Companies that have since been delisted are missing. The prompts carry the company name, and Qwen may already know some of what happened next. DCF values use today's interest rate, as in the earlier set.
