"""
train_grpo.py

GRPO (Group Relative Policy Optimization) training entrypoint for the
RLVR direction-prediction task -- see app/training/rlvr_prompt.py and
rlvr_reward.py for the prompt/reward design, and
scripts/build_rlvr_dataset.py for how the training data is produced.

Targets a separate, local open model via LoRA (peft) -- NOT the hosted
Groq API this project's live report generation uses today (a hosted
chat-completions API can't be weight-updated by GRPO; see the project
plan doc's "Key finding" section).

Needs `pip install -r requirements-train.txt` (trl, peft, bitsandbytes)
-- deliberately NOT part of requirements.txt or requirements-dev.txt,
since these are heavy, GPU-oriented, training-only dependencies that
would bloat the deploy/CI path for no benefit (same reasoning as this
project's existing three-tier requirements split).

Usage
-----
One GPU, vLLM rollouts:
    python scripts/train_grpo.py --vllm --gradient-checkpointing --num-generations 16 --prompts-per-step 4 \\
        --per-device-train-batch-size 8

Several GPUs (the global batch stays the same, so runs are comparable):
    torchrun --nproc_per_node=2 scripts/train_grpo.py --deepspeed scripts/ds_zero3.json ... same flags ...

CPU wiring check:
    python scripts/train_grpo.py --model Qwen/Qwen2.5-0.5B-Instruct --max-steps 2 --num-generations 2

Every run folder gets metrics.jsonl, summary.json, rollouts_rank*.jsonl and rollout_summary.json; the same
metrics go to MLflow while the run is going. scripts/run_grpo_free.sh holds the exact runs for free GPUs.
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.training.rlvr_split import balance_labels
from app.training.rollout_log import LoggedReward, as_chat, summarize_rollouts

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"  # see project plan doc's "Model choice" section for why 7B, not 1.5B
DEFAULT_DATASET = str(Path(__file__).resolve().parent / "rlvr_data" / "train.jsonl")
DEFAULT_OUTPUT_DIR = str(Path(__file__).resolve().parent / "grpo_output")

# The project's one local MLflow store, shared with scripts/train_ml_classifier.py.
_MLRUNS_DIR = Path(__file__).resolve().parent.parent / "mlruns"
_MLRUNS_DIR.mkdir(exist_ok=True)
os.environ.setdefault("MLFLOW_TRACKING_URI", f"sqlite:///{_MLRUNS_DIR / 'mlflow.db'}")
os.environ.setdefault("MLFLOW_EXPERIMENT_NAME", "finsight-rlvr-grpo")

# Standard attention-projection LoRA targets for Qwen2.5-family models
# (q_proj/k_proj/v_proj/o_proj) -- matches the architecture's actual
# module names, not a generic guess.
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]


def _parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"Base model (default: {DEFAULT_MODEL})")
    p.add_argument("--dataset", default=DEFAULT_DATASET, help="Path to a JSONL dataset with a 'prompt' column")
    p.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--num-generations", type=int, default=8, help="Rollouts sampled per prompt (GRPO group size)")
    p.add_argument("--num-train-epochs", type=float, default=1.0)
    p.add_argument("--max-steps", type=int, default=-1, help="Cap total training steps (-1 = no cap); set low for a smoke test")
    p.add_argument(
        "--per-device-train-batch-size", type=int, default=None,
        help="Rollouts per forward pass on each GPU; lower it if memory runs out. Changes speed, not the result",
    )
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument("--max-completion-length", type=int, default=256)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--no-lora", action="store_true", help="Full fine-tune instead of LoRA (needs far more VRAM -- not recommended)")
    p.add_argument(
        "--load-in-4bit", action="store_true",
        help=(
            "QLoRA-style 4-bit quantized base model (bitsandbytes NF4) -- what actually makes the "
            "default 7B model fit on a consumer/laptop GPU (e.g. a 6-8GB card) instead of needing a "
            "rented A100. Only meaningful with a CUDA device and --lora (the default); has no effect "
            "on CPU (bitsandbytes 4-bit needs a GPU) and is incompatible with --no-lora (you can't "
            "backprop into 4-bit-quantized base weights)."
        ),
    )
    p.add_argument(
        "--gradient-checkpointing", action="store_true",
        help=(
            "Recompute activations during the backward pass instead of storing them -- trades some "
            "training speed for meaningfully lower activation memory, real headroom on a tight VRAM "
            "budget (e.g. lets --max-completion-length go higher on the same 6-8GB card that only "
            "just fit the smoke test without this)."
        ),
    )
    p.add_argument("--prompts-per-step", type=int, default=1, help="Prompts per optimizer step, over all GPUs together")
    p.add_argument("--vllm", action="store_true", help="Generate rollouts with vLLM on the training GPUs (Linux only)")
    p.add_argument("--vllm-memory", type=float, default=0.3, help="Share of each GPU's memory given to vLLM")
    p.add_argument("--deepspeed", help="DeepSpeed config, e.g. scripts/ds_zero3.json; start with torchrun")
    p.add_argument("--temperature", type=float, default=1.0, help="Rollout temperature; higher means more disagreement to learn from")
    p.add_argument("--beta", type=float, default=0.01, help="KL penalty weight. KL is only logged when this is above 0")
    p.add_argument("--no-balance", action="store_true", help="Keep the market's Buy-heavy label mix instead of equal Buy and Sell")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-name")
    p.add_argument("--price-per-gpu-hour", type=float, default=0.0, help="USD, for the cost log. 0 on a free machine")
    p.add_argument("--no-mlflow", action="store_true")
    return p.parse_args(argv)


def batch_plan(prompts_per_step, num_generations, world_size, per_device=None):
    """(per-device batch, accumulation steps) giving the same global batch on any number of GPUs."""
    rollouts = prompts_per_step * num_generations
    if rollouts % world_size:
        raise ValueError(f"{rollouts} rollouts per step cannot be split evenly over {world_size} GPUs")
    per_gpu = rollouts // world_size
    per_device = min(per_device or per_gpu, per_gpu)
    if per_gpu % per_device:
        raise ValueError(f"per-device batch {per_device} does not divide the {per_gpu} rollouts each GPU handles")
    return per_device, per_gpu // per_device


def precision(torch):
    """bf16 where the GPU has it, fp16 on older ones such as the T4, neither on CPU."""
    if not torch.cuda.is_available():
        return None
    return "bf16" if torch.cuda.is_bf16_supported(including_emulation=False) else "fp16"


def stop_kwargs(eos_token_id, vllm):
    """The model's full set of stop tokens, under the name each generator accepts."""
    if not vllm:
        return {"eos_token_id": eos_token_id}
    return {"stop_token_ids": eos_token_id if isinstance(eos_token_id, list) else [eos_token_id]}


def load_rows(path, balance, seed):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if balance:
        rows = balance_labels(rows, seed=seed)
    columns = ("ticker", "as_of_date", "realized_return_pct")
    return [{"prompt": as_chat(r["prompt"]), **{c: r[c] for c in columns}} for r in rows]


def _model_init_kwargs(args, torch):
    if not torch.cuda.is_available():
        # Same "meta" vs. real-device split from_pretrained's auto
        # device_map heuristics can produce -- see the caller's own
        # comment for the CPU smoke-test failure this avoids.
        return {"device_map": None, "low_cpu_mem_usage": False}

    dtype = torch.bfloat16 if precision(torch) == "bf16" else torch.float16
    if not args.load_in_4bit:
        return {"dtype": dtype}

    from transformers import BitsAndBytesConfig

    return {
        "quantization_config": BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            # Nested (double) quantization -- an extra ~0.4 bits/param
            # saved by quantizing the quantization constants themselves,
            # real headroom on a 6-8GB card where every few hundred MB
            # of base-model footprint is the difference between fitting
            # and OOMing on the LoRA/optimizer/activation memory left over.
            bnb_4bit_use_double_quant=True,
        ),
        # bitsandbytes' 4-bit layers require every param to already be
        # materialized on ONE real CUDA device before quantization --
        # letting from_pretrained's default heuristic auto-shard across
        # devices (or a meta device) breaks that assumption.
        "device_map": {"": int(os.environ.get("LOCAL_RANK", 0))},
    }


def main(argv=None):
    args = _parse_args(argv)

    try:
        import torch
        from datasets import Dataset
        from transformers import GenerationConfig
        from trl import GRPOConfig, GRPOTrainer
        from peft import LoraConfig
    except ImportError as e:
        raise SystemExit(
            "Missing training dependencies. Run:\n"
            "    pip install -r requirements-train.txt\n"
            f"(original error: {e})"
        )

    if torch.cuda.is_available():
        # Free speedup on any Ampere-or-newer GPU (e.g. RTX 30-series):
        # matmuls/convolutions run in TF32 instead of full FP32 with a
        # precision loss (~10 bits of mantissa vs. 23) that's a non-issue
        # here -- LoRA training is already bf16 compute, and generation/
        # reward scoring don't need FP32 precision either. Off by default
        # in torch even when the hardware supports it.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    dataset = Dataset.from_list(load_rows(args.dataset, not args.no_balance, args.seed))
    world_size, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
    print(f"Loaded {len(dataset)} training examples from {args.dataset}, {world_size} process(es)", file=sys.stderr)

    try:
        per_device, accumulation = batch_plan(
            args.prompts_per_step, args.num_generations, world_size, args.per_device_train_batch_size)
    except ValueError as e:
        raise SystemExit(str(e))

    if args.load_in_4bit and args.deepspeed:
        raise SystemExit("--load-in-4bit does not work with ZeRO-3 sharding; drop one of them.")
    if args.load_in_4bit and args.no_lora:
        raise SystemExit("--load-in-4bit requires LoRA (can't backprop into 4-bit-quantized base weights) -- drop --no-lora.")
    if args.load_in_4bit and not torch.cuda.is_available():
        raise SystemExit("--load-in-4bit needs a CUDA GPU (bitsandbytes 4-bit has no CPU path).")

    peft_config = None
    if not args.no_lora:
        peft_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            target_modules=LORA_TARGET_MODULES,
            task_type="CAUSAL_LM",
        )

    training_args = GRPOConfig(
        output_dir=args.output_dir,
        num_generations=args.num_generations,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=per_device,
        gradient_accumulation_steps=accumulation,
        learning_rate=args.learning_rate,
        max_completion_length=args.max_completion_length,
        gradient_checkpointing=args.gradient_checkpointing,
        temperature=args.temperature,
        beta=args.beta,
        seed=args.seed,
        bf16=precision(torch) == "bf16",
        fp16=precision(torch) == "fp16",
        deepspeed=args.deepspeed,
        use_vllm=args.vllm,
        **({"vllm_mode": "colocate", "vllm_gpu_memory_utilization": args.vllm_memory,
            "vllm_max_model_length": 2048} if args.vllm else {}),
        save_strategy="no",  # only the final adapter is used, and free disks are small
        logging_steps=1,
        # Not "mlflow": see app/training/run_tracking.py.
        report_to=[],
        # Auto-detected, not hardcoded either way: a real GPU training
        # run must NOT force CPU, but transformers' TrainingArguments
        # otherwise assumes bf16/GPU by default and refuses to run on a
        # CPU-only smoke-test machine without this explicitly set.
        use_cpu=not torch.cuda.is_available(),
        # Without this, from_pretrained's automatic device_map/disk-
        # offload heuristics can split a model across the real "cpu"
        # device and a placeholder "meta" device (seen during the CPU
        # smoke test: backward() then fails with "expected device meta
        # but got cpu", since gradients can't flow between the two).
        # Forcing everything onto one real device sidesteps that.
        model_init_kwargs=_model_init_kwargs(args, torch),
        # GRPOTrainer builds its own internal generation_config from a
        # SINGLE `tokenizer.eos_token_id` (see trl's grpo_trainer.py) --
        # for Qwen2.5-Instruct that's only <|im_end|> (151645), not the
        # model's own real stopping set, `[151645, 151643]`
        # (<|im_end|> + <|endoftext|>), from generation_config.json.
        # Found live: every rollout in a real run hit the token cap and
        # NEVER stopped naturally (completions/mean_terminated_length:
        # 0 on every single step) despite the identical prompt closing
        # cleanly in 90-120 tokens under plain model.generate() with no
        # generation_config override at all -- this override, not more
        # max_completion_length, was the actual fix.
        generation_kwargs=stop_kwargs(GenerationConfig.from_pretrained(args.model).eos_token_id, args.vllm),
    )

    from app.training.run_tracking import RunTracker

    params = {k: getattr(args, k) for k in (
        "model", "num_generations", "prompts_per_step", "learning_rate", "temperature", "beta", "lora_r", "no_lora",
        "load_in_4bit", "gradient_checkpointing", "vllm", "deepspeed", "seed", "price_per_gpu_hour")}
    params.update(examples=len(dataset), precision=precision(torch) or "fp32")
    run_name = args.run_name or f"{Path(args.model).name}_g{args.num_generations}_gpu{world_size}_s{args.seed}"
    tracker = RunTracker(args.output_dir, params, run_name, args.price_per_gpu_hour, use_mlflow=not args.no_mlflow)

    trainer = GRPOTrainer(
        model=args.model,
        reward_funcs=LoggedReward(args.output_dir, rank),
        args=training_args,
        train_dataset=dataset,
        peft_config=peft_config,
        callbacks=[tracker],
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    trainer.accelerator.wait_for_everyone()
    if trainer.is_world_process_zero():
        rollouts = summarize_rollouts(args.output_dir)
        (Path(args.output_dir) / "rollout_summary.json").write_text(json.dumps(rollouts, indent=1), encoding="utf-8")
        print(f"Saved to {args.output_dir}. Prompts whose rollouts disagreed: {rollouts.get('mixed_fraction', 0):.0%}",
              file=sys.stderr)


if __name__ == "__main__":
    main()
