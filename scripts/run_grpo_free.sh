#!/usr/bin/env bash
# The GRPO runs for a free 2-GPU machine (Kaggle, 2 x T4). Finished runs are skipped, so it can be restarted.
#   bash scripts/run_grpo_free.sh check|scaling|pilot|rollouts|serve
# "pilot" compares learning rates; pick one on val.jsonl only, then pass it as LR to "rollouts".
# On a bigger machine set GPUS="1 2 4" and MODEL=Qwen/Qwen2.5-7B-Instruct.
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL=${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}
GPUS=${GPUS:-"1 2"}
SEEDS=${SEEDS:-"0 1 2"}
ROLLOUTS=${ROLLOUTS:-"2 8 16 32"}
PLAN=${PLAN:-}  # "rollouts:seed" pairs, e.g. "32:0 2:1", instead of every ROLLOUTS x SEEDS
RUNS=${RUNS:-scripts/grpo_runs}
MICRO=${MICRO:-8}
LR=${LR:-1e-5}
LRS=${LRS:-"1e-5 1e-4"}
PREFIX=${PREFIX:-rollouts_}  # which runs "serve" scores
SETS=${SETS:-"val heldout_large heldout_117"}
MOST=${GPUS##* }

train() {  # name gpus rollouts seed [extra flags]
  local name=$1 gpus=$2 rollouts=$3 seed=$4; shift 4
  [ -f "$RUNS/$name/rollout_summary.json" ] && { echo "skip $name"; return; }
  echo "== $name"
  CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((gpus - 1))) torchrun --nproc_per_node="$gpus" scripts/train_grpo.py \
    --model "$MODEL" --run-name "$name" --output-dir "$RUNS/$name" --num-generations "$rollouts" --seed "$seed" --learning-rate "$LR" \
    --prompts-per-step 8 --per-device-train-batch-size "$MICRO" --vllm --gradient-checkpointing \
    --deepspeed scripts/ds_zero3.json "$@"
}

sweep() {
  local s n pair failed=0 pilot="$RUNS/pilot_lr$LR"
  if [ -f "$pilot/rollout_summary.json" ] && [ ! -d "$RUNS/rollouts_16_s0" ]; then  # same settings, no need to repeat
    cp -r "$pilot" "$RUNS/rollouts_16_s0"
    sed -i 's/"run_name": "[^"]*"/"run_name": "rollouts_16_s0"/' "$RUNS/rollouts_16_s0/summary.json"
  fi
  [ -n "$PLAN" ] || for s in $SEEDS; do for n in $ROLLOUTS; do PLAN+=" $n:$s"; done; done
  for pair in $PLAN; do train "rollouts_${pair%:*}_s${pair#*:}" "$MOST" "${pair%:*}" "${pair#*:}" || failed=1; done
  return $failed
}

serve_and_score() {
  local adapters=() run
  for run in "$RUNS"/"$PREFIX"*; do
    [ -f "$run/adapter_config.json" ] && adapters+=("$(basename "$run")=$run")
  done
  vllm serve "$MODEL" --port 8000 --max-model-len 2048 --enable-lora --max-lora-rank 16 \
    ${adapters:+--lora-modules "${adapters[@]}"} > "$RUNS/vllm.log" 2>&1 &
  local server=$!
  trap "kill $server 2>/dev/null || true" EXIT
  for _ in $(seq 120); do
    curl -sf localhost:8000/health > /dev/null && break
    kill -0 $server 2>/dev/null || { tail -30 "$RUNS/vllm.log"; exit 1; }
    sleep 5
  done
  local set levels
  for set in $SETS; do
    levels="32"; [ "$set" = heldout_117 ] && levels="32 8 1"  # latency is measured on the small set only
    python scripts/evaluate_served_model.py --model "$MODEL" --dataset "scripts/rlvr_data/$set.jsonl" \
      --out "$RUNS/base_$set.json" --concurrency $levels > /dev/null
    for run in "${adapters[@]}"; do
      python scripts/evaluate_served_model.py --model "${run%%=*}" --dataset "scripts/rlvr_data/$set.jsonl" \
        --out "${run#*=}/eval_$set.json" --baseline "$RUNS/base_$set.json" --concurrency $levels > /dev/null
    done
  done
}

case "${1:-}" in
  check)    train check "$MOST" 4 0 --max-steps 2 ;;
  scaling)  for g in $GPUS; do train "scale_${g}gpu" "$g" 16 0 --max-steps 12; done ;;
  pilot)    for LR in $LRS; do train "pilot_lr$LR" "$MOST" 16 0; done ;;
  rollouts) sweep ;;
  serve)    serve_and_score ;;
  *) echo "usage: $0 check|scaling|pilot|rollouts|serve"; exit 1 ;;
esac
