"""
rollout_log.py

The GRPO reward function plus a record of how much the rollouts of each prompt disagreed. GRPO learns nothing
from a prompt whose rollouts all earn the same reward, so this is the number to watch.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import List, Union

from app.training.rlvr_prompt import parse_verdict
from app.training.rlvr_reward import compute_reward


def as_chat(prompt: str) -> List[dict]:
    """The message list evaluation uses. A bare string would be trained on without the chat template."""
    return [{"role": "user", "content": prompt}]


def completion_text(completion: Union[str, List[dict]]) -> str:
    return completion if isinstance(completion, str) else "".join(m.get("content") or "" for m in completion)


class LoggedReward:
    """trl-compatible reward function. Writes one line per prompt and step to rollouts_rank<N>.jsonl.

    A prompt's rollouts can be spread over several GPUs, so each rank writes its own counts and
    summarize_rollouts() adds them up."""

    __name__ = "verdict_reward"  # trl names the metric after this

    def __init__(self, output_dir, rank: int = 0):
        self.path = Path(output_dir) / f"rollouts_rank{rank}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")

    def __call__(self, completions, realized_return_pct, ticker, as_of_date, trainer_state=None, log_metric=None, **_):
        texts = [completion_text(c) for c in completions]
        rewards = [compute_reward(t, r) for t, r in zip(texts, realized_return_pct)]
        verdicts = [parse_verdict(t) or "none" for t in texts]

        groups = defaultdict(list)
        for i, key in enumerate(zip(ticker, as_of_date)):
            groups[key].append(i)
        step = getattr(trainer_state, "global_step", 0)
        with open(self.path, "a", encoding="utf-8") as f:
            for (name, as_of), members in groups.items():
                f.write(json.dumps({
                    "step": step, "ticker": name, "as_of_date": as_of, "rollouts": len(members),
                    "correct": int(sum(rewards[i] for i in members)),
                    "verdicts": Counter(verdicts[i] for i in members),
                }) + "\n")
        if log_metric:
            log_metric("rollouts/parsed", 1 - verdicts.count("none") / len(verdicts))
            log_metric("rollouts/buy_share", verdicts.count("Buy") / len(verdicts))
        return rewards


def summarize_rollouts(output_dir) -> dict:
    """Reward variance per prompt, merged over ranks. "mixed" = the prompt could teach the model something."""
    merged = defaultdict(lambda: [0, 0])
    for path in sorted(Path(output_dir).glob("rollouts_rank*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            totals = merged[(row["step"], row["ticker"], row["as_of_date"])]
            totals[0] += row["rollouts"]
            totals[1] += row["correct"]
    if not merged:
        return {"prompts": 0}
    prompts = [
        {"step": step, "ticker": ticker, "as_of_date": as_of, "rollouts": n, "mean_reward": k / n,
         "reward_variance": (k / n) * (1 - k / n)}
        for (step, ticker, as_of), (n, k) in sorted(merged.items())
    ]
    return {
        "prompts": len(prompts),
        "mean_reward": sum(p["mean_reward"] for p in prompts) / len(prompts),
        "mean_reward_variance": sum(p["reward_variance"] for p in prompts) / len(prompts),
        "mixed_fraction": sum(p["reward_variance"] > 0 for p in prompts) / len(prompts),
        "per_prompt": prompts,
    }
