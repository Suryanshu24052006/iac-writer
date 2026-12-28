"""The parts of training that need no GPU: encoding, equal arms, step order, learning rate and the step loop."""

import json
import math
import random
import time
from collections.abc import Callable
from pathlib import Path

END = "<|im_end|>"
MAX_TOKENS = 1536


def find_one(root: Path, name: str) -> Path:
    found = sorted(Path(root).rglob(name))
    if len(found) != 1:
        raise FileNotFoundError(f"need exactly one {name} under {root}, found {[str(p) for p in found]}")
    return found[0]


def encode(tok, chat: list[dict], answer: str, max_tokens: int = MAX_TOKENS) -> dict | None:
    """Token ids and labels (loss on the answer and its end token only), or None if too long to keep whole."""
    head = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    prompt = tok(head, add_special_tokens=False)["input_ids"]
    reply = tok(answer + END, add_special_tokens=False)["input_ids"]
    if len(prompt) + len(reply) > max_tokens:
        return None
    return {"ids": prompt + reply, "labels": [-100] * len(prompt) + reply}


def equalise(arms: dict[str, list], seed: int) -> dict[str, list]:
    """Every arm cut to the smallest arm's count by a seeded sample."""
    n = min(len(v) for v in arms.values())
    if not n:
        raise ValueError(f"an arm has no examples: { {k: len(v) for k, v in arms.items()} }")
    return {k: random.Random(seed).sample(v, n) for k, v in arms.items()}


def step_order(n: int, epochs: int, accum: int, seed: int) -> list[int]:
    """Example indices for the whole run, shuffled each epoch, cut to whole optimizer steps."""
    rng, order = random.Random(seed), []
    for _ in range(epochs):
        order += rng.sample(range(n), n)
    if len(order) < accum:
        raise ValueError(f"{n} examples over {epochs} epochs do not fill one step of {accum}")
    return order[: len(order) // accum * accum]


def lr_factor(step: int, total: int, warmup: int) -> float:
    """Linear warmup, then cosine decay to zero at `total`."""
    if step < warmup:
        return (step + 1) / warmup
    done = min(1.0, (step - warmup) / max(1, total - warmup))
    return 0.5 * (1 + math.cos(math.pi * done))


def train_loop(order: list[int], accum: int, micro: Callable[[int], float], step: Callable[[], None],
               checkpoint: Callable[[dict], None], deadline: float, every: int,
               clock: Callable[[], float] = time.time) -> dict:
    """`micro(i)` adds one example's gradient and returns its loss; `step()` applies the accumulated gradient."""
    log = {"planned_steps": len(order) // accum, "steps": 0, "losses": [], "stopped": "running"}
    for start in range(0, len(order), accum):
        if clock() >= deadline:
            log["stopped"] = "budget"
            return log
        total = 0.0
        for i in order[start : start + accum]:
            loss = micro(i)
            if not math.isfinite(loss):
                log["stopped"] = "nonfinite"
                return log
            total += loss
        step()
        log["steps"] += 1
        log["losses"].append(round(total / accum, 4))
        if log["steps"] % every == 0:
            checkpoint(log)
    log["stopped"] = "done"
    return log


def summarise(out: Path, arms: tuple[str, ...]) -> dict:
    """Both arms' logs in one, saying whether they took the same number of optimizer steps."""
    logs = {}
    for arm in arms:
        try:
            logs[arm] = json.loads((Path(out) / arm / "train_log.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            logs[arm] = None
    steps = {arm: log and log["steps"] for arm, log in logs.items()}
    same = None not in steps.values() and len(set(steps.values())) == 1
    return {"steps": steps, "same_steps": same, "arms": logs}


def require_equal_training(summary: dict) -> None:
    """Stop unless every arm finished its full schedule with the same number of steps."""
    stopped = {arm: log.get("stopped") for arm, log in summary["arms"].items()}
    if not summary["same_steps"] or set(stopped.values()) != {"done"}:
        raise ValueError(f"arms are not comparable: stopped {stopped}, steps {summary['steps']}")
