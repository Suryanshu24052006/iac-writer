"""Pure helpers for generating replies to the benchmark tasks and scoring them."""


import json
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

TASKS = 186
ADAPTERS = ("raw", "verified")
# Tasks whose own reference answer fails its own policy, checked offline. Left out for every model.
UNPASSABLE = {
    "aws/task-129",  # wants an image ID and an autoscaling group that neither the prompt states nor the answer has
    "aws/task-190",  # same policy
    "aws/task-360",  # reads `expressions` from resource_changes, which a plan never contains
}


class CheckerCrash(RuntimeError):
    """The checker itself broke. This says nothing about the model, so the run must stop."""


def check_tasks(rows: list[dict], expected: int = TASKS) -> list[dict]:
    if len(rows) != expected:
        raise ValueError(f"expected {expected} tasks, got {len(rows)}")
    if len({r["task_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate task_id in the tasks")
    return [r for r in rows if r["task_id"] not in UNPASSABLE]


def prompts_only(rows: list[dict]) -> list[dict]:
    """What the generator may see: no intent, policy or reference answer."""
    return [{"task_id": r["task_id"], "prompt": r["prompt"]} for r in rows]


def pending_batches(tasks: list[dict], done: Iterable[str], size: int, shard: int = 0, shards: int = 1) -> list[list[dict]]:
    """This shard's batches that still miss a reply.

    Batches are cut from the full task list, so padding is the same for every model and after a restart.
    """
    done = set(done)
    batches = [tasks[i : i + size] for i in range(0, len(tasks), size)]
    return [b for b in batches[shard::shards] if any(t["task_id"] not in done for t in b)]


def cut_reply(new_ids: list[int], eos_ids: Iterable[int]) -> tuple[list[int], bool]:
    """The tokens before the first end token, and whether the reply was cut off without one."""
    eos = set(eos_ids)
    for i, token in enumerate(new_ids):
        if token in eos:
            return new_ids[:i], False
    return new_ids, True


def append_row(path: Path, row: dict) -> None:
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row) + "\n")


def read_replies(path: Path) -> dict[str, dict]:
    if not path.is_file():
        raise FileNotFoundError(f"missing replies file: {path}")
    replies = {}
    with open(path, "rb") as f:
        for number, line in enumerate(f, 1):
            try:
                if not line.endswith(b"\n"):
                    raise ValueError("unfinished line")
                row = json.loads(line.decode("utf-8"))
                task_id = row["task_id"]
                if not isinstance(row["reply"], str) or not isinstance(row["truncated"], bool):
                    raise TypeError("reply must be text and truncated true or false")
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path.name} line {number}: {exc}") from exc
            if task_id in replies:
                raise ValueError(f"{path.name} line {number}: duplicate task_id {task_id}")
            replies[task_id] = row
    return replies


def resume_replies(path: Path) -> dict[str, dict]:
    """The replies already saved; a line cut short by a killed run is removed first."""
    if not path.is_file():
        return {}
    with open(path, "rb+") as f:
        end = 0
        for line in f:
            if line.endswith(b"\n"):
                end += len(line)
        f.truncate(end)
    return read_replies(path)


def require_complete(tasks: list[dict], replies: dict[str, dict], name: str) -> None:
    ids = {t["task_id"] for t in tasks}
    if missing := sorted(ids - replies.keys()):
        raise ValueError(f"{name}: {len(missing)} missing replies, first {missing[:3]}")
    if unknown := sorted(replies.keys() - ids):
        raise ValueError(f"{name}: {len(unknown)} replies to unknown tasks, first {unknown[:3]}")


def find_adapters(root: Path) -> dict[str, Path]:
    """LoRA adapter folders named raw or verified, anywhere under root."""
    found: dict[str, Path] = {}
    for config in sorted(root.rglob("adapter_config.json")):
        name = config.parent.name
        if name in ADAPTERS:
            if name in found:
                raise ValueError(f"two {name} adapters: {found[name]} and {config.parent}")
            found[name] = config.parent
    return found


def find_one(root: Path, filename: str) -> Path:
    found = sorted(root.rglob(filename))
    if len(found) != 1:
        raise FileNotFoundError(f"expected one {filename} under {root}, found {len(found)}")
    return found[0]


def score_all(tasks: list[dict], replies: dict[str, dict], run_check: Callable, out: Path, *,
              alive: Callable[[], bool], workers: int = 4) -> list[dict]:
    """Check every reply with run_check(reply, policy) and write one row each.

    A failed check is the model's result. An exception, or a dead checker service, stops the run.
    """
    require_complete(tasks, replies, out.name)

    def one(task: dict) -> dict:
        task_id = task["task_id"]
        try:
            result = run_check(replies[task_id]["reply"], task["rego_policy"])
            healthy = alive()
        except Exception as exc:
            raise CheckerCrash(f"checker crashed on {task_id}: {type(exc).__name__}: {exc}") from exc
        if not healthy:
            raise CheckerCrash(f"checker service is down at {task_id}")
        return {"task_id": task_id, "difficulty": task["difficulty"], "stage": result.stage,
                "passed": result.passed, "error": result.error}

    rows = []
    out.write_bytes(b"")
    pool = ThreadPoolExecutor(workers)
    try:
        for future in as_completed([pool.submit(one, t) for t in tasks]):
            rows.append(future.result())
            append_row(out, rows[-1])
    finally:
        pool.shutdown(cancel_futures=True)
    return rows
