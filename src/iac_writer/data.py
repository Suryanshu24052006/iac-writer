"""Training pairs from SASVAAI/terraform-multicloud, with anything resembling a test task removed."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Iterator
from pathlib import Path

SYSTEM = (
    "You are a Terraform expert. Given a description of AWS infrastructure, write one complete, valid Terraform "
    "configuration that implements it. Output only HCL: no markdown and no explanation."
)
_BLOCK = re.compile(r'^\s*(?:resource|data)\s+"(\w+)"\s+"([^"]+)"', re.MULTILINE)
_WORD = re.compile(r"[a-z0-9_]+")


def without_terraform_block(hcl: str) -> str:
    """The configuration without its `terraform {}` blocks: version pins and state storage, not infrastructure.

    Rows are checked in this form, so both training sets use it too.
    """
    while m := re.search(r"^[ \t]*terraform\s*\{", hcl, re.MULTILINE):
        depth, i = 1, m.end()
        while i < len(hcl) and depth:
            depth += {"{": 1, "}": -1}.get(hcl[i], 0)
            i += 1
        hcl = hcl[: m.start()] + hcl[i:]
    return hcl.strip()


def messages(request: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": request.strip()}]


def shingles(text: str, n: int = 8) -> set[tuple[str, ...]]:
    words = _WORD.findall(text.lower())
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def overlap(text: str, seen: set[tuple[str, ...]]) -> float:
    own = shingles(text)
    return len(own & seen) / len(own) if own else 0.0


def usable(row: dict, max_chars: int = 5000) -> bool:
    return row["provider_family"] == "aws" and 150 <= len(row["output"]) <= max_chars and bool(_BLOCK.search(row["output"]))


def select(rows: Iterable[dict], tests: list[dict], limit: float = 0.3) -> Iterator[dict]:
    """AWS rows whose request and code share under `limit` of their 8-word runs with the test tasks."""
    prompts = set().union(*(shingles(t["prompt"]) for t in tests))
    code = set().union(*(shingles(t["reference_output"]) for t in tests))
    seen: set[str] = set()
    for row in rows:
        key = hashlib.sha256(re.sub(r"\s+", "", row["output"]).encode()).hexdigest()
        if not usable(row) or key in seen or overlap(row["input"], prompts) >= limit or overlap(row["output"], code) >= limit:
            continue
        seen.add(key)
        yield {"request": row["input"], "hcl": row["output"].strip(), "repo": row["repo"], "license": row["license"]}


def read_jsonl(path: str) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def training_sets(checked: list[Iterable[dict]], pool: list[dict], expected: int) -> dict[str, list[dict]]:
    """The training sets from the checking shards: "verified" rows that planned, as many "raw" pool rows, and
    "filtered": every row that looked self-contained as text, whether or not it planned."""
    rows = [r for part in checked for r in part]
    keys = {hashlib.sha256(r["hcl"].encode()).hexdigest() for r in rows}
    if len(rows) != expected or len(keys) != expected:
        raise ValueError(f"expected {expected} different checked rows, got {len(rows)} rows, {len(keys)} different")
    good = [r for r in rows if r["stage"] == "pass"]
    if not good or len(pool) < len(good):
        raise ValueError(f"{len(good)} verified rows but a raw pool of {len(pool)}")
    return {"verified": good, "raw": pool[: len(good)], "filtered": rows}


def load_training_sets(root: Path) -> dict[str, list[dict]]:
    """Find the shards' files anywhere under root."""
    pools, sizes = sorted(root.rglob("raw_pool.jsonl")), sorted(root.rglob("size.json"))
    if len(pools) != 1 or len(sizes) != 1:
        raise FileNotFoundError(f"need one raw_pool.jsonl and one size.json under {root}, found {len(pools)}, {len(sizes)}")
    parts = [list(read_jsonl(p)) for p in sorted(root.rglob("checked_*.jsonl"))]
    return training_sets(parts, list(read_jsonl(pools[0])), json.loads(sizes[0].read_text())["self_contained"])
