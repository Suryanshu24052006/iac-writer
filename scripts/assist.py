"""Prepare prompts with a provider reference, or for a second try after a Terraform error. Runs no model.

python scripts/assist.py schema      terraform's provider schema -> work/assist/schema.json
python scripts/assist.py lookup      -> work/assist/prompts_lookup.jsonl
python scripts/assist.py retry NAME  work/local/{replies,scores}_NAME.jsonl -> work/assist/prompts_retry_NAME.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from iac_writer import assist
from iac_writer import evaluation as ev
from iac_writer.check import environment
from iac_writer.data import read_jsonl

TERRAFORM = ROOT / "tools" / ("terraform.exe" if os.name == "nt" else "terraform")
DATA = ROOT / "data" / "iac_eval_v2.parquet"
CACHE = ROOT / "work" / "tfcache"
SHARDS = ROOT / "work" / "shards"
LOCAL = ROOT / "work" / "local"
OUT = ROOT / "work" / "assist"
VERSION = "6.75.0"
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")


def model_name(text: str) -> str:
    if not NAME.fullmatch(text):
        raise argparse.ArgumentTypeError(f"bad name {text!r}: letters, digits, _ and -, at most 64 characters")
    return text


def within(low: int, high: int):
    def parse(text: str) -> int:
        if not text.isdecimal() or not low <= int(text) <= high:
            raise argparse.ArgumentTypeError(f"need a whole number from {low} to {high}, got {text!r}")
        return int(text)

    return parse


def write(path: Path, text: str) -> None:
    """Whole file or nothing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(text, encoding="utf-8", newline="\n")
    part.replace(path)


def write_prompts(path: Path, rows: list[dict]) -> None:
    write(path, "".join(json.dumps(r) + "\n" for r in rows))
    sizes = [len(r["prompt"]) for r in rows]
    extra = f", median {statistics.median(sizes):.0f} and largest {max(sizes)} characters" if sizes else ""
    print(f"{path}: {len(rows)} prompts{extra}")


def schema_command() -> None:
    """Reads the already downloaded provider as a local mirror: nothing is downloaded or added to the cache."""
    if not TERRAFORM.is_file():
        raise FileNotFoundError(f"missing terraform: expected {TERRAFORM}")
    if not (CACHE / "registry.terraform.io" / "hashicorp" / "aws" / VERSION).is_dir():
        raise FileNotFoundError(f"missing AWS provider {VERSION} under {CACHE}")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        work = Path(tmp)
        (work / "main.tf").write_text(
            'terraform {\n required_providers {\n  aws = { source = "hashicorp/aws", version = "' + VERSION
            + '" }\n }\n}\n', encoding="utf-8")
        mirror = json.dumps(CACHE.as_posix())
        (work / "mirror.tfrc").write_text(f"provider_installation {{\n filesystem_mirror {{ path = {mirror} }}\n}}\n",
                                          encoding="utf-8")
        env = environment(CACHE)
        del env["TF_PLUGIN_CACHE_DIR"]
        env["TF_CLI_CONFIG_FILE"] = str(work / "mirror.tfrc")
        for args in (["init", "-no-color"], ["providers", "schema", "-json"]):
            p = subprocess.run([str(TERRAFORM), *args], cwd=work, env=env, capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=900, check=False)
            if p.returncode != 0:
                raise RuntimeError(f"terraform {args[0]} failed: {(p.stderr or p.stdout).strip()[-1500:]}")
        compact = assist.compact_schema(json.loads(p.stdout), VERSION)
    write(OUT / "schema.json", json.dumps(compact, separators=(",", ":")))
    print(f"{OUT / 'schema.json'}: {len(compact['resources'])} resources, {len(compact['data'])} data sources")


def load_schema() -> dict:
    path = OUT / "schema.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing {path}: run `python scripts/assist.py schema` first")
    try:
        schema = json.loads(path.read_text(encoding="utf-8"))
        if not (schema["version"] and schema["resources"]) or "data" not in schema:
            raise ValueError("empty")
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"damaged {path} ({exc}): run `schema` again") from exc
    return schema


def load_tasks() -> list[dict]:
    """Only the id and the prompt are read: never the policy or the reference answer."""
    import pyarrow.parquet as pq

    if not DATA.is_file():
        raise FileNotFoundError(f"missing tasks file: {DATA}")
    return ev.prompts_only(ev.check_tasks(pq.read_table(DATA, columns=["task_id", "prompt"]).to_pylist()))


def load_examples() -> list[dict]:
    """The training pairs in work/shards, each request once."""
    files = sorted(SHARDS.rglob("raw_pool.jsonl")) + sorted(SHARDS.rglob("checked_*.jsonl"))
    if not files:
        raise FileNotFoundError(f"no training data under {SHARDS}")
    found: dict[str, dict] = {}
    for path in files:
        try:
            for row in read_jsonl(str(path)):
                found.setdefault(row["request"], {k: row[k] for k in ("request", "hcl", "repo")})
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"damaged {path}: {exc!r}") from exc
    return list(found.values())


def lookup_command(top: int, budget: int) -> None:
    schema, tasks, examples = load_schema(), load_tasks(), load_examples()
    parts = assist.split(examples)
    scores, n = assist.recall(assist.Ranker(schema, parts["index"] + parts["dev"]), parts["test"])
    print(f"recall on {n} held-out training answers:", ", ".join(f"at {k} {v:.3f}" for k, v in scores.items()))
    rows = assist.lookup_rows(tasks, assist.Ranker(schema, examples), schema, top, budget)
    write_prompts(OUT / "prompts_lookup.jsonl", rows)


def retry_command(name: str, budget: int) -> None:
    schema, tasks = load_schema(), load_tasks()
    replies = ev.read_replies(LOCAL / f"replies_{name}.jsonl")
    scores = assist.read_scores(LOCAL / f"scores_{name}.jsonl")
    ev.require_complete(tasks, replies, f"replies_{name}")
    ev.require_complete(tasks, scores, f"scores_{name}")
    rows = assist.retry_rows(tasks, replies, scores, schema, budget)
    print(f"{len(rows)} of {len(tasks)} answers get a second try")
    write_prompts(OUT / f"prompts_retry_{name}.jsonl", rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("schema")
    look = sub.add_parser("lookup")
    look.add_argument("--top", type=within(1, assist.MAX_TOP), default=assist.TOP, help="resource types per task")
    again = sub.add_parser("retry")
    again.add_argument("name", type=model_name, metavar="NAME")
    for p in (look, again):
        p.add_argument("--budget", type=within(assist.MIN_BUDGET, assist.MAX_BUDGET), default=assist.BUDGET,
                       help=f"most characters of reference (default {assist.BUDGET})")
    args = parser.parse_args(argv)
    try:
        if args.command == "schema":
            schema_command()
        elif args.command == "lookup":
            lookup_command(args.top, args.budget)
        else:
            retry_command(args.name, args.budget)
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        print(f"assist: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
