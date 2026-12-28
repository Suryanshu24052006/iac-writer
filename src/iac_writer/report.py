"""Compare two evaluation runs on the same tasks: pass rates, a paired bootstrap, McNemar's test, and Markdown.

Usage: python -m iac_writer.report BASE.jsonl TUNED.jsonl [--out results/report.md]

Each JSONL row is {"task_id": str, "difficulty": int, "stage": str, "passed": bool}, where stage is the first
stage that failed (see iac_writer.check.STAGES), or "pass".
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from iac_writer.check import STAGES

VALIDATED = ("plan", "policy", "pass")
PLANNED = ("policy", "pass")
FAILED_STAGES = tuple(s for s in STAGES if s != "pass")
RESAMPLES = 10_000


@dataclass(frozen=True)
class Row:
    task_id: str
    difficulty: int
    stage: str
    passed: bool


@dataclass(frozen=True)
class Summary:
    rows: int
    passes: int
    pass_rate: float
    validate_rate: float
    plan_rate: float
    passes_by_difficulty: dict[int, tuple[int, int]]  # difficulty -> (passed, tasks)
    failures_by_stage: dict[str, int]


@dataclass(frozen=True)
class Comparison:
    base: Summary
    tuned: Summary
    diff: float  # tuned pass rate minus base pass rate
    ci_low: float
    ci_high: float
    base_only: int  # tasks only the base passed (McNemar discordant pairs)
    tuned_only: int  # tasks only the tuned run passed
    p_value: float
    resamples: int
    seed: int


def parse_rows(lines: Sequence[str], name: str) -> list[Row]:
    rows = []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{name} line {number}: invalid JSON ({exc.msg})") from exc
        if not isinstance(obj, dict):
            raise TypeError(f"{name} line {number}: expected a JSON object")
        missing = [k for k in ("task_id", "difficulty", "stage", "passed") if k not in obj]
        if missing:
            raise ValueError(f"{name} line {number}: missing {', '.join(missing)}")
        task_id, difficulty, stage, passed = obj["task_id"], obj["difficulty"], obj["stage"], obj["passed"]
        if not isinstance(task_id, str):
            raise TypeError(f"{name} line {number}: task_id must be a string")
        if not task_id:
            raise ValueError(f"{name} line {number}: task_id must not be empty")
        if not isinstance(difficulty, int) or isinstance(difficulty, bool):
            raise TypeError(f"{name} line {number}: difficulty must be an integer")
        if stage not in STAGES:
            raise ValueError(f"{name} line {number}: unknown stage {stage!r}")
        if not isinstance(passed, bool):
            raise TypeError(f"{name} line {number}: passed must be true or false")
        if passed != (stage == "pass"):
            raise ValueError(f"{name} line {number}: passed={passed} contradicts stage {stage!r}")
        rows.append(Row(task_id, difficulty, stage, passed))
    if not rows:
        raise ValueError(f"{name}: no rows")
    return rows


def load(path: Path) -> list[Row]:
    return parse_rows(path.read_text(encoding="utf-8").splitlines(), str(path))


def _index(label: str, rows: Sequence[Row]) -> dict[str, Row]:
    counts = Counter(r.task_id for r in rows)
    duplicates = sorted(t for t, c in counts.items() if c > 1)
    if duplicates:
        raise ValueError(f"{label}: duplicate task ids: {', '.join(duplicates)}")
    return {r.task_id: r for r in rows}


def pair(base_rows: Sequence[Row], tuned_rows: Sequence[Row]) -> list[tuple[Row, Row]]:
    base = _index("base", base_rows)
    tuned = _index("tuned", tuned_rows)
    only_base = sorted(base.keys() - tuned.keys())
    only_tuned = sorted(tuned.keys() - base.keys())
    if only_base or only_tuned:
        raise ValueError(f"task ids differ: only in base: {only_base or 'none'}; only in tuned: {only_tuned or 'none'}")
    return [(base[t], tuned[t]) for t in base]


def summarize(rows: Sequence[Row]) -> Summary:
    n = len(rows)
    passes = sum(r.passed for r in rows)
    by_difficulty: dict[int, tuple[int, int]] = {}
    for r in rows:
        done, total = by_difficulty.get(r.difficulty, (0, 0))
        by_difficulty[r.difficulty] = (done + r.passed, total + 1)
    failures = Counter(r.stage for r in rows if not r.passed)
    return Summary(
        rows=n,
        passes=passes,
        pass_rate=passes / n,
        validate_rate=sum(r.stage in VALIDATED for r in rows) / n,
        plan_rate=sum(r.stage in PLANNED for r in rows) / n,
        passes_by_difficulty=dict(sorted(by_difficulty.items())),
        failures_by_stage={s: failures.get(s, 0) for s in FAILED_STAGES},
    )


def bootstrap_interval(diffs: Sequence[int], resamples: int, seed: int) -> tuple[float, float]:
    """95% percentile interval for the mean of paired differences (each -1, 0 or 1), resampling tasks."""
    n = len(diffs)
    rng = random.Random(seed)
    values = (1, -1, 0)
    weights = (diffs.count(1), diffs.count(-1), diffs.count(0))
    means = sorted(sum(rng.choices(values, weights, k=n)) / n for _ in range(resamples))
    return means[resamples * 25 // 1000], means[resamples * 975 // 1000 - 1]


def mcnemar_exact(base_only: int, tuned_only: int) -> float:
    """Two-sided exact McNemar p-value: binomial test on the discordant pairs with p = 0.5."""
    n = base_only + tuned_only
    if n == 0:
        return 1.0
    tail, term = 0, 1  # term is C(n, k), built up one step at a time
    for k in range(min(base_only, tuned_only) + 1):
        tail += term
        term = term * (n - k) // (k + 1)
    return min(1.0, 2 * tail / 2**n)


def compare(
    base_rows: Sequence[Row], tuned_rows: Sequence[Row], resamples: int = RESAMPLES, seed: int = 0
) -> Comparison:
    if resamples < 1:
        raise ValueError(f"resamples must be at least 1, not {resamples}")
    pairs = pair(base_rows, tuned_rows)
    base = summarize(base_rows)
    tuned = summarize(tuned_rows)
    diffs = [int(t.passed) - int(b.passed) for b, t in pairs]
    base_only = sum(b.passed and not t.passed for b, t in pairs)
    tuned_only = sum(t.passed and not b.passed for b, t in pairs)
    ci_low, ci_high = bootstrap_interval(diffs, resamples, seed)
    return Comparison(
        base=base,
        tuned=tuned,
        diff=tuned.pass_rate - base.pass_rate,
        ci_low=ci_low,
        ci_high=ci_high,
        base_only=base_only,
        tuned_only=tuned_only,
        p_value=mcnemar_exact(base_only, tuned_only),
        resamples=resamples,
        seed=seed,
    )


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _points(x: float) -> str:
    return f"{100 * x:+.1f}"


def render(cmp: Comparison, base_label: str, tuned_label: str) -> str:
    b, t = cmp.base, cmp.tuned
    lines = [
        "# Base vs tuned",
        "",
        f"- Base: `{base_label}`",
        f"- Tuned: `{tuned_label}`",
        f"- Tasks: {b.rows} (paired by task_id)",
        "",
        "## Rates",
        "",
        "| Metric | Base | Tuned |",
        "| --- | ---: | ---: |",
        f"| Pass rate | {_pct(b.pass_rate)} ({b.passes}/{b.rows}) | {_pct(t.pass_rate)} ({t.passes}/{t.rows}) |",
        f"| Validates (reached plan) | {_pct(b.validate_rate)} | {_pct(t.validate_rate)} |",
        f"| Plans (reached policy) | {_pct(b.plan_rate)} | {_pct(t.plan_rate)} |",
        "",
        "## Pass-rate difference (tuned minus base)",
        "",
        f"- Difference: {_points(cmp.diff)} points",
        (
            f"- 95% paired bootstrap interval: [{_points(cmp.ci_low)}, {_points(cmp.ci_high)}] points "
            f"({cmp.resamples:,} resamples, seed {cmp.seed})"
        ),
        (
            f"- McNemar exact two-sided p: {cmp.p_value:.3g} "
            f"(base-only passes {cmp.base_only}, tuned-only passes {cmp.tuned_only})"
        ),
        "",
        "## Passes by difficulty",
        "",
        "| Difficulty | Base | Tuned |",
        "| ---: | ---: | ---: |",
    ]
    for d in sorted(set(b.passes_by_difficulty) | set(t.passes_by_difficulty)):
        bp, bt = b.passes_by_difficulty.get(d, (0, 0))
        tp, tt = t.passes_by_difficulty.get(d, (0, 0))
        lines.append(f"| {d} | {bp}/{bt} | {tp}/{tt} |")
    lines += [
        "",
        "## Failures by stage",
        "",
        "| Failed stage | Base | Tuned |",
        "| --- | ---: | ---: |",
    ]
    for s in FAILED_STAGES:
        lines.append(f"| {s} | {b.failures_by_stage[s]} | {t.failures_by_stage[s]} |")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m iac_writer.report", description=__doc__.splitlines()[0])
    parser.add_argument("base", type=Path, help="JSONL rows from the base model")
    parser.add_argument("tuned", type=Path, help="JSONL rows from the tuned model")
    parser.add_argument("--out", type=Path, help="write the Markdown here instead of stdout")
    args = parser.parse_args(argv)
    try:
        cmp = compare(load(args.base), load(args.tuned))
    except (OSError, TypeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    text = render(cmp, str(args.base), str(args.tuned))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
