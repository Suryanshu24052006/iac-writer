from __future__ import annotations

import json
from pathlib import Path

import pytest

from iac_writer import report
from iac_writer.report import Row, compare, mcnemar_exact, pair, parse_rows, render, summarize


def row(task_id: str, stage: str, difficulty: int = 1) -> Row:
    return Row(task_id, difficulty, stage, stage == "pass")


def jsonl(rows: list[dict]) -> list[str]:
    return [json.dumps(r) for r in rows]


def test_rates_stage_counts_and_difficulty():
    rows = [row("a", "pass", 1), row("b", "policy", 1), row("c", "plan", 2), row("d", "init", 2), row("e", "pass", 3)]
    s = summarize(rows)
    assert s.rows == 5 and s.passes == 2
    assert s.pass_rate == pytest.approx(2 / 5)
    assert s.validate_rate == pytest.approx(4 / 5)  # plan, policy, pass
    assert s.plan_rate == pytest.approx(3 / 5)  # policy, pass
    assert s.passes_by_difficulty == {1: (1, 2), 2: (0, 2), 3: (1, 1)}
    assert s.failures_by_stage == {"init": 1, "validate": 0, "plan": 1, "policy": 1}


def test_mcnemar_exact_values():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 0) == pytest.approx(0.0625)
    assert mcnemar_exact(0, 5) == pytest.approx(0.0625)
    assert mcnemar_exact(3, 3) == 1.0
    assert mcnemar_exact(2, 10) == pytest.approx(2 * (1 + 12 + 66) / 4096)


def test_identical_runs_have_no_difference():
    rows = [row("a", "pass"), row("b", "init")]
    c = compare(rows, rows, resamples=50)
    assert c.diff == 0 and (c.ci_low, c.ci_high) == (0, 0)
    assert c.p_value == 1.0 and c.base_only == c.tuned_only == 0


def test_compare_counts_discordant_pairs_and_is_deterministic():
    base = [row(str(i), "pass" if i < 6 else "init") for i in range(10)]
    tuned = [row(str(i), "pass" if i >= 3 else "policy") for i in range(10)]
    c1 = compare(base, tuned, resamples=500)
    c2 = compare(base, tuned, resamples=500)
    assert c1 == c2
    assert c1.base_only == 3  # tasks 0,1,2 passed only in base
    assert c1.tuned_only == 4  # tasks 6..9 passed only in tuned
    assert c1.diff == pytest.approx(0.7 - 0.6)
    assert c1.p_value == pytest.approx(mcnemar_exact(3, 4))
    assert c1.ci_low <= c1.diff <= c1.ci_high


def test_order_of_rows_does_not_matter():
    base = [row("a", "pass"), row("b", "init"), row("c", "pass")]
    tuned = [row("c", "init"), row("a", "pass"), row("b", "pass")]
    c = compare(base, tuned, resamples=100)
    assert c.base_only == 1 and c.tuned_only == 1 and c.diff == 0


def test_mismatched_task_ids_are_named():
    base = [row("a", "pass"), row("b", "pass")]
    tuned = [row("a", "pass"), row("c", "pass")]
    with pytest.raises(ValueError, match=r"only in base: \['b'\].*only in tuned: \['c'\]"):
        compare(base, tuned)


def test_duplicate_task_ids_are_named():
    base = [row("a", "pass"), row("a", "init"), row("b", "pass")]
    with pytest.raises(ValueError, match="duplicate task ids: a"):
        compare(base, [row("a", "pass"), row("b", "pass")])


def test_different_sizes_are_rejected():
    with pytest.raises(ValueError, match="only in base: \\['b'\\]"):
        compare([row("a", "pass"), row("b", "pass")], [row("a", "pass")])


def test_passed_must_match_stage():
    bad = jsonl([{"task_id": "a", "difficulty": 1, "stage": "pass", "passed": False}])
    with pytest.raises(ValueError, match="contradicts stage 'pass'"):
        parse_rows(bad, "x")
    bad = jsonl([{"task_id": "a", "difficulty": 1, "stage": "init", "passed": True}])
    with pytest.raises(ValueError, match="contradicts stage 'init'"):
        parse_rows(bad, "x")


@pytest.mark.parametrize(
    "obj, error, message",
    [
        ({"task_id": "a", "difficulty": 1, "stage": "build", "passed": False}, ValueError, "unknown stage 'build'"),
        ({"task_id": "a", "difficulty": True, "stage": "init", "passed": False}, TypeError, "difficulty must be"),
        ({"task_id": "a", "difficulty": 1.0, "stage": "init", "passed": False}, TypeError, "difficulty must be"),
        ({"task_id": "", "difficulty": 1, "stage": "init", "passed": False}, ValueError, "task_id must not be empty"),
        ({"task_id": 7, "difficulty": 1, "stage": "init", "passed": False}, TypeError, "task_id must be a string"),
        ({"task_id": "a", "difficulty": 1, "stage": "init", "passed": "false"}, TypeError, "passed must be"),
        ({"task_id": "a", "difficulty": 1, "stage": "init"}, ValueError, "missing passed"),
        (["a", 1], TypeError, "expected a JSON object"),
    ],
)
def test_invalid_rows_are_rejected_with_line_number(obj, error, message):
    lines = jsonl([{"task_id": "ok", "difficulty": 1, "stage": "pass", "passed": True}]) + [json.dumps(obj)]
    with pytest.raises(error, match=f"x line 2: {message}"):
        parse_rows(lines, "x")


def test_blank_lines_skipped_and_damaged_json_reported():
    good = jsonl([{"task_id": "a", "difficulty": 1, "stage": "pass", "passed": True}])
    assert len(parse_rows(["", *good, "   "], "x")) == 1
    with pytest.raises(ValueError, match="x line 2: invalid JSON"):
        parse_rows([good[0], '{"task_id": "b", '], "x")


def test_empty_input_rejected(tmp_path: Path):
    with pytest.raises(ValueError, match="no rows"):
        parse_rows(["", "  "], "x")
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="no rows"):
        report.load(empty)


def test_resamples_must_be_positive():
    rows = [row("a", "pass")]
    compare(rows, rows, resamples=1)
    with pytest.raises(ValueError, match="at least 1"):
        compare(rows, rows, resamples=0)


def test_pair_keeps_base_order():
    base = [row("b", "pass"), row("a", "init")]
    tuned = [row("a", "pass"), row("b", "init")]
    assert [(b.task_id, t.task_id) for b, t in pair(base, tuned)] == [("b", "b"), ("a", "a")]


def test_render_has_sections_and_all_stages():
    base = [row("a", "pass", 1), row("b", "init", 2)]
    tuned = [row("a", "pass", 1), row("b", "policy", 2)]
    text = render(compare(base, tuned, resamples=20), "base.jsonl", "tuned.jsonl")
    for heading in ("## Rates", "## Pass-rate difference", "## Passes by difficulty", "## Failures by stage"):
        assert heading in text
    assert "| policy | 0 | 1 |" in text and "| init | 1 | 0 |" in text
    assert text.isascii()


def test_cli_writes_markdown_and_creates_folders(tmp_path: Path):
    base = tmp_path / "base.jsonl"
    tuned = tmp_path / "tuned.jsonl"
    base.write_text("\n".join(jsonl([{"task_id": "a", "difficulty": 1, "stage": "pass", "passed": True}])))
    tuned.write_text("\n".join(jsonl([{"task_id": "a", "difficulty": 1, "stage": "plan", "passed": False}])))
    out = tmp_path / "results" / "report.md"
    assert report.main([str(base), str(tuned), "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8").startswith("# Base vs tuned")


def test_cli_reports_errors_with_exit_code(tmp_path: Path, capsys):
    base = tmp_path / "base.jsonl"
    base.write_text('{"task_id": "a"\n', encoding="utf-8")
    assert report.main([str(base), str(base)]) == 1
    assert "invalid JSON" in capsys.readouterr().err
    assert report.main([str(tmp_path / "missing.jsonl"), str(base)]) == 1
