from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import pytest

from iac_writer import evaluation as ev


@dataclass
class Fake:
    stage: str = "pass"
    error: str = ""

    @property
    def passed(self) -> bool:
        return self.stage == "pass"


def tasks(n: int = 5) -> list[dict]:
    return [{"task_id": f"t{i}", "difficulty": 2, "prompt": f"p{i}", "rego_policy": f"r{i}", "intent": "secret",
             "reference_output": "secret"} for i in range(n)]


def replies(n: int = 5) -> dict[str, dict]:
    return {f"t{i}": {"task_id": f"t{i}", "reply": f"a{i}", "truncated": False} for i in range(n)}


def test_task_count_and_unique_ids():
    assert len(ev.check_tasks(tasks(186))) == 186
    for bad in (tasks(185), tasks(187), [*tasks(185), tasks(1)[0]]):
        with pytest.raises(ValueError):
            ev.check_tasks(bad)


def test_generator_sees_only_the_prompt():
    assert ev.prompts_only(tasks(1)) == [{"task_id": "t0", "prompt": "p0"}]


def test_batches_are_fixed_and_shared_between_gpus():
    all_tasks = tasks(10)

    def ids(*args):
        return [[t["task_id"] for t in b] for b in ev.pending_batches(all_tasks, *args)]

    assert ids([], 4) == [["t0", "t1", "t2", "t3"], ["t4", "t5", "t6", "t7"], ["t8", "t9"]]
    assert ids([], 4, 0, 2) == [ids([], 4)[0], ids([], 4)[2]]
    assert ids([], 4, 1, 2) == [ids([], 4)[1]]
    # a half-done batch is generated whole again; a finished one is skipped
    assert ids(["t0", "t1", "t2", "t3", "t4"], 4) == ids([], 4)[1:]


def test_cut_reply():
    assert ev.cut_reply([5, 6, 9, 0, 0], [9, 8]) == ([5, 6], False)
    assert ev.cut_reply([5, 6, 8], [9, 8]) == ([5, 6], False)
    assert ev.cut_reply([5, 6, 7], [9]) == ([5, 6, 7], True)


def test_resume_drops_only_the_unfinished_line(tmp_path: Path):
    path = tmp_path / "replies_base.jsonl"
    assert ev.resume_replies(path) == {}
    for row in replies(2).values():
        ev.append_row(path, row)
    whole = path.read_bytes()
    path.write_bytes(whole + b'{"task_id": "t2", "reply": "x", "truncated": false}')
    with pytest.raises(ValueError, match="unfinished"):
        ev.read_replies(path)
    assert ev.resume_replies(path) == replies(2)
    assert path.read_bytes() == whole


@pytest.mark.parametrize("bad", [
    "not json\n", '{"task_id": "t9"}\n', '{"task_id": "t9", "reply": null, "truncated": false}\n',
    '{"task_id": "t9", "reply": "", "truncated": 0}\n', '{"task_id": "t0", "reply": "", "truncated": false}\n',
])
def test_damaged_or_duplicate_replies_are_errors(tmp_path: Path, bad: str):
    path = tmp_path / "replies_base.jsonl"
    ev.append_row(path, replies(1)["t0"])
    with open(path, "a", encoding="utf-8") as f:
        f.write(bad)
    with pytest.raises(ValueError, match="line 2"):
        ev.resume_replies(path)


def test_missing_file_and_missing_or_unknown_replies(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        ev.read_replies(tmp_path / "replies_raw.jsonl")
    with pytest.raises(ValueError, match="1 missing"):
        ev.require_complete(tasks(), replies(4), "raw")
    with pytest.raises(ValueError, match="unknown"):
        ev.require_complete(tasks(), replies(6), "raw")


def test_adapters_and_single_file(tmp_path: Path):
    assert ev.find_adapters(tmp_path) == {}
    for folder in ("a/raw", "a/verified", "a/other", "a/raw/checkpoint-1"):
        (tmp_path / folder).mkdir(parents=True)
        (tmp_path / folder / "adapter_config.json").write_text("{}")
    assert ev.find_adapters(tmp_path) == {"raw": tmp_path / "a/raw", "verified": tmp_path / "a/verified"}
    assert ev.find_one(tmp_path / "a/other", "adapter_config.json").parent.name == "other"
    for name in ("adapter_config.json", "models.json"):
        with pytest.raises(FileNotFoundError):
            ev.find_one(tmp_path, name)
    (tmp_path / "b/raw").mkdir(parents=True)
    (tmp_path / "b/raw/adapter_config.json").write_text("{}")
    with pytest.raises(ValueError, match="two raw"):
        ev.find_adapters(tmp_path)


def test_scores_every_task_and_model_failures_do_not_stop(tmp_path: Path):
    out = tmp_path / "scores_base.jsonl"
    out.write_text("old\n")
    seen = []

    def run(reply, policy):
        seen.append((reply, policy))
        return Fake("plan", "boom") if reply == "a1" else Fake()

    rows = ev.score_all(tasks(), replies(), run, out, alive=lambda: True)
    assert sorted(seen) == [(f"a{i}", f"r{i}") for i in range(5)]
    saved = {r["task_id"]: r for r in map(json.loads, out.read_text().splitlines())}
    assert len(rows) == len(saved) == 5
    assert saved["t1"] == {"task_id": "t1", "difficulty": 2, "stage": "plan", "passed": False, "error": "boom"}
    assert saved["t0"]["passed"] is True


def test_missing_reply_stops_before_any_check(tmp_path: Path):
    called = []
    with pytest.raises(ValueError, match="missing"):
        ev.score_all(tasks(), replies(4), lambda *a: called.append(a), tmp_path / "s.jsonl", alive=lambda: True)
    assert called == []


@pytest.mark.parametrize("how", ["exception", "dead service"])
def test_checker_crash_stops_the_run(tmp_path: Path, how: str):
    called = []

    def run(reply, policy):
        called.append(reply)
        time.sleep(0.01)
        if how == "exception":
            raise OSError("terraform is gone")
        return Fake("plan")

    out = tmp_path / "s.jsonl"
    with pytest.raises(ev.CheckerCrash):
        ev.score_all(tasks(100), replies(100), run, out, alive=lambda: how == "exception", workers=1)
    assert len(called) < 100
    assert out.read_text() == ""
