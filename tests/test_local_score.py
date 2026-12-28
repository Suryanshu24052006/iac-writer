from __future__ import annotations

import argparse
import importlib.util
import json
import os
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "local_score.py"
spec = importlib.util.spec_from_file_location("local_score", SCRIPT)
ls = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ls)
ev = ls.ev

ORIGINAL_PORT_IN_USE = ls.port_in_use
ORIGINAL_DATA = ls.DATA
TASKS = 186
EVENTS: list[tuple] = []


def tid(i: int) -> str:
    return f"fake/task-{i:03d}"


def model_reply(i: int) -> str:
    """Fails at validate for i % 3 == 0, at the policy for odd i, passes otherwise."""
    return f'resource "aws_s3_bucket" "b{i}" {{}}' + (" # BROKEN" if i % 3 == 0 else "")


def model_stage(i: int) -> str:
    return "validate" if i % 3 == 0 else "policy" if i % 2 == 1 else "pass"


def reference_stage(i: int) -> str:
    return "validate" if i % 7 == 0 else "policy" if i % 2 == 1 else "pass"


def policy_for(i: int) -> str:
    return "package terraform.policy\n\nmain := " + ("false" if i % 2 else "true") + "\n"


def write_tasks(path: Path, n: int = TASKS) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    rows = {
        "task_id": [tid(i) for i in range(n)],
        "difficulty": [str(i % 5 + 1) for i in range(n)],
        "rego_policy": [policy_for(i) for i in range(n)],
        "reference_output": [
            f'resource "aws_s3_bucket" "b{i}" {{}}' + (" # BROKEN" if i % 7 == 0 else "") for i in range(n)
        ],
    }
    pq.write_table(pa.table(rows), path)


def done(cmd, code, out="", err=""):
    return subprocess.CompletedProcess(cmd, code, out, err)


class Tools:
    """Stands in for terraform and opa. A reply containing BROKEN fails validate, and a policy must say main := true to pass."""

    def __init__(self):
        self.init_fails = False
        self.opa_always_false = False
        self.raise_on = None
        self.die_after = None
        self.validates = 0

    def __call__(self, cmd, cwd=None, **kwargs):
        tool, cwd = Path(cmd[0]).name, Path(cwd)
        if tool.startswith("terraform"):
            if cmd[1] == "init":
                EVENTS.append(("init", cwd.name))
                return done(cmd, 1 if self.init_fails else 0, err="no network")
            hcl = (cwd / "main.tf").read_text(encoding="utf-8")
            if cmd[1] == "validate":
                self.validates += 1
                EVENTS.append(("validate", hcl))
                if self.raise_on and self.raise_on in hcl:
                    raise RuntimeError("fake terraform broke")
                if self.die_after == self.validates:
                    FakeMoto.instances[-1].returncode = 1
                return done(cmd, 1, err="Error: invalid") if "BROKEN" in hcl else done(cmd, 0)
            if cmd[1] == "plan":
                (cwd / "plan.bin").write_text("plan", encoding="utf-8")
                return done(cmd, 0)
            if cmd[1] == "show":
                return done(cmd, 0, out=json.dumps({"planned_values": {}}))
        if tool.startswith("opa"):
            policy = (cwd / "policy.rego").read_text(encoding="utf-8")
            value = "main := true" in policy and not self.opa_always_false
            return done(cmd, 0, out=json.dumps({"result": [{"expressions": [{"value": value}]}]}))
        raise AssertionError(f"unexpected command: {cmd}")


class FakeMoto:
    """Stands in for the moto server process."""

    instances: ClassVar[list[FakeMoto]] = []
    start_code = None
    stubborn = False

    def __init__(self, cmd, **kwargs):
        self.cmd = cmd
        self.returncode = FakeMoto.start_code
        FakeMoto.instances.append(self)
        EVENTS.append(("moto-start",))

    def poll(self):
        return self.returncode

    def terminate(self):
        EVENTS.append(("moto-terminate",))
        if not FakeMoto.stubborn:
            self.returncode = 0

    def kill(self):
        EVENTS.append(("moto-kill",))
        self.returncode = -9

    def wait(self, timeout=None):
        if self.returncode is None:
            raise subprocess.TimeoutExpired(self.cmd, timeout)
        return self.returncode


@pytest.fixture
def env(tmp_path, monkeypatch):
    EVENTS.clear()
    FakeMoto.instances.clear()
    FakeMoto.start_code, FakeMoto.stubborn = None, False
    root = tmp_path / "repo"
    tools_dir = root / "tools"
    tools_dir.mkdir(parents=True)
    for tool in ("terraform", "opa"):
        (tools_dir / f"{tool}{ls.SUFFIX}").write_bytes(b"")
    write_tasks(root / "data" / "iac_eval_v2.parquet")
    paths = {
        "TOOLS": tools_dir,
        "DATA": root / "data" / "iac_eval_v2.parquet",
        "WORK": root / "work",
        "LOCAL": root / "work" / "local",
        "CACHE": root / "work" / "tfcache",
        "PRIME_DIR": root / "work" / "tfprime",
    }
    for key, value in paths.items():
        monkeypatch.setattr(ls, key, value)
    tools = Tools()
    monkeypatch.setattr(subprocess, "run", tools)
    monkeypatch.setattr(subprocess, "Popen", FakeMoto)
    monkeypatch.setattr(ls, "moto_installed", lambda: True)
    monkeypatch.setattr(ls, "port_in_use", lambda: False)
    monkeypatch.setattr(ls, "accepting", lambda: True)
    return SimpleNamespace(root=root, tools=tools, local=paths["LOCAL"], work=paths["WORK"], tools_dir=tools_dir)


def run(*argv: str) -> int:
    return ls.main(list(argv))


def reply_lines(ids=range(TASKS)) -> list[str]:
    return [json.dumps({"task_id": tid(i), "reply": model_reply(i), "truncated": False}) + "\n" for i in ids]


def write_replies(env, name: str, lines: list[str] | None = None) -> Path:
    env.local.mkdir(parents=True, exist_ok=True)
    path = env.local / f"replies_{name}.jsonl"
    path.write_text("".join(reply_lines() if lines is None else lines), encoding="utf-8", newline="\n")
    return path


def read_scores(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# ---- argument rules ----


@pytest.mark.parametrize("name", ["base", "raw", "verified", "model-2", "a_b", "A", "9x", "a" * 64])
def test_names_accepted(name):
    assert ls.model_name(name) == name


@pytest.mark.parametrize("name", ["", "references", "-x", "_x", "../x", "a/b", "a\\b", " a", "a b", "a" * 65, "é"])
def test_names_rejected(name):
    with pytest.raises(argparse.ArgumentTypeError, match="bad name"):
        ls.model_name(name)


@pytest.mark.parametrize("text, value", [("1", 1), ("3", 3), ("100000", 100000)])
def test_workers_limits_accepted(text, value):
    assert ls.worker_count(text) == value


@pytest.mark.parametrize("text", ["0", "-1", "1.5", "", "x", " "])
def test_workers_limits_rejected(text):
    with pytest.raises(argparse.ArgumentTypeError, match="workers"):
        ls.worker_count(text)


def test_default_workers_is_three():
    assert ls.build_parser().parse_args(["base"]).workers == 3


@pytest.mark.parametrize("argv", [[], ["--references", "base"], ["base", "base"], ["../x"], ["--workers", "0", "base"]])
def test_bad_argument_combinations_exit_two(argv, env, capsys):
    with pytest.raises(SystemExit) as exc:
        run(*argv)
    assert exc.value.code == 2
    assert FakeMoto.instances == []


# ---- missing tools and input ----


@pytest.mark.parametrize("tool", ["terraform", "opa"])
def test_missing_tool_is_named(env, tool, capsys):
    (env.tools_dir / f"{tool}{ls.SUFFIX}").unlink()
    write_replies(env, "base")
    assert run("base") == 1
    assert f"missing {tool}" in capsys.readouterr().err
    assert FakeMoto.instances == [] and EVENTS == []


def test_missing_moto_is_named(env, monkeypatch, capsys):
    monkeypatch.setattr(ls, "moto_installed", lambda: False)
    write_replies(env, "base")
    assert run("base") == 1
    assert "missing moto" in capsys.readouterr().err
    assert FakeMoto.instances == []


def test_missing_replies_names_the_file(env, capsys):
    assert run("base") == 1
    assert "replies_base.jsonl" in capsys.readouterr().err
    assert FakeMoto.instances == [] and not env.local.exists()


DAMAGED = {
    "unfinished last line": lambda lines: ["".join(lines)[:-1]],
    "not json": lambda lines: ["not json\n", *lines[1:]],
    "reply not text": lambda lines: [
        json.dumps({"task_id": tid(0), "reply": 5, "truncated": False}) + "\n",
        *lines[1:],
    ],
    "truncated not bool": lambda lines: [
        json.dumps({"task_id": tid(0), "reply": "x", "truncated": "no"}) + "\n",
        *lines[1:],
    ],
    "missing key": lambda lines: [json.dumps({"task_id": tid(0), "truncated": False}) + "\n", *lines[1:]],
    "duplicate task": lambda lines: [*lines, lines[0]],
    "unknown task": lambda lines: [lines[0].replace("task-000", "task-999"), *lines[1:]],
    "one row short": lambda lines: lines[:-1],
    "empty file": lambda lines: [],
}


@pytest.mark.parametrize("case", sorted(DAMAGED))
def test_damaged_replies_stop_before_anything_starts(env, case, capsys):
    write_replies(env, "base", DAMAGED[case](reply_lines()))
    assert run("base") == 1
    assert capsys.readouterr().err.startswith("local_score: ")
    assert FakeMoto.instances == [] and EVENTS == []
    assert not (env.local / "scores_base.jsonl").exists()


def test_all_replies_checked_before_the_first_model_is_scored(env, capsys):
    write_replies(env, "base")
    write_replies(env, "raw", reply_lines()[:-1])
    assert run("base", "raw") == 1
    assert FakeMoto.instances == [] and EVENTS == []
    assert not (env.local / "scores_base.jsonl").exists()


def test_wrong_task_count_is_refused(env, capsys):
    write_tasks(env.root / "data" / "iac_eval_v2.parquet", n=185)
    write_replies(env, "base")
    assert run("base") == 1
    assert "expected 186 tasks" in capsys.readouterr().err
    assert FakeMoto.instances == []


def test_real_task_file_leaves_out_the_unpassable_task_with_references(monkeypatch):
    monkeypatch.setattr(ls, "DATA", ORIGINAL_DATA)
    rows = ls.load_tasks()
    assert len(rows) == TASKS - len(ls.ev.UNPASSABLE) and all(r["reference_output"] for r in rows)


# ---- the scoring flow ----


def test_scores_two_models_and_reads_back(env):
    write_replies(env, "base")
    write_replies(
        env,
        "raw",
        [
            json.dumps({"task_id": tid(i), "reply": 'resource "x" "y" {}', "truncated": False}) + "\n"
            for i in range(TASKS)
        ],
    )
    assert run("base", "raw") == 0
    rows = read_scores(env.local / "scores_base.jsonl")
    assert [r["stage"] for r in rows] == [model_stage(int(r["task_id"][-3:])) for r in rows]
    assert sum(r["passed"] for r in rows) == sum(model_stage(i) == "pass" for i in range(TASKS))
    assert set(rows[0]) == {"task_id", "difficulty", "stage", "passed", "error"}
    assert len(read_scores(env.local / "scores_raw.jsonl")) == TASKS


def test_moto_started_once_and_canary_first(env):
    write_replies(env, "base")
    assert run("base") == 0
    starts = [e for e in EVENTS if e[0] == "moto-start"]
    assert len(starts) == 1 and EVENTS.index(("moto-start",)) < EVENTS.index(("validate", ls.CANARY_HCL + "\n"))
    assert EVENTS[-1] == ("moto-terminate",)
    cmd = FakeMoto.instances[0].cmd
    assert cmd[1:3] == ["-m", "moto.server"] and cmd[3:] == ["-H", "127.0.0.1", "-p", "5000"]


def test_plugin_cache_primed_once(env):
    write_replies(env, "base")
    assert run("base") == 0
    assert run("base") == 0
    assert [e for e in EVENTS if e == ("init", "tfprime")] == [("init", "tfprime")]
    assert (env.work / "tfcache" / "primed.txt").is_file()


def test_prime_failure_is_reported_and_moto_not_started(env, capsys):
    env.tools.init_fails = True
    write_replies(env, "base")
    assert run("base") == 1
    assert "plugin cache" in capsys.readouterr().err
    assert FakeMoto.instances == []


def test_workers_are_passed_through(env, monkeypatch):
    seen = []
    real = ev.score_all

    def spy(*args, **kwargs):
        seen.append(kwargs["workers"])
        return real(*args, **kwargs)

    monkeypatch.setattr(ev, "score_all", spy)
    write_replies(env, "base")
    assert run("base", "--workers", "1") == 0
    assert run("base") == 0
    assert seen == [1, 3]


def test_references_need_no_replies_file(env):
    assert run("--references") == 0
    rows = sorted(read_scores(env.local / "scores_references.jsonl"), key=lambda r: r["task_id"])
    assert [r["stage"] for r in rows] == [reference_stage(i) for i in range(TASKS)]
    assert not (env.local / "replies_references.jsonl").exists()


def test_canary_failure_stops_the_run(env, capsys):
    env.tools.opa_always_false = True
    write_replies(env, "base")
    assert run("base") == 1
    assert "known good answer failed at policy" in capsys.readouterr().err
    assert not (env.local / "scores_base.jsonl").exists()
    assert EVENTS[-1] == ("moto-terminate",)


def test_moto_dying_mid_run_stops_the_run(env, capsys):
    env.tools.die_after = 40
    write_replies(env, "base")
    assert run("base") == 1
    assert "checker service is down" in capsys.readouterr().err


def test_moto_exiting_at_startup(env, capsys):
    FakeMoto.start_code = 1
    write_replies(env, "base")
    assert run("base") == 1
    assert "exited at startup with code 1" in capsys.readouterr().err


def test_checker_exception_stops_the_run_and_moto(env, capsys):
    env.tools.raise_on = '"b5"'
    write_replies(env, "base")
    assert run("base") == 1
    assert "checker crashed" in capsys.readouterr().err
    assert EVENTS[-1] == ("moto-terminate",)


def test_keyboard_interrupt_stops_moto(env, monkeypatch, capsys):
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(ev, "score_all", interrupted)
    write_replies(env, "base")
    assert run("base") == 130
    assert "moto was stopped" in capsys.readouterr().err
    assert EVENTS[-1] == ("moto-terminate",)


def test_stubborn_moto_is_killed(env, monkeypatch):
    FakeMoto.stubborn = True
    write_replies(env, "base")
    assert run("base") == 0
    assert EVENTS[-2:] == [("moto-terminate",), ("moto-kill",)]


def test_port_already_in_use_is_refused(env, monkeypatch, capsys):
    monkeypatch.setattr(ls, "port_in_use", ORIGINAL_PORT_IN_USE)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        monkeypatch.setattr(ls, "PORT", s.getsockname()[1])
        write_replies(env, "base")
        assert run("base") == 1
    assert "already in use" in capsys.readouterr().err
    assert FakeMoto.instances == []


def test_free_port_is_detected_as_free(monkeypatch):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    monkeypatch.setattr(ls, "PORT", port)
    assert ORIGINAL_PORT_IN_USE() is False


# ---- volume and failures, through score_all with a fast fake checker ----


@dataclass
class Result:
    stage: str
    error: str = ""

    @property
    def passed(self) -> bool:
        return self.stage == "pass"


def big_tasks(n: int) -> list[dict]:
    return [{"task_id": f"t{i}", "difficulty": "1", "rego_policy": "p"} for i in range(n)]


def big_replies(n: int) -> dict[str, dict]:
    return {f"t{i}": {"task_id": f"t{i}", "reply": str(i), "truncated": False} for i in range(n)}


def test_volume_30000_items(tmp_path):
    n = 30000
    began = time.time()

    def checker(reply, policy):
        return Result("pass" if int(reply) % 2 == 0 else "policy")

    rows = ev.score_all(big_tasks(n), big_replies(n), checker, tmp_path / "scores.jsonl", alive=lambda: True, workers=3)
    elapsed = time.time() - began
    lines = (tmp_path / "scores.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(rows) == n and len(lines) == n
    assert sum(json.loads(line)["passed"] for line in lines) == n // 2
    assert elapsed < 120 and (tmp_path / "scores.jsonl").stat().st_size < 10_000_000


def test_30000_failing_at_once(tmp_path):
    rows = ev.score_all(
        big_tasks(30000),
        big_replies(30000),
        lambda reply, policy: Result("plan", "boom"),
        tmp_path / "scores.jsonl",
        alive=lambda: True,
        workers=3,
    )
    assert len(rows) == 30000 and not any(r["passed"] for r in rows)
    assert len((tmp_path / "scores.jsonl").read_text(encoding="utf-8").splitlines()) == 30000


def test_30000_failing_later(tmp_path):
    def checker(reply, policy):
        return Result("pass") if int(reply) < 15000 else Result("policy", "late")

    rows = ev.score_all(
        big_tasks(30000), big_replies(30000), checker, tmp_path / "scores.jsonl", alive=lambda: True, workers=3
    )
    assert sum(r["passed"] for r in rows) == 15000 and len(rows) == 30000


def test_30000_checker_dies_stops_the_run(tmp_path):
    state = {"n": 0}

    def alive():
        state["n"] += 1
        return state["n"] < 20000

    began = time.time()
    with pytest.raises(ev.CheckerCrash, match="service is down"):
        ev.score_all(
            big_tasks(30000),
            big_replies(30000),
            lambda reply, policy: Result("pass"),
            tmp_path / "scores.jsonl",
            alive=alive,
            workers=3,
        )
    assert time.time() - began < 120


def test_30000_checker_raises_immediately_stops_the_run(tmp_path):
    def checker(reply, policy):
        raise RuntimeError("broken")

    began = time.time()
    with pytest.raises(ev.CheckerCrash):
        ev.score_all(
            big_tasks(30000), big_replies(30000), checker, tmp_path / "scores.jsonl", alive=lambda: True, workers=3
        )
    assert time.time() - began < 120


# ---- start: another folder, a folder link, missing input ----


def run_script(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-I", *args], cwd=cwd, capture_output=True, text=True, timeout=120, check=False
    )


def test_runs_from_another_folder_and_through_a_link(tmp_path):
    link = tmp_path / "linked"
    if os.name == "nt":
        made = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(SCRIPT.parent)], capture_output=True, check=False
        )
        if made.returncode != 0:
            pytest.skip("folder junctions are not available here")
    else:
        os.symlink(SCRIPT.parent, link, target_is_directory=True)
    other = tmp_path / "elsewhere"
    other.mkdir()
    helped = run_script(other, str(link / "local_score.py"), "--help")
    assert helped.returncode == 0 and "--references" in helped.stdout
    missing = run_script(other, str(link / "local_score.py"), "no-such-model")
    assert missing.returncode == 1
    assert "replies_no-such-model.jsonl" in missing.stderr
