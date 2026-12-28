import importlib.util
import json
import runpy
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "kaggle_job.py"
spec = importlib.util.spec_from_file_location("kaggle_job", SCRIPT)
kj = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kj)

FUTURE = "from __future__ import annotations"


class Fake:
    """Stands in for subprocess.run: records every call and returns the given exit code."""

    def __init__(self, code=0):
        self.code, self.calls = code, []

    def __call__(self, cmd, env=None, check=False, **kwargs):
        self.calls.append((cmd, env))
        if isinstance(self.code, BaseException):
            raise self.code
        return subprocess.CompletedProcess(cmd, self.code)


@pytest.fixture(autouse=True)
def no_kaggle(monkeypatch):
    """Any subprocess call that a test did not replace fails loudly, so Kaggle is never contacted."""

    def refuse(*args, **kwargs):
        raise AssertionError(f"unexpected subprocess call: {args}")

    monkeypatch.setattr(kj.subprocess, "run", refuse)


@pytest.fixture
def fake_run(monkeypatch):
    fake = Fake()
    monkeypatch.setattr(kj.subprocess, "run", fake)
    return fake


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "src" / "iac_writer").mkdir(parents=True)
    (tmp_path / "kaggle").mkdir()
    return tmp_path


def put(root, rel, text):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def use_jobs(monkeypatch, **jobs):
    table = {name: {"modules": [], "gpu": False, "sources": []} | body for name, body in jobs.items()}
    monkeypatch.setattr(kj, "JOBS", table)


def test_build_orders_modules_then_driver_with_one_future_import(repo, monkeypatch):
    use_jobs(monkeypatch, demo={"modules": ["b", "a"]})
    put(repo, "src/iac_writer/a.py", f'"""A."""\n{FUTURE}\n\nVALUE_A = 1\n')
    put(repo, "src/iac_writer/b.py", f"{FUTURE}\n\nVALUE_B = 2\n")
    put(repo, "kaggle/demo/driver.py", "print(VALUE_A + VALUE_B)\n")
    kj.build("demo", repo)
    text = (repo / "kaggle/demo/main.py").read_text(encoding="utf-8")
    assert text.startswith(FUTURE + "\n")
    assert text.count(FUTURE) == 1
    assert text.index("VALUE_B") < text.index("VALUE_A") < text.index("print(VALUE_A")


def test_build_drops_single_and_multi_line_iac_writer_imports(repo, monkeypatch):
    use_jobs(monkeypatch, demo={"modules": ["a"]})
    put(
        repo,
        "src/iac_writer/a.py",
        f"{FUTURE}\nfrom iac_writer.check import STAGES\nfrom iac_writer.data import (\n    one,\n    two,\n)\n"
        "import json\n\n\ndef f():\n    from iac_writer import check\n    return json, check\n",
    )
    put(repo, "kaggle/demo/driver.py", "f()\n")
    kj.build("demo", repo)
    text = (repo / "kaggle/demo/main.py").read_text(encoding="utf-8")
    assert "iac_writer" not in text
    assert "import json" in text
    assert text.count(FUTURE) == 1


def test_build_keeps_other_imports_that_only_look_similar(repo, monkeypatch):
    use_jobs(monkeypatch, demo={"modules": ["a"]})
    put(repo, "src/iac_writer/a.py", f"{FUTURE}\nimport iac_writer_extra\nfrom iac_writer_extra import x\nX = 1\n")
    put(repo, "kaggle/demo/driver.py", "print(X)\n")
    kj.build("demo", repo)
    text = (repo / "kaggle/demo/main.py").read_text(encoding="utf-8")
    assert "import iac_writer_extra" in text
    assert "from iac_writer_extra import x" in text


def test_build_strips_future_import_in_the_middle_and_bom(repo, monkeypatch):
    use_jobs(monkeypatch, demo={"modules": ["a"]})
    put(repo, "src/iac_writer/a.py", '\ufeff"""doc"""\n' + FUTURE + "\nX = 1\n")
    put(repo, "kaggle/demo/driver.py", f"{FUTURE}\nprint(X)\n")
    kj.build("demo", repo)
    text = (repo / "kaggle/demo/main.py").read_text(encoding="utf-8")
    assert text.count(FUTURE) == 1
    assert "\ufeff" not in text


def test_build_fails_and_writes_nothing_when_result_does_not_compile(repo, monkeypatch):
    use_jobs(monkeypatch, demo={"modules": ["a"]})
    put(repo, "kaggle/demo/main.py", "OLD = 1\n")
    put(repo, "src/iac_writer/a.py", "def broken(:\n")
    put(repo, "kaggle/demo/driver.py", "print(1)\n")
    with pytest.raises(kj.JobError, match="does not parse"):
        kj.build("demo", repo)
    assert (repo / "kaggle/demo/main.py").read_text(encoding="utf-8") == "OLD = 1\n"
    assert not (repo / "kaggle/demo/kernel-metadata.json").exists()


def test_build_drops_every_future_import_so_only_the_header_remains(repo, monkeypatch):
    use_jobs(monkeypatch, demo={"modules": ["a"]})
    put(repo, "src/iac_writer/a.py", f"{FUTURE}, print_function\nX = 1\n")
    put(repo, "kaggle/demo/driver.py", "print(X)\n")
    kj.build("demo", repo)
    text = (repo / "kaggle/demo/main.py").read_text(encoding="utf-8")
    assert text.count("__future__") == 1
    assert "print_function" not in text


def test_build_fails_when_a_module_is_not_python_after_stripping(repo, monkeypatch):
    use_jobs(monkeypatch, demo={"modules": ["a"]})
    put(repo, "src/iac_writer/a.py", "from iac_writer.x import (\n    y\nX = = 1\n")
    put(repo, "kaggle/demo/driver.py", "print(1)\n")
    with pytest.raises(kj.JobError, match="does not parse"):
        kj.build("demo", repo)


@pytest.mark.parametrize("missing", ["a", "driver"])
def test_build_fails_on_missing_module_or_driver(repo, monkeypatch, missing):
    use_jobs(monkeypatch, demo={"modules": ["a"]})
    if missing != "a":
        put(repo, "src/iac_writer/a.py", "X = 1\n")
    if missing != "driver":
        put(repo, "kaggle/demo/driver.py", "print(1)\n")
    with pytest.raises(kj.JobError, match="missing"):
        kj.build("demo", repo)


def test_build_fails_on_damaged_non_utf8_input(repo, monkeypatch):
    use_jobs(monkeypatch, demo={"modules": ["a"]})
    path = repo / "src/iac_writer/a.py"
    path.write_bytes(b"X = '\xff\xfe'\n")
    put(repo, "kaggle/demo/driver.py", "print(1)\n")
    with pytest.raises(kj.JobError, match="cannot read"):
        kj.build("demo", repo)


def test_metadata_matches_the_jobs_table(repo):
    for job, spec in kj.JOBS.items():
        meta = kj.metadata(job)
        assert meta["id"] == f"suryanshuchandel/iac-writer-{job}"
        assert meta["title"] == f"iac-writer {job}"
        assert meta["is_private"] is True
        assert meta["enable_internet"] is True
        assert meta["enable_gpu"] is (job in {"probe", "baseline", "train", "train2b", "generate", "generate2b", "baseline2b",
                                               "train2bf", "generate2bf"})
        assert meta["kernel_sources"] == [f"suryanshuchandel/iac-writer-{s}" for s in spec["sources"]]


def test_build_writes_kernel_metadata_json(repo, monkeypatch):
    use_jobs(monkeypatch, train={"modules": [], "gpu": True, "sources": ["dataprep"]})
    put(repo, "kaggle/train/driver.py", "print(1)\n")
    kj.build("train", repo)
    meta = json.loads((repo / "kaggle/train/kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["enable_gpu"] is True
    assert meta["kernel_sources"] == ["suryanshuchandel/iac-writer-dataprep"]
    assert meta["code_file"] == "main.py"


def test_push_builds_first_and_passes_gpu_and_seconds(repo, monkeypatch, fake_run):
    use_jobs(monkeypatch, probe={"modules": ["a"], "gpu": True}, score={"modules": ["a"], "gpu": False})
    put(repo, "src/iac_writer/a.py", "X = 1\n")
    put(repo, "kaggle/probe/driver.py", "print(X)\n")
    put(repo, "kaggle/score/driver.py", "print(X)\n")
    assert kj.main(["push", "probe", "-t", "600"], root=repo) == 0
    cmd, env = fake_run.calls[-1]
    assert cmd == [
        kj.KAGGLE,
        "kernels",
        "push",
        "-p",
        str(repo / "kaggle/probe"),
        "-t",
        "600",
        "--accelerator",
        "NvidiaTeslaT4",
    ]
    assert env["PYTHONIOENCODING"] == "utf-8"
    assert (repo / "kaggle/probe/main.py").exists()
    assert kj.main(["push", "score"], root=repo) == 0
    cmd, _ = fake_run.calls[-1]
    assert "--accelerator" not in cmd
    assert cmd[cmd.index("-t") + 1] == str(kj.DEFAULT_SECONDS)


def test_push_does_not_call_kaggle_when_build_fails(repo, fake_run):
    assert kj.main(["push", "probe"], root=repo) == 1
    assert fake_run.calls == []


@pytest.mark.parametrize("value", ["1", "43200"])
def test_push_accepts_smallest_and_largest_seconds(repo, monkeypatch, fake_run, value):
    use_jobs(monkeypatch, score={"modules": []})
    put(repo, "kaggle/score/driver.py", "print(1)\n")
    assert kj.main(["push", "score", "-t", value], root=repo) == 0
    assert fake_run.calls[-1][0][-1] == str(int(value))


@pytest.mark.parametrize("value", ["0", "-1", "43201", "abc", "1.5", ""])
def test_push_rejects_seconds_outside_the_limits(repo, fake_run, value):
    with pytest.raises(SystemExit) as exc:
        kj.main(["push", "score", "-t", value], root=repo)
    assert exc.value.code == 2
    assert fake_run.calls == []


def test_unknown_job_is_an_error_for_every_command(repo, fake_run):
    for cmd in ("build", "push", "status", "fetch"):
        with pytest.raises(SystemExit) as exc:
            kj.main([cmd, "nope"], root=repo)
        assert exc.value.code == 2
    with pytest.raises(kj.JobError, match="unknown job"):
        kj.status("nope")
    assert fake_run.calls == []


def test_status_calls_kaggle_and_reports_failure(fake_run):
    fake_run.code = 1
    assert kj.main(["status", "probe"]) == 1
    cmd, env = fake_run.calls[-1]
    assert cmd == [kj.KAGGLE, "kernels", "status", "suryanshuchandel/iac-writer-probe"]
    assert env["PYTHONIOENCODING"] == "utf-8"


def test_fetch_creates_out_folder_and_reports_success(repo, fake_run):
    assert kj.main(["fetch", "generate"], root=repo) == 0
    assert (repo / "kaggle/generate/out").is_dir()
    cmd, _ = fake_run.calls[-1]
    assert cmd == [
        kj.KAGGLE,
        "kernels",
        "output",
        "suryanshuchandel/iac-writer-generate",
        "-p",
        str(repo / "kaggle/generate/out"),
    ]


def test_missing_kaggle_cli_is_a_clean_error(repo, fake_run):
    fake_run.code = FileNotFoundError("kaggle")
    assert kj.main(["status", "probe"], root=repo) == 1


def test_a_job_can_reuse_another_jobs_driver(repo, monkeypatch):
    use_jobs(monkeypatch, first={"modules": []}, second={"modules": [], "driver": "first"})
    (repo / "kaggle" / "first").mkdir()
    (repo / "kaggle" / "first" / "driver.py").write_text("print('shared')\n", encoding="utf-8")
    assert "print('shared')" in (kj.build("second", repo) / "main.py").read_text(encoding="utf-8")


def test_override_replaces_a_module_constant_before_the_driver_runs(repo, monkeypatch):
    use_jobs(monkeypatch, demo={"modules": ["a"], "override": "X = 2"})
    put(repo, "src/iac_writer/a.py", "X = 1\n")
    put(repo, "kaggle/demo/driver.py", "Y = X\n")
    kj.build("demo", repo)
    assert runpy.run_path(str(repo / "kaggle/demo/main.py"))["Y"] == 2
