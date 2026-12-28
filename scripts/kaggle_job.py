"""Build and run the Kaggle kernels: python scripts/kaggle_job.py {build,push,status,fetch} JOB.

build writes kaggle/JOB/main.py (the chosen src/iac_writer modules, then driver.py) and kernel-metadata.json.
push, status and fetch call the Kaggle CLI, which is never reached from the tests.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OWNER = "suryanshuchandel"
ACCELERATOR = "NvidiaTeslaT4"
DEFAULT_SECONDS = 9 * 3600
MAX_SECONDS = 12 * 3600
HEADER = "from __future__ import annotations\n\n"
_LOCAL = Path(sys.executable).with_name("kaggle.exe" if os.name == "nt" else "kaggle")
KAGGLE = str(_LOCAL) if _LOCAL.exists() else "kaggle"  # prefer the one in this virtual environment

JOBS = {
    "checker": {"modules": ["check", "images"], "gpu": False, "sources": []},
    **{f"shard{i}": {"modules": ["check", "data", "selfcontained", "images"], "gpu": False, "sources": [],
                     "driver": "dataprep", "settings": f"SHARD, SHARDS = {i}, 4"} for i in range(4)},
    "probe": {"modules": [], "gpu": True, "sources": []},
    "baseline": {"modules": ["data", "training", "evaluation"], "gpu": True, "sources": [], "driver": "generate",
                 "settings": 'BASE = "Qwen/Qwen3.5-4B"'},
    "baseline2b": {"modules": ["data", "training", "evaluation"], "gpu": True, "sources": [], "driver": "generate",
                   "settings": 'BASE = "Qwen/Qwen3.5-2B"'},
    "train": {"modules": ["data", "training"], "gpu": True, "sources": [f"shard{i}" for i in range(4)],
              "settings": 'MODEL, SEEDS = "Qwen/Qwen3.5-4B", {"verified": 0, "raw": 0}'},
    "train2b": {"modules": ["data", "training"], "gpu": True, "sources": [f"shard{i}" for i in range(4)], "driver": "train",
                "settings": 'MODEL, SEEDS = "Qwen/Qwen3.5-2B", {"verified": 1, "raw": 1}'},  # the laptop trains 2B with seed 0
    "train2bf": {"modules": ["data", "training"], "gpu": True, "sources": [f"shard{i}" for i in range(4)], "driver": "train",
                 "settings": 'MODEL, SEEDS = "Qwen/Qwen3.5-2B", {"filtered": 1, "filtered_seed0": 0}'},
    "generate": {"modules": ["data", "training", "evaluation"], "gpu": True, "sources": ["train"],
                 "settings": 'BASE = "Qwen/Qwen3.5-4B"'},
    "generate2b": {"modules": ["data", "training", "evaluation"], "gpu": True, "sources": ["train2b"], "driver": "generate",
                   "settings": 'BASE = "Qwen/Qwen3.5-2B"'},
    "generate2bf": {"modules": ["data", "training", "evaluation"], "gpu": True, "sources": ["train2bf"], "driver": "generate",
                    "settings": 'BASE = "Qwen/Qwen3.5-2B"', "override": 'ADAPTERS = ("filtered", "filtered_seed0")'},
    "score": {"modules": ["check", "evaluation", "images"], "gpu": False, "sources": ["baseline", "generate"]},
}


class JobError(Exception):
    pass


def job_spec(job):
    if job not in JOBS:
        raise JobError(f"unknown job {job!r}; expected one of {', '.join(JOBS)}")
    return JOBS[job]


def kernel_id(job):
    return f"{OWNER}/iac-writer-{job}"


def read_part(path):
    if not path.is_file():
        raise JobError(f"missing {path}")
    try:
        return path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as e:
        raise JobError(f"cannot read {path}: {e}") from e


def clean(source, path):
    """Drop the future import and the iac_writer imports, multi-line ones included."""
    try:
        tree = ast.parse(source, str(path))
    except (SyntaxError, ValueError) as e:
        raise JobError(f"{path} does not parse: {e}") from e
    skip = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom) or not node.module:
            continue
        if node.module == "__future__" or node.module.split(".")[0] == "iac_writer":
            skip.update(range(node.lineno, node.end_lineno + 1))
    return "\n".join(line for number, line in enumerate(source.split("\n"), 1) if number not in skip)


def metadata(job):
    spec = job_spec(job)
    return {
        "id": kernel_id(job),
        "title": f"iac-writer {job}",
        "code_file": "main.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": spec["gpu"],
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [kernel_id(s) for s in spec["sources"]],
    }


def build(job, root=ROOT):
    spec = job_spec(job)
    src = root / "src" / "iac_writer"
    out_dir = root / "kaggle" / job
    paths = [src / f"{name}.py" for name in spec["modules"]] + [root / "kaggle" / spec.get("driver", job) / "driver.py"]
    parts = [clean(read_part(p), p).strip("\n") for p in paths]
    if "override" in spec:  # replaces a module's constant, so it goes after the modules
        parts.insert(-1, spec["override"])
    body = "\n\n".join(parts)
    text = HEADER + spec.get("settings", "") + "\n\n" + body + "\n"
    try:
        compile(text, str(out_dir / "main.py"), "exec")
    except (SyntaxError, ValueError) as e:
        raise JobError(f"built main.py does not compile: {e}") from e
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "main.py").write_text(text, encoding="utf-8", newline="\n")
    (out_dir / "kernel-metadata.json").write_text(
        json.dumps(metadata(job), indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return out_dir


def kaggle(args):
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    try:
        return subprocess.run([KAGGLE, *args], env=env, check=False).returncode
    except FileNotFoundError as e:
        raise JobError("kaggle command not found; install the Kaggle CLI") from e


def push(job, seconds, root=ROOT):
    build(job, root)
    args = ["kernels", "push", "-p", str(root / "kaggle" / job), "-t", str(seconds)]
    if job_spec(job)["gpu"]:
        args += ["--accelerator", ACCELERATOR]
    return kaggle(args)


def status(job):
    job_spec(job)
    return kaggle(["kernels", "status", kernel_id(job)])


def fetch(job, root=ROOT):
    job_spec(job)
    out = root / "kaggle" / job / "out"
    out.mkdir(parents=True, exist_ok=True)
    return kaggle(["kernels", "output", kernel_id(job), "-p", str(out)])


def seconds_arg(text):
    value = int(text)
    if not 1 <= value <= MAX_SECONDS:
        raise argparse.ArgumentTypeError(f"must be between 1 and {MAX_SECONDS}")
    return value


def main(argv=None, root=ROOT):
    parser = argparse.ArgumentParser(description="Build and run the iac-writer Kaggle kernels.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("build", "push", "status", "fetch"):
        p = sub.add_parser(name)
        p.add_argument("job", choices=list(JOBS))
        if name == "push":
            p.add_argument("-t", "--timeout", dest="seconds", type=seconds_arg, default=DEFAULT_SECONDS)
    args = parser.parse_args(argv)
    try:
        if args.cmd == "build":
            print(f"wrote {build(args.job, root)}")
            code = 0
        elif args.cmd == "push":
            code = push(args.job, args.seconds, root)
        elif args.cmd == "status":
            code = status(args.job)
        else:
            code = fetch(args.job, root)
    except JobError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0 if code == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
