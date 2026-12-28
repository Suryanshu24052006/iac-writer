"""Score saved replies on this machine, with the same checks as kaggle/score/driver.py.

python scripts/local_score.py NAME...     work/local/replies_NAME.jsonl -> work/local/scores_NAME.jsonl
python scripts/local_score.py --references  the benchmark's reference_output -> work/local/scores_references.jsonl

terraform and opa come from tools/, plugins from work/tfcache, and moto serves a fake AWS on 127.0.0.1:5000.
Every input is checked before anything starts, a known good answer must pass, and the run stops if moto dies.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import importlib.util
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from iac_writer import evaluation as ev
from iac_writer.check import check, environment, extract_hcl
from iac_writer.images import write_images

SUFFIX = ".exe" if os.name == "nt" else ""
TOOLS = ROOT / "tools"
DATA = ROOT / "data" / "iac_eval_v2.parquet"
WORK = ROOT / "work"
LOCAL = WORK / "local"
CACHE = WORK / "tfcache"
PRIME_DIR = WORK / "tfprime"
HOST, PORT = "127.0.0.1", 5000
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
PROVIDERS = (("aws", ', version = "~> 6.0"'), ("archive", ""), ("random", ""), ("tls", ""), ("null", ""), ("local", ""))
CANARY_HCL = 'resource "aws_s3_bucket" "canary" {}'
CANARY_POLICY = "package terraform.policy\n\nmain := true\n"


class SetupError(RuntimeError):
    """Something needed before scoring is missing or broken."""


def model_name(text: str) -> str:
    if text == "references" or not NAME.fullmatch(text):
        raise argparse.ArgumentTypeError(
            f"bad name {text!r}: letters, digits, _ and -, starting with a letter or digit, at most 64 characters, "
            "and not 'references'"
        )
    return text


def worker_count(text: str) -> int:
    try:
        n = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"--workers needs a whole number, got {text!r}") from None
    if n < 1:
        raise argparse.ArgumentTypeError(f"--workers must be at least 1, got {n}")
    return n


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", type=model_name, metavar="NAME")
    parser.add_argument("--references", action="store_true", help="score the benchmark's own reference answers")
    parser.add_argument("--workers", type=worker_count, default=3, help="parallel checks (default 3)")
    return parser


def moto_installed() -> bool:
    return importlib.util.find_spec("moto") is not None


def require_tools() -> dict[str, Path]:
    tools = {"terraform": TOOLS / f"terraform{SUFFIX}", "opa": TOOLS / f"opa{SUFFIX}"}
    for name, path in tools.items():
        if not path.is_file():
            raise SetupError(f"missing {name}: expected {path}")
    if not moto_installed():
        raise SetupError("missing moto: install moto[server] in this Python environment")
    return tools


def load_tasks() -> list[dict]:
    import pyarrow.parquet as pq

    if not DATA.is_file():
        raise SetupError(f"missing tasks file: {DATA}")
    rows = pq.read_table(DATA, columns=["task_id", "difficulty", "rego_policy", "reference_output"]).to_pylist()
    return ev.check_tasks(rows)


def load_replies(name: str, tasks: list[dict]) -> dict[str, dict]:
    replies = ev.read_replies(LOCAL / f"replies_{name}.jsonl")
    ev.require_complete(tasks, replies, name)
    return replies


def prime_config() -> str:
    body = "".join(f'  {name} = {{ source = "hashicorp/{name}"{pin} }}\n' for name, pin in PROVIDERS)
    return "terraform {\n required_providers {\n" + body + " }\n}\n"


def prime_cache(terraform: Path) -> None:
    """Fill the plugin cache once; later runs skip the download."""
    marker = CACHE / "primed.txt"
    if marker.is_file():
        return
    PRIME_DIR.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    (PRIME_DIR / "main.tf").write_text(prime_config(), encoding="utf-8")
    try:
        proc = subprocess.run(
            [str(terraform), "init", "-no-color"],
            cwd=PRIME_DIR,
            env=environment(CACHE),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=900,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise SetupError("terraform init timed out while filling the plugin cache") from None
    if proc.returncode != 0:
        raise SetupError(
            f"terraform init could not fill the plugin cache: {(proc.stderr or proc.stdout).strip()[-1500:]}"
        )
    marker.write_text("aws ~> 6.0, archive, random, tls, null, local\n", encoding="utf-8")


def port_in_use() -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((HOST, PORT))
        except OSError:
            return True
    return False


def accepting() -> bool:
    try:
        with socket.create_connection((HOST, PORT), timeout=30):
            return True
    except OSError:
        return False


def alive(moto: subprocess.Popen) -> bool:
    return moto.poll() is None and accepting()


def wait_ready(moto: subprocess.Popen, seconds: float = 60) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if moto.poll() is not None:
            raise SetupError(f"moto exited at startup with code {moto.returncode}")
        if accepting():
            return
        time.sleep(0.5)
    raise SetupError(f"moto did not accept connections on {HOST}:{PORT} within {seconds:g}s")


def stop_moto(moto: subprocess.Popen) -> None:
    """Stops only the process this run started."""
    if moto.poll() is not None:
        return
    moto.terminate()
    try:
        moto.wait(timeout=10)
    except subprocess.TimeoutExpired:
        moto.kill()
        moto.wait()


@contextlib.contextmanager
def moto_server():
    if port_in_use():
        raise SetupError(f"{HOST}:{PORT} is already in use; stop the process holding it and run again")
    images = ROOT / "work" / "images.json"
    images.parent.mkdir(parents=True, exist_ok=True)
    moto = subprocess.Popen(
        [sys.executable, "-m", "moto.server", "-H", HOST, "-p", str(PORT)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env={**os.environ, "MOTO_AMIS_PATH": str(write_images(images))},
    )
    try:
        wait_ready(moto)
        yield moto
    finally:
        stop_moto(moto)


def score(tasks: list[dict], replies_by_name: dict[str, dict[str, dict]], workers: int, tools: dict[str, Path]) -> None:
    LOCAL.mkdir(parents=True, exist_ok=True)
    terraform, opa = str(tools["terraform"]), str(tools["opa"])
    prime_cache(tools["terraform"])

    def run_check(reply: str, policy: str):
        return check(extract_hcl(reply), policy, CACHE, terraform, opa)

    with moto_server() as moto:

        def alive_now() -> bool:
            return alive(moto)

        # A known good answer must pass, or every model would be failed by a broken setup.
        canary = run_check(CANARY_HCL, CANARY_POLICY)
        if not canary.passed or not alive_now():
            raise ev.CheckerCrash(f"the known good answer failed at {canary.stage}: {canary.error}")
        for name, replies in replies_by_name.items():
            began = time.time()
            rows = ev.score_all(
                tasks, replies, run_check, LOCAL / f"scores_{name}.jsonl", alive=alive_now, workers=workers
            )
            print(
                name,
                "passed",
                sum(r["passed"] for r in rows),
                "of",
                len(rows),
                dict(collections.Counter(r["stage"] for r in rows)),
                round(time.time() - began),
                "s",
                flush=True,
            )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.references and args.names:
        parser.error("--references takes no NAME")
    if not args.references and not args.names:
        parser.error("give at least one NAME, or --references")
    if len(set(args.names)) != len(args.names):
        parser.error("a NAME is given twice")
    try:
        tasks = load_tasks()
        if args.references:
            replies = {
                "references": {
                    t["task_id"]: {"task_id": t["task_id"], "reply": t["reference_output"], "truncated": False}
                    for t in tasks
                }
            }
        else:
            replies = {name: load_replies(name, tasks) for name in args.names}
        tools = require_tools()
        score(tasks, replies, args.workers, tools)
    except KeyboardInterrupt:
        print("interrupted; moto was stopped", file=sys.stderr)
        return 130
    except (SetupError, ev.CheckerCrash, ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"local_score: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
