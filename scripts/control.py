"""Simple commands for the experiment on this laptop.

  results        scores so far, in plain words
  status         Kaggle jobs, GPU and progress
  log            last lines of the newest laptop log
  start          run every remaining laptop step (train, answer, score, compare); finished steps are skipped
  stop --yes     stop the laptop run; a training that is part-way starts again from its beginning
  submit JOB     send probe or baseline to Kaggle
"""

import argparse
import contextlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from iac_writer.data import load_training_sets
from iac_writer.report import compare, load

LOCAL, SHARDS, LOCK = ROOT / "work" / "local", ROOT / "work" / "shards", ROOT / "work" / "local" / "run.json"
ARMS = ("raw", "verified")
TASKS = 183
NAMES = {"base": "Untrained", "raw": "Trained on raw data", "verified": "Trained on cleaned data"}


def lines(path):
    return len(path.read_text(encoding="utf-8").splitlines()) if path.is_file() else 0


def running():
    """The process id of a live laptop run, or None. A reused id is not mistaken for ours."""
    try:
        pid = int(json.loads(LOCK.read_text())["pid"])
    except (OSError, ValueError, KeyError):
        return None
    ask = f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}').CommandLine"
    out = subprocess.run(["powershell", "-NoProfile", "-Command", ask], check=False, capture_output=True, text=True).stdout
    return pid if "control.py" in out and "start" in out else None


def trained(arm):
    try:
        return json.loads((LOCAL / arm / "train_log.json").read_text(encoding="utf-8"))["stopped"] == "done"
    except (OSError, ValueError, KeyError):
        return False


def step(name, *cmd):
    log = LOCAL / f"{name}.log"
    print(time.strftime("%H:%M"), name, flush=True)
    LOCK.write_text(json.dumps({"pid": os.getpid(), "step": name, "since": time.strftime("%d %b %H:%M")}))
    with open(log, "w", encoding="utf-8") as f:
        code = subprocess.run([sys.executable, *map(str, cmd)], check=False, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT).returncode
    if code:
        raise SystemExit(f"{name} failed:\n" + "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-4:]))


def wait_for_data(hours=12):
    LOCK.write_text(json.dumps({"pid": os.getpid(), "step": "waiting for the cleaned data", "since": time.strftime("%d %b %H:%M")}))
    for _ in range(hours * 60):
        with contextlib.suppress(FileNotFoundError, ValueError):
            print("training examples per version:", len(load_training_sets(SHARDS)["raw"]), flush=True)
            return
        time.sleep(60)
    raise SystemExit("the cleaned data never became complete")


def start():
    if pid := running():
        raise SystemExit(f"already running (process {pid})")
    LOCAL.mkdir(parents=True, exist_ok=True)
    try:
        if not all(map(trained, ARMS)):
            wait_for_data()
        for arm in ARMS:
            if not trained(arm):
                (LOCAL / f"scores_{arm}.jsonl").unlink(missing_ok=True)  # scores of an earlier adapter
                step(f"train_{arm}", "scripts/local_gpu.py", "train", arm)
        for arm in ARMS:
            if lines(LOCAL / f"replies_{arm}.jsonl") < TASKS:
                step(f"generate_{arm}", "scripts/local_gpu.py", "generate", arm)
        todo = [a for a in ("base", *ARMS) if lines(LOCAL / f"scores_{a}.jsonl") < TASKS]
        if todo:
            step("score", "scripts/local_score.py", *todo)
        for a, b in (("base", "raw"), ("base", "verified"), ("raw", "verified")):
            step(f"report_{a}_{b}", "-c", "import sys; sys.path.insert(0, 'src'); from iac_writer.report import main; sys.exit(main())",
                 LOCAL / f"scores_{a}.jsonl", LOCAL / f"scores_{b}.jsonl", "--out", ROOT / "results" / f"qwen3.5-2b_{a}_vs_{b}.md")
        results()
    finally:
        LOCK.unlink(missing_ok=True)


def stop(yes):
    pid = running()
    if not pid:
        raise SystemExit("nothing is running")
    if not yes:
        raise SystemExit(f"this would stop: {json.loads(LOCK.read_text())['step']}. Run again with --yes to do it")
    subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], check=True)
    LOCK.unlink(missing_ok=True)


def results():
    rows = {}
    print("QWEN3.5-2B: tasks solved, checked by running real Terraform\n")
    for name, label in NAMES.items():
        path = LOCAL / f"scores_{name}.jsonl"
        if lines(path) < TASKS:
            print(f"  {label:26} not ready yet")
            continue
        rows[name] = load(path)
        good = sum(r.passed for r in rows[name])
        valid = sum(r.stage in ("plan", "policy", "pass") for r in rows[name])
        print(f"  {label:26} {good:3} of {TASKS} ({100 * good / TASKS:.1f}%)   valid Terraform: {valid} of {TASKS}")
    for a, b in (("base", "raw"), ("base", "verified"), ("raw", "verified")):
        if a in rows and b in rows:
            c = compare(rows[a], rows[b])
            sure = "a clear difference" if c.p_value < 0.05 else "could be chance"
            print(f"\n  {NAMES[a]} -> {NAMES[b]}: {100 * c.diff:+.1f} points (95% range {100 * c.ci_low:+.1f} to {100 * c.ci_high:+.1f}, "
                  f"p = {c.p_value:.2g}: {sure})")
    state = f"running: {json.loads(LOCK.read_text())['step']}" if running() else "no laptop run is active"
    print("\nNow:", state)


def newest_log():
    logs = sorted(LOCAL.glob("*.log"), key=lambda p: p.stat().st_mtime)
    if not logs:
        raise SystemExit("no logs yet")
    text = [line for line in logs[-1].read_text(encoding="utf-8", errors="replace").splitlines() if "Loading weights" not in line]
    print(logs[-1].name, *text[-8:], sep="\n  ")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("results", "status", "log", "start"):
        sub.add_parser(name)
    sub.add_parser("stop").add_argument("--yes", action="store_true")
    sub.add_parser("submit").add_argument("job", choices=("probe", "baseline"))
    a = parser.parse_args()
    if a.command == "stop":
        stop(a.yes)
    elif a.command == "submit":
        sys.exit(subprocess.run([sys.executable, "scripts/kaggle_job.py", "push", a.job, "-t", "14400"], check=False, cwd=ROOT).returncode)
    elif a.command == "status":
        import status

        status.main()
    else:
        {"results": results, "log": newest_log, "start": start}[a.command]()


if __name__ == "__main__":
    main()
