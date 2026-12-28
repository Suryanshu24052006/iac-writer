"""One-screen status of the experiment: Kaggle jobs, laptop GPU, download, training and scores. Changes nothing."""

import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHARDS = tuple(f"shard{i}" for i in range(4))
JOBS = (*SHARDS, "probe", "baseline", "train", "generate", "score")
SHARD_ROWS = 1078
KAGGLE = str(Path(sys.executable).with_name("kaggle.exe" if os.name == "nt" else "kaggle"))
ENV = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}


def run(cmd, timeout):
    try:
        p = subprocess.run(cmd, check=False, capture_output=True, timeout=timeout, env=ENV)
        return (p.stdout + p.stderr).decode("utf-8", "replace")
    except subprocess.TimeoutExpired as e:  # a followed log never ends by itself
        return (e.stdout or b"").decode("utf-8", "replace")
    except OSError as e:
        return str(e)


def job(name):
    text = run([KAGGLE, "kernels", "status", f"suryanshuchandel/iac-writer-{name}"], 40)
    found = re.search(r"KernelWorkerStatus\.(\w+)", text)
    if not found:
        return name, "not submitted yet" if "404" in text else "could not be read", ""
    state, detail = found.group(1).lower(), ""
    if state == "running":
        log = run([KAGGLE, "kernels", "logs", f"suryanshuchandel/iac-writer-{name}", "-f"], 35)
        if name in SHARDS and (rows := re.findall(r"^(\d+) (\{.*?\}) (\d+) s", log, re.MULTILINE)):
            detail = f"{rows[-1][0]} of about {SHARD_ROWS} {rows[-1][1]}"
        else:
            detail = (log.strip().splitlines() or [""])[-1][:160]
    return name, state, detail


def main():
    print("Status at", time.strftime("%d %b %Y %H:%M"), "\n\nKAGGLE")
    with ThreadPoolExecutor(len(JOBS)) as pool:
        for name, state, detail in pool.map(job, JOBS):
            print(f"  {name:9} {state:18} {detail}")
    quota = re.search(r"GPU\s+(\S+)\s+(\S+)", run([KAGGLE, "quota"], 40))
    print("  GPU hours used / left:", " / ".join(quota.groups()) if quota else "could not be read")
    print("\nLAPTOP")
    query = ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu", "--format=csv,noheader"]
    print("  GPU busy, memory, temperature:", run(query, 20).strip())
    size = sum(f.stat().st_size for f in (ROOT / "models").rglob("*") if f.is_file())
    print(f"  Qwen3.5-2B on disk: {size / 1e9:.2f} of about 4.57 GB")
    for log in sorted((ROOT / "work" / "local").glob("*/train_log.json")):
        d = json.loads(log.read_text(encoding="utf-8"))
        print(f"  training {log.parent.name}: step {d.get('steps')} of {d.get('planned_steps')}, {d.get('stopped')}")
    for f in sorted((ROOT / "work" / "local").glob("replies_*.jsonl")):
        print(f"  {f.stem}: {len(f.read_text(encoding='utf-8').splitlines())} of 183 answers")
    for f in sorted([*(ROOT / "work" / "local").glob("scores_*.jsonl"), *ROOT.glob("kaggle/score/out/scores_*.jsonl")]):
        rows = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines()]
        print(f"  {f.stem}: {sum(r['passed'] for r in rows)} of {len(rows)} passed")


if __name__ == "__main__":
    main()
