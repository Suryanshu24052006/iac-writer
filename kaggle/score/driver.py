# ---- Kaggle driver: score every model's replies on the benchmark ----
import os
import collections
import json
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

W = Path("/kaggle/working")
INPUT = Path("/kaggle/input")
BIN = Path("/tmp/bin")
CACHE = Path("/tmp/tfcache")
TF, OPA = "1.17.3", "1.16.1"
TASKS_URL = "https://huggingface.co/api/datasets/iac-eval-v2/iac-eval-v2/parquet/default/train/0.parquet"


def sh(c):
    subprocess.run(c, shell=True, check=True)


def setup():
    BIN.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    base = f"https://releases.hashicorp.com/terraform/{TF}/terraform_{TF}"
    sh(f"cd /tmp && curl -sLO {base}_linux_amd64.zip && curl -sL {base}_SHA256SUMS | grep linux_amd64 | sha256sum -c - "
       f"&& unzip -qo terraform_{TF}_linux_amd64.zip terraform -d {BIN}")
    sh(f"curl -sL -o {BIN}/opa https://github.com/open-policy-agent/opa/releases/download/v{OPA}/opa_linux_amd64_static "
       f"&& chmod +x {BIN}/opa && {BIN}/opa version | head -1")
    sh("pip install -q 'moto[server]' pyarrow")
    moto = subprocess.Popen(["moto_server", "-H", "127.0.0.1", "-p", "5000"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     env={**os.environ, "MOTO_AMIS_PATH": str(write_images(Path("/tmp/images.json")))})
    time.sleep(8)
    prime = 'terraform {\n required_providers {\n' + "".join(
        f'  {n} = {{ source = "hashicorp/{n}"{v} }}\n' for n, v in
        (("aws", ', version = "~> 6.0"'), ("archive", ""), ("random", ""), ("tls", ""), ("null", ""), ("local", ""))) + " }\n}\n"
    d = Path("/tmp/prime")
    d.mkdir(exist_ok=True)
    (d / "main.tf").write_text(prime)
    subprocess.run([f"{BIN}/terraform", "init", "-no-color"], cwd=d, env=environment(CACHE), check=True)
    return moto


def run_check(reply, policy):
    return check(extract_hcl(reply), policy, CACHE, f"{BIN}/terraform", f"{BIN}/opa")


def main():
    import pyarrow.parquet as pq

    urllib.request.urlretrieve(TASKS_URL, "/tmp/v2.parquet")
    tasks = check_tasks(pq.read_table("/tmp/v2.parquet").to_pylist())
    # The base model and the trained ones come from two jobs, each with its own models.json.
    folders = {n: f.parent for f in INPUT.rglob("models.json") for n in json.loads(f.read_text())}
    names = sorted(folders)
    if names != ["base", "raw", "verified"]:
        raise ValueError(f"need replies from base, raw and verified, found {names}")
    # Every file is checked before any scoring starts.
    replies = {n: read_replies(folders[n] / f"replies_{n}.jsonl") for n in names}
    for name in names:
        require_complete(tasks, replies[name], name)

    moto = setup()

    def alive():
        if moto.poll() is not None:
            return False
        with socket.create_connection(("127.0.0.1", 5000), timeout=30):
            return True

    # A known good answer must pass, or every model would be failed by a broken setup.
    canary = run_check('resource "aws_s3_bucket" "canary" {}', "package terraform.policy\n\nmain := true\n")
    if not canary.passed or not alive():
        raise CheckerCrash(f"the known good answer failed at {canary.stage}: {canary.error}")
    for name in names:
        began = time.time()
        rows = score_all(tasks, replies[name], run_check, W / f"scores_{name}.jsonl", alive=alive)
        print(name, "passed", sum(r["passed"] for r in rows), "of", len(rows),
              dict(collections.Counter(r["stage"] for r in rows)), round(time.time() - began), "s", flush=True)


main()
