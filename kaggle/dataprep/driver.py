
# ---- Kaggle driver: build the "raw" and "verified" training sets ----
import os
import collections
import random
import shutil
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

W = Path("/kaggle/working")
BIN, CACHE = Path("/tmp/bin"), Path("/tmp/tfcache")
TF, WORKERS, BUDGET = "1.17.3", 4, 8 * 3600
HF = "https://huggingface.co"


def sh(c):
    subprocess.run(c, shell=True, check=True)


def main():
    import pyarrow.parquet as pq

    BIN.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    base = f"https://releases.hashicorp.com/terraform/{TF}/terraform_{TF}"
    sh(f"cd /tmp && curl -sLO {base}_linux_amd64.zip && curl -sL {base}_SHA256SUMS | grep linux_amd64 | sha256sum -c - "
       f"&& unzip -qo terraform_{TF}_linux_amd64.zip terraform -d {BIN}")
    sh("pip install -q 'moto[server]' pyarrow 2>/dev/null")
    subprocess.Popen(["moto_server", "-H", "127.0.0.1", "-p", "5000"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     env={**os.environ, "MOTO_AMIS_PATH": str(write_images(Path("/tmp/images.json")))})
    urllib.request.urlretrieve(f"{HF}/api/datasets/iac-eval-v2/iac-eval-v2/parquet/default/train/0.parquet", "/tmp/v2.parquet")
    urllib.request.urlretrieve(f"{HF}/datasets/SASVAAI/terraform-multicloud/resolve/main/data/train.jsonl", "/tmp/train.jsonl")
    tests = pq.read_table("/tmp/v2.parquet").to_pylist()
    rows = list(select(read_jsonl("/tmp/train.jsonl"), tests))
    alone = [r for r in rows if not problems(r["hcl"])]
    print("clean AWS rows", len(rows), "self-contained", len(alone), flush=True)
    random.Random(0).shuffle(alone)
    if SHARD == 0:
        (W / "size.json").write_text(json.dumps({"clean": len(rows), "self_contained": len(alone)}))
        with open(W / "raw_pool.jsonl", "w") as f:  # as many as could ever be needed, in a fixed random order
            f.writelines(json.dumps(r) + "\n" for r in random.Random(1).sample(rows, len(alone)))
    alone = alone[SHARD::SHARDS]

    env = environment(CACHE)
    need = "terraform {\n  required_providers {\n" + "".join(
        f'    {n} = {{ source = "hashicorp/{n}"{v} }}\n' for n, v in
        (("aws", ', version = "~> 6.0"'), ("archive", ""), ("random", ""), ("tls", ""), ("null", ""), ("local", ""))) + "  }\n}\n"
    dirs = []
    for i in range(WORKERS):
        d = Path(f"/tmp/w{i}")
        d.mkdir()
        (d / "versions.tf").write_text(need)
        subprocess.run([f"{BIN}/terraform", "init", "-no-color"], cwd=d, env=env, check=True, stdout=subprocess.DEVNULL)
        dirs.append(d)
    free, lock, began, stages, done = list(dirs), threading.Lock(), time.time(), collections.Counter(), []

    def one(r):
        if time.time() - began > BUDGET:
            return
        with lock:
            d = free.pop()
        (d / "main.tf").write_text(without_terraform_block(r["hcl"]), encoding="utf-8")
        stage, error = "pass", ""
        for name, args in (("validate", ["validate", "-no-color"]), ("plan", ["plan", "-no-color", "-lock=false", "-refresh=false"])):
            ok, _, err = _retrying([f"{BIN}/terraform", *args], d, env, 90)
            if not ok:
                stage, error = name, err.strip()[:300]
                break
        with lock:
            free.append(d)
            stages[stage] += 1
            done.append(1)
            with open(W / f"checked_{SHARD}.jsonl", "a") as f:
                f.write(json.dumps({**r, "stage": stage, "error": error}) + "\n")
            if len(done) in (5, 20) or len(done) % 200 == 0:
                print(len(done), dict(stages), round(time.time() - began), "s", flush=True)

    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(one, alone))
    print("DONE", dict(stages), "of", len(alone), flush=True)


main()
