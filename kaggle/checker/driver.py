
# ---- Kaggle driver: do the benchmark's own reference answers pass offline? ----
import collections
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

W = Path("/kaggle/working")
ONLY = set()  # task ids to check; empty means all of them
BIN = Path("/tmp/bin")
CACHE = Path("/tmp/tfcache")
TF, OPA = "1.17.3", "1.16.1"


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
    subprocess.Popen(["moto_server", "-H", "127.0.0.1", "-p", "5000"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     env={**os.environ, "MOTO_AMIS_PATH": str(write_images(Path("/tmp/images.json")))})
    time.sleep(8)
    prime = 'terraform {\n required_providers {\n' + "".join(
        f'  {n} = {{ source = "hashicorp/{n}"{v} }}\n' for n, v in
        (("aws", ', version = "~> 6.0"'), ("archive", ""), ("random", ""), ("tls", ""), ("null", ""), ("local", ""))) + " }\n}\n"
    d = Path("/tmp/prime")
    d.mkdir(exist_ok=True)
    (d / "main.tf").write_text(prime)
    subprocess.run([f"{BIN}/terraform", "init", "-no-color"], cwd=d, env=environment(CACHE), check=True)


def main():
    import pyarrow.parquet as pq

    setup()
    urllib.request.urlretrieve(
        "https://huggingface.co/api/datasets/iac-eval-v2/iac-eval-v2/parquet/default/train/0.parquet", "/tmp/v2.parquet")
    rows = pq.read_table("/tmp/v2.parquet").to_pylist()
    if ONLY:
        rows = [r for r in rows if r["task_id"] in ONLY]
    began = time.time()

    def one(r):
        t = time.time()
        res = check(r["reference_output"], r["rego_policy"], CACHE, f"{BIN}/terraform", f"{BIN}/opa")
        row = {"task_id": r["task_id"], "seconds": round(time.time() - t, 1), **res.to_dict()}
        with open(W / "references.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(row["task_id"], row["stage"], row["seconds"], flush=True)
        return row

    with ThreadPoolExecutor(4) as ex:
        out = list(ex.map(one, rows))
    (W / "references.json").write_text(json.dumps(out, indent=1))
    print("stages", collections.Counter(o["stage"] for o in out), "seconds", round(time.time() - began))
    for o in out:
        if not o["passed"]:
            print(o["task_id"], o["stage"], re.sub(r"\s+", " ", o["error"])[:260])


main()
