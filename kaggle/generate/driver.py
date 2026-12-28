# ---- Kaggle driver: answer every benchmark task with the base model and each LoRA adapter ----
import json
import multiprocessing
import subprocess
import urllib.request
from pathlib import Path

W = Path("/kaggle/working")
INPUT = Path("/kaggle/input")
# BASE, the untrained model, is set by scripts/kaggle_job.py
BATCH, MAX_NEW = 8, 2048
TASKS_URL = "https://huggingface.co/api/datasets/iac-eval-v2/iac-eval-v2/parquet/default/train/0.parquet"


def generate(gpu, gpus, name, adapter, tasks, lock):
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    path = W / f"replies_{name}.jsonl"
    with lock:
        done = set(resume_replies(path))
    batches = pending_batches(tasks, done, BATCH, gpu, gpus)
    if not batches:
        return
    device = f"cuda:{gpu}"
    tok = AutoTokenizer.from_pretrained(BASE)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForImageTextToText.from_pretrained(BASE, dtype=torch.float16, device_map={"": gpu})
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    eos = model.generation_config.eos_token_id
    eos = sorted({tok.eos_token_id, *(eos if isinstance(eos, list) else [eos])} - {None})
    for n, batch in enumerate(batches, 1):
        heads = [tok.apply_chat_template(messages(t["prompt"]), tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False) for t in batch]
        enc = tok(heads, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, num_beams=1,
                                 eos_token_id=eos, pad_token_id=tok.pad_token_id)
        for t, ids in zip(batch, out[:, enc["input_ids"].shape[1]:].tolist()):
            if t["task_id"] in done:
                continue
            ids, truncated = cut_reply(ids, eos)
            row = {"task_id": t["task_id"], "reply": tok.decode(ids, skip_special_tokens=True), "truncated": truncated}
            with lock:
                append_row(path, row)
        print(name, "gpu", gpu, "batch", n, "of", len(batches), flush=True)


def main():
    subprocess.run("pip install -q -U transformers peft accelerate", shell=True, check=True)
    import pyarrow.parquet as pq

    adapters = find_adapters(INPUT)
    trained = [f for f in INPUT.rglob("train_log.json") if f.parent.name not in ADAPTERS]
    if trained or adapters:  # the generate job; the baseline job has no training input
        if set(adapters) != set(ADAPTERS) or len(trained) != 1:
            raise ValueError(f"need both adapters and one training summary, found {sorted(adapters)} and {trained}")
        require_equal_training(json.loads(trained[0].read_text()))
    urllib.request.urlretrieve(TASKS_URL, "/tmp/v2.parquet")
    tasks = prompts_only(check_tasks(pq.read_table("/tmp/v2.parquet", columns=["task_id", "prompt"]).to_pylist()))
    gpus = len(subprocess.check_output(["nvidia-smi", "-L"], text=True).splitlines())
    models = {k: str(v) for k, v in adapters.items()} or {"base": None}  # base is its own job: baseline
    print("models", models, "gpus", gpus, flush=True)
    (W / "models.json").write_text(json.dumps(list(models)))
    # CUDA is only touched inside the forked workers: one process per GPU, fresh for each model.
    ctx = multiprocessing.get_context("fork")
    lock = ctx.Lock()
    for name, adapter in models.items():
        procs = [ctx.Process(target=generate, args=(g, gpus, name, adapter, tasks, lock)) for g in range(gpus)]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
        if any(p.exitcode != 0 for p in procs):
            raise RuntimeError(f"{name}: generation failed, exit codes {[p.exitcode for p in procs]}")
        replies = read_replies(W / f"replies_{name}.jsonl")
        require_complete(tasks, replies, name)
        print(name, "DONE", len(replies), "truncated", sum(r["truncated"] for r in replies.values()), flush=True)


main()
