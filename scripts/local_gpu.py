"""The same experiment on one local GPU with a smaller model: probe, generate (base or an adapter) and train.

Settings match the Kaggle drivers, except that this GPU supports bf16, so no loss scaling is needed.
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["USE_HUB_KERNELS"] = "0"  # the downloaded fast kernels need triton, which has no Windows build

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForImageTextToText, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from iac_writer import evaluation as ev
from iac_writer import training as tr
from iac_writer.data import load_training_sets, messages, read_jsonl, without_terraform_block

MODEL = str(ROOT / "models" / "Qwen3.5-2B")  # Qwen/Qwen3.5-2B, downloaded
SEED, EPOCHS, ACCUM, LR, CLIP, WARMUP, EVERY = 0, 3, 8, 2e-4, 1.0, 0.05, 100
LORA = r".*language_model.*\.(in_proj_qkv|in_proj_z|out_proj|q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
OUT = ROOT / "work" / "local"


def load():
    model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, device_map={"": 0})
    model.model.visual = None  # text only: the image encoder would just take memory
    torch.cuda.empty_cache()
    return model.requires_grad_(False)


def trainable(model):
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    torch.manual_seed(SEED)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules=LORA))
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    model.train()
    return model, params


def loss_of(model, row, chunk=256):
    """The model's own loss, with word scores computed only where there is an answer token, a chunk at a time.

    Scoring all 248,320 words at every position takes more memory than this GPU has.
    """
    inner = model.get_base_model()
    ids = torch.tensor([row["ids"]], device="cuda:0")
    labels = torch.tensor(row["labels"][1:], device="cuda:0")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = inner.model(input_ids=ids, use_cache=False).last_hidden_state[0, :-1]
        keep = labels != -100
        hidden, labels = hidden[keep], labels[keep]

        def part(h, y):
            return torch.nn.functional.cross_entropy(inner.lm_head(h).float(), y, reduction="sum")

        total = sum(checkpoint(part, hidden[k : k + chunk], labels[k : k + chunk], use_reentrant=False)
                    for k in range(0, len(labels), chunk))
    return total / len(labels)


def encoded(examples):
    tok = AutoTokenizer.from_pretrained(MODEL)
    rows = [tr.encode(tok, messages(r["request"]), without_terraform_block(r["hcl"])) for r in examples]
    return [r for r in rows if r]


def answers(model, tok, prompts, max_new):
    eos = model.generation_config.eos_token_id
    eos = sorted({tok.eos_token_id, *(eos if isinstance(eos, list) else [eos])} - {None})
    heads = [tok.apply_chat_template(messages(p), tokenize=False, add_generation_prompt=True, enable_thinking=False)
             for p in prompts]
    enc = tok(heads, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, num_beams=1, eos_token_id=eos,
                             pad_token_id=tok.pad_token_id)
    return [ev.cut_reply(ids, eos) for ids in out[:, enc["input_ids"].shape[1] :].tolist()]


def tokenizer():
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    tok.pad_token = tok.pad_token or tok.eos_token
    return tok


def tasks():
    import pyarrow.parquet as pq

    rows = pq.read_table(ROOT / "data" / "iac_eval_v2.parquet", columns=["task_id", "prompt"]).to_pylist()
    return ev.prompts_only(ev.check_tasks(rows))


def probe():
    """Speed and memory on validation rows; nothing is kept."""
    source = [{"request": r["input"], "hcl": r["output"]} for r in read_jsonl(ROOT / "data" / "validation.jsonl")
              if r["provider_family"] == "aws"][:60]
    tok = tokenizer()
    rows = [r for r in (tr.encode(tok, messages(s["request"]), s["hcl"]) for s in source) if r][:14]
    model = load()
    began = time.time()
    replies = answers(model, tok, [t["prompt"] for t in tasks()[:4]], 128)
    print("generate tok/s, batch 4:", round(sum(len(r[0]) for r in replies) / (time.time() - began), 1), flush=True)
    model, params = trainable(model)
    short = min(rows, key=lambda r: len(r["ids"]))
    ids, labels = (torch.tensor([short[k]], device="cuda:0") for k in ("ids", "labels"))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        print("same loss as the library's:", loss_of(model, short).item(), model(input_ids=ids, labels=labels).loss.item())
    torch.cuda.reset_peak_memory_stats()
    opt = torch.optim.AdamW(params, lr=LR)
    rows[0] = max(rows, key=lambda r: len(r["ids"]))
    seconds, losses = [], []
    for row in rows:
        began = time.time()
        loss = loss_of(model, row)
        loss.backward()
        opt.step()
        opt.zero_grad()
        losses.append(round(loss.item(), 2))
        seconds.append(time.time() - began)
    tokens = [len(r["ids"]) for r in rows]
    print("losses", losses, "\ntrain tok/s", round(sum(tokens[2:]) / sum(seconds[2:])), "longest", tokens[0],
          "peak GB", round(torch.cuda.max_memory_allocated() / 1e9, 2), flush=True)


def assisted_tasks(path):
    """The benchmark tasks with their prompts replaced by the longer ones from scripts/assist.py."""
    rows = ev.prompts_only(list(read_jsonl(path)))
    if [r["task_id"] for r in rows] != [t["task_id"] for t in tasks()]:
        raise ValueError(f"{path} does not hold exactly the benchmark's tasks, in order")
    return rows


def generate(name, batch, max_new=2048, prompts=None, suffix="", limit=None):
    path = OUT / f"replies_{name}{suffix}.jsonl"
    OUT.mkdir(parents=True, exist_ok=True)
    todo = ev.pending_batches(assisted_tasks(prompts) if prompts else tasks(), ev.resume_replies(path), batch)[:limit]
    tok, model = tokenizer(), load()
    if name != "base":
        tr.require_equal_training(tr.summarise(OUT, ev.ADAPTERS))
        model = PeftModel.from_pretrained(model, OUT / name)
    model.eval()
    began = time.time()
    for n, part in enumerate(todo, 1):
        done = ev.resume_replies(path)
        for task, (ids, cut) in zip(part, answers(model, tok, [t["prompt"] for t in part], max_new)):
            if task["task_id"] not in done:
                ev.append_row(path, {"task_id": task["task_id"], "reply": tok.decode(ids, skip_special_tokens=True),
                                     "truncated": cut})
        print(name, n, "of", len(todo), round(time.time() - began), "s", flush=True)
    if limit:
        print("peak GB", round(torch.cuda.max_memory_allocated() / 1e9, 2))
        return
    ev.require_complete(tasks(), ev.read_replies(path), name)


def train(arm, data, hours):
    sets = load_training_sets(data)
    kept = tr.equalise({a: encoded(sets[a]) for a in ("verified", "raw")}, SEED)
    rows, out = kept[arm], OUT / arm
    out.mkdir(parents=True, exist_ok=True)
    (OUT / f"replies_{arm}.jsonl").unlink(missing_ok=True)  # answers from an earlier adapter
    model, params = trainable(load())
    order = tr.step_order(len(rows), EPOCHS, ACCUM, SEED)
    total = len(order) // ACCUM
    opt = torch.optim.AdamW(params, lr=LR)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: tr.lr_factor(s, total, max(1, int(total * WARMUP))))
    began = time.time()

    def micro(i):
        loss = loss_of(model, rows[i])
        if math.isfinite(value := loss.item()):
            (loss / ACCUM).backward()
        return value

    def step():
        torch.nn.utils.clip_grad_norm_(params, CLIP)
        opt.step()
        opt.zero_grad()
        schedule.step()

    def write(log):
        log.update(arm=arm, model=MODEL, seed=SEED, examples=len(rows), epochs=EPOCHS, accum=ACCUM, lr=LR, clip=CLIP,
                   seconds=round(time.time() - began))
        (out / "train_log.json").write_text(json.dumps(log), encoding="utf-8")

    def save(log):
        model.save_pretrained(out)
        write(log)
        print(arm, "step", log["steps"], "of", total, "loss", log["losses"][-1], flush=True)

    log = tr.train_loop(order, ACCUM, micro, step, save, time.time() + hours * 3600, EVERY)
    if log["stopped"] != "nonfinite" and log["steps"]:
        model.save_pretrained(out)
    write(log)
    print(arm, "finished:", log["stopped"], log["steps"], "of", total, flush=True)
    sys.exit(log["stopped"] == "nonfinite" or not log["steps"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("probe")
    g = sub.add_parser("generate")
    g.add_argument("name", choices=("base", *ev.ADAPTERS))
    g.add_argument("--batch", type=int, default=8)
    g.add_argument("--lookup", action="store_true", help="use the prompts with a provider reference -> replies_NAME_lookup.jsonl")
    g.add_argument("--limit", type=int, help="stop after this many batches; run again to continue")
    t = sub.add_parser("train")
    t.add_argument("arm", choices=ev.ADAPTERS)
    t.add_argument("--data", type=Path, default=ROOT / "work" / "shards")
    t.add_argument("--hours", type=float, default=10)
    a = parser.parse_args()
    if a.command == "probe":
        probe()
    elif a.command == "generate":
        extra = {"prompts": ROOT / "work" / "assist" / "prompts_lookup.jsonl", "suffix": "_lookup"} if a.lookup else {}
        generate(a.name, a.batch, limit=a.limit, **extra)
    else:
        train(a.arm, a.data, a.hours)
