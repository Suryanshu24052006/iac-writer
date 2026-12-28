# ---- Kaggle driver: LoRA-train two adapters, one T4 each ----
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

# MODEL and SEEDS, {arm: seed}, are set by scripts/kaggle_job.py; an arm is a training set, "raw" or "raw_seed0"
ARMS = tuple(SEEDS)
INPUT, OUT, TMP = Path("/kaggle/input"), Path("/kaggle/working"), Path("/tmp")
EPOCHS, ACCUM, LR, CLIP, WARMUP, EVERY = 3, 8, 2e-4, 1.0, 0.05, 100
BUDGET = 10 * 3600  # the longer version needs about 6 hours on a T4; Kaggle stops at 12
LORA = r".*language_model.*\.(in_proj_qkv|in_proj_z|out_proj|q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"


def train(arm, deadline):
    import torch
    from peft import LoraConfig, get_peft_model
    from torch.utils.checkpoint import checkpoint as recompute
    from transformers import AutoModelForImageTextToText

    seed = SEEDS[arm]
    rows = list(read_jsonl(TMP / f"{arm}.tokens.jsonl"))
    out = OUT / arm
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.float16, device_map={"": 0})
    model.model.visual = None  # text only: the image encoder would just take memory
    for p in model.parameters():
        p.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules=LORA))
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    model.train()  # gradient checkpointing only acts in training mode

    order = step_order(len(rows), EPOCHS, ACCUM, seed)
    total = len(order) // ACCUM
    opt = torch.optim.AdamW(params, lr=LR)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, total, max(1, int(total * WARMUP))))
    scaler = torch.amp.GradScaler("cuda")
    skipped, began = [0], time.time()

    inner = model.get_base_model()

    def part(h, y):
        return torch.nn.functional.cross_entropy(inner.lm_head(h).float(), y, reduction="sum")

    def micro(i):
        # The library's loss, but scoring words only where there is an answer token, a chunk at a time, to save memory.
        # scripts/local_gpu.py does the same, and its probe checks the value against the library's.
        ids = torch.tensor([rows[i]["ids"]], device="cuda:0")
        labels = torch.tensor(rows[i]["labels"][1:], device="cuda:0")
        with torch.autocast("cuda", dtype=torch.float16):
            hidden = inner.model(input_ids=ids, use_cache=False).last_hidden_state[0, :-1]
            hidden, labels = hidden[labels != -100], labels[labels != -100]
            loss = sum(recompute(part, hidden[k : k + 256], labels[k : k + 256], use_reentrant=False)
                       for k in range(0, len(labels), 256)) / len(labels)
        value = loss.item()
        if math.isfinite(value):
            scaler.scale(loss / ACCUM).backward()
        return value

    def step():
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, CLIP)
        before = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        skipped[0] += scaler.get_scale() < before  # fp16 overflow: the optimizer did not move
        opt.zero_grad()
        schedule.step()

    def write(log):
        log.update(arm=arm, model=MODEL, seed=seed, examples=len(rows), epochs=EPOCHS, accum=ACCUM, lr=LR,
                   clip=CLIP, skipped_steps=int(skipped[0]), seconds=round(time.time() - began))
        (out / "train_log.json").write_text(json.dumps(log), encoding="utf-8")

    def checkpoint(log):
        model.save_pretrained(out)
        write(log)
        print(arm, "step", log["steps"], "of", total, "loss", log["losses"][-1], flush=True)

    log = train_loop(order, ACCUM, micro, step, checkpoint, deadline, EVERY)
    if log["stopped"] != "nonfinite" and log["steps"]:
        model.save_pretrained(out)  # after a non-finite loss the last checkpoint is kept instead
    write(log)
    print(arm, "finished:", log["stopped"], log["steps"], "of", total, flush=True)
    if log["stopped"] == "nonfinite" or not log["steps"]:
        sys.exit(1)


def main():
    deadline = time.time() + BUDGET
    sets = load_training_sets(INPUT)
    subprocess.run("pip install -q -U transformers peft accelerate", shell=True, check=True)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    kept, counts = {}, {}
    for name in sets:  # all of them, so every job cuts its sets to the same size
        rows = [encode(tok, messages(r["request"]), without_terraform_block(r["hcl"])) for r in sets[name]]
        kept[name] = [r for r in rows if r]
        counts[name] = {"rows": len(rows), "too_long": len(rows) - len(kept[name])}
    for arm, seed in SEEDS.items():
        rows = equalise(kept, seed)[arm.split("_")[0]]
        counts[arm] = {**counts[arm.split("_")[0]], "used": len(rows)}
        with open(TMP / f"{arm}.tokens.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    print("examples", counts, flush=True)

    for arm in ARMS:
        (OUT / arm / "train_log.json").unlink(missing_ok=True)
    runs = [subprocess.Popen([sys.executable, os.path.abspath(__file__), arm, str(deadline)],
                             env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)})
            for gpu, arm in enumerate(ARMS)]
    codes = {}
    for arm, run in zip(ARMS, runs):
        try:
            codes[arm] = run.wait(max(0, deadline - time.time()) + 1800)
        except subprocess.TimeoutExpired:
            run.kill()
            codes[arm] = run.wait()
    summary = {**summarise(OUT, ARMS), "counts": counts, "exit_codes": codes}
    (OUT / "train_log.json").write_text(json.dumps(summary), encoding="utf-8")
    print("steps", summary["steps"], "same", summary["same_steps"], "exit codes", codes, flush=True)
    if any(codes.values()):
        sys.exit(1)


if len(sys.argv) == 3 and sys.argv[1] in ARMS:
    train(sys.argv[1], float(sys.argv[2]))
else:
    main()
