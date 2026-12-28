"""Do the smaller Qwen3.5 models train on one Kaggle T4 each? Memory, seconds per step and generation speed; nothing is kept."""
import json
import subprocess
import sys

subprocess.run("pip install -q -U transformers peft accelerate bitsandbytes", shell=True, check=True)
CODE = r'''
import sys, time, json, itertools, urllib.request, torch, transformers
from transformers import AutoTokenizer, AutoModelForImageTextToText, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model
name, bits = sys.argv[1], sys.argv[2]
print("versions", transformers.__version__, torch.__version__, [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)
q = {"8": BitsAndBytesConfig(load_in_8bit=True), "4": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True), "16": None}[bits]
tok = AutoTokenizer.from_pretrained(name)
t = time.time()
model = AutoModelForImageTextToText.from_pretrained(name, dtype=torch.float16, quantization_config=q, device_map="balanced" if bits != "16" else {"": 0})
print("loaded", round(time.time() - t), "s", flush=True)
model.model.visual = None
for p in model.parameters(): p.requires_grad_(False)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads()
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules=r".*language_model.*\.(in_proj_qkv|in_proj_z|out_proj|q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"))
for p in model.parameters():
    if p.requires_grad: p.data = p.data.float()
model.train()  # gradient checkpointing only acts in training mode
model.print_trainable_parameters()
from torch.utils.checkpoint import checkpoint as recompute
inner = model.get_base_model()
def part(h, y): return torch.nn.functional.cross_entropy(inner.lm_head(h).float(), y, reduction="sum")
def loss_of(ids, lab):
    # the same memory-saving loss as kaggle/train/driver.py
    h = inner.model(input_ids=ids, use_cache=False).last_hidden_state[0, :-1]; y = lab[0, 1:]
    h, y = h[y != -100], y[y != -100]
    return sum(recompute(part, h[k:k + 256], y[k:k + 256], use_reentrant=False) for k in range(0, len(y), 256)) / len(y)
rows = []
with urllib.request.urlopen("https://huggingface.co/datasets/SASVAAI/terraform-multicloud/resolve/main/data/validation.jsonl") as f:
    for line in itertools.islice(f, 400):
        r = json.loads(line)
        if r["provider_family"] == "aws": rows.append(r)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
scaler = torch.amp.GradScaler("cuda")
losses, secs, toks = [], [], []
with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
    x = torch.randint(100, 50000, (1, 300)).to("cuda:0"); y = x.clone(); y[:, :60] = -100
    print("loss: library", round(model(input_ids=x, labels=y).loss.item(), 4), "ours", round(loss_of(x, y).item(), 4), flush=True)
torch.cuda.reset_peak_memory_stats()
for i, r in enumerate(rows[:12] + [None] * 3):  # the last three are as long as an example can be
    if r is None: a, b = [100] * 60, torch.randint(100, 50000, (1476,)).tolist()
    else:
        head = tok.apply_chat_template([{"role": "user", "content": r["input"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        a = tok(head)["input_ids"]; b = tok(r["output"] + "<|im_end|>")["input_ids"]
    ids = torch.tensor([(a + b)[:1536]]).to("cuda:0"); lab = ids.clone(); lab[:, :len(a)] = -100
    t = time.time()
    with torch.autocast("cuda", dtype=torch.float16): loss = loss_of(ids, lab)
    scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); opt.zero_grad()
    losses.append(round(loss.item(), 3)); torch.cuda.synchronize(); secs.append(time.time() - t); toks.append(ids.shape[1])
print("losses", losses, "tokens", toks)
print("train tok/s", round(sum(toks[2:]) / sum(secs[2:])), "peak GB", [round(torch.cuda.max_memory_allocated(i) / 1e9, 1) for i in range(torch.cuda.device_count())], flush=True)
model.eval(); model.gradient_checkpointing_disable(); tok.padding_side = "left"
if tok.pad_token is None: tok.pad_token = tok.eos_token
heads = [tok.apply_chat_template([{"role": "user", "content": r["input"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in rows[:8]]
enc = tok(heads, return_tensors="pt", padding=True).to("cuda:0"); t = time.time()
with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16): out = model.generate(**enc, max_new_tokens=96, min_new_tokens=96, do_sample=False)
print("generate tok/s, batch 8:", round(8 * 96 / (time.time() - t), 1)); print(tok.decode(out[0][enc["input_ids"].shape[1]:])[:300])
'''
open("/tmp/one.py", "w").write(CODE)
import os

runs = [(n, subprocess.Popen([sys.executable, "/tmp/one.py", n, "16"], stdout=open(f"/tmp/{g}.out", "w"), stderr=open(f"/tmp/{g}.err", "w"),
                             env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g)}))
        for g, n in enumerate(("Qwen/Qwen3.5-4B",))]
for g, (n, p) in enumerate(runs):
    try:
        p.wait(1500)
    except subprocess.TimeoutExpired:
        p.kill()
    print("=====", n, "EXIT", p.returncode, "\n", open(f"/tmp/{g}.out").read()[-3000:], "\n", open(f"/tmp/{g}.err").read()[-1800:] if p.returncode else "", flush=True)
