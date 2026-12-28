# Details

The full method, statistics, limits and commands behind the [front page](../README.md).

## Statistics

| Comparison | 4B Kaggle | 2B Kaggle | 2B laptop |
| --- | --- | --- | --- |
| Checked vs ordinary | +21.3 (+15.3 to +27.9), p = 3.8e-11 | +14.8 (+9.8 to +20.2), p = 1.1e-07 | +10.4 (+4.9 to +16.4), p = 0.00088 |
| Checked vs untrained | +6.6 (+0.0 to +13.1), p = 0.073 | +12.0 (+6.0 to +18.0), p = 0.00031 | +6.6 (+1.1 to +12.6), p = 0.043 |
| Ordinary vs untrained | -14.8 (-21.9 to -7.7), p = 9.8e-05 | -2.7 (-7.7 to +1.6), p = 0.36 | -3.8 (-8.7 to +0.5), p = 0.17 |

Points are the difference in pass rate with a 95% paired bootstrap range; p is McNemar's exact two-sided test. No
correction was made for the number of comparisons.

## What the results show

- Checked data beat ordinary data in all three runs.
- Checked data beat the untrained model clearly for 2B on Kaggle and narrowly on the laptop. For 4B the gain just
  misses the usual 0.05 level, so one run does not settle it.
- Ordinary data never helped, and it made the 4B model clearly worse (47 to 20). The smaller drops for 2B could be
  chance.
- **Why:** 77% of the ordinary rows use a variable they never declare. The models trained on them did the same in
  98 (2B Kaggle), 89 (2B laptop) and 95 (4B) of 183 answers, and none of those answers passed. The models trained on
  checked data never did it. So most of the gain comes from complete examples. Whether running Terraform on each example
  adds more than a simple text check for completeness is not tested yet.
- Training helped on easy tasks, not hard ones. The checked 4B model passed 44 of 83 at levels 1 and 2 (untrained: 27),
  12 of 52 at level 3 (17) and 3 of 48 at levels 4 to 6 (3).

Full comparisons, every answer and every score are in [results/](../results).

## Method

1. **Data.** AWS rows from [SASVAAI/terraform-multicloud](https://huggingface.co/datasets/SASVAAI/terraform-multicloud),
   without duplicates, very short or long files, and near-copies of the test tasks: 40,804 rows.
   - *Ordinary*: a random sample of them.
   - *Checked*: 4,311 look self-contained as text, and 3,620 of those also pass `terraform validate` and `plan`.
2. **Training.** LoRA (r=16), 3 epochs, 1,337 steps, 3,567 examples for each version. The 4B model and
   one 2B run used free Kaggle T4 GPUs; the other 2B run used a 6 GB laptop GPU.
3. **Scoring.** Each answer goes through `terraform init`, `validate` and `plan` against
   [moto](https://github.com/getmoto/moto), a local AWS simulator, then the task's OPA policy. No cloud account is used.
   Three of the 186 tasks are left out because their own reference answers fail here.

## Limits

- AWS only, and one training run per row.
- moto is not real AWS: code that plans here may fail on a real account, and the reverse.
- Nothing is applied, so a pass does not show that the infrastructure would work.
- Scores are not directly comparable with published ones, which use another setup.
- The benchmark is public, so the base models may have seen parts of it.
- `terraform plan` can run programs named in the code (for example `data "external"`). Check untrusted code only on a
  machine you can afford to lose.

## Run

Tests (no GPU, Terraform or model needed):

    pip install -e . pytest ruff "moto[server]"
    curl -fsSL --create-dirs -o data/iac_eval_v2.parquet https://huggingface.co/api/datasets/iac-eval-v2/iac-eval-v2/parquet/default/train/0.parquet
    ruff check .
    pytest

Demo app. It needs an NVIDIA GPU that supports bf16, the libraries `torch`, `transformers` and `peft`, and `terraform` and
`opa` on PATH or in `tools/`:

    pip install -e . streamlit "moto[server]"
    hf download Qwen/Qwen3.5-2B --local-dir models/Qwen3.5-2B
    # unzip iac-writer-2b.zip from the release into work/local/verified
    moto_server -p 5000          # in a second terminal
    streamlit run app/app.py

It shows the code and the stage it reached, and never runs `terraform apply`.

Kaggle jobs: `python scripts/kaggle_job.py {build,push,status,fetch} JOB`. Local GPU:
`python scripts/local_gpu.py {probe,generate,train}`.

## Not finished

- `scripts/assist.py` adds the AWS provider's reference to a prompt, or feeds a Terraform error back for a second try.
  The code is tested, but no score with it exists yet.
- A 2B version trained on examples chosen only by the text check, to separate the two filters.
