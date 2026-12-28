# iac-writer

[![CI](https://github.com/Suryanshu24052006/iac-writer/actions/workflows/ci.yml/badge.svg)](https://github.com/Suryanshu24052006/iac-writer/actions/workflows/ci.yml)

**Small open language models fine-tuned to write AWS Terraform, scored by running the code they write.**

- **Result:** training on examples that pass Terraform's own checks took a 2B model from 23 to **45** and a 4B model
  from 47 to **59** of 183 test tasks. A second 2B run on a laptop went from 27 to 39.
- **Finding:** the same training on ordinary public Terraform helped no model, and cut the 4B model from 47 to 20.
- **Budget:** free Kaggle GPUs and one 6 GB laptop GPU. No cloud account.

![Tasks passed out of 183 by each model](results/chart.svg)

## Results

Tasks passed, out of 183 from [iac-eval-v2](https://huggingface.co/datasets/iac-eval-v2/iac-eval-v2):

| Model | Untrained | Ordinary data | Checked data |
| --- | ---: | ---: | ---: |
| Qwen3.5-4B (Kaggle, seed 0) | 47 (25.7%) | 20 (10.9%) | **59 (32.2%)** |
| Qwen3.5-2B (Kaggle, seed 1) | 23 (12.6%) | 18 (9.8%) | **45 (24.6%)** |
| Qwen3.5-2B (laptop, seed 0) | 27 (14.8%) | 20 (10.9%) | **39 (21.3%)** |

- Checked data beat ordinary data in all three runs (p < 0.001 each).
- Against the untrained model, the gain is clear for 2B on Kaggle (p < 0.001), narrow for 2B on the laptop (p = 0.043)
  and not settled for 4B (p = 0.073).
- The gains are on easier tasks. The models still fail most tasks, so read the code before using it.

## Why ordinary data fails

Most public `.tf` files are pieces of larger projects: 77% of the ordinary examples use a variable they never declare.
Models trained on them copy that mistake. Real answers from the 2B models to *"Create an AWS resource to help me store
images that I want to display on my website"*:

```hcl
# trained on ordinary data: fails, "Reference to undeclared input variable"
resource "aws_s3_bucket" "image_storage" {
  bucket = var.bucket_name
}

# trained on checked data: passes
resource "aws_s3_bucket" "image_storage" {
  bucket = "my-image-storage"
}
```

## How it works

```mermaid
flowchart LR
    A[40,804 public<br/>AWS Terraform files] --> B[Keep files that pass<br/>validate and plan]
    B --> C[LoRA fine-tuning<br/>Qwen3.5 2B and 4B]
    C --> D[Model writes code<br/>for 183 test tasks]
    D --> E[terraform init,<br/>validate, plan]
    E --> F[OPA policy:<br/>is it what was asked?]
```

Terraform runs against [moto](https://github.com/getmoto/moto), a local AWS simulator, and nothing is ever applied.

**Built with:** Python, PyTorch, Transformers, PEFT (LoRA), Terraform, Open Policy Agent, moto, Streamlit, Kaggle,
GitHub Actions.

## Explore

| Look at | Where |
| --- | --- |
| Trained models (three LoRA adapters) | [v0.1.0 release](https://github.com/Suryanshu24052006/iac-writer/releases/tag/v0.1.0) |
| Every answer, score and comparison | [results/](results) |
| Data checks, training and scoring code | [src/iac_writer/](src/iac_writer) |
| Statistics, limits, and how to run it | [docs/DETAILS.md](docs/DETAILS.md) |

## Credits

- Training data: SASVAAI/terraform-multicloud, CC-BY-4.0. Test tasks: iac-eval-v2, Apache-2.0.
- Base models: [Qwen3.5](https://huggingface.co/Qwen), Apache-2.0.
- Related work: TerraFormer ([arXiv 2601.08734](https://arxiv.org/abs/2601.08734)).

MIT licence, see [LICENSE](LICENSE).
