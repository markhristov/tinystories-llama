"""Sync polished model card + code to Hugging Face Hub and deploy a live Gradio Space.

Usage (one-time login, then run):
    hf auth login
    python push_to_hf.py
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi, get_token

MODEL_REPO_ID = os.environ.get("HF_MODEL_REPO", "markhristov/tinystories-llama-25m")
SPACE_REPO_ID = os.environ.get("HF_SPACE_REPO", "markhristov/tinystories-llama-demo")
ROOT = Path(__file__).resolve().parent

MODEL_CARD = """---
language:
- en
license: mit
tags:
- llama
- pytorch
- tinystories
- causal-lm
- from-scratch
datasets:
- roneneldan/TinyStories
---

# TinyStories Llama From Scratch (≈25.7M)

A **25.7M-parameter Llama-style causal language model** built and pre-trained completely from scratch in pure PyTorch (no Hugging Face `transformers` wrapper) on [`roneneldan/TinyStories`](https://huggingface.co/datasets/roneneldan/TinyStories).

- **GitHub Repository & Colab Notebook:** [markhristov/tinystories-llama](https://github.com/markhristov/tinystories-llama)
- **Open Training Notebook in Colab:** [TinyStories_Llama_From_Scratch.ipynb](https://colab.research.google.com/github/markhristov/tinystories-llama/blob/main/TinyStories_Llama_From_Scratch.ipynb)

## Architecture

| Component | Configuration |
| :--- | :--- |
| **Unique Parameters** | `25,698,816` (≈25.7M, stored in `bfloat16`, ≈51 MB) |
| **Model Dimension (`d_model`)** | `512` |
| **Layers** | `8` pre-norm Transformer blocks |
| **Attention** | Grouped-Query Attention (`8` Q heads / `4` KV heads) via PyTorch SDPA |
| **Positional Encoding** | Real-valued RoPE (`theta=10000.0`) |
| **Feed-Forward** | SwiGLU (`ffn_hidden=1408`, `bias=False`) |
| **Normalization** | RMSNorm (FP32 variance) |
| **Tokenizer** | Custom `4,096`-vocab Byte-Level BPE (`8.2%` of total params, tied embeddings) |
| **Context Length** | `512` tokens |

## Empirical Training Benchmark (A100 vs. L4)

This model was trained and benchmarked across two Google Colab Pro GPU tiers using the exact same `bfloat16` precision, `65,536` tokens/step effective batch size, and cosine LR schedule:

| GPU | Steps | Tokens Seen | Training Time | Best Val Loss | Best Val Perplexity |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **NVIDIA A100-SXM4-40GB** | 8,000 | 524.3M | **16.5 min** (`638.5k tok/s`) | **1.3386** | **3.81** |
| **NVIDIA L4-24GB** *(hosted weights)* | 6,000 | 393.2M | **≈40 min** | **1.3573** | **3.89** |

**Key takeaway:** By step 6,000 (≈15.3 tokens/param on L4), validation loss is already within `0.019` of the 8,000-step A100 run (`3.89` vs `3.81` perplexity), producing virtually indistinguishable multi-paragraph story quality while confirming A100's ~2.5× wall-clock efficiency advantage for dense pre-training.

![Training Curves](training_curves.png)

## Quick Usage (Python)

```bash
pip install torch tokenizers huggingface-hub
python generate.py --prompt "Once upon a time, a tiny blue robot found a"
```

Or load directly in Python using `model.py` and `generate.py` from this repo:

```python
from generate import generate_story, load_from_hub

model, tokenizer, eos_id, device = load_from_hub("markhristov/tinystories-llama-25m")
print(generate_story(model, tokenizer, "Once upon a time, a tiny blue robot found a", eos_id, device))
```
"""

SPACE_README = """---
title: TinyStories Llama 25.7M
emoji: 📖
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: "4.44.1"
app_file: app.py
pinned: false
license: mit
---

# TinyStories Llama-25.7M Live Demo

Interactive story generator powered by [`markhristov/tinystories-llama-25m`](https://huggingface.co/markhristov/tinystories-llama-25m), a 25.7M-parameter Llama-style Transformer pre-trained from scratch in PyTorch.
"""


def main():
    parser = argparse.ArgumentParser(description="Push TinyStories Llama code and model card to Hugging Face Hub")
    parser.add_argument(
        "--deploy-space",
        action="store_true",
        help="Also deploy a Gradio Space (requires Hugging Face PRO for cpu-basic Gradio Spaces)",
    )
    args = parser.parse_args()

    token = get_token()
    if not token:
        raise SystemExit(
            "Not logged in to Hugging Face locally.\n"
            "Run `hf auth login` (or set HF_TOKEN) with a Write token, then re-run `python push_to_hf.py`."
        )
    api = HfApi(token=token)

    user = api.whoami()["name"]
    print(f"Authenticated as Hugging Face user: {user}")

    # 1. Upgrade the model repo with modular inference code, Gradio app, notebook, and polished model card
    print(f"\nUpdating model repository: {MODEL_REPO_ID}")
    api.create_repo(repo_id=MODEL_REPO_ID, repo_type="model", exist_ok=True)
    api.upload_file(
        path_or_fileobj=MODEL_CARD.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=MODEL_REPO_ID,
        repo_type="model",
        commit_message="Polish model card with A100 vs L4 benchmark, Colab link, and usage",
    )
    for fname in [
        "model.py",
        "generate.py",
        "app.py",
        "requirements.txt",
        "TinyStories_Llama_From_Scratch.ipynb",
    ]:
        fpath = ROOT / fname
        if fpath.exists():
            api.upload_file(
                path_or_fileobj=str(fpath),
                path_in_repo=fname,
                repo_id=MODEL_REPO_ID,
                repo_type="model",
                commit_message=f"Add {fname} to model repository",
            )
            print(f"  Uploaded {fname}")
    print(f"  Model repo live: https://huggingface.co/{MODEL_REPO_ID}")

    # 2. Optional Gradio Space deployment (requires HF PRO for Gradio SDK)
    if args.deploy_space:
        print(f"\nDeploying Gradio Space: {SPACE_REPO_ID}")
        api.create_repo(
            repo_id=SPACE_REPO_ID,
            repo_type="space",
            space_sdk="gradio",
            exist_ok=True,
        )
        api.upload_file(
            path_or_fileobj=SPACE_README.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=SPACE_REPO_ID,
            repo_type="space",
            commit_message="Configure Gradio Space metadata",
        )
        for fname in ["app.py", "model.py", "generate.py", "requirements.txt"]:
            fpath = ROOT / fname
            if fpath.exists():
                api.upload_file(
                    path_or_fileobj=str(fpath),
                    path_in_repo=fname,
                    repo_id=SPACE_REPO_ID,
                    repo_type="space",
                    commit_message=f"Upload {fname} for Gradio Space",
                )
                print(f"  Uploaded {fname}")
        print(f"  Gradio Space live: https://huggingface.co/spaces/{SPACE_REPO_ID}")


if __name__ == "__main__":
    main()
