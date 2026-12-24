# TinyStories Llama From Scratch (≈25.7M)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/markhristov/tinystories-llama/blob/main/TinyStories_Llama_From_Scratch.ipynb)
[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-tinystories--llama--25m-yellow)](https://huggingface.co/markhristov/tinystories-llama-25m)

A clean, self-contained PyTorch implementation of a modern **Llama-style causal language model (≈25.7M parameters)** built and pre-trained from scratch on [`roneneldan/TinyStories`](https://huggingface.co/datasets/roneneldan/TinyStories) in Google Colab—complete with modular inference code (`model.py`, `generate.py`), a Gradio web demo (`app.py`), and hosted `bfloat16` weights on Hugging Face Hub.

## Empirical Training Benchmark (A100 vs. L4)

To evaluate hardware efficiency and compute-unit tradeoffs on Google Colab Pro, the exact same 25.7M architecture, `bfloat16` precision, `65,536` tokens/step effective batch size, and cosine LR schedule were benchmarked across two GPU tiers:

| GPU | Steps | Tokens Seen | Wall-Clock Time | Best Val Loss | Best Val Perplexity |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **NVIDIA A100-SXM4-40GB** | 8,000 | 524.3M (≈20.4 tok/param) | **16.5 min** (`638.5k tok/s`) | **1.3386** | **3.81** |
| **NVIDIA L4-24GB** *(hosted on HF)* | 6,000 | 393.2M (≈15.3 tok/param) | **≈40 min** | **1.3573** | **3.89** |

**Key takeaway:** Both runs converge smoothly from initial random cross-entropy (`8.47 ≈ ln(4096)`) with zero loss spikes and minimal train/val gap (`1.3205` vs `1.3386` on A100). Stopping at 6,000 steps on the more widely available L4 lands within `0.019` val loss (`3.89` vs `3.81` perplexity) and generates comparable multi-paragraph stories, while the A100 delivers ≈2.4× higher training speed and lower compute-unit cost per token when available.

![Training Curves](assets/training_curves.png)

### Sample Generations (From Scratch)

> **Prompt:** *"Once upon a time, a tiny blue robot found a"* *(L4 checkpoint, step 6,000 — hosted on HF)*
>
> Once upon a time, a tiny blue robot found a shiny silver key. He wanted to open the door and see what was inside. He tried to open it but it was locked. He tried to open the door but he couldn't. Suddenly, a friendly voice said, "I can help you open the door, but first you must promise to be careful and listen to the voice."

> **Prompt:** *"One rainy morning, Emma discovered a secret door behind the"* *(A100 checkpoint, step 8,000)*
>
> One rainy morning, Emma discovered a secret door behind the house. She couldn't open it, but she wanted to find out what was behind the door. Emma asked her mom to open the door, but her mom said no. Emma was so sad. Then one day, Emma decided to find out what was behind the door. She walked and walked, until she came across a door that looked very open. She slowly opened the door and found a surprise. Emma was very excited. The surprise was a big, shiny slide. Emma was so happy that she jumped up and down. She laughed and played for hours, sliding down and having lots of fun.

## Architecture

| Component | Configuration |
| :--- | :--- |
| **Unique Parameters** | `25,698,816` (≈25.7M, tied embeddings) |
| **Model Dimension (`d_model`)** | `512` |
| **Transformer Layers** | `8` (pre-norm residual blocks) |
| **Attention** | Grouped-Query Attention (`8` Q heads / `4` KV heads) via PyTorch SDPA / FlashAttention |
| **Positional Encoding** | Real-valued RoPE (`cos`/`sin`, `theta=10000.0`) |
| **Feed-Forward** | SwiGLU (`ffn_hidden=1408`, `bias=False`) |
| **Normalization** | RMSNorm (computed in FP32) |
| **Context Length** | `512` tokens |
| **Tokenizer** | Custom `4,096`-vocab Byte-Level BPE trained on TinyStories (`8.2%` of total params) |

## Repository Layout

```text
├── TinyStories_Llama_From_Scratch.ipynb  # End-to-end Colab training notebook (GPU auto-config + HF export)
├── model.py                              # Pure PyTorch TinyLlama architecture (RMSNorm, RoPE, GQA, SwiGLU)
├── generate.py                           # CLI inference script (downloads bfloat16 weights from HF Hub)
├── app.py                                # Interactive Gradio demo (ready for Hugging Face Spaces)
├── push_to_hf.py                         # Syncs model card/code to HF Model repo & deploys the Gradio Space
├── requirements.txt                      # Inference & Gradio dependencies
└── assets/training_curves.png            # Loss & perplexity training plot
```

## Quickstart

### 1. Run Inference Locally (CPU or GPU)
Downloads the hosted ≈51 MB `bfloat16` weights and tokenizer directly from [`markhristov/tinystories-llama-25m`](https://huggingface.co/markhristov/tinystories-llama-25m):

```bash
pip install -r requirements.txt
python generate.py --prompt "Once upon a time, a tiny blue robot found a"
```

### 2. Launch the Interactive Gradio Web App

```bash
python app.py
```

Or deploy both the upgraded Hugging Face model card and a free live **Hugging Face Gradio Space** (`markhristov/tinystories-llama-demo`) in one command:

```bash
hf auth login
python push_to_hf.py
```

### 3. Re-Train in Google Colab (Zero Google Drive Permissions)
1. *(Optional, to save weights)* Add a Hugging Face **Write** token in Colab's **Secrets** sidebar (🔑 icon) named `HF_TOKEN` with **Notebook access** enabled.
2. Click the **Open in Colab** badge above and select **Runtime → Change runtime type → A100 GPU** (or **L4 GPU**).
3. Click **Runtime → Run all**.

| GPU | Precision | Effective Batch | Steps | Tokens | Measured / Est. Runtime |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A100 (40GB/80GB)** | BF16 | 128 × 512 = 65,536 | 8,000 | ≈524M | **16.5 min** (measured) |
| **L4 (24GB)** | BF16 | 128 × 512 = 65,536 | 6,000 | ≈393M | **≈40 min** (measured) |
| **T4 (16GB)** | FP16 + GradScaler | 128 × 512 = 65,536 | 3,000 | ≈196M | ≈110–140 min (est.) |
