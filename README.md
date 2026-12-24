# TinyStories Llama From Scratch (~25.7M)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/markhristov/tinystories-llama/blob/main/TinyStories_Llama_From_Scratch.ipynb)

A clean, self-contained PyTorch implementation of a modern **Llama-style causal language model (~25.7M parameters)** trained from scratch on [`roneneldan/TinyStories`](https://huggingface.co/datasets/roneneldan/TinyStories) in Google Colab.

## Architecture

| Component | Configuration |
| :--- | :--- |
| **Unique Parameters** | `25,698,816` (~25.7M, tied embeddings) |
| **Model Dimension (`d_model`)** | `512` |
| **Transformer Layers** | `8` (pre-norm residual blocks) |
| **Attention** | Grouped-Query Attention (`8` Q heads / `4` KV heads) via PyTorch SDPA / FlashAttention |
| **Positional Encoding** | Real-valued RoPE (`cos`/`sin`, `theta=10000.0`) |
| **Feed-Forward** | SwiGLU (`ffn_hidden=1408`, `bias=False`) |
| **Normalization** | RMSNorm (computed in FP32) |
| **Context Length** | `512` tokens |
| **Tokenizer** | Custom `4,096`-vocab Byte-Level BPE trained on TinyStories (`8.2%` of total params) |

## Colab GPU Auto-Configuration

The notebook automatically detects your assigned GPU and configures precision, batch size, compilation, and step count:

| GPU | Precision | Effective Batch | Steps | Tokens | Est. Runtime |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A100 (40GB/80GB)** | BF16 | 128 × 512 = 65,536 | 8,000 | ~524M | ~30–40 min |
| **L4 (24GB)** | BF16 | 128 × 512 = 65,536 | 6,000 | ~393M | ~75–95 min |
| **T4 (16GB)** | FP16 + GradScaler | 128 × 512 = 65,536 | 3,000 | ~196M | ~110–140 min |

## Quickstart

1. Click the **Open in Colab** badge above.
2. Select **Runtime → Change runtime type → A100 GPU** (or **L4 GPU** / **T4 GPU**).
3. Click **Runtime → Run all** and approve the Google Drive mount prompt.

All artifacts—tokenizer, pre-tokenized `uint16` memmap binaries (`train.bin`, `val.bin`), `latest_checkpoint.pt`, `best_checkpoint.pt`, `training_curves.png`, and `generated_samples.txt`—are saved automatically to `MyDrive/tinystories_llama_run1/` so disconnects never wipe your progress.

The final cell has `AUTO_DISCONNECT = True` enabled by default, which flushes Drive writes and calls `runtime.unassign()` as soon as training, plotting, and sampling complete so you don't burn idle compute units (set `AUTO_DISCONNECT = False` if you want to keep the session open for interactive prompting).

## Key Engineering Details

- **No black-box wrappers:** every module (`RMSNorm`, `RoPE`, `GQA`, `SwiGLU`, `TinyLlama`, weight initialization, cosine LR schedule, sampling) is written directly in PyTorch.
- **FP16 & `torch.compile` friendly:** real-valued RoPE avoids `view_as_complex`, and checkpoint helpers always unwrap `model._orig_mod` before saving or loading.
- **Fast data pipeline:** one-time `uint16` pre-tokenization cached to Google Drive and copied to Colab's local SSD for fast `np.memmap` reads with `pin_memory()` and `non_blocking=True`.
