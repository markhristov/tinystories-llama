# TinyStories Llama From Scratch (~25.7M)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/markhristov/tinystories-llama/blob/main/TinyStories_Llama_From_Scratch.ipynb)

A clean, self-contained PyTorch implementation of a modern **Llama-style causal language model (~25.7M parameters)** trained from scratch on [`roneneldan/TinyStories`](https://huggingface.co/datasets/roneneldan/TinyStories) in Google Colab.

## Training Results (A100-SXM4-40GB)

| Metric | Result |
| :--- | :--- |
| **Hardware** | NVIDIA A100-SXM4-40GB (`PyTorch 2.14.1`, `bfloat16`, `torch.compile`) |
| **Total Tokens Seen** | `524.3M` (`8,000` steps × `65,536` tokens/step, ~20 tokens/param) |
| **Throughput** | **`638.5k` tokens/sec** |
| **Training Time** | **`16.5` minutes** |
| **Final Train Loss** | `1.3205` |
| **Best Validation Loss** | **`1.3386`** (down from `8.47` initial random loss) |
| **Best Validation Perplexity** | **`3.81`** |

![Training Curves](assets/training_curves.png)

### Sample Generations (From Scratch, Step 8,000)

> **Prompt:** *"Once upon a time, a tiny blue robot found a"*
>
> Once upon a time, a tiny blue robot found a box. The robot wanted to see what was inside the box. The robot said to the box, "Do you want to play with me?" The box said, "Yes, let's play!" They played with the box all day long. But then, the robot started to complain. "I am tired. I want to sleep." The box said, "Please sleep, little robot. You are tired too." The robot was sad. But then, the robot had an idea. It said, "Okay, you can sleep in the box. But be careful." The robot closed its eyes and fell asleep. The box was happy to see the robot resting.

> **Prompt:** *"One rainy morning, Emma discovered a secret door behind the"*
>
> One rainy morning, Emma discovered a secret door behind the house. She couldn't open it, but she wanted to find out what was behind the door. Emma asked her mom to open the door, but her mom said no. Emma was so sad. Then one day, Emma decided to find out what was behind the door. She walked and walked, until she came across a door that looked very open. She slowly opened the door and found a surprise. Emma was very excited. The surprise was a big, shiny slide. Emma was so happy that she jumped up and down. She laughed and played for hours, sliding down and having lots of fun.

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
| **A100 (40GB/80GB)** | BF16 | 128 × 512 = 65,536 | 8,000 | ~524M | ~16–20 min |
| **L4 (24GB)** | BF16 | 128 × 512 = 65,536 | 6,000 | ~393M | ~65–85 min |
| **T4 (16GB)** | FP16 + GradScaler | 128 × 512 = 65,536 | 3,000 | ~196M | ~110–140 min |

## Quickstart (Zero Google Drive Permissions + Hugging Face Hub Export)

1. *(Optional, to keep trained weights)* Create a **Write** token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) and add it in Colab's **Secrets** sidebar (🔑 icon) as `HF_TOKEN` with **Notebook access** enabled. Update `HF_REPO_ID` in Section 9 to your Hugging Face username if needed.
2. Click the **Open in Colab** badge above and select **Runtime → Change runtime type → A100 GPU**.
3. Click **Runtime → Run all**.

Everything runs on Colab's local SSD (`/content/tinystories_llama_run1/`) with no Google Drive permissions required. At the end, Section 9 uploads compact `bfloat16` weights (`best_model_weights.pt`, ~51 MB), `tokenizer.json`, `config.json`, `training_curves.png`, `generated_samples.txt`, and an auto-generated model card to Hugging Face Hub in ~2 seconds, then calls `runtime.unassign()` (`AUTO_DISCONNECT = True`) to stop burning compute units. If the Hub upload fails (e.g., missing token), auto-disconnect is automatically skipped so your trained weights are preserved.

## Key Engineering Details

- **No black-box wrappers:** every module (`RMSNorm`, `RoPE`, `GQA`, `SwiGLU`, `TinyLlama`, weight initialization, cosine LR schedule, sampling) is written directly in PyTorch.
- **FP16/BF16 & `torch.compile` friendly:** real-valued RoPE avoids `view_as_complex`, and checkpoint helpers always unwrap `model._orig_mod` before saving or loading.
- **Fast data pipeline:** one-time `uint16` pre-tokenization on Colab's local SSD (`484.4M` train tokens, `4.9M` val tokens) for fast `np.memmap` reads with `pin_memory()` and `non_blocking=True`.
