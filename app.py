"""Gradio web demo for TinyStories Llama-25.7M (ready for Hugging Face Spaces)."""

from __future__ import annotations

import os
import time

import gradio as gr
import torch

from generate import DEFAULT_REPO, generate_story, load_from_hub

MODEL_REPO = os.environ.get("MODEL_REPO", DEFAULT_REPO)
model, tokenizer, eos_id, device = load_from_hub(MODEL_REPO)


def run_generation(
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    seed: int,
):
    prompt = prompt.strip()
    if not prompt:
        return "Please enter a short story prompt.", ""

    if seed >= 0:
        torch.manual_seed(int(seed))

    t0 = time.perf_counter()
    story = generate_story(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        eos_id=eos_id,
        device=device,
        max_new_tokens=int(max_new_tokens),
        temperature=float(temperature),
        top_k=int(top_k),
        top_p=float(top_p),
    )
    dt = time.perf_counter() - t0
    out_tokens = len(tokenizer.encode(story).ids)
    stats = f"Generated {out_tokens} total tokens in {dt:.2f}s on {device.upper()} ({out_tokens / max(dt, 1e-6):.1f} tok/s)"
    return story, stats


EXAMPLES = [
    ["Once upon a time, a tiny blue robot found a", 220, 0.8, 50, 0.9, -1],
    ["One rainy morning, Emma discovered a secret door behind the", 220, 0.8, 50, 0.9, -1],
    ["Lily wanted to bake a birthday cake for her dog, so", 220, 0.8, 50, 0.9, -1],
    ["Deep in the quiet forest, a little owl heard a strange", 220, 0.8, 50, 0.9, -1],
]

with gr.Blocks(title="TinyStories Llama 25.7M — From Scratch") as demo:
    gr.Markdown(
        f"""# TinyStories Llama-25.7M (Pre-Trained From Scratch)

Interactive demo of a **25.7M-parameter Llama-style Transformer** (RMSNorm, RoPE, Grouped-Query Attention, SwiGLU, custom 4,096-vocab BPE tokenizer) trained completely from scratch in PyTorch on `roneneldan/TinyStories`.

- **Model weights:** [{MODEL_REPO}](https://huggingface.co/{MODEL_REPO}) (`val_loss = 1.3573`, `perplexity = 3.89`)
- **Source code & training notebook:** [markhristov/tinystories-llama](https://github.com/markhristov/tinystories-llama)
"""
    )

    with gr.Row():
        with gr.Column(scale=2):
            prompt_in = gr.Textbox(
                label="Story Prompt",
                value="Once upon a time, a tiny blue robot found a",
                lines=3,
                placeholder="Start a children's story...",
            )
            generate_btn = gr.Button("Generate Story", variant="primary")
            story_out = gr.Textbox(label="Generated Story", lines=10)
            stats_out = gr.Markdown()

        with gr.Column(scale=1):
            max_tokens_in = gr.Slider(32, 384, value=220, step=16, label="Max New Tokens")
            temp_in = gr.Slider(0.0, 1.5, value=0.8, step=0.05, label="Temperature (0 = greedy)")
            top_k_in = gr.Slider(0, 200, value=50, step=5, label="Top-K (0 = off)")
            top_p_in = gr.Slider(0.1, 1.0, value=0.9, step=0.05, label="Top-P (Nucleus)")
            seed_in = gr.Number(value=-1, precision=0, label="Seed (-1 = random)")

    gr.Examples(
        examples=EXAMPLES,
        inputs=[prompt_in, max_tokens_in, temp_in, top_k_in, top_p_in, seed_in],
        outputs=[story_out, stats_out],
        fn=run_generation,
    )

    generate_btn.click(
        fn=run_generation,
        inputs=[prompt_in, max_tokens_in, temp_in, top_k_in, top_p_in, seed_in],
        outputs=[story_out, stats_out],
    )

if __name__ == "__main__":
    demo.launch()
