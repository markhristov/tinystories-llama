"""CLI inference script for TinyStories Llama-25.7M hosted on Hugging Face Hub."""

from __future__ import annotations

import argparse
from dataclasses import fields

import torch
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from model import ModelConfig, TinyLlama

DEFAULT_REPO = "markhristov/tinystories-llama-25m"


def load_from_hub(repo_id: str = DEFAULT_REPO, device: str | None = None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    weights_path = hf_hub_download(repo_id=repo_id, filename="best_model_weights.pt")
    tokenizer_path = hf_hub_download(repo_id=repo_id, filename="tokenizer.json")

    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    valid_keys = {f.name for f in fields(ModelConfig)}
    cfg_dict = {k: v for k, v in ckpt["config"].items() if k in valid_keys}
    cfg = ModelConfig(**cfg_dict)

    model = TinyLlama(cfg)
    model.load_state_dict(ckpt["model"])
    if device == "cpu":
        model = model.float()
    else:
        model = model.to(dtype=torch.bfloat16)
    model = model.to(device).eval()

    tokenizer = Tokenizer.from_file(tokenizer_path)
    eos_id = tokenizer.token_to_id("<|eos|>")
    return model, tokenizer, eos_id, device


@torch.no_grad()
def generate_story(
    model: TinyLlama,
    tokenizer: Tokenizer,
    prompt: str,
    eos_id: int | None,
    device: str,
    max_new_tokens: int = 220,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.9,
) -> str:
    ids = tokenizer.encode(prompt).ids
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(
        idx,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        eos_id=eos_id,
    )
    return tokenizer.decode(out[0].tolist(), skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser(description="Generate stories with TinyStories Llama-25.7M")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="Hugging Face model repo ID")
    parser.add_argument(
        "--prompt",
        default="Once upon a time, a tiny blue robot found a",
        help="Story opening prompt",
    )
    parser.add_argument("--max-tokens", type=int, default=220)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    model, tokenizer, eos_id, device = load_from_hub(args.repo)
    print(f"Loaded {args.repo} ({model.num_parameters():,} params) on {device}\n")
    story = generate_story(
        model,
        tokenizer,
        args.prompt,
        eos_id,
        device,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
    )
    print(story)


if __name__ == "__main__":
    main()
