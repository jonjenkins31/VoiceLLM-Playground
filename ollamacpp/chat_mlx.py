#!/usr/bin/env python3
"""CLI chat using mlx-lm (Apple Silicon MLX-accelerated inference).

Loads the model and runs a 1-token warm-up before the first prompt so the
first user message doesn't pay graph-compilation / KV-cache-alloc tax.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path


DEFAULT_MODEL = Path(
    "/Users/jonathanjenkins/.lmstudio/models/mlx-community/gemma-4-26b-a4b-4bit"
)
DEFAULT_SYSTEM_PROMPT = "You are a helpful, concise assistant."
EXIT_COMMANDS = {"/exit", "/quit", "exit", "quit", "q"}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Chat with an MLX model via mlx-lm.")
    p.add_argument(
        "-m",
        "--model-path",
        default=str(DEFAULT_MODEL),
        help="Local MLX model directory or HF repo id (e.g. mlx-community/...).",
    )
    p.add_argument("--system", default=DEFAULT_SYSTEM_PROMPT)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--no-stream", action="store_true")
    return p


def load_model(args: argparse.Namespace):
    from mlx_lm import load, generate

    candidate = Path(args.model_path).expanduser()
    model_id = str(candidate) if candidate.exists() else args.model_path

    print(f"[mlx-lm] Loading {model_id}...", flush=True)
    t0 = time.perf_counter()
    model, tokenizer = load(model_id)
    print(f"[mlx-lm] Loaded in {time.perf_counter() - t0:.1f}s. Warming up...", flush=True)

    # Gemma 4's tokenizer separates <eos> from <turn|>; mlx-lm only stops on
    # eos_token_id by default, so add the end-of-turn token too.
    eot = getattr(tokenizer, "eot_token", None)
    if eot and eot != tokenizer.eos_token:
        tokenizer.add_eos_token(eot)

    warm_prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "hi"}], add_generation_prompt=True, tokenize=False
    )
    t0 = time.perf_counter()
    generate(model, tokenizer, prompt=warm_prompt, max_tokens=1, verbose=False)
    print(f"[mlx-lm] Warm-up done in {time.perf_counter() - t0:.1f}s. Ready.\n", flush=True)
    return model, tokenizer


def render_prompt(tokenizer, messages: list[dict]) -> str:
    return tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False
    )


def make_sampler(temperature: float, top_p: float):
    try:
        from mlx_lm.sample_utils import make_sampler as _make
        return _make(temp=temperature, top_p=top_p)
    except Exception:
        return None


def run_chat(args: argparse.Namespace) -> int:
    from mlx_lm import generate, stream_generate

    model, tokenizer = load_model(args)
    sampler = make_sampler(args.temperature, args.top_p)
    messages = [{"role": "system", "content": args.system}]
    print("Type /exit to quit, /reset to clear history.")

    while True:
        try:
            user_text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            return 0

        if not user_text:
            continue
        if user_text.lower() in EXIT_COMMANDS:
            print("Goodbye.")
            return 0
        if user_text.lower() == "/reset":
            messages = [{"role": "system", "content": args.system}]
            print("History cleared.")
            continue

        messages.append({"role": "user", "content": user_text})
        prompt = render_prompt(tokenizer, messages)

        try:
            print("Assistant: ", end="", flush=True)
            gen_kwargs = {"max_tokens": args.max_tokens}
            if sampler is not None:
                gen_kwargs["sampler"] = sampler

            if args.no_stream:
                reply = generate(model, tokenizer, prompt=prompt, **gen_kwargs).strip()
                print(reply)
            else:
                parts: list[str] = []
                for resp in stream_generate(model, tokenizer, prompt=prompt, **gen_kwargs):
                    text = resp.text
                    if text:
                        print(text, end="", flush=True)
                        parts.append(text)
                print()
                reply = "".join(parts).strip()
        except Exception as exc:
            messages.pop()
            print(f"\nGeneration failed: {exc}", file=sys.stderr)
            return 1

        messages.append({"role": "assistant", "content": reply})


def main() -> int:
    return run_chat(build_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
