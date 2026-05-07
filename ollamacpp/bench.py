#!/usr/bin/env python3
"""Benchmark across backends and formats.

Full 2x2 matrix (loaded sequentially; memory released between runs):
                    GGUF (llama.cpp)        MLX (mlx-lm)
  Gemma 3 12B       config 1                config 2
  Gemma 4 26B-A4B   config 3                config 4

Greedy decode (temp=0). Reports load, warm-up, TTFT, decode tok/s.
"""

from __future__ import annotations

import gc
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path

LMSTUDIO = Path("/Users/jonathanjenkins/.lmstudio/models")

GEMMA3_GGUF = LMSTUDIO / "lmstudio-community/gemma-3-12b-it-GGUF/gemma-3-12b-it-Q4_K_M.gguf"
GEMMA3_MLX  = LMSTUDIO / "mlx-community/gemma-3-12b-it-qat-4bit"
GEMMA4_GGUF = LMSTUDIO / "lmstudio-community/gemma-4-26B-A4B-it-GGUF/gemma-4-26B-A4B-it-Q4_K_M.gguf"
GEMMA4_MLX  = LMSTUDIO / "mlx-community/gemma-4-26b-a4b-4bit"

PROMPTS = [
    "What is 2 + 2? Answer with just the number.",
    "Explain quantum entanglement in one short paragraph.",
    "Write a Python function `running_median` that maintains the median of a "
    "stream of integers using two heaps. Include a 1-line docstring and one "
    "example call.",
]
MAX_TOKENS = 200


@dataclass
class RunStats:
    prompt: str
    ttft_s: float
    decode_s: float
    n_tokens: int

    @property
    def decode_tps(self) -> float:
        return (self.n_tokens - 1) / self.decode_s if self.decode_s > 0 and self.n_tokens > 1 else 0.0


@dataclass
class Result:
    label: str
    load_s: float = 0.0
    warm_s: float = 0.0
    runs: list[RunStats] = field(default_factory=list)

    @property
    def median_tps(self) -> float:
        tps = [r.decode_tps for r in self.runs if r.decode_tps > 0]
        return statistics.median(tps) if tps else 0.0

    @property
    def mean_tps(self) -> float:
        tps = [r.decode_tps for r in self.runs if r.decode_tps > 0]
        return statistics.mean(tps) if tps else 0.0

    @property
    def median_ttft_ms(self) -> float:
        return statistics.median(r.ttft_s for r in self.runs) * 1000

    @property
    def total_tokens(self) -> int:
        return sum(r.n_tokens for r in self.runs)


def section(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}", flush=True)


# ---------- llama.cpp ----------
def run_llamacpp(label: str, model_path: Path) -> Result:
    from llama_cpp import Llama

    section(f"{label}  |  {model_path.name}")
    res = Result(label=label)

    t0 = time.perf_counter()
    llm = Llama(model_path=str(model_path), n_ctx=8192, n_gpu_layers=-1, verbose=False)
    res.load_s = time.perf_counter() - t0
    print(f"load: {res.load_s:.2f}s")

    t0 = time.perf_counter()
    llm.create_chat_completion(
        messages=[{"role": "user", "content": "hi"}], max_tokens=1, temperature=0.0
    )
    res.warm_s = time.perf_counter() - t0
    print(f"warm-up: {res.warm_s:.2f}s")

    for prompt in PROMPTS:
        text_parts: list[str] = []
        first_t: float | None = None
        start = time.perf_counter()
        for chunk in llm.create_chat_completion(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=MAX_TOKENS, temperature=0.0, stream=True,
        ):
            delta = chunk["choices"][0].get("delta", {}).get("content", "")
            if delta:
                if first_t is None:
                    first_t = time.perf_counter()
                text_parts.append(delta)
        end = time.perf_counter()

        text = "".join(text_parts)
        n = len(llm.tokenize(text.encode("utf-8"), add_bos=False))
        ttft = (first_t - start) if first_t else 0.0
        decode = end - first_t if first_t else (end - start)
        rs = RunStats(prompt, ttft, decode, n)
        res.runs.append(rs)
        print(f"  prompt[{len(prompt):>3}c] toks={n:>3} ttft={ttft*1000:6.0f}ms tps={rs.decode_tps:5.1f}")

    del llm
    gc.collect()
    return res


# ---------- mlx-lm ----------
def run_mlx(label: str, model_path: Path) -> Result:
    from mlx_lm import load, generate, stream_generate
    try:
        from mlx_lm.sample_utils import make_sampler
        sampler = make_sampler(temp=0.0)
    except Exception:
        sampler = None

    section(f"{label}  |  {model_path.name}")
    res = Result(label=label)

    t0 = time.perf_counter()
    model, tokenizer = load(str(model_path))
    res.load_s = time.perf_counter() - t0
    print(f"load: {res.load_s:.2f}s")

    if not getattr(tokenizer, "chat_template", None):
        raise SystemExit(f"{model_path} tokenizer has no chat_template; patch it first.")

    # Some Gemma-family tokenizers separate eos_token (<eos>) from end-of-turn
    # (<turn|>). mlx-lm only stops on eos_token_id by default, so add eot too.
    eot = getattr(tokenizer, "eot_token", None)
    if eot and eot != tokenizer.eos_token:
        tokenizer.add_eos_token(eot)
        print(f"note: added stop token {eot!r}")

    warm = tokenizer.apply_chat_template(
        [{"role": "user", "content": "hi"}], add_generation_prompt=True, tokenize=False
    )
    t0 = time.perf_counter()
    generate(model, tokenizer, prompt=warm, max_tokens=1, verbose=False)
    res.warm_s = time.perf_counter() - t0
    print(f"warm-up: {res.warm_s:.2f}s")

    for prompt in PROMPTS:
        chat = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True, tokenize=False,
        )
        first_t: float | None = None
        n = 0
        gen_kwargs = {"max_tokens": MAX_TOKENS}
        if sampler is not None:
            gen_kwargs["sampler"] = sampler

        start = time.perf_counter()
        for _resp in stream_generate(model, tokenizer, prompt=chat, **gen_kwargs):
            if first_t is None:
                first_t = time.perf_counter()
            n += 1
        end = time.perf_counter()

        ttft = (first_t - start) if first_t else 0.0
        decode = end - first_t if first_t else (end - start)
        rs = RunStats(prompt, ttft, decode, n)
        res.runs.append(rs)
        print(f"  prompt[{len(prompt):>3}c] toks={n:>3} ttft={ttft*1000:6.0f}ms tps={rs.decode_tps:5.1f}")

    del model, tokenizer
    try:
        import mlx.core as mx
        mx.metal.clear_cache()
    except Exception:
        pass
    gc.collect()
    return res


# ---------- summary ----------
def print_summary(results: list[Result]) -> None:
    section("SUMMARY")
    h = ["config", "load", "warm", "TTFT", "median tps", "mean tps", "tokens"]
    print(f"{h[0]:<34}{h[1]:>8}{h[2]:>8}{h[3]:>10}{h[4]:>14}{h[5]:>13}{h[6]:>9}")
    print("-" * 96)
    for r in results:
        print(
            f"{r.label:<34}"
            f"{r.load_s:>7.2f}s"
            f"{r.warm_s:>7.2f}s"
            f"{r.median_ttft_ms:>7.0f}ms"
            f"{r.median_tps:>11.1f} t/s"
            f"{r.mean_tps:>10.1f} t/s"
            f"{r.total_tokens:>9}"
        )

    by_label = {r.label: r for r in results}
    g3_gguf = by_label.get("llama.cpp Gemma3-12B GGUF")
    g3_mlx  = by_label.get("mlx-lm    Gemma3-12B MLX")
    g4_gguf = by_label.get("llama.cpp Gemma4-26B-A4B GGUF")
    g4_mlx  = by_label.get("mlx-lm    Gemma4-26B-A4B MLX")

    def _format_pair(label: str, a: Result, b: Result, a_tag: str, b_tag: str) -> None:
        if not (a and b and a.median_tps and b.median_tps):
            return
        ratio = max(a.median_tps, b.median_tps) / min(a.median_tps, b.median_tps)
        winner = a_tag if a.median_tps > b.median_tps else b_tag
        print(f"\n{label}")
        print(f"  decode tps:  {a_tag} {a.median_tps:5.1f}  vs  {b_tag} {b.median_tps:5.1f}   → {winner} {ratio:.2f}× faster")
        print(f"  TTFT:        {a_tag} {a.median_ttft_ms:5.0f}ms vs {b_tag} {b.median_ttft_ms:5.0f}ms")
        print(f"  load:        {a_tag} {a.load_s:5.1f}s  vs  {b_tag} {b.load_s:5.1f}s")

    print("\n=== FORMAT comparison (same model, GGUF vs MLX) ===")
    _format_pair("Gemma 3 12B (dense):",      g3_gguf, g3_mlx,  "GGUF", "MLX ")
    _format_pair("Gemma 4 26B-A4B (MoE):",    g4_gguf, g4_mlx,  "GGUF", "MLX ")

    print("\n=== ARCHITECTURE comparison (same backend, dense vs MoE) ===")
    _format_pair("llama.cpp: Gemma3-12B vs Gemma4-26B-A4B:", g3_gguf, g4_gguf, "G3", "G4")
    _format_pair("mlx-lm:    Gemma3-12B vs Gemma4-26B-A4B:", g3_mlx,  g4_mlx,  "G3", "G4")


def main() -> int:
    results = [
        run_llamacpp("llama.cpp Gemma3-12B GGUF",      GEMMA3_GGUF),
        run_mlx     ("mlx-lm    Gemma3-12B MLX",       GEMMA3_MLX),
        run_llamacpp("llama.cpp Gemma4-26B-A4B GGUF",  GEMMA4_GGUF),
        run_mlx     ("mlx-lm    Gemma4-26B-A4B MLX",   GEMMA4_MLX),
    ]
    print_summary(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
