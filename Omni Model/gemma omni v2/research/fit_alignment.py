"""Fit linear maps between Qwen3-4096 and Gemma-2560 token-embedding spaces.

Pairs = the same (space-prefixed) English words embedded by both models'
token tables (subword rows averaged). Ridge both directions:
    W_fwd: qwen(4096) -> gemma(2560)   for the audio projector
    W_rev: gemma(2560) -> qwen(4096)   for the TTS hidden-state consumers
"""
import numpy as np
from pathlib import Path
from gguf import GGUFReader
from gguf.quants import dequantize

SCRATCH = Path(__file__).parent
QWEN = Path.home() / "models/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-Q8_0.gguf"
GEMMA = Path.home() / ".lmstudio/models/lmstudio-community/gemma-4-E4B-it-GGUF/gemma-4-E4B-it-Q4_K_M.gguf"


def token_table(path):
    r = GGUFReader(str(path))
    for t in r.tensors:
        if t.name == "token_embd.weight":
            return dequantize(t.data, t.tensor_type).astype(np.float32)
    raise SystemExit(f"token_embd.weight not found in {path}")


def words():
    seen = []
    for w in Path("/usr/share/dict/words").read_text().split("\n"):
        w = w.strip()
        if 2 <= len(w) <= 9 and w.islower() and w.isalpha():
            seen.append(w)
    rng = np.random.default_rng(0)
    rng.shuffle(seen)
    return seen[:16000]


def main():
    from llama_cpp import Llama
    print("loading vocabs…", flush=True)
    lq = Llama(model_path=str(QWEN), vocab_only=True, verbose=False)
    lg = Llama(model_path=str(GEMMA), vocab_only=True, verbose=False)
    print("dequantizing embedding tables…", flush=True)
    eq = token_table(QWEN)          # (vocab_q, 4096)
    eg = token_table(GEMMA)         # (vocab_g, 2560)
    print(f"  qwen {eq.shape}  gemma {eg.shape}", flush=True)

    X, Y = [], []
    for w in words():
        b = f" {w}".encode()
        tq = lq.tokenize(b, add_bos=False, special=False)
        tg = lg.tokenize(b, add_bos=False, special=False)
        if not tq or not tg:
            continue
        X.append(eq[tq].mean(axis=0))
        Y.append(eg[tg].mean(axis=0))
    X = np.stack(X)
    Y = np.stack(Y)
    n = X.shape[0]
    print(f"{n} word pairs", flush=True)
    idx = np.random.default_rng(1).permutation(n)
    tr, te = idx[: int(n * 0.9)], idx[int(n * 0.9):]

    def ridge(A, B, lam):
        d = A.shape[1]
        return np.linalg.solve(A.T @ A + lam * np.eye(d, dtype=np.float64),
                               A.T @ B).astype(np.float32)

    def cos(A, B):
        num = (A * B).sum(1)
        den = np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1) + 1e-9
        return float((num / den).mean())

    best = None
    for lam in (1e-2, 1e-1, 1.0, 10.0):
        W = ridge(X[tr].astype(np.float64), Y[tr].astype(np.float64), lam)
        c = cos(X[te] @ W, Y[te])
        print(f"  fwd lam={lam:<6} holdout cosine {c:.4f}", flush=True)
        if best is None or c > best[1]:
            best = (W, c, lam)
    W_fwd = best[0]
    print(f"fwd: lam={best[2]} cosine {best[1]:.4f}")

    best = None
    for lam in (1e-2, 1e-1, 1.0, 10.0):
        W = ridge(Y[tr].astype(np.float64), X[tr].astype(np.float64), lam)
        c = cos(Y[te] @ W, X[te])
        print(f"  rev lam={lam:<6} holdout cosine {c:.4f}", flush=True)
        if best is None or c > best[1]:
            best = (W, c, lam)
    W_rev = best[0]
    print(f"rev: lam={best[2]} cosine {best[1]:.4f}")

    # sanity: norms of mapped vectors should sit near the target space's norms
    print(f"norm check: gemma raw {np.linalg.norm(Y[te], axis=1).mean():.2f}  "
          f"mapped {np.linalg.norm(X[te] @ W_fwd, axis=1).mean():.2f}")
    np.save(SCRATCH / "W_fwd.npy", W_fwd)
    np.save(SCRATCH / "W_rev.npy", W_rev)
    print("saved W_fwd.npy (4096->2560), W_rev.npy (2560->4096)")


if __name__ == "__main__":
    main()
