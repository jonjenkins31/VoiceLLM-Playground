# gemmaomni — THE MODEL FORGE (role clarified 2026-09-02)

Reviewed against v2: NOT superseded — different layer. This folder trains
and evaluates nodes (the 21 GB of checkpoints, the trained
stream-bargein-93h node at 3.136% WER / 81% barge F1, the training and
eval stacks); `../gemma omni v2` is the AGENT GRAPH that mounts them. The
one thing v2 does supersede is this folder's framework thesis (context in
the adapter, behind Whisper) — build no new app surface here. The
pipeline: forge trains a head → it clears its gate (v2 WHITEPAPER) → the
graph mounts it in place of a v0.


A Qwen-free omni audio model: stock Whisper encoder (frozen) → an adapter we
own and train → Gemma-4 E4B (frozen). MiniCPM-o is a conceptual reference
only — no Qwen or MiniCPM weights or code appear anywhere in this pipeline.

Everything the model needs lives in this folder.

## Layout

    core/               the model itself — adapter, causal streaming trunk,
                        perception heads, Gemma decode path, node registry
    nodes/              swappable encoder+adapter pairings (the live model)
    native_runtime/     vendored Gemma runtime; no sibling-repo dependency
    training/           precompute, distil, CE/KL training, head training,
                        data synthesis, augmentation, and the shell drivers
    eval/               benchmark suite, leakage audit, matched A/B, latency,
                        head metrics, lockbox builder, cross-model comparisons
    research/           experiments kept for the record, not on the live path
    docs/               GEMMAOMNI.md (the running record) and design notes
    tests/              run_selftests.sh — every GPU-free check
    artifacts/          past run outputs: json, logs, captured wavs
    checkpoints/        trained adapters (gitignored)
    gemmaomni_cache50/  encoded features (gitignored, large)
    benchmark_results/  our gate results (gitignored)

Run everything that does not need a GPU:

    bash tests/run_selftests.sh

## The live model

    python node_registry.py --all --verify

`stock-whisper-medium-stream-bargein-93h` is the default: 3.136% WER on
matched dev-clean, causal/streaming, self-voice-aware barge-in at 81.0% F1,
87x real-time. Its manifest records what it cannot yet do as well as what it
can.

## Why nodes

The encoder and adapter ship as ONE node. The adapter is trained against one
encoder's exact output width and distribution, so a whisper-medium adapter fed
large-v3 states is meaningless rather than merely worse. Swapping encoders
means swapping the whole perception node, and `nodes/README.md` explains the
guardrails that enforce it.

## Evaluating

    python leakage_audit.py                    # always runs first
    JAEGER_GPU_WINDOW=YES python benchmark_suite.py --node <id>

The audit drops any gate whose clips appear in our training pool; today that
is `trainother64` (51.8% overlap). Numbers on a leaked gate are false, not
merely optimistic, so they are never produced rather than footnoted.
