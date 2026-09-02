# HANDOFF — Gemma-backboned MiniCPM-o experiment

Written 2026-08-20 for the next agent. Read this whole file before touching
anything. The user's goal: **a MiniCPM-o 4.5 variant whose Qwen3-8B backbone is
replaced by gemma-4-E4B**. The mechanical stitching is DONE and runs without
crashing; the semantic bridge is the remaining work, and the user has
authorized **training the adapter on open-source data** (LibriSpeech-style
corpora with transcripts) — that is the next step, scoped at the bottom.

> **2026-08-22 release addendum:** the training step described below is now
> implemented. The MLX direct-neural audio-input v1 default is
> `adapter_sparse_vox1375_k022_b000.npz`, SHA-256
> `8393460562cfd97f9d705aaccbc91171ea733e62fd1b876631c7d1cdd47ef250`.
> It reproduced 9.09% WER on the retained physical conversation with zero
> drops/duplicates and 11.59% on paced JFK. Read
> `MICROPHONE_ACCEPTANCE_20260822.md` and
> `MLX_AUDIO_INPUT_STATUS_20260821.md` for current evidence; the older
> “semantics not solved” and “next step” sections below are historical.

## Standing user directives (do not violate)

- Every production voice app is ONE self-contained file — no shared core/,
  duplicated code across apps is deliberate. Vendored `# ══ section:` blocks.
- Never silently drop heard audio; anything dropped is counted on screen.
- Default LLM everywhere is gemma-4-E4B (~5GB); 26B via `--llm 26b`. 32GB RAM.
- Only natively FULL-DUPLEX omni models matter for this track (audio+video in,
  speech out, model-decided listen/speak). Text-only releases are irrelevant.
- Keep `"Voice LLm production"/run_tests.sh` green (4 suites, currently green).

## Repo geography (recently renamed by the user — many docs predate this)

- `Voice LLm production/` — the cascade voice apps + tests + ab_test rig.
- `Omni Model/Minicpm 4.5o /` (NOTE: trailing space in dirname — always glob)
  — voice_omni.py, native/omni_shim.cpp + build.sh + libomni_shim.dylib,
  assets/ref_english.wav + question.wav.
- `Omni Model/Full Duplex/omni_duplex_gui.py` — PySide6 GUI, INPUT left /
  OUTPUT right. WORKING with the real model: `--selftest` made the model
  choose SPEAK ("Paris.", text + voice) on 2026-08-20 — first time ever.
  Real-time wall-clock pacing is REQUIRED for SPEAK; burst-feeding never works.
  `--check` = fast no-model sanity. `OMNI_LLM_GGUF` env var overrides the LLM.
- Engine: `~/GITHUB/llama.cpp-omni` (tc-mb fork, clean tree, no local edits).
  The shim compiles against its headers and links its build/bin dylibs.
- Models: `~/models/MiniCPM-o-4_5-gguf/` (LLM + audio/ + tts/ + vision/),
  hybrid experiment dir `~/models/gemma-omni-yolo/` (see below).

## What was done (chronological, with evidence)

1. **Dim mismatch identified**: Qwen3 backbone n_embd=4096, gemma-4-E4B
   n_embd=2560 (gguf metadata). Every cross-modal projector speaks 4096.
2. **Naive swap**: engine LOADS gemma4 arch fine, sizes its emb_cache off the
   LLM (log: `hidden=2560`), duplex spins forever, simplex "segfaulted" —
   **but the segfault was OUR bug**: ctypes calls without argtypes truncate
   the 64-bit ctx pointer (crash at `omni_c_stream_prefill + 32`,
   address 0xffffffff…). Fixed by binding argtypes for the full simplex
   surface — the GUI's `_load_shim` now binds them defensively too.
3. **Alignment maps fitted** (`fit_alignment.py`): ridge regression between
   the two models' token-embedding spaces over 16k space-prefixed dictionary
   words (subword rows averaged). Results: W_fwd (4096→2560) holdout cosine
   **0.68**, W_rev (2560→4096) **0.59**. Ridge shrinks norms 0.96→0.70; the
   1.37× rescale is surgery.py's CLI arg. Saved here: W_fwd.npy / W_rev.npy.
4. **GGUF surgery** (`surgery.py [scale]`): writes adapted copies into
   `~/models/gemma-omni-yolo/`:
   - audio: `audio_projector.linear2.{weight,bias}` composed with W_fwd —
     the APM now OUTPUTS 2560 (Gemma-shaped) directly.
   - tts: `projector_semantic/spk.linear1.weight` composed with W_rev
     (accept 2560). NOTE: engine's TTS loader has hardcoded expected shapes
     (omni.cpp ~1790-1900: `expected_shapes_pytorch` {768,4096}) and
     `projector_semantic_input_dim = 4096` (line 1937), and the standalone
     `tts/MiniCPM-o-4_5-projector-F16.gguf` loader hardcodes
     `ggml_new_tensor_2d(..., 4096, 768)` (line ~1472). The standalone
     projector gguf was NOT adapted. TTS is therefore still broken for the
     hybrid — engine patches needed (validation exists at lines 2181/2215 and
     will pass once loaders read dims from file). Audio-in and text-out do
     not need any engine patch.
5. **Key test** (`yolo_simplex.py`, run from `Omni Model/Full Duplex/`):
   ref prefill → question.wav prefill → decode → pop_text. Baseline with the
   real backbone answers "Paris." (from the GUI --selftest). Findings:
   - duplex-mode init forces LISTEN for the first 3 decodes
     ("force_listen 1/3") — use `duplex=False` (OmniNative now takes it).
   - Gemma GENERATES (22→238 chunks) but only **parrots the Qwen chat
     template** as literal text (`<|im_start|>user`, `<|tts_bos|>`, …loop).
     No semantic content. Scale 1.37 (run A): same. Gemma-native prompt via
     new shim export `omni_c_set_system_prompt` (run B): same — other
     template fragments are hardcoded deeper in the engine, and a linear map
     alone doesn't make Gemma understand speech embeddings.
6. **Shim additions** (all in `native/omni_shim.cpp`, rebuilt, backwards
   compatible): `omni_c_push_frame_av` (audio+image duplex frame),
   `omni_c_append_system_prompt` (insert before <|im_end|>),
   `omni_c_set_system_prompt` (full replace).

## Current verdict

Mechanics: SOLVED — hybrid loads, prefills, decodes, no crashes.
Semantics: NOT solved — cosine-0.68 linear remap is too lossy and the model
has never been trained to attend to audio embeds. **This is the training gap
the user has authorized closing with open data.**

## Next step: train the audio→Gemma adapter (user-approved)

Recipe (standard LLaVA-style stage-1 alignment, all local):
1. Precompute APM embeddings: load MiniCPM-o 4.5's audio tower from HF
   (`openbmb/MiniCPM-o-4_5`, ~20GB download, NOT gated) on MPS, run
   LibriSpeech clips through APM + audio_projector.linear1 (keep 1024-d or
   pre-linear2 4096-d — pick ONE and stay consistent with where the trained
   adapter will be spliced back by surgery.py). Cache to disk as .npy.
2. Data: LibriSpeech train-clean-100 (~6GB, no auth) — audio + transcripts
   ("premade tags" per the user). dev-clean (337MB) for eval.
3. Trainer: mlx_lm 0.31.3 is installed; torch 2.13 + MPS also available.
   Freeze everything except a projector (start linear 4096→2560, upgrade to
   2-layer MLP if loss plateaus). Objective: next-token CE on the transcript
   given [projected audio embeds] in Gemma's own chat template. Batch small,
   clips ≤10s. Gemma-E4B HF weights: check whether the repo is license-gated;
   if so the USER must accept terms / provide HF_TOKEN — flag it, don't stall.
4. Export: reshape trained projector into `audio_projector.linear2` via
   surgery.py's transform hook (replace the W_fwd composition with the
   trained weights), rerun `yolo_simplex.py`. Success = any English text
   about the question audio; "Paris." = jackpot.
5. Only then bother with TTS: patch the three hardcoded loader sites in
   omni.cpp (read dims from file — keeps the original model working), adapt
   the standalone projector gguf, and expect voice quality to be poor (the
   TTS head reads hidden states, which no linear map fixes — a second
   adapter training would be needed there).

Installed: torch 2.13 (MPS ok), transformers 5.14.1, mlx_lm 0.31.3,
soundfile. MISSING: `datasets` (pip install if wanted). Disk: 4.2TB free.

## Gotchas that cost hours — do not rediscover

- ctypes without argtypes = truncated pointers = fake "engine" segfaults.
- stdio buffering eats the tail of engine.log on crash; macOS crash reports
  (`~/Library/Logs/DiagnosticReports/python*.ips`) have the real stack.
- `.venv/bin/pip` has a broken shebang — use `.venv/bin/python -m pip`.
- The engine ships Chinese-default prompts (set_language("en") before any
  prefill) and the ref audio's language leaks into replies (ref_english.wav).
- n_ctx=0 → engine silently generates nothing. Always set it.
- Duplex needs wall-clock pacing or the model never SPEAKs. Confirmed both
  directions now.
- The dirname `Minicpm 4.5o ` ends with a space. Glob, don't hardcode.

## Continuation — trained adapter pilot (2026-08-20)

The stage-1 path is now implemented and verified end to end in
`train_audio_adapter.py`. It is a single self-contained CLI with `init`,
`convert`, `precompute`, `train`, and `probe` commands. It does not touch the
working MiniCPM app or the engine.

### Exact boundary and native equivalence

- The existing 660 MB F16 audio GGUF contains the exact APM and projector
  weights, so the rest of the 20 GB MiniCPM HF checkpoint is unnecessary.
- Cached features are
  `AvgPool5(ReLU(audio_projector.linear1(Whisper(audio))))`, shape `[T,4096]`
  at 10 Hz. Moving the affine linear2 after pooling is exact.
- The trainer mirrors Gemma/llama.cpp's multimodal quirks: raw external audio
  embeddings are not multiplied by sqrt(2560), and Gemma's per-layer side
  embeddings use pad token ID 0. Missing either detail trains against the
  wrong inference graph.
- `surgery.py --adapter CHECKPOINT.npz` now directly replaces linear2. The
  tensor read back from the written GGUF matched the checkpoint bit-for-bit
  (weight and bias, max error 0).

### Access, conversion, and installed dependencies

- `google/gemma-4-E4B-it`, `openbmb/MiniCPM-o-4_5`, and LibriSpeech were all
  accessible without a token. Gemma's 15 GB BF16 snapshot was already cached.
- `train_audio_adapter.py convert` created
  `~/models/gemma-4-E4B-it-4bit-mlx/` (3.9 GB, 4.501 effective bits/weight).
  The current HF Gemma file contains 54 redundant K/V tensors for layers
  24-41 even though its config shares those K/Vs. The command has a narrowly
  checked, runtime-only sanitizer: it must discard exactly 54, and edits
  neither MLX nor the source model. Text sanity: prompt asking for only Paris
  returned `Paris`.
- Added to `.venv`: datasets 5.0.1, pyarrow, torchcodec, Pillow, librosa and
  their dependencies. Continue invoking entry points through
  `.venv/bin/python`; several installed console-script shebangs still point at
  an old environment.

### Pilot evidence (not a final model)

- Cache: 32 train-clean-100 utterances (speakers 374 and 7800) and 8
  dev-clean/`validation` utterances (speaker 2277), clips <=10 seconds.
- Train: 40 shuffled batch-1 steps, linear 4096->2560 only, AdamW 2e-5;
  frozen 4-bit Gemma. The adapter moved 11.7% in relative weight norm.
- Eight-clip CE at the W_fwd initialization: **5.8686**.
- After the pilot: rolling train CE **0.7380**, eight-clip CE **1.1368**.
- Direct held-out greedy probes prove acoustic semantics were learned:
  - expected `HE WAS IN A FEVERED STATE OF MIND ...`; generated
    `WE WAS IN A FEVERED STATE OF MIND ...` before a repetition loop.
  - expected `MANY LITTLE WRINKLES GATHERED BETWEEN HIS EYES ...`; generated
    `WE NEED TO FIND QUICKLY GATHERED BEFORE WE SEE HIS EYE'S ...`.
- Checkpoint (exact weights used in the native test):
  `adapter_pilot_32x40.npz` in this directory. Runtime caches and intermediate
  checkpoints are under `~/models/gemma-audio-adapter/`.

### Native verdict after pilot splice

`yolo_simplex.py` loaded/prefilled/decoded without a crash. The old failure
was literal Qwen template parroting. With the pilot adapter it instead emitted
353 chunks of ordinary English beginning:

`Hello! I can help with your questions! I can help with your questions!...`

This clears the first semantic bar (English rather than template tokens) but
**does not clear the task**: it repeats a generic phrase, does not transcribe
the question, and does not answer `Paris`. Audio output remains zero because
the known TTS 4096 hardcoding is deliberately still unpatched.

The contrast with the accurate direct-MLX transcript probe means the next
problem is twofold: scale alignment data, then close the native prompt/template
mismatch. Do not interpret the native generic-English loop as proof that the
audio adapter itself learned nothing.

### Next run

The trainer now right-pads after the supervised answer to a fixed 224-token
sequence. This is causally inert and removed the worst shape-compilation
stalls: a five-step resumed check took 29 seconds instead of minutes. Resume
steps honor the checkpoint's `step` value (optimizer moments are intentionally
not serialized yet).

Recommended next milestone before another native splice: cache at least 1k
train-clean-100 examples across many speakers, train to 1k total steps, probe
several dev utterances, then splice only if held-out generations improve:

```bash
.venv/bin/python 'Omni Model/gemma-backbone/train_audio_adapter.py' \
  precompute --split train.100 --max-examples 1000 --shuffle-buffer 10000
.venv/bin/python 'Omni Model/gemma-backbone/train_audio_adapter.py' \
  precompute --split validation --max-examples 128
.venv/bin/python 'Omni Model/gemma-backbone/train_audio_adapter.py' train \
  --resume 'Omni Model/gemma-backbone/adapter_pilot_32x40.npz' \
  --max-steps 1000 --save-every 25
.venv/bin/python 'Omni Model/gemma-backbone/train_audio_adapter.py' probe \
  --adapter ~/models/gemma-audio-adapter/adapter_trained.npz --index 0
```

After this continuation, `Voice LLm production/run_tests.sh` again reported
**4 suites passed, 0 failed, 0 skipped**. The real MiniCPM-o demo was not
modified.

## Continuation — capability-gated backbone benchmark (2026-08-20)

`benchmark_backbones.py` now runs the original and hybrid in isolated
processes with identical reference/question WAVs. It covers forced-response
simplex and the real wall-clock-paced native duplex selftest, records raw JSON
and engine logs, and never treats missing/wrong speech as a speed win.

Corrected simplex result (the harness explicitly waits for the asynchronous
WAV writer's `generation_done.flag`): original answered
`The capital of France is Paris.`, produced 2.76 seconds of readable speech
across three WAV chunks, and decoded in 0.35 s. The hybrid decoded for 89.94 s,
repeated Qwen/omni control tokens (4-gram repetition 0.99), did not answer
Paris, and produced no WAV.

Native 15-frame duplex result: original made 12 LISTEN / 3 SPEAK decisions,
answered Paris, and had 250 ms median decision latency. Hybrid made 3 LISTEN /
11 SPEAK decisions, emitted corrupted `<unit>` text, failed Paris, and had
737 ms median decision latency.

An additional output-path gap was discovered: the hybrid model root has no
`token2wav-gguf` directory, so its vocoder assets are not currently shared.
Linking the original directory is required for a fair future speech test, but
will not solve the known hidden-state semantics or 2560-vs-4096 loader issue.

The concise interpretation, exact table, reproduction commands, future metric
suite, and links to both raw runs are in `BENCHMARK.md`.
