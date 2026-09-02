# GemmaOmni audio input — the owned Jaeger lineage

Two audio-input tracks exist on purpose. This document says what each one is,
why both are alive, and how to run them.

## The tracks

| | BRIDGE (current accuracy leader) | GEMMAOMNI (the owned lineage) |
|---|---|---|
| encoder | MiniCPM-tuned Whisper-medium (from their audio GGUF) | **stock `openai/whisper-medium` encoder**, MIT weights |
| pre-projector | MiniCPM's `linear1` + ReLU + AvgPool5 | none — stride-4 mean pool of raw encoder states |
| adapter | affine 4096→2560, initialised from a Qwen→Gemma ridge map | **fresh** LN(1024) → 2048 GELU → 2560, He-init, ours |
| LLM | Gemma-4 E4B (MLX, frozen) | same |
| Qwen ancestry | yes — inherited through the tuned encoder + projector init | **none** |
| runtime | `mlx_audio_streaming.py` | `gemmaomni_adapter.py` |
| trainer | `train_audio_adapter.py` | `gemmaomni_train.py` |
| adapters | `~/models/gemma-audio-adapter/` | `~/models/jaeger-cleanroom/` |

Both share **everything else**: `EndpointedSession` (Silero VAD, pre-roll,
turn sealing), the ECAPA speaker pipeline, the immutable commit ledger, the
decode path (chat template, reasoning-channel suppression, loop blockers).
`CleanroomTranscriber` subclasses the bridge transcriber and swaps *only* the
front end and adapter — so any comparison measures the seam, nothing else.

## Why GemmaOmni is built this way

MiniCPM is a **conceptual reference, not a parts donor**. They pair a Whisper
encoder with Qwen; we pair one with Gemma. Carrying their Qwen-aligned weights
means carrying a bias toward a representation space we do not use, and it
leaves the seam only half-ours. A fresh adapter trained directly against frozen
Gemma is the module we can extend with speaker, delivery, turn-state and
emotion supervision later — the whole point of owning the junction.

Non-Qwen donors stay: Whisper (MIT), ECAPA/VoxCeleb (speaker), Silero (VAD).
The rule was never "no donors" — it is "no competitor lineage, every seam ours
and trainable."

## Rules the GemmaOmni track must not break

- no MiniCPM encoder/projector weights, no `linear1`, no `linear2`
- no Qwen→Gemma ridge maps, no Qwen templates or control tokens
- no MiniCPM feature caches
- no Whisper **text decoder** anywhere in the path
- **no transcript handoff at inference** — transcript labels supervise training
  only; they never enter Gemma's context at runtime
- fair comparisons run the Gemma-native tower with `transcript_hint=None`

## Running it

```bash
PY=../../.venv/bin/python

# plumbing check (untrained adapter -> gibberish is EXPECTED; shapes are the test)
$PY gemmaomni_adapter.py --smoke

# cache stock-encoder features (add --save-audio for an eval set)
$PY gemmaomni_train.py precompute --split train.100 --limit 2000
$PY gemmaomni_train.py precompute --split validation --limit 200 --save-audio

# train (only the adapter learns; Gemma and Whisper stay frozen)
$PY gemmaomni_train.py train --split train.100 --steps 5000 \
    --checkpoint-every 1000 --save adapter_cleanroom_v2.npz

# held-out WER through the FULL runtime path
$PY gemmaomni_train.py eval --limit 100 \
    --adapter ~/models/jaeger-cleanroom/adapter_cleanroom_v2.npz

# head-to-head on identical audio, same referee
$PY compare_tracks.py --audio live_room_eval_X.wav \
    --cleanroom-adapter ~/models/jaeger-cleanroom/adapter_cleanroom_v2.npz
```

## Promotion policy

The GemmaOmni track does **not** replace the bridge on transcription WER
alone. WER is the cheap diagnostic during the curriculum stage; the promotion
metric is free-running answer quality on held-out spoken questions, with the
transcript hint OFF for every candidate. Until then:

- production default: unchanged (bridge, `adapter_trained_1k.npz`)
- live control: Gemma's native audio tower (`jaeger_agent_omni`)
- external benchmark: MiniCPM-o (never a candidate architecture)

## Results log

| checkpoint | data | steps | train loss | held-out WER | live capture WER |
|---|---|---|---|---|---|
| fresh (untrained) | — | 0 | 5.40 | — | nonsense (expected) |
| smoke | 24 clips | 40 | 5.30 → 3.52 | — | — |
| v1 | 400 clips (1.45h) | 1500 | 5.40 → 3.44 | pending | **131.18%** — fluent but unrelated |

**v1 diagnosis (measured, not guessed).** The failure mode is hallucination:
Gemma emits fluent LibriSpeech-style audiobook prose with no relation to the
audio. Two checks proved the wiring is sound and the cause is data scale:

* *scale check* — fresh adapter output RMS 0.027 (post `/sqrt(2560)`) vs
  Gemma's token embeddings 0.024: near-perfect match; v1 sits at 0.064, 2.7x
  hot but harmless. Magnitude is NOT the problem.
* *influence check* — the fresh adapter makes Gemma answer "I don't understand,
  this looks like a sequence of symbols"; v1 makes it produce audiobook prose.
  Different audio -> different behaviour, so the embeddings genuinely reach and
  condition the model. It has learned the DOMAIN, not yet the CONTENT.

Context for why that is expected: v1 saw 1.45 hours from random init; the
bridge adapter had 46 hours **and** a warm start from an already-aligned
projector. This is a compute/data climb, not a bug.

Bridge reference on the same live capture: **16.67%** (promoted adapter),
**13.98%** (sparse candidate). Gemma native tower: **15.05%**. MiniCPM matched
short turns: **4.65%** — the same-encoder ceiling worth chasing.

## The probe (pre-Gemma check) — use it before trusting any WER

`gemmaomni_train.py probe` scores every audio frame against Gemma's whole
vocabulary (the same `as_linear` dot product the output head uses) and reports:

* **content recall@k** — share of the TRUE transcript's tokens that appear in
  some frame's top-k. Rising = learning content.
* **frame diversity** — share of frames whose nearest token is distinct. A low
  number means mode collapse: many frames landing on the same junk token.
* **nearest-token strip** — the frames decoded greedily, i.e. what the audio
  "looks like" in Gemma's vocabulary.

It caught what WER could not distinguish. v1 looked like ordinary
under-training (131% WER, fluent-but-unrelated); the probe showed training was
actively **degrading** the seam:

| adapter | content recall@10 | frame diversity |
|---|---|---|
| fresh (pool-then-project) | 2.4% | 85.5% |
| v1, 1500 steps | **0.8%** | **45.2%** |

Frames collapsed onto repeated junk (`()){` …). That is the degenerate
minimum: emitting uninformative vectors lets Gemma's language prior carry the
CE loss down, so the audio is ignored. More steps would have deepened it.

Two fixes followed, both now in the code:

1. **project-then-pool** (`gemmaomni_adapter.py`) — LN -> Linear 2048 -> GELU
   -> avgpool/4 -> Linear 2560. Averaging raw encoder states over 80 ms blurs
   phonemes; projecting first lets the network choose what survives.
2. **warmup + cosine decay + grad clipping** (`gemmaomni_train.py --warmup
   --clip`) — v1 ran a flat LR from step 1 and inflated its output RMS
   1.35 -> 3.24 on the way into the collapse.

`--probe-every N` runs the recall check during training, so a collapse is
visible within minutes instead of after a full campaign.

## CPU PREP ROUND (2026-08-22, after the handoff)

The data blocker is solved and the next GPU window is a single command:

    bash next_gpu_session.sh                    # 3000 steps on dev-clean
    STEPS=8000 SPLIT=train100 bash next_gpu_session.sh

Done on CPU/network only (GPU untouched):

* **Local corpus.** LibriSpeech now lives at `~/datasets/librispeech/`,
  pulled straight from openslr.org — no HF, no rate limits, reusable forever.
  `www.openslr.org` served at ~1.5 MB/s; `us.openslr.org` was dead and
  `openslr.elda.org` was 5x slower, so prefer www.
* **Local precompute path**: `precompute --local <dir> --device cpu` walks an
  extracted LibriSpeech tree (`*.trans.txt` + `.flac`), and records the
  **speaker id** from the path — free supervision for later speaker
  conditioning. Ran at ~4 clips/s on CPU.
* **Collapse guard**: `--abort-below` stops training when content recall falls
  under a fraction of its first probe reading, saving a repeat of v1's 1500
  wasted steps. Aborts write `*.collapsed.npz` for inspection.
* **Shape + scale validation** (no Gemma load, memory-safe):
  all clips pool exactly T/4, the sub-pool-window guard returns 1 frame, and
  the new architecture's output RMS is **0.0240 vs Gemma's 0.0239** — a near
  exact scale match at init, better than the old 0.0268.

### Curriculum: short clips first (new, evidence-based)

train-clean-100 measured (600-clip sample): mean 12.9 s, **median 14.2 s**,
~10% at or under 7 s. That length profile is part of why v1 collapsed — in a
14 s utterance Gemma's language prior can carry the loss down on its own, so
there is little gradient pressure to use the audio. A 3-5 s utterance carries
too few words to guess, making the audio the only route to a lower loss.

`next_gpu_session.sh` therefore trains in two stages: **2a** on clips <=7 s at
lr 1e-4, then **2b** on everything at lr 7e-5 resuming from 2a. The short-clip
pool is topped up by a dedicated pass (`precompute --max-seconds 7`) so the
warm-up has thousands of clips rather than the ~10% a proportional sample
would give.

### Caches ready for the next GPU window

| split | clips | hours | speakers | median | <=7 s pool |
|---|---:|---:|---:|---:|---:|
| `devclean` (eval + probe) | 2,688 | 5.26 | 40 | 5.9 s | 1,608 |
| `train100` (training) | 11,917 | 37.12 | 247 | 13.2 s | 3,203 |

**37 hours vs v1's 1.45** — a 25x increase, with 3,203 short clips for the
curriculum warm-up and 247 speakers of variety. Built entirely on CPU while
the GPU was in use elsewhere. Licence for both: CC BY 4.0, recorded per row.

See `DATA.md` for the corpus inventory, the licence rule that governs which
material may train a shipped adapter, and why augmentation outranked another
read-speech corpus.

## STATE AT HANDOFF (2026-08-22)

Nothing is running. The bridge track and all production defaults are
**unchanged and verified working** (bridge re-tested after the runtime edit
below: perfect transcript on question.wav).

GemmaOmni status:

* architecture **v2 is written but never trained** — project-then-pool +
  warmup/cosine/clip landed after the v1 collapse was diagnosed. The only
  trained checkpoints on disk (`adapter_cleanroom_v1*.npz`) belong to the OLD
  pool-then-project architecture and are **collapsed — do not resume from
  them**. Start fresh.
* caches: `cleanroom_cache/` (685 MB) is the OLD pooled 12.5 Hz format, now
  obsolete. `gemmaomni_cache50/` (66 MB) is the current 50 Hz unpooled format
  and holds **validation only, 100 clips with audio** — enough to probe and
  eval, not to train.
* **blocker: no training audio.** Every corpus was streamed from HF, never
  downloaded (16 KB of metadata cached). HF began stalling mid-session
  (0% CPU, waiting on network — unauthenticated rate limiting). Two ways
  forward: set `HF_TOKEN`, or pull LibriSpeech straight from openslr.org
  (`https://www.openslr.org/resources/12/` — dev-clean 337 MB ≈ 5.4 h,
  train-clean-100 6.3 GB ≈ 100 h) and add a local-directory precompute path.
  A direct-download speed test from this machine returned 0 B/s on the first
  mirror, so try `us.openslr.org` / a mirror before assuming the approach is
  bad.

One runtime edit touched the shared bridge file: `transcribe()` now derives the
audio placeholder count from `adapter(...).shape[0]` instead of
`len(features)`, because the GemmaOmni adapter changes length by pooling.
Behaviour is identical for the bridge's 1:1 affine, and it was regression
tested.

## Fallback if CE collapses again: distil Gemma's own tower

Two independent efforts have now measured plain Gemma-CE from a random adapter
collapsing (131% WER here, 117% in the parallel repo). If the short-clip
curriculum does not escape it, `gemmaomni_distill.py` is the prepared answer:

    teacher   audio -> Gemma audio_tower -> embed_audio -> (T, 2560)
    student   audio -> stock Whisper enc -> our adapter  -> (T, 2560)
    loss      MSE + cosine

The teacher is **Gemma's own audio tower** — Google weights, already aligned to
Gemma's embedding space, so the GemmaOmni stays intact. The parallel repo
distilled from a MiniCPM-tuned path instead, which works but inherits MiniCPM's
representation geometry.

Strategic payoff: the native tower is sealed — no speaker, emotion or turn-end
head can be attached to it. An owned adapter that reproduces its output gives
an equivalent seam that IS extensible, which is the whole reason the owned
track exists.

Run `--probe-rate` first: the student pools a 50 Hz encoder by `POOL`, the
teacher subsamples mel by 4, and distillation needs matching sequence lengths.
The probe reports the POOL that lines them up rather than trusting arithmetic.

**Borrowed correction:** the parallel repo found a checkpoint selected by
nearest-token recall still scored 106% WER — soft audio prompts need not sit on
vocabulary rows. The collapse guard here was therefore rekeyed to **frame
diversity** (the unambiguous pathology); recall now only warns.

## Distillation run log (2026-08-23)

**CE curriculum: abandoned at step 300, on evidence.** The step-200 probe read
0.00% content recall / 20.4% frame diversity (healthy distilled runs elsewhere
sit at 48-60%, collapsed at 5-8%). Combined with two independent measurements
of CE-from-random collapsing (131% here, 117% in the parallel repo), the
objective — not the architecture — is the problem. The short-clip curriculum
weakens the language prior's advantage but does not remove it.

**Corrections adopted from the parallel effort's receipts:**

* loss `smooth_l1 + 0.1*cosine`, not MSE — MSE lets high-activation dimensions
  dominate the gradient
* constant LR 1e-4, weight decay 0.0, no annealing — their best Qwen-free
  stock-Whisper checkpoint was found by sweeping a non-monotonic curve
  (1500 -> 106%, 3000 -> 22.4%, 4500 -> **16.34%**, 5000 -> 17.9%)
* their CE LR was 2e-5; mine was 1e-4, i.e. 5x too high for that objective
* frame diversity is the collapse gate, recall is anti-correlated with quality

**POOL was wrong and measurement caught it.** `--probe-rate` showed Gemma's own
tower emits **25 Hz** (147 frames for 5.86 s) while the adapter pooled to
12.5 Hz — a 2x sequence mismatch that would have trained on half-aligned
frames. POOL is now 2, confirmed across three clips (1.99 / 1.99 / 2.00).

**Leakage caught before it could flatter a result.** The first distillation ran
on `devclean`, which is also the eval split, because only that split had audio
paths recorded. Audio paths for `train100` have been backfilled from disk
(11,917 clips / 37.1 h, zero missing), so the real run trains on `train100` and
evaluates on `devclean`. The devclean run is retained only as a pipeline
validation and to settle the scale convention.

**Open question the sweep answers:** the runtime divides adapter output by
sqrt(2560) because a CE-trained adapter emits unscaled vectors, but a distilled
adapter regresses onto targets that already carry the correct scale. Same
distinction the parallel repo records as `output_mode: unit_norm_scaled` vs
`raw`. `sweep_checkpoints.py --scale both` measures it.

### Capacity note for the next iteration

If distillation loss plateaus, adapter width is a candidate. Ours is
LN(1024) -> 2048 -> GELU -> 2560, about **7.3M** trainable parameters. The
parallel effort's projector is Linear(1024,4096) -> ReLU -> Linear(4096,2560),
about **14.7M** — twice the parameters and a hidden layer twice as wide. They
also use ReLU rather than GELU and no LayerNorm inside the projector (relying
on Whisper's own `ln_post` ahead of it). Widening is a cheap A/B once the
current geometry is measured.

## Why an adapter needs training at all

A fair question: Whisper already recognises speech, so why is any of this hard?

**The information arrives intact; the encoding is the barrier.** Proof from our
own numbers: the *same* Whisper encoder features give ~9% WER through MiniCPM's
trained projector and ~89% through our undertrained adapter. Same audio, same
encoder, same Gemma. The only variable is the translator, so the content is
demonstrably present in those vectors.

What the encoder emits is not text and not phonemes — it is 1024 numbers per
20 ms frame in a coordinate system that exists only because it made Whisper's
own *decoder* work. Gemma reads a different space (2560 dims, organised for
lexical/semantic prediction). Two networks trained independently hold the same
facts in private, mutually unreadable encodings, and no analytic formula maps
one to the other: the correspondence can only be fitted from examples.

The job is also harder than a change of coordinates. Whisper states are
**acoustic** ("this sound is happening now"); Gemma embeddings are **lexical**
("this is the token 'capital'"). The adapter must therefore perform part of the
recognition itself, which is why a linear map was insufficient and why width
may matter.

**The error pattern confirms mistranslation rather than loss:**
capital→cathedral, apostle→apostrophe, Quilter→Porter, middle→underworld.
Phonetic neighbours mean the acoustic detail is present and the mapping to word
identity is still fuzzy. Lost information looks different — the collapsed CE
run emitted unrelated prose ("AND SO THE MATTER WAS RESOLVED..."). Cosine 0.66
is the same fact as a number: two thirds of the way to the teacher's direction,
one third mistranslation.

Whisper's decoder does better because it was co-trained with that encoder over
680k hours. Gemma's native tower works because Google did this same job at
scale with an encoder co-designed for Gemma's space. Our adapter has had ~10
hours and 15k steps.

The one genuine information loss is pooling 50 Hz -> 25 Hz. That is why the
projection happens *before* the average, so the network chooses what survives
rather than blurring raw acoustics across an 80 ms window.

This is also the cleanest argument for distillation over cross-entropy: "produce
the right words" lets the language model cheat while the adapter flounders;
"produce these exact vectors" is a well-posed regression with a correct answer
to aim at.

## Findings from the first distillation session

**It transcribes.** Stock Whisper -> our adapter -> Gemma, no MiniCPM or Qwen
anywhere:

    model : "Mr. Porter is the apostrophe of the underworld classes,
             and I would like to comment his gospel."
    truth : "MISTER QUILTER IS THE APOSTLE OF THE MIDDLE CLASSES
             AND WE ARE GLAD TO WELCOME HIS GOSPEL"

Phonetic tracking word by word — the signature of a working seam with an
imprecise mapping, not of a hallucinating one.

**A prompt was worth 3.7x more than any weight change so far.** The runtime's
default user turn is the bare audio marker, i.e. no task at all. A CE-trained
adapter bakes "transcribe" into its weights; a distilled adapter only matches
embeddings and must be told. Adding one instruction line moved held-out WER
**332% -> 89.4%**, because without it the model prefixes commentary ("The
correct version of the sentence is:...") while the transcript underneath is
fine. A WER-only workflow would have blamed the adapter and retrained.

**Temporal alignment verified, not assumed.** Lag scan of cosine(student[i],
teacher[i+lag]) peaks cleanly at lag 0 (0.664) and falls off symmetrically
(0.598 at -1, 0.627 at +1, ~0.36 by +/-4). A frame offset would have capped
cosine while looking exactly like "needs more training" — now ruled out.

**The magnitude gap is real but minor.** Student norm 76.7 vs teacher 116.6.
Testing inference-time gains: 1.0x -> 92.6%, 2.0x -> 90.6% WER. Directionally
right, small. Direction error dominates, which is why capacity is the next
lever rather than scaling.

**Distillation needs no transcripts — this is the big practical unlock.** The
target is the teacher's vectors, so `row["text"]` is never read. Any audio is
therefore valid training data, at any volume, and this does not breach the
"human labels beat volume" rule because there are no labels involved at all.
`precompute --no-transcript --local <any audio dir>` walks arbitrary audio.
That is how training data gets matched to the failure domain: conversational
room audio, where we measure 16.67% WER against 7.94% on clean read speech.

## HANDOFF — end of GPU round, 2026-08-23

**Distillation is the working approach. Cross-entropy from random init is not,
and that is now measured twice independently** (131% WER here, 117% in the
parallel repo). Do not restart a CE run without a new argument.

Trained this round, on `train100` (4,824 clips <=12 s), eval on `devclean`
(disjoint):

    adapter_distill_t100.npz        15,000 steps, loss 1.72 -> 0.88
      probe@1500  recall 14.1%  diversity 28.2%
      probe@15000 recall 18.1%  diversity 38.8%     (both climbing throughout)
    adapter_distill_v1.npz          6,000 steps on devclean — LEAKY, keep only
                                    as a pipeline reference, not a result

Held-out WER by checkpoint (devclean, 16 clips / 323 words, instructed
prompt, divided scale):

| step | 2,500 | 5,000 | 7,500 | 10,000 | 12,500 | **15,000** |
|---|---|---|---|---|---|---|
| WER | 84.5% | 85.5% | 70.3% | 71.5% | 67.8% | **62.5%** |

**The best checkpoint is the LAST one and the curve is still descending.**
This run did not converge — it ended because the GPU window did. The parallel
effort's curve was non-monotonic (their 4,500 beat their 6,000), so sweeping
remains correct practice, but for THIS trajectory the clear read is: train
longer. Local bumps at 5k and 10k are noise on a downward trend, not a plateau.

### Settled this round (do not re-litigate)

* **Scale convention: divided.** Adapter output is divided by sqrt(2560), the
  model cancels it. Raw overshoots ~50x and produces pure prior text (stock
  pangrams, "Bengali script"). Settled by reading transcripts, not WER.
* **POOL = 2.** Gemma's own tower emits 25 Hz (147 frames / 5.86 s), measured
  by `gemmaomni_distill.py --probe-rate`. POOL 4 would train on half-aligned
  frames.
* **Temporal alignment is correct.** Lag scan peaks at 0 (0.664) and falls off
  symmetrically. Not a source of the cosine ceiling.
* **A task instruction is mandatory for a distilled adapter.** Without it,
  held-out WER is 332%; with it, 89.4%. The model prefixes commentary while the
  transcript underneath is fine. CE-trained adapters bake the task into their
  weights; distilled ones do not.
* **Magnitude gain is marginal.** Student norm 76.7 vs teacher 116.6; testing
  gains 1.0x/1.5x/2.0x moved WER 92.6/92.6/90.6%. Direction error dominates.

### Open, in priority order

1. **Capacity A/B — staged, not run.** `--hidden 4096` gives 14.7M params vs
   the current 7.3M, matching the width that reached 16.34% elsewhere.
   Checkpoints carry their own shapes, so both load interchangeably. Leading
   hypothesis for the cos-0.664 ceiling: the parallel effort hit ~60% frame
   diversity by step 6,000 where this run reached 38.8% at 15,000.
2. **Domain-matched distillation.** Distillation reads no transcripts, so ANY
   audio trains the adapter — `precompute --no-transcript --local <dir>`,
   verified on room captures. This is the route at the real gap (16.67% room
   vs 7.94% clean) and it does not breach the labels rule, because there are
   no labels at all.
3. Longer training. Every metric was still improving at 15,000 steps.

### Known broken

`sample@N` inside the *currently saved* training log reads "generation
failed" — that job launched before the sampler was fixed. The fix (route
sampling through the mlx_lm runtime rather than the multimodal wrapper, which
ignores spliced embeddings) is in `gemmaomni_distill.py` now and verified
standalone. Next run will print transcripts inline.

## Lessons adopted from the parallel effort (2026-08-23)

**The dual probe, copied verbatim — the largest measured win in either repo.**
Their prompt moved an otherwise identical adapter from **0/12 to 9/12** on
spoken questions, with no retraining:

    Listen to the spoken audio. Return exactly two lines. Line 1 must begin
    TRANSCRIPT: and contain the exact spoken words. Line 2 must begin ANSWER:
    and directly answer the spoken question. Do not repeat the question as
    the answer.

Why it works: a transcript-trained adapter PARROTS the question, and in a
direct probe that parroting lands in the answer slot (hence 0/12). The scaffold
gives the parrot a legitimate home on line 1, freeing line 2 to answer. It is a
single generation pass — the transcript is a prefix the model conditions on,
never a second call and never fed back as text. Token budget must rise 48 -> 96
or a truncated ANSWER scores as a miss. Their exact parse regexes are in
`eval_transcript_answer.py`.

**Their dual-probe misses were all TRANSCRIPT failures, not answer failures**
("ONE IS TWO PLEASE TO" for "what is two plus two"). So ASR quality is the
lever on answer quality too — the two objectives are not as separate as the
0/12 direct result suggests.

**Answer-specific training was tried and rejected.** Their QA-trained adapter
scored 6/12 with *confidently wrong* content ("largest planet" -> "The capital
of France is Paris."), the signature of a small-corpus overfit. Their local QA
set has 15 unique templates, 12 overlapping the benchmark — training on it
would invalidate the benchmark. Their planned fix is a serialized joint target
(`TRANSCRIPT: <human text>\nANSWER: <ground truth>`), never Gemma's own
generated transcript.

**Reciprocal GPU guard.** Their trainer now refuses to start when it sees OUR
job names; ours now does the same for theirs (`refuse_gpu_contention`,
`--force-gpu` to override). Concurrent Metal work does not merely slow runs, it
corrupts them — they measured a 635 ms pipeline reading 48,514 ms. Note the
guard must exclude its own process tree: the job-name list appearing in a
heredoc made it detect itself on first write.

**Their warning about this branch, worth honouring:** do not blend GemmaOmni
weights with their MiniCPM-shaped adapter. If a GemmaOmni checkpoint beats the
promoted stock adapter, port it as a *named native branch* with its own
LayerNorm/GELU checkpoint format — do not silently reinterpret it as the other
architecture.

**Still to adopt** (cheap, not yet done): hash-deterministic train/val splits
(`sha1(id) % 100 < 10`) instead of random, so splits are stable across re-runs
and separately-built caches; lowercase + marker-stripping text normalisation
before mixing corpora, because raw LibriSpeech UPPERCASE mixed with natural-case
corpora "teaches the model their disagreement rather than the speech"; and
duration-derived generation budgets, since a fixed cap made their answer score
depend on the cap.

## Two agents, shared files — coordination

Both efforts now run **these scripts** and write **`~/models/jaeger-cleanroom/`**.
Observed, not assumed: `adapter_distill_h4096_mindsvox*` checkpoints appeared
here from the parallel effort's MINDS-14 + VoxPopuli round, and `--sample-every`
was added to `gemmaomni_distill.py` by them (default 0, because sampling loads a
second Gemma and memory is the binding constraint on this machine).

Conventions that keep this safe:

* **Distinct `--save` names.** Mine `adapter_distill_long*`, theirs
  `adapter_distill_h4096_mindsvox*`. A collision silently overwrites a run.
* **One GPU job at a time**, enforced by `refuse_gpu_contention()` on both
  sides. Concurrent Metal work corrupts measurements rather than merely slowing
  them. A live wide run was killed here once because it was mistaken for a
  stale process — check `ps -o etime` before killing anything.
* **RSS lies about Metal.** A 15 GB model can read as 1.2 GB. Use `vm_stat`
  free+inactive, or `torch.mps.driver_allocated_memory()`.
* **Split the axes.** They vary capacity and corpus; this side varies training
  duration. Same checkpoint format, so results compare directly and neither
  run is redundant.
* **Do not blend weights across branches.** If a GemmaOmni checkpoint wins,
  port it as a named native branch with its own LayerNorm/GELU format rather
  than reinterpreting it as the MiniCPM-shaped adapter.

## Two ceilings, and why the plan is two stages

These get conflated and they are different numbers.

**Information ceiling — under 1%.** Whisper's encoder demonstrably holds
everything needed: its own decoder reads those same states and scores 0.49% in
the production cascade. Nothing is lost at the encoder.

**Distillation ceiling — the teacher's competence.** A student trained to
reproduce a teacher's vectors can reach that teacher and no further. Matching
perfectly a teacher whose vectors support 30% WER yields 30%. So the bound on
ANY pure-distillation result is the best available Gemma-space teacher, and the
strongest known is MiniCPM's tuned projector at 13.6%. That is roughly where
the parallel effort's 16.3% sits, and it is why a 5% target needs more than
copying.

**Therefore: distil to bootstrap, then cross-entropy to surpass.**

Cross-entropy optimises against ground truth rather than another model's
output, so it is the only objective here that can exceed a teacher and chase
the sub-1% information ceiling. It collapsed for both efforts — but note the
precise condition: **from RANDOM init**, where the adapter emits noise and the
language prior wins by default ("at scale, emitting a constant genuinely
minimises loss better than a weak audio signal does").

From a DISTILLED init the setup differs: the adapter already emits
audio-informative vectors, so the prior cannot explain the transcript alone and
the gradient has somewhere useful to go. Each objective solves what the other
cannot — distillation gets training started, CE gets past the teacher.

Staged as `stage2_ce.sh`: resume a distilled checkpoint, CE at **lr 2e-5** (the
parallel effort's setting; ours was 5x too high), frame-diversity guard armed,
probes every 500 steps so a collapse surfaces in minutes. Checkpoint formats
already match, so no new plumbing was needed. If diversity holds and WER falls,
the recipe is confirmed; if it collapses anyway, the basin is wider than hoped
and that is worth knowing for ~10 minutes of GPU.

## The teacher has an expiry date

A teacher helps only until the student matches it; past that point it is a
ceiling, not a guide. If Gemma's native tower transcribes at ~15%, it cannot
carry us past 15% — so it should be dropped at that point, not defended.

The switch trigger is measurable: **stop distilling when student WER approaches
teacher WER.** `teacher_ceiling.py` establishes the number.

What replaces the teacher, in order:

1. **Cross-entropy against human transcripts** (`stage2_ce.sh`). Optimises
   against truth, not another model's output, so it is the only objective that
   can exceed a teacher.
2. **Whisper-decoder agreement** (`whisper_agreement.py`) as the
   teacher-independent quality signal. Whisper's decoder reads the same encoder
   states our adapter reads and scores 0.49% in the cascade, so it is the
   practical stand-in for the information ceiling. On labelled audio it reports
   student-vs-human and whisper-vs-human side by side; the distance between
   them is exactly the headroom the adapter has left. On UNLABELLED audio (AMI,
   room captures) it is the only quality signal available — which matters
   because the failure we care about, 16.67% room vs 7.94% clean, lives in
   audio nobody transcribed.

Deliberately NOT a training target by default: a wrong pseudo-label is
reproduced faithfully, and the standing data rule is that human labels beat
volume. Measure with it; train on human transcripts.

## FINAL BENCHMARK — end of GPU window, 2026-08-23

**The two-stage recipe is validated end to end: the student passed its
teacher.** Distil (40k steps) then cross-entropy (1k steps at lr 2e-5):

| checkpoint | held-out WER | note |
|---|---|---|
| distilled final (40k) | 32.72% | distillation converged (cos flat ~0.687) |
| + CE step 500 | 25.08% | diversity RISING (53.1%) — no collapse |
| + CE step 1000 | **22.60%** | **below the 22.88% teacher ceiling** |
| teacher (Gemma native tower) | 22.88% | now retired per the expiry rule |
| Whisper large-v3-turbo | 2.97% | the practical ceiling; headroom 17.9 pts |

CE was still falling steeply when the window closed (recent-mean 0.43 and
dropping). Frame diversity rose throughout CE — 44.6 -> 53.1 -> 55.3% — the
exact opposite of the from-random collapse (86 -> 45%). Initialization, not
objective, was the collapse variable.

Dual probe, the session's product proof (fully GemmaOmni seam):

    TRANSCRIPT: what is the capital of france answer in one short sentence
    ANSWER: paris

Session trajectory on one line:
131% (CE-from-random, collapsed) -> 89% (first distill) -> 62.5% (15k) ->
32.7% (40k) -> **22.6% (distill + 1k CE)** -> next: CE continues + text-KL
(`--text-teacher-weight`) + width 4096 + 600h staged corpus -> target <10%.

## Shared-file collision (2026-08-23) — protocol

Both agents edited `gemmaomni_distill.py` within one minute and the second
write clobbered the first (my `make_adapter` wiring lost to their
`--architecture` registry; my `--arch` flag is now orphaned there). Protocol
going forward: **the shared trainers belong to whoever is actively training;
new work goes in new files.** The context adapter lives in `context_train.py`,
fully self-contained.

Known landmine left in place to avoid another collision:
`gemmaomni_train.py` line ~547's STEP-checkpoint save still uses the v1
array saver — through the `--arch context` path it would silently write
checkpoints MISSING the attention weights (the context adapter also has
ln/up/out attributes, so nothing errors). Do not run context training through
that trainer; use `context_train.py`, whose saver is tree-based.

Context adapter status: 40.9M params, all gradients verified live on CPU,
converges at lr 1e-4 + clip 1.0 (1.33 -> 0.018 in 30 steps), save/load exact.

## Secondary objectives: speaker ID and barge-in (real-time conversation)

These are not add-on features — they are perception outputs the OWNED seam
must emit so that interruption behaviour becomes a **policy choice** ("yield
here, keep talking there") instead of a hardcoded reflex. A sealed tower
cannot do this; our junction can. That asymmetry is the point of the clean
room.

**Already in place:**
* Runtime speaker ID — ECAPA pipeline tags live commits S1/S2 with a purity
  score (validated on real two-speaker room audio, 2 speakers found correctly).
* Speaker labels preserved per clip in every manifest (`speaker` field from
  LibriSpeech paths); AMI multi-speaker meeting audio staged (real overlap).
* Barge-in mechanics exist in the OTHER pipelines (cascade generation-IDs;
  MiniCPM stop_speak; parallel repo measured 26 ms capture gap and the
  "13 replies in 90 s → rate-limit the mouth" lesson). What is missing is the
  owned seam PERCEIVING interruption, not the plumbing reacting to it.

**Design — auxiliary heads on the context adapter.** The 41M context adapter
attends over the whole pooled sequence, so per-frame heads are cheap grafts on
its final hidden states:

    speaker-change head   frame-level: p(speaker changed here)
    overlap head          frame-level: p(>1 voice active)   <- barge-in signal
    turn-end head         frame-level: p(utterance completing)

Their outputs become tokens/annotations in Gemma's context alongside the audio
(e.g. `[S2 overlaps]`), which is what lets a PROMPT decide the behaviour:
"keep talking through backchannels, yield to direct address." Talk-while-listen
then falls out at the system level: capture never stops (proven in the duplex
GUI), the seam keeps perceiving during TTS playback, and the policy chooses.

**The data engine is free.** Synthetic overlap from single-speaker corpora:
mix two labelled clips at a known offset and SNR — every frame's speaker,
overlap span, and interruption point is then known exactly, no annotation
needed. LibriSpeech's 247 speakers give unlimited pairs; AMI provides the
real-world eval. This mirrors how the augmentation path works (RIR/MUSAN) and
carries no licence issues.

**Sequencing** (unchanged campaign, heads ride along):
1. Context adapter reaches competitive WER first (a seam that mishears cannot
   host reliable perception heads).
2. Speaker-change + overlap heads trained on synthetic mixes, frozen seam —
   small heads, cheap, cannot damage the transcription path.
3. Head outputs surface as context annotations; behaviour policies prompted,
   later trained on our own captured sessions (`capture.py` turn boundaries —
   the one data source that is genuinely ours).

## CROSSOVER SCOREBOARD — the bar the GemmaOmni track must clear

The bridge (MiniCPM/Qwen-inspired) is today's best adapter; the GemmaOmni
track retires it the day it wins on the same evals. Bar, as of 2026-08-23:

| eval | bridge to beat | GemmaOmni now (2026-08-23 session 3) |
|---|---|---|
| held-out LibriSpeech | 7.94% | **7.55% — CROSSOVER** (ctx adapter, step 1500) |
| live room capture (same wav) | 13.98% (sparse) | 54.30% — domain gap, see below |
| physical mic conversation | 9.09% (sparse) | unmeasured |

Session-3 results: CE+KL on the MLP reached 18.08% (diversity 61.6%, a track
record). The 41M CONTEXT adapter then went distill 20k (teacher-fit 0.43 vs
the MLP's 0.80 floor — capacity is real) -> CE+KL -> **7.55%** at step 1500
(9.15 @1000, 8.24 @2000 — swept, non-monotonic as always). One word wrong on
the probe sentence ("Culter"/"Quilter").

**The split verdict is the roadmap.** Crossover achieved on clean read speech;
the room capture regressed (54.3%) because ctx-CE trained ONLY on clean <=12s
LibriSpeech — no reverb, no noise, no hard-split turns. The bridge survives
rooms because its 46h campaign was multi-domain. The staged fix is exactly the
queued data plan: mix600 + RIR/MUSAN augmentation + AMI. Domain robustness is
now the LAST gap, not accuracy.

Rules: same audio, same referee (pooled WER, same normaliser), sweep before
claiming. `compare_tracks.py --audio <wav> --cleanroom-adapter <npz>` runs both
tracks on identical audio in one command and the session script now ends with
it. When the GemmaOmni wins, the bridge is kept as a reference and no longer
defended — the same retirement the native-tower teacher got.

## Everything learned from the OLD (bridge) track — the ledger

Adopted and already load-bearing in the GemmaOmni track:

* **lr 2e-5 for CE** (mine was 5x hot — their number saved stage-2)
* **smooth-L1 + 0.1 cosine** distillation loss; constant LR; sweep every
  checkpoint (non-monotonicity is real on both tracks)
* **frame diversity as the collapse gate; nearest-token recall anti-correlated
  with quality** (their recall-preferred checkpoint: 106% WER)
* **free-running eval only** — teacher-forced 0.939 coexisted with 33% real
* project-then-pool; output-scale pinning; the divided-scale convention
* the **dual-probe prompt verbatim** (their 0/12 -> 9/12)
* text normalisation, hash-deterministic splits, duration-derived budgets
* precompute-everything ("I ran whisper on every step all day" confession)
* one-GPU-at-a-time guards; RSS-lies-about-Metal; tee-never-tail (fell into
  that one anyway, once)

Not yet adopted — candidates for the next windows:

1. **Sparse-delta merge** — their promotion winner (9.09% physical): keep only
   the top-22%-magnitude weight delta per output row between a robust base and
   a domain candidate, keep the base bias. Directly applicable to blending my
   CE checkpoint with the distilled base if CE ever trades JFK-style
   robustness for in-domain gains, exactly as theirs did.
2. **Both-gates promotion** — never promote on one eval: their rule was
   held-out clean AND out-of-domain must both hold (their step-7000 was
   rejected for regressing clean by 2 points while FLEURS improved by 0.1).
   Adopt as: devclean AND live-room capture, both or no promotion.
3. **Mix ratios asserted in code** — 0.8 labelled / 0.2 far-field for warmup;
   never warm up on tiny in-domain data ("memorises instead of aligning").
   Apply when mix600 lands.
4. **Per-clip error forensics old-vs-new** — compare_tracks JSONs store full
   transcripts; diff the two tracks clip-by-clip after the next session to
   learn WHERE the bridge still wins (clip length? speaker? phonetic class?)
   before spending training on the wrong lever.

Rejected by them with receipts — do not repeat: CTC pretraining (99% WER with
excellent CTC loss), embedding-anchor retention, teacher-logit-KL retention,
zero-init residual bottlenecks, dense adapter blends (all regressed a gate),
answer-only training on a 15-template QA set (6/12, confidently wrong).

## CROSSOVER CONFIRMED — matched evaluation, 2026-08-25

Earlier "crossover" claim was WITHDRAWN after the parallel effort's review: my
7.55% came from 24 single-speaker clips that had ALSO been used to select that
checkpoint, compared against a stale 7.94% measured on different clips under a
different prompt. The honest matched re-test put the bridge ahead,
**7.59% vs 10.39%**.

The fix was data, not architecture. Training corpus went from ~10h clean-only
to **93h / 42,498 clips / 744 speakers, 37% room-degraded** (RIR + MUSAN).
Result on the bridge's EXACT 128 clips / 2,041 words, identical decoder
settings, checkpoints chosen by SCHEDULE not by score:

| model | instructed | empty prompt |
|---|---:|---:|
| bridge (sparse vox, promoted) | — | **7.594%** |
| GemmaOmni ctx, 93h, step 1000 | 3.577% | 4.655% |
| GemmaOmni ctx, 93h, step 2000 | **3.234%** | 5.047% |

Apples-to-apples (empty prompt, as the bridge was measured): **4.66% vs
7.59%**. With instruction: **3.23%**, less than half the bridge's error and
approaching Whisper's own decoder (2.97% on this material). Exact-match
utterances 65.6%. Both checkpoints beat the bridge under BOTH prompt
conditions, so the win is not a prompt artifact.

The curve had not turned at step 2000 (3.58 -> 3.23 instructed), so more
training should help further. Artifacts with per-clip references, hypotheses,
edit counts and checkpoint SHA-256:
`matched_eval_adapter_1000_ce.step00{1,2}000_*.json`.

**Still unproven, do not claim:** untouched test-clean lockbox (download
finishing), test-other lockbox (built, 192 clips/33 speakers, not yet run),
room/meeting regression, cases12 answer quality, five-minute pipeline
integrity. The 128 clips are only 2 speakers.

## Streaming + perception heads (2026-08-25)

Causal attention replaces bidirectional in `streaming_adapter.py`. Verified on
CPU: appending future audio shifts earlier frames by 1e-06 (causal) vs 6.5e-02
(bidirectional control), and incremental emission equals one-shot output
exactly. That is what makes live emission and mid-utterance perception honest.

**Regression gate: PASSED, no measurable cost.**

| | instructed | empty |
|---|---:|---:|
| bidirectional keypoint | 3.234% | 5.047% |
| causal + heads | **3.136%** | **4.606%** |

A 2-edit difference on 2,041 words is noise. Causality usually costs 5-15%
relative WER in ASR; here it cost nothing detectable. Only 6,147 of 40.9M
params (0.015%) train for the heads — the trunk is frozen, so transcription
*cannot* regress by construction.

**Head quality — measured honestly, calibrated thresholds** (`head_calibration.json`).
Frame accuracy was misleading: speaker_change scored "99.2%" simply because
positives are 0.2% of frames. Real numbers, +/-80 ms tolerance for events:

| head | threshold | precision | recall | F1 | verdict |
|---|---:|---:|---:|---:|---|
| overlap (BARGE-IN) | 1.0 | 82.8% | 60.8% | **70.1%** | usable |
| turn_end | 2.0 | 48.5% | 39.9% | 43.8% | weak |
| speaker_change | 1.0 | 33.9% | 41.7% | 37.4% | weak |

Barge-in is the one that works, and it is the one that matters most: at
threshold 1.0 it catches 61% of overlap with 83% precision, and a false
barge-in (wrongly interrupting the agent) is costlier than a missed one.

The two sparse heads are NOT production-ready and must not be presented as
diarization or as a Silero replacement. They fire on the right events (recall
65-85% with tolerance) but over-fire. Fixes, in order: train on the full 2,906
mixes rather than 3k random draws, add AMI real overlap, and predict spans
rather than single boundary frames.

## Known next steps

1. Scale data and steps — the only lever that matters early.
2. Encoder bake-off: `STOCK_WHISPER`/`ENC_DIM` are two constants; large-v3
   (1280-d) deserves a run once medium's curve is understood.
3. Spoken-Q→A curriculum: needs synthesized spoken questions (TTS as a data
   engine, not as a product), because open spoken-QA corpora are thin.
4. Then the extensions the seam exists for: turn-end head, speaker/emotion
   conditioning.

## Self-voice awareness — why barge-in needs it (2026-08-25)

An overlap head alone cannot power barge-in in a real duplex agent, and the
reason is structural rather than a training shortfall. The agent's own TTS
output reaches its own microphone. Every reply it speaks therefore looks like
a second voice arriving on top of the first, so a naive overlap detector fires
continuously while the agent talks — precisely when barge-in matters most, and
precisely when acting on it means interrupting yourself.

Acoustic echo cancellation is the conventional answer and it is imperfect:
it degrades with room coupling, speaker volume and non-linear distortion, and
it is a signal-processing dependency to own and tune.

The information is already free. The agent knows its own playback buffer
exactly, sample-aligned. "Was I speaking during this frame?" needs no
inference — it is a lookup. So it is supplied as an explicit model input
rather than left to be re-derived from the mixed waveform:

    self_speech: (frames,) in {0,1} at 25 Hz, 1 = agent was playing audio

wired through a `self_proj: Linear(1, hidden)` added to the pooled trunk
before attention. Two properties made this safe to add to a validated model:

  * ZERO-INITIALISED — with no flag supplied, or an all-zero flag, the trunk
    is bit-identical to the keypoint. Transcription cannot move. The
    regression test is a formality by construction, not by luck.
  * ADDITIVE PRE-ATTENTION — placed before attention rather than after, so
    the model can attend across "this stretch is me" spans instead of merely
    masking frames. That matters for the case the labels encode: the agent is
    speaking AND a human interrupts, where the correct output is overlap=1 on
    the human's frames only.

Training data: `make_overlap_data.py` gained a `self_echo` scenario. Speaker A
is attenuated (0.25-0.6x, standing in for echo-path loss) and labelled SELF
rather than a talker. Half the clips are pure self-echo with nobody else
present — ground-truth overlap is exactly zero, which is the case a naive
detector gets wrong every time. The other half add a genuine interrupter, so
the model cannot learn the degenerate rule "self-speech present -> never fire".

`overlap` counts simultaneous voices INCLUDING the agent's own (see the bug
below for why the first version got this wrong).

Evaluation is an A/B on one checkpoint and one clip set, differing only in
whether the flag is supplied (`eval_bargein.py`), because the interesting
quantity is the flag's contribution, not the retraining's. Both halves are
always reported together — false alarms on self_echo AND recall on barge_in —
since suppressing everything trivially wins the first and fails the product.

### Bug found while measuring: overlap silently meant the wrong thing

The first version excluded SELF from the active-talker count. Intuitive, and
wrong. With the agent's voice removed, a self-echo clip has at most ONE
remaining talker, so `overlap` could never be 1 — the label collapsed to
"two HUMANS are talking", an event that never occurs in those clips.

Two consequences, the second much worse than the first:

  * the reported 0.00% false-alarm rate was measured against a label that is
    trivially zero. It looked like a perfect result and carried no information.
  * a human interrupting the AGENT — the entire point of barge-in — was
    labelled as no-overlap, so the head was actively trained to stay silent
    during the one event it exists to catch.

The verification that caught it was cheap and worth repeating: before
believing a suspiciously perfect number, count the positives in the holdout.
0 of 101 self_echo clips had a single positive frame. A perfect score on a
question with no positive instances is not a result.

Corrected definition — simultaneous voices, counting your own:

    agent alone      1 voice  -> 0     hearing yourself is not a barge-in
    human alone      1 voice  -> 0     normal listening
    agent + human    2 voices -> 1     THE duplex barge-in
    two humans       2 voices -> 1

This also makes the self-flag load-bearing instead of decorative: with two
voices present, the model must decide whether the second is its own playback
(stay quiet) or somebody else (fire), and `self_speech` is the only evidence
separating those cases.

### Second methodology fix: compare on the curve, not at a threshold

The corrected run first reported "NO BENEFIT" because the pass rule required
false alarms to drop at a FIXED threshold. But the flag shifts the whole
operating curve — at a shared threshold the head simply fires more, so recall
and false alarms both rise. Judging two detectors at one threshold rather than
at a matched operating point is a standard way to talk yourself out of a real
improvement (or into a fake one).

Re-scored at matched false-alarm rate, choosing the flagged threshold whose
false-alarm rate is <= the flagless one so the comparison can never flatter
the flag:

    false-alarm rate            2.42% (flagless)  vs  1.51% (flagged)
    human-interrupts-AGENT      66.8%  ->  84.7%      <- the duplex case
    human-human barge-in        69.4%  ->  75.5%
    best F1 over all thresholds 70.4%  ->  81.0%

    VERDICT: PASS — +17.9 pts recall at a LOWER false-alarm rate

Regression gate: 3.136% instructed / 4.606% uninstructed, byte-identical to
the pre-self-voice streaming checkpoint. Not "within noise" — identical,
which is what the zero-init + frozen-trunk construction guarantees and is
now asserted in `streaming_adapter.py --selftest`.

## Latency — measured, and the answer is "do not optimise" (2026-08-25)

Measured before touching anything, using the PRODUCTION front end rather than
a re-implementation. That mattered: a naive bench would have encoded Whisper's
padded 30 s window, when `StockWhisperFrontEnd` already trims the mel to the
true length and slices positional embeddings. Benchmarking the naive path
would have "discovered" a bottleneck the pipeline does not have.

    BATCH   24 clips / 178.1 s audio
      encode    72.0 ms median   p90 123.7   92.5% of time
      adapt      5.5 ms median   p90  10.4    7.5% of time
      TOTAL     77.5 ms median   RTF 0.0115  -> 87x faster than real time

    STREAMING  320 ms chunks, recompute-per-chunk
      per chunk 54.4 ms median   p90 115.8   budget 320 ms -> KEEPS UP (6x)
      tail after the user stops speaking: 79.1 ms

Conclusion: the audio-in path is not the latency budget. 79 ms of tail is
below the ~200 ms at which a conversational pause becomes perceptible, and
the streaming loop has 6x headroom even while recomputing the whole prefix
each chunk (so incremental encoder caching is not worth its complexity yet).

The stage we OWN is 7.5% of the time, so perfecting the adapter could win at
most ~6 ms. Any real latency work belongs in Gemma prefill/decode, which we
do not own. Optimising here would have been motion without movement.

Sole caveat: the causal adapter still recomputes attention over the full
prefix per chunk — O(n^2) in turn length. Fine at 20 s turns, worth a KV
cache if turns get long. Ceiling named, upgrade path known, not built.

## Benchmark expansion — and what a single-domain number was hiding (2026-08-26)

The parallel effort maintains a wider gate battery on dedicated evaluation
caches and ran it against OUR 93 h keypoint. The result reframes the project:

    dev-clean (their 64-clip gate)      4.92%   read audiobook speech
    AMI meeting audio (64 clips)       34.47%   real multi-party conversation
    cases12 free-running spoken QA     12/12    median 501 ms

Seven times worse on meeting audio. Every WER we had quoted — 3.136%, 3.234%,
the crossover over the bridge — came from LibriSpeech dev-clean, which is
read speech close to what we trained on. That number was never wrong, but it
was answering a narrower question than we were using it to answer.

This is the clearest case yet for the discipline the rest of this file keeps
insisting on: a metric is only evidence for the distribution it was measured
on. We had flagged "room/meeting regression: unproven" for days; unproven
turned out to mean bad, not merely unmeasured.

Consequence for the roadmap: more LibriSpeech hours is now the WRONG lever.
It buys accuracy on the domain we already win and cannot touch the 34%. Domain
diversity — AMI, VoxPopuli, MINDS-14, room-degraded — is the binding
constraint, and all of it is already encoded at 1024-d in the shared caches.

### The suite, and why it has a preflight

`benchmark_suite.py` runs our architecture over their splits: shared data so
comparisons are matched, our loader because our checkpoints carry perception
heads theirs rejects. Gates: devclean64, mindsvox591, ami64, clean360val128,
novelvox128, cases12, plus a one-shot test-clean lockbox.

Adopted from their harness: every gate declares its exact reference-word count
and a mismatch aborts the run. That makes "the eval got easier" incapable of
impersonating "the model got better".

Added on our side: `leakage_audit.py` runs FIRST and compares clip IDs (not
paths — the same utterance cached under two roots is the same utterance). It
found that 354 of 684 `train_other_validation` clips, 51.8%, are in our
training pool via `trainother`/`trainotheraug`/`mix1000`. That gate is dropped
automatically rather than annotated: a held-out number computed on training
clips is false, and it fails in the flattering direction. Their harness
anticipated this with `JAEGER_SKIP_TRAIN_OTHER`; ours derives it from the data
instead of from a flag someone has to remember to set.

All other gates — including AMI, clean360, VoxPopuli and the lockbox — are
clean, taking reference words under test from 2,041 to 17,011.

### Encoder bake-off is cheaper than estimated

`stock-whisper-large-*` caches already hold ~124 h encoded at 1280-d
(clean360 63 h, room-aug 26 h, voxpopuli 12 h, base 23 h) — comparable to our
121.6 h at medium. The bake-off no longer needs a 4.5-hour encode to start.

## Diagnosing the AMI gap without a GPU (2026-08-26)

`eval/analyze_results.py` turns a pooled WER into a shape, because the two
failure shapes a single number hides have opposite remedies:

    BROAD   most clips somewhat wrong    -> genuine domain gap, add data
    NARROW  most fine, a few catastrophic -> decode/length bug, adding data
                                            would waste a week

Run against the parallel effort's per-clip rows for our 93 h keypoint:

    AMI meeting     pooled 34.47%   median clip 37.17%   exact 9%
                    worst 10% of clips carry only 23% of errors
                    -> BROAD. Every clip is roughly equally wrong.

    dev-clean       pooled  4.92%   median clip  0.00%   exact 56%
                    worst 10% carry 45% of errors
                    -> MIXED, and the tail is mostly proper nouns
                       ("KALIKO" -> "calico"), not comprehension failure.

So the AMI number is not hallucination and not a decode bug — it is the model
faithfully transcribing a distribution it was never shown. The failures are
exactly what that predicts: disfluencies, spelled acronyms, and mumbled
overlapping speech.

    ref: um well that's the t are you using t. f. i. d. f. for the information density
    hyp: um last i eaten tea fidef for the information density

    ref: uh i don't know i thought were you gonna use that in the end
    hyp: I don't know so veganist at night.

Training data is therefore the correct lever, which is what
`training/build_domain_mix.py` addresses.

## Domain-balanced training mix

Pooling every corpus does not work: meeting audio would be 2.6% of the mix and
the gradient would ignore it. The mixer samples to a target composition
instead, repeating scarce domains to reach their share.

    domain        target   actual   repeat
    read             40%    48.0h      1x
    degraded         20%    24.0h      1x
    spontaneous      15%    18.0h      2x
    commands         10%    12.0h      2x
    meeting          15%    15.5h      4x   SHORT

    67,863 clips / 117.5 h, from 121.6 h that was ~95% read audiobook

Meeting is reported SHORT rather than silently padded: only 3.8 h of AMI
exists at the 1024-d boundary, so reaching 15% needs 4x repeats, which trains
against those particular rooms and speakers rather than meeting audio in
general. Repetition is a stopgap and the manifest says so.

The real fix is on disk: ~20 hours of AMI Mix-Headset audio sits in
`~/datasets/ami`, of which only 3.8 h has been encoded. Segmenting the rest
needs the AMI annotation files (not present locally) and a GPU pass. That is
the highest-value data task available.

Leakage is prevented by construction — 7,004 evaluation clip ids are excluded
before sampling, so no benchmark clip can enter training through a second
corpus root.

## Speaker-attributed supervision — the ground truth we already had (2026-08-26)

We had been synthesising two-speaker audio since the barge-in work: mix two
known LibriSpeech clips at a chosen offset and every frame's speaker, overlap
and turn boundary is exact by construction. What we did with it was narrow —
only the frame labels were used. The transcripts were concatenated:

    "text": f"{ra['text']} {rb['text']}"

Both speakers' words in one string, no attribution, even though the mixer
knew precisely who said which half. So the supervision could teach "these
words are present somewhere in this audio" and never "speaker 1 said X while
speaker 2 said Y".

That is very likely why `speaker_change` stalled at F1 37.4% and was marked
not production-ready. A binary change signal is a shadow of the real target:
it says a boundary occurred and refuses to say between whom. Identity was
free in the data and thrown away at the last step.

Now emitted per mix:

    attributed_text   "SPEAKER 1: ... SPEAKER 2: ..." in start-time order,
                      an ASR target that requires attribution to satisfy
    segments          per-speaker spans with source speaker id and timings
    speaker_index     per frame: 0 nobody, 1 first talker, 2 second, 3 BOTH

`speaker_index` is the important one. Verified on a smoke batch:

    sequential   1:300  0:7   2:79        clean handoff, never 3
    barge_in     1:65   3:43  2:118       genuine simultaneous speech
    backchannel  1:81   3:12              short interjection inside a turn

The agent's own playback is labelled AGENT rather than numbered, because "was
that me" and "which guest was that" are different questions and collapsing
them is what made naive barge-in fire on every reply.

Real counterpart: `training/segment_ami.py` produces the same structure from
genuine AMI meetings, where the interruption dynamics are real rather than
two readers summed — people cut in at turn boundaries, hesitate, and back off,
none of which a synthetic mix reproduces. Synthetic gives volume and exactness;
AMI gives realism. Both are wanted, and neither is encoded yet.

## First multi-domain baseline, and three harness bugs (2026-08-26)

Node `stock-whisper-medium-stream-bargein-93h`, scored with `core/wer.py`
(contractions kept whole, matching the parallel effort's counts on 4 of 5
gates exactly):

    clean360val128    5.25%   read audiobook
    devclean64        5.97%   read audiobook
    novelvox128       9.94%   parliament, accented spontaneous
    mindsvox591      15.32%   banking commands
    ami64            33.73%   meeting, multi-party spontaneous
    cases12          12/12    free-running spoken QA, median 330 ms

A 28-point spread. Every previously quoted number came from the left end.

### The bugs, all of which produced false results

1. THE LEAKAGE GUARD SILENTLY PASSED. `benchmark_suite` invoked
   `ROOT/"leakage_audit.py"`, but the audit had moved to `eval/`. The
   subprocess failed, produced no stdout, `leaked_gates()` returned an empty
   set, and the suite scored `trainother64` — 51.8% of which is in our
   training pool — reporting 7.35% as a held-out number.

   This is the worst failure shape a safety check has: not a wrong answer, an
   ABSENT one that reads as approval. Silence from a guard is indistinguishable
   from a pass unless the guard is required to speak. It now aborts if the
   audit is missing, exits with an unexpected code, or prints no verdict line.

2. cases12 scored 0/12 while the model was perfect. The transcription
   instruction was still applied, so it transcribed "What is the capital of
   France?" rather than answering. Prompt modes are now explicit per gate.

3. cases12 then scored 9/12 while the model was STILL perfect. The three
   "failures" were "twenty-five", "24 hours" and "0 degrees Celsius" — correct
   answers rejected by substring matching against "twenty five", "twenty four"
   and "zero degrees celsius". `_canon` folds number words to digits and
   joins compounds; verified it still rejects a genuinely wrong answer.

Two regressions would have been reported that did not exist, and one leaked
gate would have been quoted as held-out. The lesson is the same in all three:
a measurement harness needs its own tests, because a broken harness fails
quietly and in the direction that flatters.

### Open, not settled

Our streaming node scores 5.97% on devclean64 where the parallel effort's
harness scored our older BIDIRECTIONAL keypoint at 4.92% on the identical 64
clips with the same 955-word denominator. Candidate explanations: the cost of
causal attention, or a decode/prompt difference between the two harnesses.
Untested, so unclaimed in either direction.

### Also fixed

`context_train` could not resume from a heads-bearing checkpoint (the same
`head_*` mismatch as before) and its `save_ctx` would have written a streaming
module out tagged `context_v2` — which the loader dispatches on, so the next
load would silently drop the perception heads and self-voice projection.
Both load and save are now arch-aware.

## Round 1 of domain rebalancing — what it bought and what it cost (2026-08-27)

Error-weighted mix (meeting 40%, read floored at 10%), 4000 CE steps resumed
from the streaming keypoint:

    gate             domain        before    after    delta
    clean360val128   read           5.25%    8.65%   +3.40
    devclean64       read           5.97%    7.33%   +1.36
    novelvox128      spontaneous    9.94%    8.10%   -1.84
    mindsvox591      commands      15.32%   14.38%   -0.93
    ami64            meeting       33.73%   26.15%   -7.58

    SPREAD  28.5 -> 18.8 pts      MEAN 14.04% -> 12.92%

The objective was met — worst domain improved 22% relative, spread closed by a
third — and it was NOT free. Read speech regressed, so part of the tightening
came from the ceiling falling rather than the floor rising. `analyze_results`
says the read regression is BROAD: median per-clip WER doubled (3.29% ->
6.78%) and exact clips fell 60/128 -> 43/128, while error concentration barely
moved. That is forgetting from a 10% share, not a decode bug, so the remedy is
more read data rather than a decode guard.

### The instruction collapse, and its cause

cases12 fell 12/12 -> 9/12. Two of the three were scorer artefacts again
("fall" for "autumn"; a truncated answer). The third was real and diagnostic:
asked "Who wrote Romeo and Juliet?", the model replied "who wrote romeo and
juliet" — a flawless transcript of a question it was told to answer.

Cause: `command_ce` rendered an EMPTY instruction — the audio marker alone —
while every evaluation prepends a real one. Four thousand steps of that teach
"audio in, transcript out, unconditionally", and the instruction stops being
read at all. It also explains the long-standing instructed/uninstructed gap.

Fixed with `--prompt-variety`: the task instruction is sampled per step from
several phrasings including the empty one, making it a variable the model must
attend to rather than a constant it can ignore.

### Two mixer bugs found while preparing round 2

Both would have silently produced the wrong training mix:

  * `measured_targets` globbed EVERY result file, averaging the baseline with
    the run meant to improve on it. The allocation was computed for a blend of
    two models, neither of which exists. Now scoped to one run.
  * The floor had no validity check. Five domains at 0.25 sum to 1.25, and the
    redistribution drove the largest share NEGATIVE — meeting came out at 0.0%.
    At exactly 0.20 the mix is uniform, so error weighting silently does
    nothing while appearing to work. `n * floor >= 1` is now a hard error
    naming the maximum.

### Round 2, prepared and queued

`training/run_round2.sh`, built on the round-1 results rather than the
baseline, so shares track CURRENT error — meeting already falls 39.9% ->
30.3% because it improved:

    meeting 30.3%  commands 18.9%  degraded 18.7%  spontaneous 16.0%  read 16.0%
    117.6h, 68,246 clips, no domain above 3x repeats

Changes: read floor 10% -> 16% (the regression), `--prompt-variety` (the
instruction collapse), and the perception heads retrained on REAL AMI overlap
(5,326 clips) instead of summed LibriSpeech readers. The segmenter now emits
all four head labels; the join asserts completeness rather than defaulting
missing labels to zeros, which would train a head to never fire — silently.

## Ready for the final training window (2026-08-28)

### The token-budget bug, and why it changes the order of operations

Chasing the AMI adapter penalty found a measurement fault of ours. Penalty by
corpus: dev-clean +1.23, clean-360 +1.83, VoxPopuli +2.44, MINDS +2.93, and
then AMI +18.61. Flat, then a 6x jump — a discontinuity, not a difficulty
gradient, so something specific was breaking.

The first hypothesis (Gemma's fluency prior fighting disfluent speech) was
WRONG and the data said so plainly: clips with more disfluencies scored
BETTER, 29.6% -> 12.7%. The actual driver is clip length — under 6 reference
words gives 58% WER, 12+ words gives 21.6%.

Cause: `max_tokens` was 2.8*1.6 = 4.48 tokens/s, about 3.4 words/s. Measured
speech rates: dev-clean median 2.38 words/s, AMI median 3.33, AMI p95 5.37.
The budget was calibrated on read speech and applied to everything, so meeting
clips were cut off mid-sentence and the truncation scored as error:

    ref: but i don't think it will be very hard   (9 words, 1.7 s, cap 8)
    hyp: but i don't think it will                 <- correct, then cut

12 of 64 AMI clips carry 28% of that gate's edits; dev-clean has 0. Across all
gates 27% of clips exceeded the budget. Now set from measured p99 (5.91
words/s) with headroom: 12 tok/s, floor 24.

Consequence for sequencing: `build_domain_mix` ALLOCATES TRAINING DATA FROM
MEASURED WER. Building the final mix before re-measuring would spend the last
window optimising against our own artefact, over-weighting meetings because
meetings were the domain the bug punished hardest.

### Whisper-only as source control

Correct discipline, adopted: the pipeline cannot exceed the information in the
encoder states, so matched Whisper-decoder WER is the control and
ADAPTER PENALTY (ours minus Whisper's) is the real metric. On four corpora we
sit 1-3 points above source; AMI is the outlier.

One qualification worth keeping: the adapter consumes frozen ENCODER states,
not decoder output. A decoder error does not prove the encoder discarded the
information — the decoder is a lossy readout. This is why our clean number
sits level with Whisper's rather than strictly above it. So Whisper WER is a
strong warning signal and gating criterion, not a hard ceiling.

Gating policy: filter the LEXICAL curriculum on Whisper quality, but route
hard clips to the overlap/speaker/barge-in objectives rather than discarding
them — those capabilities need messy audio. Route, do not delete.

### The window, prepared

`training/run_final_window.sh`, resumable, stage-gated:

  1. re-measure both endpoints with the corrected budget
  2. sweep four weight-interpolation soups on the two decisive gates
  3. pick the start by WORST-GATE score, so nothing wins by sacrificing a domain
  4. rebuild the mix from corrected numbers
  5. train once, prompt variety on, read floor 16%
  6. retrain heads on real AMI overlap
  7. full battery

Soups are already built on CPU (`soup_a020/035/050/065`). Interpolation is the
one free experiment available: the parallel effort reached 3.97% on an
untouched 51,311-word lockbox by blending 10% toward our own checkpoint, and
round 1 left us with exactly the right pair — one good at meetings, one good
at read speech.

### Not ready for production, and these are training-independent

No VAD. No endpointing policy (the turn_end head is the learned half; the
policy half does not exist). No AEC at signal level. No TTS. No soak test of
any length. The causal trunk recomputes attention over the whole prefix per
chunk, O(n^2) in turn length — fine at 20 s, unproven at five minutes.

The test-clean lockbox, 2,603 clips, remains SEALED.

## Final window result (2026-08-28)

Trained from round 1 on the corrected mix (read floor 16%), heads retrained on
REAL AMI overlap:

    gate             keypoint  round1   FINAL   vs keypoint
    clean360val128     5.10%    6.06%   6.45%      +1.35
    devclean64         5.86%    7.12%   6.49%      +0.63
    novelvox128        9.91%    8.10%   7.57%      -2.34
    mindsvox591       15.04%   14.22%  13.06%      -1.98
    ami64             32.99%   25.56%  23.03%      -9.96

    SPREAD 27.9 -> 16.6 pts   MEAN 13.78% -> 11.32%   WORST 32.99% -> 23.03%

### The number that matters: adapter penalty

Matched Whisper-medium decoder run in OUR harness, our tokenizer, identical
clips — so the subtraction is valid rather than cross-harness:

    gate             whisper    ours   penalty
    clean360val128     6.81%   6.45%    -0.35   <- we BEAT the decoder
    novelvox128        7.25%   7.57%    +0.32
    mindsvox591       12.20%  13.06%    +0.85
    devclean64         4.92%   6.49%    +1.57
    ami64             19.91%  23.03%    +3.12

The AMI adapter penalty was ~+18.6 before this work. It is now +3.12. Most of
the remaining 23% on meetings is SOURCE limitation — Whisper's own decoder
gets 19.91% on those clips — not adapter transfer loss.

On clean-360 the adapter is 0.35 points BETTER than Whisper's decoder, which
is the concrete demonstration that decoder WER is not a hard ceiling: the
adapter reads encoder states and Gemma's language prior can recover words the
decoder drops.

### Weight interpolation works and is free

Soups between the keypoint and round 1, evaluated on the two decisive gates:

    candidate      dev-clean     AMI
    keypoint          5.86%   32.99%
    round1            7.12%   25.56%
    soup a=0.20       5.65%   30.61%
    soup a=0.35       5.76%   27.49%
    soup a=0.50       5.55%   27.64%   <- better on read than EITHER parent
    soup a=0.65       5.55%   28.08%

Two blends beat both endpoints on read speech for the cost of a weighted
average. Worth applying to the final checkpoint as a selection step.

### The prompt-variety fix was wrong in principle

cases12 went 12/12 -> 9/12 -> 8/12, every failure the model transcribing
instead of answering. The cause is my own reasoning error: I sampled four
instruction PHRASINGS but all four were transcription instructions, including
the empty one. Varying the wording while holding the target behaviour constant
does not teach instruction-conditioning — it teaches "whatever the instruction
says, transcribe", which is the behaviour it was meant to break.

The real fix needs at least one instruction whose TARGET is different: QA with
answer targets. The 2,914 question-clips identified earlier plus Gemma
self-distillation is the route, and it should have been connected before this
change shipped.

### Two evaluation faults found and fixed

`eval_bargein` crashed on real AMI (`KeyError: scenario` — a synthetic-mix
field), and its verdict printed NO BENEFIT because AMI contains no agent
playback, so there were no self-echo positives to recall. It was also
confounded: once `self_proj` is trained, an all-zero flag still contributes
its BIAS while withholding the flag contributes nothing, so "without flag"
measures a model missing an expected input rather than one denied self-voice
information. Now reports NOT APPLICABLE with the absolute figure.

Barge-in on REAL multi-party AMI overlap: best F1 81.4%, matching the 81.0%
measured on synthetic mixes. The capability survives contact with real
interruption dynamics.

The test-clean lockbox (2,603 clips) remains SEALED.

## Addressee detection — how GemmaOmni should decide "was that for me?"

The production voice apps answer this with a wake phrase, which is reliable and
unnatural: it makes you address a machine every turn. For a companion sitting
in a shared room the real question is whether the TURN was aimed at the agent.
MiniCPM cannot answer it at all — it is a sealed stack that treats whatever it
hears as input, which is exactly why it talks over a room.

We own the seam, so we can learn it. Recommended design, cheapest layer first,
each one able to reject before the next runs:

    0  level / proximity   free, no model. You sit near it; the TV does not.
    1  `directed` head     trained, 2049 params on the existing trunk
    2  wake phrase         explicit override, guaranteed way in
    3  follow-up window    conversation state; no phrase needed mid-exchange
    4  Gemma semantics     only for scores near the boundary, costs a forward

Layer 1 is the new part and the reason this belongs in the model rather than in
the app. Device-directed and human-directed speech genuinely differ — device
speech is louder, more carefully articulated, more canonical in syntax, far
less disfluent — and those cues live in PROSODY, which survives in the encoder
states and is gone by the time the words are text. A cascade that gates on the
transcript cannot see them. The head costs one 2048->1 matrix on a forward pass
that already happened.

The wake phrase is kept, not replaced. The head makes the common case natural;
the phrase is the guaranteed entry when the head is unsure.

### The confound, and the control

Both classes were already encoded at 1024-d:

    DEVICE  MINDS-14 banking commands  4,892 clips  "i would like to set up a joint account"
    HUMAN   AMI + VoxPopuli           12,945 clips  "there's too much gear"  "can't draw"

But MINDS is entirely banking and AMI is entirely meetings, so a head can score
90%+ by learning BANKING VOCABULARY rather than directedness — and would then
fail on "what's the weather", the exact case it exists to serve. Pooled
accuracy would never show this.

Two controls, both built in:

  * `build_addressee_data.py` balances by DURATION BUCKET, not just count.
    Device clips skew short, so an unbalanced set lets the head learn
    "short = for me". Result: 9,784 clips, 4,892 per class, matched per bucket.
  * `train_directed.py` reports a CROSS-DOMAIN number — cases12 spoken
    questions, device-directed with no banking in them, never trained on. A
    head that learned directedness transfers; one that learned banking
    collapses there while still looking excellent in-domain. That is the
    number to believe.

### The operating point is not 0.5

The two errors are not symmetric. A false wake means the agent interrupts a
conversation it was not part of — the behaviour that makes people switch an
assistant off. A miss means the user repeats themselves or says the wake
phrase, which still works. So the threshold is chosen as the first point
reaching >=95% PRECISION on the device class, not the point maximising
accuracy.

`directed_score()` averages the per-frame logits rather than taking the max: a
single confident frame is what a stray word from a television produces, while
genuine address holds across the whole turn.

Status: head added and selftested, data built, trainer written. Training is
blocked on the GPU (the parallel effort holds it) — the guard refused, which
is correct.
