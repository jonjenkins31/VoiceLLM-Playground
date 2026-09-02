# Review prompt for GemmaOmni

Paste everything below the line into a fresh agent.

---

You are reviewing **GemmaOmni**, a local voice AI perception model, and
proposing how to improve it. Be adversarial and specific. I would rather hear
that a result is unsound than be told it is good.

## What it is

A Qwen-free audio-input pipeline:

```
PCM -> stock openai/whisper-medium ENCODER (frozen, 1024-d @ 50 Hz)
    -> OUR adapter (41M params, "streaming_causal_v1", trainable)
    -> Gemma-4 E4B (frozen, MLX 4-bit) -> text
```

The adapter is the only trained component. It pools 50 Hz -> 25 Hz (POOL=2,
matching Gemma's own audio tower rate), applies causal self-attention, and
projects into Gemma's 2560-d embedding space. It also carries three per-frame
perception heads (speaker_change, overlap, turn_end) plus a self-voice input
flag.

**Hard constraint:** no Qwen or MiniCPM weights, code, or vocabulary anywhere
in the pipeline. MiniCPM-o is a conceptual reference only. Proposals that
require MiniCPM components are out of scope — say so if you think that
constraint is the thing holding us back, but do not quietly assume it away.

## Where things are

Root: `Omni Model/gemma omni/` in the VoiceLLM-Playground repo.

```
core/           adapter, causal trunk + heads, Gemma decode path,
                node registry, WER tokenizer, GPU guard
nodes/          swappable encoder+adapter pairings (the live model)
training/       precompute, distil, CE/KL training, head training,
                domain mixing, AMI segmentation
eval/           benchmark suite, leakage audit, per-clip analyzer,
                matched A/B, latency, head metrics
docs/GEMMAOMNI.md   the full running record: every decision, result,
                    and mistake, in chronological order. READ THIS FIRST.
tests/run_selftests.sh   every GPU-free check
```

Start with `docs/GEMMAOMNI.md`. It is long but it is the honest history,
including the failures. `README.md` explains the layout.

## Current state (measured, not estimated)

Node `stock-whisper-medium-stream-bargein-93h`, scored with `core/wer.py`
(standard tokenizer, contractions kept whole):

| gate | domain | WER |
|---|---|---|
| clean360val128 | read audiobook | 5.25% |
| devclean64 | read audiobook | 5.97% |
| novelvox128 | parliament, accented | 9.94% |
| mindsvox591 | banking commands | 15.32% |
| ami64 | meeting, spontaneous | 33.73% |
| cases12 | free-running spoken QA | 12/12, 330 ms median |

After one round of domain rebalancing (meeting 40% of the mix, read floored at
10%, 4000 CE steps):

| gate | before | after |
|---|---|---|
| clean360val128 | 5.25% | 8.65% |
| devclean64 | 5.97% | 7.33% |
| novelvox128 | 9.94% | 8.10% |
| mindsvox591 | 15.32% | 14.38% |
| ami64 | 33.73% | **26.15%** |
| spread | 28.5 pts | **18.8 pts** |

Other measured facts:

- **Latency**: whole audio front end runs 87x faster than real time. 77.5 ms
  median for a 7.4 s clip; encoder is 92.5% of it, our adapter 7.5%. Streaming
  at 320 ms chunks keeps up with 6x headroom; 79 ms tail after speech ends.
- **Barge-in**: overlap head best F1 81.0%; catches 84.7% of interruptions of
  the agent at 1.51% false-alarm rate. Requires the self-voice flag.
- **Weak heads**: speaker_change F1 37.4%, turn_end F1 43.8%. Not production
  ready. Likely cause identified but not yet fixed: they were trained on
  binary frame labels while exact per-speaker identity was available and
  discarded.
- **Reference points on identical clips**: MiniCPM-o 4.5 native **1.903%**;
  stock whisper-medium's own decoder **2.97%**; our previous "bridge" track
  7.594%.

## What has already been tried (do not re-propose without new argument)

- **CE from random init collapses** — fluent, unrelated prose, 131% WER. The
  two-stage recipe (distil from Gemma's own audio tower to bootstrap, then CE
  to surpass it) is what works.
- **Data scale was the binding constraint early**: 10h -> 93h took WER from
  10.39% -> 3.23% (old tokenizer, matched clips).
- **Causal attention costs little on read speech** but enables streaming.
- **Domain diversity, not more LibriSpeech**, is the current lever: the model
  is near whisper-medium's own decoder on read speech but 5x worse on meetings.
- **Encoder swap to large-v3 (1280-d) is prepared but untried** — a scaffold
  node exists; ~124h is already encoded at 1280-d in the shared caches.
  Encoder and adapter are one node because the adapter is trained against a
  specific encoder width and distribution.

## Known open problems

1. Read speech regressed 3.4 pts when its training share dropped to 10%.
   Diagnosed as broad forgetting, not a decode bug.
2. Training rendered an EMPTY task instruction while every eval prepends a
   real one, so the model learned to transcribe unconditionally and stopped
   reading instructions. Fix implemented (`--prompt-variety`), not yet
   validated.
3. speaker_change and turn_end heads are weak.
4. Our streaming node scores 5.97% on a 64-clip dev-clean gate where the
   older BIDIRECTIONAL checkpoint scored 4.92% on identical clips with an
   identical denominator. Unexplained. Could be the cost of causal attention,
   could be a harness difference. Untested.
5. Only ~11.8h of meeting audio exists at 1024-d, so meeting share requires
   3-4x clip repetition.

## What I want from you

**A. Review the approach.** Where is the architecture or training recipe
leaving value on the table? Be concrete: name the file, the function, the
hyperparameter, the loss term. Rank by expected gain per unit of effort and
say what evidence would confirm or kill each idea.

**B. Attack the measurements.** This matters more than A. I have already
caught myself producing three false results: a leakage guard that silently
passed and scored a training-contaminated gate as held-out; a QA gate scored
0/12 because the transcription prompt was left applied; and a scorer that
marked correct answers wrong over hyphens and digits. Assume more of these
exist. Specifically check:
   - Is anything in `eval/` measuring what it claims to measure?
   - Is there train/eval contamination `eval/leakage_audit.py` would miss?
   - Are the WER numbers comparable across gates and across projects?
   - Am I overfitting to gates I re-read every round? (The test-clean lockbox,
     2603 clips, is deliberately untouched.)

**C. MiniCPM-o 4.5: compare honestly, then plot a route past it.**
   MiniCPM is at 1.903% on matched clips; we are at 3.136% (old tokenizer) /
   5.97% (standard tokenizer, different clips). It is a fully trained omni
   model with its own audio tower; we are an adapter between two frozen
   models.
   - Where is the 1.9% vs our number actually coming from? Encoder quality,
     adapter capacity, training data volume, the frozen-LLM constraint, or
     decode/prompting? Propose an experiment that ISOLATES each rather than
     an argument about which is likely.
   - What is the theoretical ceiling of our architecture? Whisper-medium's own
     decoder gets 2.97% on those clips, which suggests a floor we cannot beat
     with this encoder. Is that reasoning correct, or is it wrong because the
     adapter sees richer encoder states than the decoder does?
   - Where can we plausibly BEAT MiniCPM rather than match it? We already win
     on latency (87x real-time) and on exposing perception signals (barge-in,
     speaker change) that a sealed stack structurally cannot provide. Is there
     a defensible strategy that leans into those instead of chasing WER parity?

## Ground rules

- **Do not run GPU jobs.** Another agent holds the GPU. Everything here is
  readable and analyzable on CPU. `core/gpu_guard.py` will refuse anyway.
- **Do not write outside this repo.** Shared training data lives in
  `~/models/jaeger-training-data/` and is read-only to you.
- **Verify before asserting.** If you claim a bug, show the line. If you claim
  a number is wrong, show the calculation. Cite `file:line`.
- **Say "I don't know."** A confident wrong diagnosis costs more than an
  admitted gap.

Deliverable: a prioritized list of concrete changes, each with the evidence
that would confirm or refute it, plus your honest assessment of whether
surpassing MiniCPM on WER is achievable with this architecture or whether we
should be competing on a different axis.
