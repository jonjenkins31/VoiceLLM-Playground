# Gap analysis against jaeger_agent_omni (2026-08-27)

End-to-end read of the parallel repo — nodes, gates, runtime, training, docs —
to find capability GemmaOmni is missing. Written from their files, not from
memory.

## The thing to know first

They imported OUR 41M checkpoint and improved it by **weight interpolation**:
"JaegerOmni 41M Medium — 10% interpolation from the frozen import toward
Jaeger's retained room continuation". Results: **3.97% on the untouched
test-clean lockbox (51,311 words)**, 4.92% clean64, 34.18% AMI.

Two consequences:

* **Model soup is a technique we have not tried and it is nearly free.**
  Averaging two checkpoints trained on different distributions recovered
  broad-corpus accuracy without retraining. Our round-1 model regressed on
  read speech; interpolating it toward the pre-rebalance keypoint is an
  obvious, cheap experiment — no training, just a weighted parameter average
  and a benchmark run.
* **They have spent the test-clean lockbox.** Ours is still untouched. That is
  now a genuinely scarce asset and should stay sealed until a candidate is
  selected.

Where we are AHEAD on the same gate: their interpolated model scores 34.18% on
ami64; our round-1 domain rebalance scores **26.15%**. Domain-balanced
training beat weight interpolation on meeting audio by 8 points. The two
approaches are complementary, not competing.

## What they have that we do not

### Signal gates — we have NOTHING here
`gates/` is a deliberate second registry, separate from `nodes/`, on the
principle that "a deterministic DSP gate is not made better merely by
replacing it with a trained network."

| gate | what it does | our status |
|---|---|---|
| `silero-vad` | speech probability + admission decision | **missing** |
| `speex-aec` | subtracts known playback from mic PCM | **missing** |

We have no VAD and no echo cancellation. Every WER number we have is on
pre-segmented clips; nothing in GemmaOmni decides when audio starts or stops,
or removes our own voice from the microphone at the signal level.

### Runtime capability

| module | what it provides | our status |
|---|---|---|
| `endpoint.py` | automatic turn-end so audio can stream continuously and the turn closes itself; documented as beating MiniCPM's turn-taking by **2.28x** | we have a `turn_end` HEAD (F1 43.8%, weak) but **no endpoint policy** |
| `duplex.py` | time-interleaved modality loop, reproducing MiniCPM's omni ordering on native Gemma | **missing** |
| `speaker.py` | CampPlus speaker embeddings for conversation identity | we just added an identity HEAD; no enrolment/retrieval |
| `aec.py` | echo-cancellation integration | **missing** |
| `interaction.py`, `reporting.py` | interaction state + telemetry | **missing** |
| `token2wav_service.py` | speech synthesis service | **missing** |

### Session engineering (pure latency/quality wins, no training)
From `PIPELINES.md`: persistent Gemma KV cache across turns, exact
abandoned-reply rewind, bounded 12 s / 1 s-overlap windowed prefill for
continuous speech, full-path warmup, encoder-only Whisper loading.

We do encoder-only loading. We do **none of the rest**. The windowed prefill
matters most: our causal adapter recomputes attention over the whole prefix
per chunk, which is O(n^2) in turn length — fine for 20 s turns, not for a
five-minute session.

### Output path
`kokoro-tts` (working, text-input) and `gemma-minicpm-hidden-talker`
(experimental, consumes Gemma hidden states; 10/12 semantic, 2040.9 ms first
audio). We have **no TTS at all**. GemmaOmni is perception-only.

### Evaluation discipline
`PARITY_SCORECARD.md` — a generated, checkpoint-pinned MiniCPM comparison with
the rule "never copy a best value from another checkpoint".
`PRODUCTION_TESTING.md` — a canonical five-model gate.
Five-minute duplex soak sessions. **We have run no soak test of any length.**

## What we have that they do not

Worth stating, because it defines where to compete rather than catch up.

* **Causal streaming trunk with perception heads.** Barge-in F1 81.0%, 84.7%
  recall on interruptions of the agent at 1.51% false alarms.
* **Self-voice as a model INPUT rather than DSP subtraction.** Their AEC stress
  result is stated plainly in their own docs: "32-room CPU AEC stress currently
  fails (19 false barges, 41% recall)". We solve the same problem differently —
  the agent knows its own playback frame-by-frame and is told so directly. Our
  84.7%/1.51% is on synthetic echo and must be validated on real rooms, but the
  approach does not depend on acoustic subtraction succeeding.
* **Speaker identity supervision.** Their docs say "distinct speaker separation
  fails". We now emit per-frame `speaker_index` (0/1/2/both) plus attributed
  transcripts from the mixes, and derive speaker-change from identity rather
  than learning a 2%-positive binary target.
* **Domain-balanced training with measured allocation**, leakage audit by clip
  id, and per-clip failure-shape analysis.
* **Real meeting overlap data**: 20 h of AMI segmented locally into 8.0 h clean
  + 6.3 h genuinely overlapped, against the 3.8 h that previously existed.

## Priorities

**Do next (high value, we are blind without them):**

1. **Endpointing.** Without it there is no always-on pipeline, only clip
   scoring. Our `turn_end` head is the learned half and it is weak; their
   `endpoint.py` shows the policy half works. This is the single biggest
   functional gap.
2. **Weight interpolation.** Cheapest possible experiment. Interpolate
   round-1 (good on AMI, regressed on read) toward the pre-rebalance keypoint
   (good on read) and sweep the ratio. They demonstrated it works on our own
   weights. No training required.
3. **VAD gate.** Admission control; also the precondition for honest
   always-on latency measurement.

**Then:**

4. **Windowed prefill + KV cache across turns** — required before any
   five-minute claim; our O(n^2) prefix recompute will not survive a long
   session.
5. **Five-minute duplex soak.** We have never run one. Unknown territory,
   and unknown territory is where the embarrassing failures live.
6. **AEC as a complement, not a replacement.** Our self-voice flag is the
   model-level answer; a signal-level gate handles the residual. Their result
   suggests DSP alone is insufficient, which is an argument for our approach,
   not against theirs.

**Deliberately deferred:**

7. **TTS.** Real gap, but the audio-in path is not finished and the recipe we
   would use (owned adapter between two frozen models) transfers directly.
   Finish perception first.

## Honest note on comparison

Their PIPELINES.md is careful about what parity means, and the same care
applies to us: "answer-ear parity, not full production parity". We are further
from production than they are — no VAD, no AEC, no endpointing, no TTS, no
soak test. We are ahead on meeting-domain WER, on streaming perception
signals, and on evaluation hygiene. Neither list is the whole system.
