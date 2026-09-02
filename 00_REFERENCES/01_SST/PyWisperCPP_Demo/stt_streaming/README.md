# stt_streaming — toward TRUE streaming (audited 2026-08-31)

**The doctrine (from the 04-vs-06 benchmark):** preview-then-rethrow is not
streaming, it is turn-based with extra steps. True streaming = **monotonic
commits**: decode audio once, commit stable sentences permanently, trim
committed audio, never rewrite what was printed. (DUPLEX.md: "provisional vs
monotonic" — this is the ingredient cascaded full duplex is waiting on.)

## Mechanism benchmark (JFK 120 s, medium.en, vs whole-file oracle)

| mechanism | WER | midcut | decode work-ratio | verdict |
|---|---|---|---|---|
| accumulate-and-redecode | 7.2% | 38% | **3.7×** | archived — the "twice the work" flaw, measured |
| sliding window 3 s/10 s | (stitching-limited) | — | 3.2× | kept only as the upstream stream.cpp reference |
| chunked 3 s timer | 7.2% | 28% | 1.0× | honest but choppy — the four exiles from stt_turnbased |
| turn-based (04 family) | 13.1%* | 2% | 1.0× | the baseline to equal |

*gate-clipped audio; different reference condition — compare midcut and ratio.

## The tool: `01_streaming_transcript.py`

Production's incremental commit-and-trim engine (origin of the
`jfk_2026-08-20` measurements), vendored. Monotonic by construction —
selftest 9/9 proves: churn never commits, stability commits exactly once,
double flush emits nothing.

| run (JFK 120 s) | sentences | midcut | work-ratio | wall |
|---|---|---|---|---|
| medium.en, 1.0 s cadence | 11 | 18% | 9.2× | 0.52× realtime |
| medium.en, 2.5 s cadence | 9 | 22% | 5.7× | 0.25× |
| **large-v3-turbo, 2.5 s** | **14** | **14%** | **5.3×** | **0.24×** |

Transcript quality is the best of any streamer here — complete oratorical
sentences, no seams. The remaining gap is EFFICIENCY: the work-ratio is the
stability tax (each second is re-seen until its sentence stabilises; JFK's
30-word periods are the worst case — conversational speech commits faster).
Next levers, in order: adaptive cadence (skip a pass when the pending tail
did not change), tail-commit at acoustic pauses, and drain tuning.

## Archived (in `../_archive/`)

Re-decoders: `Live_Mic_transcribe_demo2`, `livestream_mic`,
`realtime_pywhispercpp_window`, `stream-3_improved`, `stream-5`,
`stream_pywhispercpp_sr(+_plus)`, `stream_pywhispercpp_hybrid`,
`real_time_transcribtion_gui`.

## Still here

`stream_pywhispercpp.py` — upstream stream.cpp port, reference only (3.2×).
The four chunked exiles — honest 1.0× decode-once, 28% midcut; superseded in
purpose by 01 but kept until it beats them on ratio too.

## AMI ground-truth benchmark (real conversational speech, true references)

60 s of consecutive AMI meeting utterances, large-v3-turbo, WER vs the
corpus's own verbatim transcripts (fillers included — harsh on everyone):

| config | WER | work-ratio | commit lag |
|---|---|---|---|
| fast (cad 2.0 / flush 0.6) | 47.0% | **0.90×** | 1.7 s |
| **standard (1.5 / 1.0) — the default** | **26.5%** | 2.08× | 3.0 s |
| accurate (1.2 / 1.5) | 23.2% | 4.44× | 5.9 s |
| turn-based (same audio, same model) | 29.3% | 0.83× | 0.9 s |

**The standard config beats turn-based on WER** at ~2× decode work — the
first streamer in this repo to close the quality gap without a turn-based
backend. The governor makes it possible: silence is never decoded, and a
1 s lull flushes-and-trims so the buffer stays short.

Found the hard way (one sentence committed 631 times at 100× ratio): the
engine's `flush()` assumes the caller resets audio afterward — the
pause-flush path must call `reset_audio()`, and now does.

Designated role: **this file is the monotonic-commit engine candidate for
cascaded full duplex** (DUPLEX.md) — its commits are exactly the "stable
tokens the LLM can consume mid-turn."

## Streaming honesty ranking (AMI true refs, pausey + zero-gap continuous)

"Really streaming?" = commits monotonic text DURING pause-free speech,
without rewriting anything already shown.

| rank | mechanism | pausey WER | continuous WER | ratio | verdict |
|---|---|---|---|---|---|
| 1 | **01_streaming_transcript (standard)** | 26.5% | **24.9%** | 2.1× | REALLY STREAMING — 18 midflow commits with zero pauses available; best quality on both streams |
| 2 | chunked-3s (the 4 timer files) | **26.0%** | 28.7% | **1.0×** | honest decode-once; excellent when pauses align with its timer, mid-word cuts on continuous speech |
| 3 | 01_streaming_transcript (fast) | 47.0% | 42.5% | 0.9× | really streaming, cheapest, not accurate enough yet |
| — | sliding window (stream.cpp port) | 175% | 178% | 3.1× | **FAKING IT — rewrote its display on 21/23 steps**; archived |

Latency (mean word wait, audio-clock): 0.9–1.7 s for all honest entries.
The turn-based method comparison lives in the earlier section; the actual
`stt_turnbased/01_turnbased_transcript.py` file has not been WER-scored —
no cross-folder file claim is made here.

## Clean-speech target (LibriSpeech clean360, true refs, 63 s narration)

| | WER | ratio |
|---|---|---|
| turn-based ceiling (each utterance decoded in isolation) | **1.85%** | 1.0× |
| streaming standard, **with committed-context prompting** | **4.63%** | 4.7× |
| streaming accurate, prompted | 8.33% | 5.7× |
| streaming standard, unprompted | 31.5% | 4.7× |

The lever: trimming committed audio deletes the decoder's left context, so
post-trim boundary words decoded cold. Feeding the last ~12 committed words
as `initial_prompt` (derived from `all_committed` at both decode sites)
took standard from 31.5% → 4.63% — under the 5% bar. Single clip, single
speaker: needs multi-clip averaging and an AMI regression check before the
number is load-bearing. Note the accurate config got slightly WORSE with
prompting — config × prompt interact; the frontier needs re-sweeping.

## Production bar — recalibrated by measurement (2026-08-31)

**<1% absolute WER is not attainable with large-v3-turbo**: the turn-based
CEILING (perfect segmentation, isolated-utterance decode, Whisper-style
normalized scoring) measured **2.64% mean across 3 clean360 speakers** (best
1.18%). The model's own floor sits above 1%. Production bars therefore:

* turn-based file: within 0.5 pt of the ceiling on the same material
* streaming file: within 1.0 pt of the ceiling, across >=3 speakers

**Status: streaming is NOT production-ready.** Multi-speaker scoring exposed
omission-under-churn: long literary sentences starve the stability rule, the
buffer caps, and content is lost (normalized WER 3.7% / 18.3% / 15.2% across
speakers vs 2.64% ceiling; the good speaker matches, the others do not).
Fixed this round: hard_flush discarded under stall — the drain path commits
instead (28.4% -> 18.3% on the worst speaker). Remaining levers are real
engineering, not tuning: bounded-staleness tail commits (commit the unstable
tail after N s regardless), span-bounded decoding, prompt-poisoning guards.

The single-clip 4.63% result stands as what the engine achieves when
stability keeps up; the multi-speaker table is why single-clip numbers are
never load-bearing here.

## Robustness matrix (current file, standard config, normalized WER)

| domain | WER | verdict |
|---|---|---|
| clean360 narration, speaker 210 | 3.7% | near ceiling |
| voxpopuli accented/formal | 8.2% | robust |
| clean360 narration, speakers 576/115 | 15–18% | **omission under stability churn** |
| AMI meetings (with prompting) | 28.7% | prompting REGRESSED conversational (was 26.5% unprompted) |

Two characterized weaknesses gate production: (1) omission when long
sentences starve the stability rule; (2) committed-context prompting helps
clean narration (31.5→4.6) but hurts conversational speech (~2 pts) — it
should be domain-conditional or gated on commit confidence, not always-on.

## Model decision + fix trial (full matrix, 2026-08-31)

| | ceiling 210 | ceiling 576 | ceiling AMI |
|---|---|---|---|
| medium.en | 4.63% | 4.14% | 43.7% |
| **large-v3-turbo** | **2.78%** | **1.18%** | **26.5%** |

**Both files default to large-v3-turbo** — better floor on every stream;
medium's AMI floor is worse than turbo's streaming output.

Two attempted fixes were TRIED, MEASURED, and REVERTED:
* TB cross-turn prompting: 92.8–93.4% WER on AMI under both models — the
  error cascade ignores model quality and sentence-boundary gating. Turns
  decode independently again.
* ST soft-cap 12 s: regressed both clean speakers (3.7→20.4, 18.3→36.1).
  Cap restored to 25 s; the omission fix must be a bounded-staleness tail
  commit, still unbuilt.

Also learned: isolated-utterance decoding is NOT a ceiling for
conversational speech — medium's streaming beat its own "ceiling" by 16 pts
on AMI because continuous context helps fragments. Ceilings are only valid
on self-contained narration.

## Current baseline (post-revert, turbo, gated prompt, cap 25) — 2026-08-31

| stream | ST WER | vs turbo ceiling |
|---|---|---|
| clean210 | 3.70% | +0.9 — **meets the production bar here** |
| clean576 | 30.18% | +29.0 — fails |
| ami | 28.73% | +2.2 — near bar |

**Sharpest finding: prompting is an amplifier, not a lever.** It rescues
starvation on one speaker (210: 31.5→3.7) and aggravates it on another
(576: 18.3→30.2), gated or not. Both symptoms share one root — stability
starvation on long sentences. Until bounded-staleness tail commits exist,
no prompt policy makes the engine speaker-stable, and the file is NOT
production-ready. The turn-based file needs its fairness-corrected scoring
(natural 0.5 s+ gaps) before its bar can even be judged.

## PRODUCTION VERDICT — 2026-08-31 (final)

| stream | ST WER | bar (ceiling+1.0) | verdict |
|---|---|---|---|
| clean210 | 3.70% | 3.78% | **PASS** |
| AMI | 28.73% | — | FAIL (TB gain-normalized does 23.2%) |
| clean576 | 30.18% | 2.18% | FAIL |

**NOT production-ready.** Root cause finally isolated (stable_passes=1
changed nothing — proof): the committer commits only at SENTENCE boundaries,
and long-period prose offers so few that the stability path is structurally
bypassed — every commit comes from the drain butchering the buffer. The
drought-flush governor rescue was tried and correctly vetoed by its own
buffer discriminator (210 restored to 3.70% exactly; 576 untouched because
its pathology is slow BAD commits, not absent ones). The fix is engine
surgery: clause-level commit boundaries when sentence boundaries are scarce.
Until then: production use is defensible for conversational and
typical-sentence material only, never for long-period prose.

## Fifth experiment: clause-boundary commits — tried, measured, REVERTED

Hypothesis: 576 starves because long periods offer no sentence boundaries;
clause commits (>=18-word units subdivided at commas) would feed the
stability rule. Result: 210 held (3.70%), AMI held (28.73%), but **576
regressed 30.18 -> 35.50%** — more commits, each locking in transient text.

**Root cause, final form: decode INSTABILITY, not commit granularity.** On
576's audio, turbo's overlapping incremental decodes never converge — the
same audio yields different text pass to pass, so any commit rule either
starves (sentences) or locks in churn (clauses). The engine's premise —
"text that repeats is true" — fails on this content class. The fix is
architectural (decode-consistency conditioning or a different incremental
design), beyond parameter or policy changes. Five attempts measured and
reverted this session stand as the map of what does not work.

## 2026-08-31: the four legacy streamers rebuilt on the verified pipeline

`pywhispercpp_microphone`, `kotoro_realtime_print_optimized`, and both
`microphone_vad_with_stats*` files now vendor 01's engine (monotonic
commit-and-trim + governor, turbo) and keep only their own presentation:
emoji log, rolling print, and the two stats-table styles. The forced-3 s
timer cores (28% mid-sentence cuts) are gone; pre-rebuild originals are in
`../_archive/pre-pipeline_*`. Each carries a 3-check monotonic selftest.
One pipeline, five presentations — a fix lands once, in 01, and is
re-vendored.

## Final folder structure (2026-08-31 audit)

| file | role |
|---|---|
| `01_streaming_transcript.py` | THE engine + reference transcript app; the full-duplex PoC seam is documented in its docstring |
| `02_streaming_realtime_caption.py` | live captions — locked-line feel verified live; word-churn honestly marked work-in-progress |
| `03_streaming_stats.py` | the same pipeline with running RTF/session statistics — the performance monitor |

Post-rebuild audit: the other three pipeline rebuilds differed from 01 by a
print statement each (emoji prefix, unbracketed lines, thinner stats table)
— purpose-duplicates, archived. One pipeline, three genuinely different
faces: transcript, captions, perf monitor.


## Drift anchor — the sixth experiment, the first winner (2026-09-01)

Hypothesis (user): voice changes could give the engine "more points to
anchor down." Measured truth: the fingerprint check is NOT a speaker-change
detector — it fires on single-speaker prosody drift — but firing it as a
flush BREAKS LONG BUFFERS, which is exactly the decode-instability failure.
The 6 s buffer floor is what made it safe (raw drift-flushing regressed
210@120s by +2.7).

| stream | base | drift anchor (≥6 s buffer) |
|---|---|---|
| clean576 @120 s (the architectural failure class) | 33.63% | **19.59%** |
| clean210 @120 s | 27.73% | **19.55%** |
| AMI meeting 1 | 28.73% | **28.73%** (0 fires) |
| AMI meeting 2 | 47.13% | **41.38%** |

Improved or tied every measured stream — unlike the five reverted fixes,
which each traded one speaker for another. Shipped as `DriftAnchor`,
default-on in 01/02 (and command 06). Harness: scratchpad vcflush.py /
vcconfirm.py, large-v3-turbo, normalized WER; absolute numbers are from that
harness's stream builds and are comparable within the table, not with the
earlier finals.

Also baked in the same day (additive, no behavior change): the engine's
`on_commit_audio` seam + `StreamAnnotator` — per-commit speaker/prosody
labels. Streaming has no endpointed turns, so structure is part of the
pipeline here, not an addon.
