# Voice LLM — one channel, three ways to take turns

Audio in, audio out. Three complete apps that answer the same question — *how
should a voice assistant take turns?* — and answer it differently.

They are **standalone on purpose**. Each file vendors what it needs and runs on
its own, so a change to one cannot silently break the others. The duplication
is the feature: these exist to be compared, and a shared abstraction would
average away the very differences being measured.

For text + vision + audio, see [`../Multimodal LLM/`](../Multimodal%20LLM/)
(several models joined by a text channel) and [`../Omni Model/`](../Omni%20Model/)
(one unified model).

## The three

| file | architectural name | pipeline |
|---|---|---|
| `voice_halfduplex.py` | **H0 turn-based half duplex (plain)** | REBUILT 2026-08-31 on command_wakeword/04: large-v3-turbo, wake/Command CLI, transcript-only to the LLM — the A/B control |
| `voice_halfduplex_structured.py` | **H0S turn-based half duplex (structured)** | base command_wakeword/05: + speaker ID, voice-change endpoint, HOLDING, [context:] line to the LLM (`--plain` to disable) |
| `03_voice_quasi_fullduplex_structured.py` | **Q quasi full duplex (structured)** | base 02 + Speex AEC duplex stream, barge-in (≥0.02 rms · 300 ms), adaptive follow-up window |
| `04_voice_fullduplex_structured.py` | **F cascaded full duplex (structured)** | streaming engine + drift anchor ears; recogniser runs while speaking; utterances aggregated from monotonic commits |
| `voice_live_preview_halfduplex.py` | **H1 preview-streaming half duplex** | disposable preview + authoritative final |
| `voice_chunked_preview_halfduplex.py` | **H1B chunked-preview half duplex** | two-second disposable preview + authoritative final |
| `voice_preview_stream_halfduplex.py` | **H2 preview-stream/incremental-ASR half duplex (experimental)** | rolling Whisper assembly; not accuracy baseline |
| `voice_quasi_fullduplex.py` | **Q quasi full duplex** | open mic + AEC + barge-in; turn-based understanding |
| `voice_fullduplex.py` | **F cascaded full duplex** | concurrent incremental ASR → LLM → TTS |

The controlled Home-command variants keep the same half-duplex response stack,
microphone, endpoint, STT model, LLM, and voice. Their only difference is live
STT, so they can be run side by side to measure its effect:

| file | duplex | experiment |
|---|---|---|
| `voice_halfduplex.py` | half | Silero opener + 0.055 cap + AGC + final-only large-v3-turbo (04 base, plain) |
| `voice_halfduplex_structured.py` | half | same ears + annotator, voice-change split, context row CLI (05 base) |
| `voice_live_preview_halfduplex.py` | half | same baseline + provisional live medium.en |
| `voice_chunked_preview_halfduplex.py` | half | same baseline + Live_Mic demo's cumulative 2 s preview cadence |

The former rolling `voice_halfduplex.py` is now physically named
`voice_preview_stream_halfduplex.py`. Quasi/full-duplex imports were updated to
that explicit shared runtime until its common policy and VAD pieces are later
extracted into a neutral library module.

Two axes, and they are independent — which is the thing most easily confused.
Full definitions in [../DUPLEX.md](../DUPLEX.md); the strict test is **when
the LLM learns what you are saying**, not what the microphone does.

- **Half** — mic paused during TTS. Strict turn-taking; nothing to cancel.
- **Quasi** — mic open with AEC and barge-in. It *detects* you mid-reply and
  stops, but every turn is endpointed before the LLM sees a word. Most
  shipped voice AI is this, described as full.
- **Cascaded full** — streaming ASR commits stable tokens, the LLM consumes
  them while you are still talking. **Nothing in this folder is here yet**:
  `voice_fullduplex.py` overlaps *transcription* with your turn (that is the
  734 ms reply), but the LLM still waits for the endpoint — strictly, it is
  quasi with overlapped ASR. Crossing over needs monotonic streaming ASR or
  speculative LLM rollback (see DUPLEX.md).
- **Native full** — one model, audio in and out concurrently (Moshi-class).
  Out of scope for a cascade by definition.

**Sequential vs concurrent** is the other axis: do the stages run in order,
or at once? Concurrency buys overlap (and the ordering bugs that come with
it); duplex is about the audio path. You do not need the whole pipeline
running at once to be interruptible.

Measured, not asserted:

| | definitions | threads | loops |
|---|---|---|---|
| `voice_preview_stream_halfduplex` | 127 | 2 | 3 |
| `voice_quasi_fullduplex` | 121 | 2 | 3 |
| `voice_fullduplex` | 216 | 7 | 11 |

Why "sequential full duplex" reads as a contradiction and is not one: **duplex
describes the audio path, sequential describes the compute path.** You do not
need the whole pipeline running at once to be interruptible — knowing that
someone started talking is RMS plus VAD on one cheap thread, and it does not
require understanding them. That is exactly why the middle row is *quasi*: the
audio is genuinely bidirectional, the thinking is not.

### Why there is no fourth app

`voice_quasi_fullduplex_variant.py` was removed. It shared 75 of its 76
definitions with `voice_quasi_fullduplex.py` and contributed one private
helper — but it was missing `looks_complete`, `split_sentences` and the whole
`IncrementalTranscriber` / `SentenceCommitter` path. In behavioural terms that
means it had **no completeness gate**: it would answer half a question, which
is one of the five things these apps exist to get right. Its own header called
its extra classes "UNWIRED scaffolding — defined, never started" and declared
itself "redundant".

It is in git history if the comparison is ever worth redoing.

## Which to use

**Start with `voice_live_preview_halfduplex.py`.** It preserves the
most accurate measured final-turn path while adding a disposable live preview.
Use `voice_halfduplex.py` as its final-only accuracy and latency
control. The older `voice_preview_stream_halfduplex.py` rolling assembler remains useful as an
experiment, but its stitched rolling transcript is not the production accuracy
reference: Whisper is a batch model, and provisional revisions must not become
authoritative conversation text.

Choose full duplex only if being interruptible matters more than the echo
problem being solved for free. Choose the concurrent one only if the latency
difference is worth seven threads to you.

## What they all do

Five stages, one question each. Only `speech` + `committed` + `addressed`
reaches the LLM; everything else is heard and **logged**, because an agent that
silently discards the room is indistinguishable from a broken one.

    1. HEAR        is there voice?                 Silero VAD, 0.30 open / 0.125 close
    2. CATEGORISE  silence / environment / self / speech
    3. STATE       forming, or committed?
    4. CONTEXT     was it addressed to me?         wake phrase, or follow-up window
    5. RESPOND     answer, or log and stay quiet

Every bug in this folder's history was two of those stages collapsed into one.
The worst folded proximity into stage 1, so a quiet syllable ended its own
turn — a detector answering "was that near me" when it was asked "was that
speech".

The follow-up window is contextual, not a fixed timer: 15 s after a plain
statement, 27 s when the agent asked *you* a question, 36 s deep in an
exchange, capped at 45 s. Conversation is a state, and "bye" ends it.

## Running

```bash
python voice_halfduplex.py
python voice_live_preview_halfduplex.py
python voice_chunked_preview_halfduplex.py
python voice_preview_stream_halfduplex.py
python voice_quasi_fullduplex.py
python voice_fullduplex.py

./run_tests.sh                          # 4 suites, no models or microphone
python turntaking_test.py               # endpointing only, loads instantly
python tests/room_suppression_test.py --seconds 120
```

`turntaking_test.py` is the tuning loop: no LLM, no TTS, a live level meter,
and it prints the exact moment it decides a turn ended and why. Use it for
anything endpointing-related rather than iterating through the full app.

`tests/room_suppression_test.py` is the one test the automated suite
structurally cannot do — play a conversation nobody addresses to the agent and
count the replies. Target zero. Last measured: **0 false wakes over 120 s** of
two-person speech.

## Home-command half-duplex evaluation

The Home Assistant Command demo felt faster and more accurate locally for a
measurable reason: it was listening to a different signal.

| | H2 incremental-ASR experiment | H0/H1 Home-command standard |
|---|---|---|
| Microphone | CoreAudio default | `HD Pro Webcam C920`, resolved by name |
| Measured idle signal | Elgato feed around 0.09 RMS, including program audio | webcam around 0.008 RMS |
| False content observed | Whisper produced `(dramatic music)` from the default feed | stable quiet input during direct-run test |
| Endpoint | 350 ms after a settled sentence; otherwise 1800 ms | fixed 500 ms after speech |
| STT | `large-v3-turbo`, incremental preview | `medium.en`, authoritative full-turn decode |
| Startup arguments | optional LLM selector | none required |

The result does **not** prove the smaller whole-turn STT path is generally more
accurate than large-v3-turbo. The dominant improvement is that the home-command
path uses the clean physical microphone instead of the program-audio input.
The baseline performs no transcription while the user speaks. Its live-STT
twin uses the same single medium.en model allocation for both stages: it decodes
a current snapshot every 550 ms and displays that text only in the provisional
LIVE area. At endpointing, the final request invalidates and aborts any
speculative pass, takes priority on the same model lock, and decodes the complete
captured turn. Only this authoritative result is committed, logged, wake-matched,
or sent to Gemma. There is no second preview model.

The two reference scripts named `Live_Mic_Transcription.py` and
`Live_Mic_transcribe_demo2.py` have the same executable algorithm. Their shared
method is represented once, without duplicate production files, by
`voice_chunked_preview_halfduplex.py`. It waits for two-second
chunks before replacing the cumulative provisional phrase. Its final path is
still the identical complete-turn medium.en decode; the demo's three-second
phrase timer is not trusted as commitment.

A live end-to-end run on 2026-08-30 confirmed the whole variant, not only the
mic gate. It recognized the fuzzy wake transcript `Okay, whispering can you
hear me?`, answered through Gemma and Kokoro, and then accepted three contextual
follow-ups without another wake phrase. The first, graph-warming STT pass took
391 ms; the next three took 67, 65, and 92 ms. The measured endpoint was 480 ms
in that run; frame rounding was subsequently corrected so the configured
500 ms is now 17 x 30 ms = 510 ms rather than silently rounding down. The same
run rendered `tic-tac-toe game` approximately as `tic-tac-tog-ing`, a concrete
example of why the variant was subsequently upgraded from tiny.en to medium.en.

The variant intentionally imports the canonical response and conversation
functions. That keeps Gemma, Kokoro, wake routing, history, and half-duplex
playback identical so live A/B testing isolates the capture and STT choice.
All microphone selection and calibration code remains inside the variant
itself; there is no microphone setup module and pressing Run requires no
arguments.

The model-aligned STT rules and the acceptance contract for a future genuinely
streaming recognizer are documented in [`STT_MODEL_CONTRACT.md`](STT_MODEL_CONTRACT.md).

## Wake phrases

Deliberately broad for demos: 105 phrases from 5 prefixes (`ok`, `okay`, `hey`,
`yo`, `hi`) and 21 names including `jaeger`, `google`, `siri`, `alexa`,
`jarvis`, `computer`, `gemini`, `claude`. Every phrase is **two words on
purpose** — a bare name fires on "the google results were wrong" and "my
computer crashed". `WAKE_MATCH_THRESHOLD = 0.78`; raise toward 0.85 if a
television trips it.

## Known gaps

- Only the half-duplex app has been verified in a real room. The full-duplex
  pair have never had their echo cancellation tested against actual speakers.
- Barge-in latency has never been measured with a stopwatch.


## The ladder (refined 2026-09-01)

Three product tiers; each rung adds one capability:

| tier | file | adds |
|---|---|---|
| half duplex | `01_voice_halfduplex.py` | simple turn-based: wake -> whole turn -> reply, mic dead while speaking. Its known cost: a premature reply cannot be interrupted — that is the tier, not a bug |
| quasi full duplex | `03_voice_quasi_fullduplex_structured.py` | STRUCTURED CONTEXT (speaker ID, HOLDING, [context:] line) + BARGE-IN. The defenses stack here: padded endpoint reduces premature submits, HOLDING prevents them, barge recovers the rest |
| full duplex | `04_voice_fullduplex_structured.py` | everything + STREAMING: the recogniser runs while it speaks; utterances aggregate from monotonic commits (drift-anchored engine) |

`02_voice_halfduplex_structured.py` is not a product rung — it is the
RESEARCH vehicle: the vendor-parent of 03 and the only app that can isolate
"does structure help WITHOUT barge-in" (run it `--plain` vs default, same
ears, same mouth). HOLDING's turn-taking value is proven live (it fixed the
cut-off-mid-thought failure); the [context:] line's effect on reply quality
is UNMEASURED until that A/B is run.


## Verified 2026-09-01 — simulated end-to-end campaign (real STT+LLM+TTS)

Scripted audio devices drove full conversations through the real apps —
Whisper turbo, Gemma E4B, Kokoro, with a second synthesized voice
(am_adam) as the user. All scenarios green:

| scenario | result |
|---|---|
| 01: wake -> reply -> follow-up (no wake) -> dismissal | 4/4 |
| 02: + HOLDING — "So what I want to know is… (pause) …capital of France?" drew exactly one reply, none during the pause | 6/6 |
| 03 clean: wake -> MID-REPLY BARGE -> interruption answered -> dismissal | 4/4 |
| 03 echo: 35% of jaeger's own audio looped into the mic | 2/2 — no hallucination loop |
| 04: barge cut playback (✂), interruption transcribed WHILE speaking, answered; dismissal closed | 5/5 |

Bugs the campaign found and fixed (each was invisible to selftests):
- wants_reply required ALL turns complete — a held thought, continued and
  finished, never got answered. Now the FINAL turn decides (02/03/04).
- 04's reply decision only ran on governor pause-flush — an utterance fully
  committed by decode-stability was never considered. Now a 1.5 s quiet
  period with an unconsidered aggregate triggers consideration.
- BargeMonitor's consecutive-streak reset meant real speech (inter-word
  dips) rarely barged. Now windowed majority: 10 loud of the last 12 frames.
- Whisper silence artifacts ("Thank you.") + AEC echo leakage caused a
  reply feedback loop live. Fixes: density-gated stock-phrase guard
  (family-wide incl. the transcriber tools), post-reply drain (03), and
  self-voice rejection — the apps fingerprint their own Kokoro output and
  reject matching turns near playback (03/04).

Still needing a human: real-room AEC behavior, barge feel at your mic gain,
and reply latency perception. Harness: scratchpad sim_family.py / test03_sim.py.


## External review closed — 2026-09-01

An independent agent review filed 8 findings (4 high / 4 medium); all
verified real, all fixed, all revalidated:

1. event-only sentences desynced the streaming ledger — events now ledger
   and drive the trim, never the transcript (engine, 4 carriers)
2. 04 leaked ambient talk into the next wake command — cold wake keeps only
   the command; denied aggregates clear; 12-turn bound
3. AGC could lift room noise above its own gates — `_agc_gain` noise-floor
   clamp (0.010 ceiling), 8 carriers
4. `_drain_old` bypassed the event guard + annotation seam — both wired
5. last-label-wins on batched commits — per-span label FIFO
6. question splits orphaned annotations (dropped follow-up instructions) —
   pieces re-seed the annotation, 4 carriers
7. conversation depth never reset — reset at farewell + expiry (03, 04)
8. playback interrupt raced the PortAudio callback — local-ref + flag-first

Same pass: farewell-then-close in all four apps, and the 48 kHz duplex
stream (Kokoro at native quality; mic/AEC decimate to 16 k on one clock).

Post-fix revalidation: WER matrix BYTE-IDENTICAL to pre-fix (drift anchor
sweep holds: 19.59/19.55/28.73/41.38); sims 4/4, 2/2, 5/5, 6/6; selftests
14/48/55/21 + reference chain green.
