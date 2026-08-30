# production/

The graduated voice loops. Everything here runs end-to-end on local models and
is meant to be copied into other projects — unlike `references/` and
`00_REFERENCES/`, which are experiments kept for their history.

| App | Pipeline | Audio | Wake | Benchmark twin |
| --- | --- | --- | --- | --- |
| `voice_companion_sequential_halfduplex.py` | SEQUENTIAL | HALF-DUPLEX (mic pauses) | "hey jaeger" | **A0** |
| `voice_sequential_fullduplex.py` | SEQUENTIAL | FULL-DUPLEX (AEC, barge-in) | "hey jaeger" | A0's brain |
| `voice_concurrent_fullduplex.py` | CONCURRENT | FULL-DUPLEX (AEC, barge-in) | "hey jaeger" | **A1** |
| `voice_sequential_fullduplex_variant.py` | HYBRID (experimental) | FULL-DUPLEX | "hey jaeger" | — |
| `omni/voice_omni.py` | NATIVE S2S (one model, no stages) | turn-based today; duplex experimental | none | **B** |
| — | Full-duplex apps reuse the companion's measured Silero, closure, committed-trigger, and follow-up policy while retaining their own audio/AEC and scheduling architecture. | | | |
| `ab_test/` | the benchmark: thin adapters around the apps above | | | |
| `tests/` + `run_tests.sh` | all automated checks | | | |

**Start from `voice_companion_sequential_halfduplex.py`** unless you specifically need to interrupt
the assistant mid-sentence. Half duplex is simpler, has no AEC tuning, and
cannot hear itself.

```bash
../.venv/bin/python voice_companion_sequential_halfduplex.py # wake: "hey jaeger"
../.venv/bin/python voice_sequential_fullduplex.py          # same wake word, plus barge-in
../.venv/bin/python test_voice_gate.py
```

Run them from this directory — each imports `voice_gate` as a sibling module.

## How they stay quiet in a noisy room

Three layers, cheapest first. Anything rejected early never costs a model call,
which is what keeps latency low when the TV is on:

1. **Silero VAD** — measured speech probability with 0.30/0.125 hysteresis.
2. **Non-speech filter** — drops Whisper's `[BLANK_AUDIO]`, `(clicking)`,
   `[typing sounds]`.
3. **Wake phrase** — fuzzy-matched, two words minimum. A bare name matches far
   too much TV dialogue.

After a reply, a contextual 15/27/36/45-second window accepts a turn only when
it starts before the fixed cutoff. Detected room speech never renews it.

## Knobs

Every one of these is physical — mic gain, speaker volume, and room size move
them. Defaults are a starting point, not a target.

| Constant | Where | Raise it when | Lower it when |
| --- | --- | --- | --- |
| `WAKE_MATCH_THRESHOLD` | `voice_gate.py` | TV dialogue trips the wake | your wake phrase doesn't fire |
| `BARGE_IN_RMS` | `voice_sequential_fullduplex.py` | she cuts herself off | talking over her stops working |
| `FOLLOWUP_WINDOW_S` | both | you want longer conversations | room noise leaks in between turns |
| `SILENCE_HANGOVER_MS` | both | it cuts you off mid-pause | end-of-turn feels sluggish |

`SILENCE_HANGOVER_MS` is 1800ms for an incomplete thought so a natural 1.5s
pause survives; settled sentences use the shorter sentence endpoint.

## Streaming transcript contract

- `voice_concurrent_fullduplex.py` live-feeds the accurate Whisper model. A
  settled sentence is assigned a monotonic index and appended to the UI/JSONL
  immediately. `ASR_FINAL` sends the complete turn to the LLM but logs only
  any unseen tail plus a text-free `context_end` marker; it never repeats the
  already committed prefix.
- The concurrent ASR engine rotates atomically at each VAD turn boundary. A
  rapid follow-up is captured by a new engine while the sealed previous turn
  flushes, so continuous capture cannot merge the two transcripts.
- The sequential apps use one Turbo context for live preview and endpoint
  finalization. `main()` consumes that committed transcript without re-decoding.
- Sequential preview uses normal Whisper segments (`single_segment=False`) so
  the always-listening timestamp trim/ledger works. At endpoint it flushes and
  reuses that rolling decode instead of running the fast model over the whole
  turn again.

This deliberately uses index-based delivery, not text de-duplication: saying
the same sentence twice is valid speech and produces two different indices.

## Transcript regression with real audio

The fast suites use fake timestamped segments. For a model-bearing check, run
the held-out LibriSpeech benchmark from the repository root:

```bash
.venv/bin/python 'Voice LLm production/tests/librispeech_realtime_benchmark.py'
```

It downloads a small speaker-balanced subset of LibriSpeech `dev-clean`, then
feeds 100 ms frames through the concurrent app's production incremental engine
and indexed terminal commit ledger. The saved report scores word error rate,
excess repeated phrases, inference throughput, first LIVE preview, and final
tail latency. Its manifest and original FLAC clips can be replayed offline with
`--manifest PATH/source_manifest.jsonl`. LibriSpeech is 16 kHz read English and
is distributed under CC BY 4.0 by OpenSLR.

The 2026-08-20 baseline used 12 held-out clips from four speakers: 0.49% WER,
zero excess repeated four-word phrases, 2.63x realtime throughput, a 2.0-second
median first LIVE preview, and a 558 ms median final-tail decode. The same code
also passes the 150-second continuous JFK regression at 99.7% same-model
coverage and 0.3% excess words. Results live under `tests/results/`.

## omni/ — native speech-to-speech

Lives in its own folder: [omni/](omni/). MiniCPM-o 4.5 via llama.cpp-omni —
audio in, audio out, no Whisper and no Kokoro, with voice cloning. Runs
in-process via ctypes (no server) or over the HTTP server.

It is a genuinely different architecture, not the same pipeline piped faster:
the components are joined by **hidden states** rather than text strings. See
[omni/README.md](omni/README.md) for the breakdown, measured latencies, the
full-duplex status, and seven gotchas that fail silently.

## Which one do I run?

- Just want a working assistant → `voice_companion_sequential_halfduplex.py`.
- Want to interrupt it → `voice_sequential_fullduplex.py`.
- Want native speech-to-speech / voice cloning → [omni/](omni/).
- Want to *decide* between the cascade and omni with real numbers →
  [ab_test/](ab_test/), which runs both behind one interface and scores them blind.

## Known ceilings

- **Inside the follow-up window, admitted speech that starts before the cutoff
  is accepted.** Silero distinguishes speech from noise, not the owner's voice
  from another person. Speaker verification is the upgrade path if that matters.
- `voice_sequential_fullduplex.py` needs a full-duplex device that will do 16 kHz mono in and
  out on one stream. Not every USB interface will.
- Full-duplex status for `omni/` is tracked in [omni/README.md](omni/README.md).
