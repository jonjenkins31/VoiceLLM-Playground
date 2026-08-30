# Jaeger Voice Architecture Test

One app, two selectable backends, identical everything else. The question it
exists to answer:

> Does MiniCPM-o 4.5 give a noticeably more natural, lower-latency,
> interruption-capable conversation than Whisper → LLM → Kokoro?

```
A0  mic → VAD → pywhispercpp → TEXT → llama.cpp → TEXT → Kokoro → speaker   (sequential)
A1  same three models, concurrent event-driven pipeline — see STREAMING.md
B   mic → VAD → [ MiniCPM-o 4.5 ] → speaker                                (native s2s)
```

Three backends, not two: A1 exists so "is MiniCPM better?" is not accidentally
answered by "our cascade was written sequentially." **A0 vs A1 isolates the
architecture; A1 vs B isolates the model.** Comparing B against A0 would credit
MiniCPM with the concurrency work.

There are only **two model architectures** here. A0 and A1 run the identical
three models (pywhispercpp, Gemma 4 26B, Kokoro) and differ only in execution.
MiniCPM-o 4.5 is one jointly-trained model whose LLM backbone is **Qwen3-8B — a
plain text model, not Qwen-Omni**. No Qwen-Omni pipeline exists in this repo.

Both share the same microphone stream, speaker stream, turn detector, noise
gate, prompts, event log and scoring. A difference in the numbers is a
difference in architecture, not in plumbing.

## Run

```bash
./run.sh                 # backend chosen at random
./run.sh --backend A0    # sequential cascade (baseline)
./run.sh --backend A1    # concurrent cascade
./run.sh --backend B     # MiniCPM-o 4.5
python report.py --out report.md   # final comparison across all sessions
./run.sh --blind         # hidden until after you score it
./run.sh --backend B --duplex   # engine's full-duplex API (experimental)
```

Commands at the prompt: `s` start · `1`-`7` scenario · `i` force interrupt ·
`c` clear · `e` export · `x` stop · `q` quit.

Prerequisites — see [../omni/README.md](../omni/README.md) for the model
download and the `llama.cpp-omni` build. `run.sh` builds the C shim if missing.
Backend A needs the Gemma GGUF at the path in `app.py`.

## Files

## The backends ARE the apps

The harness does not re-implement any pipeline. Each backend is a thin adapter
(mic/speaker/metrics wiring) around the code the standalone app actually runs,
so a benchmark result for a backend is a result for the app:

| backend | runs | which is the app |
| --- | --- | --- |
| A0 | `voice_companion_sequential_halfduplex.think()/load_llm()/load_tts()` — imported, not copied | `voice_companion_sequential_halfduplex.py` |
| A1 | `core/streaming/*` workers | `voice_concurrent_fullduplex.py` |
| B  | `core/omni_native` engine | `omni/voice_omni.py` |

What the adapters change, identically for all three: no wake word, and one
shared audio stack (`core/audio_io.py`, duplex + AEC — the same stack
`voice_sequential_fullduplex.py` pioneered). `voice_sequential_fullduplex.py` itself has no separate backend: its
brain is A0's (same `think()`, same models) and its distinguishing layer —
duplex AEC audio — is now the harness's shared stack, so it is covered by
construction.

| File | Role |
| --- | --- |
| `app.py` | UI, orchestration, blind A/B, rating, export |
| `backends/base.py` | `VoiceBackend` — the only thing the UI knows about |
| `backends/legacy.py` | A0 adapter around `voice_companion_sequential_halfduplex.py` |
| `backends/legacy_streaming.py` | A1 adapter around `core/streaming` — see [STREAMING.md](STREAMING.md) |
| `backends/minicpm.py` | B adapter around `core/omni_native` |
| `audio_io.py` | shared mic + speaker + turn detector |
| `metrics.py` | event log and derived latencies |
| `hardware.py` | machine inventory, embedded in every session |
| `scenarios.py` | the seven preset experiments |
| `sysmon.py` | CPU / RAM / load sampling during a run |
| `report.py` | final A0/A1/B comparison table + the eight answers |
| `test_ab_test.py` | checks the latency maths and the interface. No mic needed. |
| `test_streaming.py` | checks cancellation, chunking, backpressure. No mic needed. |

Seven concurrent tasks: mic capture (audio thread) → VAD/barge-in → inference
(executor) → audio generation (backend thread) → playback (audio thread) →
event logger → UI. The mic callback never blocks on inference or playback.

## Why blind mode matters

You already expect MiniCPM to be the exciting one. Scoring naturalness while
knowing which system is running would measure that expectation. `--blind` picks
at random, hides the label, takes your 1–10 scores, and reveals the backend only
after `ratings.json` is written.

## Metrics

Every stamp uses `time.perf_counter()`. Two response numbers are reported side
by side, and the gap between them is the point:

| Metric | Definition |
| --- | --- |
| **Response latency** | end-of-turn detected → first audible speech |
| **Perceived latency** | last meaningful user audio → first audible speech |
| **Endpoint cost** | the difference — what the turn detector itself costs |
| Interruption latency | user starts interrupting → assistant audio stops |
| Recovery latency | interruption → corrected response starts speaking |
| Conversation gap | assistant stops → user starts again |
| Dead air | neither party audible, between turns |

### Interruption attribution — read this one

The application can always stop the speaker. That is **not** evidence the model
noticed. These are logged as separate events and never merged:

| Event | Means |
| --- | --- |
| `speaker_playback_cancelled` | we flushed the speaker queue (application) |
| `generated_audio_cancelled` | we told the engine to stop (application) |
| `model_continued_receiving_audio` | the model ingested audio while speaking |
| `model_detected_interruption` | **the model itself** left SPEAK |
| `model_changed_semantic_response` | its answer actually changed |

`metrics.json` reports `model_level_barge_in_demonstrated`, which is true only
if `model_detected_interruption` was recorded. A unit test asserts an
application flush can never set it.

Reporting only response latency would hide the cascade's 700 ms of deliberate
waiting, which is the largest single component and precisely what a native
duplex model should remove.

Failure counters: ASR errors, model errors, audio underruns/overruns, TTS
failures, model crashes, missed and false interruptions.

Each session writes:

```
results/2026-08-19_141530_session_B/
    metadata.json      backend, hardware inventory, config
    events.jsonl       every timestamped event
    metrics.json       derived per-turn and summary
    ratings.json       subjective scores (after rating)
    user_audio.wav     16 kHz
    assistant_audio.wav 24 kHz
    transcript.txt
```

## Findings so far

Measured on this machine. Latency numbers below are from headless harness runs
with synthesized input; the live conversational numbers are what this app is for.

**1. Which MiniCPM implementation was selected**

`llama.cpp-omni` (tc-mb) with the official OpenBMB `MiniCPM-o-4_5-gguf` Q8_0
weights, loaded **in-process via ctypes** — no HTTP server, no subprocess.

The official PyTorch+CUDA demo was rejected for two concrete reasons: it is
CUDA-first, and it pins `transformers==4.51.0` while this venv runs 5.14.1,
which Kokoro and faster-whisper depend on. llama.cpp-omni is the path OpenBMB
themselves point to for macOS, and it is Metal-accelerated.

**2. Does true simultaneous listening/speaking work?**

**Not yet demonstrated.** The plumbing is verified: `push_frame` is genuinely
non-blocking (13 frames submitted in 1 ms), per-frame LISTEN/SPEAK decisions
return in order, and `stop_speak()` is bound. But fed recorded speech plus
digital silence, the model returned LISTEN on every frame and never spoke.

Ruled out: `force_listen_count=3` is by design and only covers the first three
frames; the duplex system prompt is applied. Leading hypothesis is that
digital-zero silence is out of distribution — real rooms have a noise floor.
**Running `--duplex` with a live microphone is the outstanding test**, and this
app is how to run it. The UI's "Full duplex" row reports honestly which mode is
actually active, so a duplex run that silently degrades cannot be mistaken for a
successful one.

Backend B therefore defaults to **simplex** (turn-based), which is verified
working end to end.

**3. Measured time-to-first-audio**

~1.6–1.7 s in-process (Q8_0, audio-only, M1 Max). Breakdown: prefill ~0.25 s,
first text token ~0.65 s, then Token2Wav at RTF ~0.47 with the HiFiGAN vocoder
on CPU.

For reference OpenBMB publish <650 ms TTFT on an M4 Max. M1 Max is a generation
below their listed support, so treat ~1.7 s as this machine's number.

**4. Interruption latency**

Instrumented (`user_barge_in` → `assistant_audio_stopped`) but not yet measured
live — it needs someone talking over the assistant. Scenarios 2 and 6 drive it.

**5. GPU / VRAM**

Apple Silicon has no discrete VRAM; the GPU shares the 32 GB unified pool.
Q8_0 omni stack ≈ 12 GB resident, leaving room to run Backend A alongside.
`hardware.py` reports this rather than inventing a VRAM figure.

**6. Compromises required**

- M1 Max is below the recommended chip generation for full duplex (M4 Max 24 GB).
- The engine writes generated speech to WAV files even in-process; that is its
  own audio path, so Backend B reads from disk while Backend A gets PCM buffers
  directly. This favours **A**, so it does not flatter the conclusion we are
  testing for.
- Backend B's simplex mode uses the same shared turn detector as A, so both pay
  the identical 700 ms endpoint cost. Only `--duplex` can remove it.

**7. Comparison against the legacy pipeline**

Pending live runs. On the headless numbers so far MiniCPM is **slower** to first
audio than the streamed cascade, so the case for it rests on conversational
quality — interruption, prosody, hesitation handling, voice cloning — not speed.
That is exactly why the blind subjective scores matter as much as the timings.

## Known limits

- Backend A cannot ingest audio while speaking; whisper.cpp works on complete
  utterances. `full_duplex` reports `False`, which is the honest answer.
- `BARGE_FRAMES = 4` (~120 ms of voiced audio) gates barge-in. It sets a floor
  on measured interruption latency — subtract it when comparing to published
  figures.
- No camera/video. Audio only, deliberately.
- Nothing here touches Jaeger's agent, tools, memory, or motor control.
