# omni/ — native speech-to-speech (MiniCPM-o 4.5)

Audio in, audio out, one model. No Whisper, no Kokoro.

```
cascade:  mic → VAD → whisper → TEXT → llama.cpp → TEXT → kokoro → speaker
omni:     mic → VAD → [ MiniCPM-o 4.5 ] → speaker
```

| File | What it is |
| --- | --- |
| `voice_omni.py` | Turn-based client over the HTTP server. **Works today.** |
| `omni_native.py` | In-process ctypes bindings. No server, no subprocess. Duplex API. |
| `native/omni_shim.cpp` | `extern "C"` wrapper — libomni's symbols are C++-mangled, so ctypes can't bind them directly. |
| `native/build.sh` | Builds `libomni_shim.dylib`. |
| `test_voice_omni.py` | Offline checks always; live round-trip when the server is up. |
| `assets/question.wav` | Kokoro-synthesized test input, so the tests need no microphone. |

## Is this actually a different architecture, or just a faster pipe?

Different, though it reuses pretrained parts. **The seam moved.**

| | cascade | omni |
| --- | --- | --- |
| Components | Whisper + llama.cpp + Kokoro | Whisper-medium encoder + Qwen3-8B + CosyVoice2 decoder + Token2Wav |
| Joined by | **text strings** | **hidden states** |
| Trained | separately | jointly |

The Whisper *decoder* — the half that produces text — is not used. The encoder
(APM) emits embeddings projected straight into the LLM's hidden space. On the
output side the TTS module reads LLM **hidden states** through a semantic
projector, not a text string. From a real run's log:

```
LLM->TTS: text='The capital of France is Paris.', n_tokens=7,
          hidden_size=28672, n_embd=4096      # 28672 = 7 tokens x 4096 dims
```

Text tokens still exist, but interleaved with speech tokens rather than as a
barrier. So the flow is:

```
audio → [APM] → embeddings → [LLM] → hidden states → [TTS] → audio tokens → [Token2Wav] → 24kHz wave
```

Your read was right, with one correction: the **input** side is continuous
embeddings, not discrete audio tokens. The output side is discrete audio tokens
→ vocoder, as you assumed.

Why that matters beyond tidiness: text erases tone, emphasis, and hesitation
before the LLM ever sees them, and each text seam is a synchronization barrier —
Whisper must *finish* before llama starts. Here nothing has to finish first.

## Fully local — no server

`omni_native.py` loads the engine into the Python process via ctypes.

```bash
bash native/build.sh          # needs llama.cpp-omni built first
```

```python
from omni_native import OmniNative, MEDIA_AUDIO

with OmniNative(llm_path, output_dir, media_type=MEDIA_AUDIO, duplex=True) as eng:
    eng.begin(ref_audio=None)        # ref_audio clones that speaker's voice
    eng.push_frame(wav)              # ~1s of audio, returns immediately
    r = eng.wait_frame()             # r.is_speak -> LISTEN or SPEAK, r.text
    eng.stop_speak()                 # barge-in: cut the current utterance
```

### The server was never the lag

Measured on this machine, loopback HTTP round trip: **median 0.554 ms, p99 0.804 ms**
— about 0.03% of a 1.6s time-to-first-audio. Removing it is worth doing for
deployment simplicity (one process, no port, no orphaned server), not for speed.

The real latency budget in the turn-based client:

| | cost | fixed by |
| --- | --- | --- |
| `SILENCE_HANGOVER_MS` — waiting to be sure you stopped | **700 ms** | full duplex (never waits for end-of-turn) |
| Token2Wav, RTF ~0.47 (HiFiGAN vocoder is on CPU) | ~450 ms/s of speech | quantization / vocoder on GPU |
| LLM first token | ~650 ms | faster chip |
| WAV file handoff | tens of ms | — (engine writes audio to disk by design) |
| HTTP | 0.5 ms | in-process |

Note the engine writes generated speech to `round_NNN/tts_wav/wav_N.wav` even
in-process. That is its own audio path, not something the binding adds.

## Full duplex: status

**The plumbing works. The model has not yet chosen to speak.**

Verified working in-process:

- `omni_c_init` + `omni_duplex_session_begin` — loads and starts the pipeline
- `push_frame` is genuinely non-blocking — **13 frames submitted in 1 ms**
- `wait_frame` returns a per-frame LISTEN/SPEAK decision, in push order,
  with per-frame timings (189 ms → 2147 ms across a 13-frame stream)
- clean teardown, no leaks, Metal buffers released

Not yet working: fed `assets/question.wav` (5 speech frames) plus 8 frames of
digital silence, the model returned LISTEN for all 13 and never spoke.

Ruled out:

- `force_listen_count = 3` — the engine forces LISTEN on the first 3 frames by
  design (stops a mic-open transient from triggering speech). Frames 4–13 were
  genuine model decisions.
- Missing system prompt — the duplex default *is* applied
  (`"Streaming Duplex Conversation! You are a helpful assistant."`).

Leading hypothesis: **digital-zero silence is out of distribution.** A real room
has a noise floor and real speech has natural decay; a hard cut to exact zeros
is not something the turn-taking head was trained on. The Comni reference demo
drives this from a live browser mic at real-time pace.

Next test, which needs a microphone and so could not be run headless: feed live
mic frames at 1 Hz wall-clock into `push_frame` and watch whether it flips to
SPEAK. If it does, the duplex loop is a small amount of glue on top of what is
already here. If it doesn't, the next suspect is frame pacing — the 1 Hz
decision cadence may assume real-time arrival rather than a burst.

## Gotchas (each cost real debugging time)

0. **`stream_decode` deadlocks from turn 2 onward.** It waits with no timeout on
   a global `prefill_done`, which only the *async* LLM worker ever sets back to
   true. Prefilling synchronously (as the engine's own CLI does) means nothing
   re-arms it: turn 1 consumes the initial `true`, turn 2 hangs forever. The
   shim sets `prefill_done = true` before each decode — accurate, since our
   prefill really has finished by then. Symptom: first exchange works, the app
   then freezes with no error.
0b. **Generated WAVs are named `wav_{round*1000 + i}.wav`.** A player that
   counts from `wav_0` each turn silently plays nothing from round 1 on. Scan
   the directory instead of assuming the index.
0c. **The engine defaults to CHINESE system prompts.** `omni_set_language()`
   exists in `omni.cpp` but is missing from `omni.h`, so it must be declared in
   the shim. Without it, English speech gets Chinese replies.

1. **Build with `-DLLAMA_OPENSSL=OFF`.** With OpenSSL found, the server builds an
   `SSLServer` from `--ssl-file-cert`/`--ssl-file-key`, which default to empty.
   `listen()` fails and the process exits **0** after printing only
   "Omni HTTP server starting..." — reads as a clean start, not a crash.
2. **Always pass `-c` / `n_ctx`.** No default. At `n_ctx=0`, init and prefill
   both report success and decode silently returns nothing.
3. **Prefill `cnt=0` yourself** — that call installs the system prompt. Over HTTP
   `omni_init` does not do it (it parses `voice_audio` then never passes it on).
4. **`audio_path_prefix` is a full path, not a prefix.** The engine's CLI does
   the `%04d` composition; the HTTP API does not.
5. **The SSE stream is text only.** Speech appears as WAV files; watching that
   directory *is* the streaming audio path.
6. **`decode()` returning ≠ speech finished.** `generation_done.flag` in the
   same directory is the real completion signal.
7. **Duplex needs `async = true`** or the pipeline threads never spawn. The shim
   sets it whenever `duplex=True`.

## Voice cloning

The WAV handed over on the `cnt=0` prefill (HTTP) or to `begin(ref_audio=...)`
(native) becomes the reference voice. That is the entire mechanism — a few
seconds of clean speech is enough.
