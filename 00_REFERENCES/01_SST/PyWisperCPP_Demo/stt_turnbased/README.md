# stt_turnbased — turn-based transcription (trimmed 2026-08-31)

Two tools remain. Everything else was tested live and benchmarked, scored
below, and moved to `../_archive/` (recoverable, nothing deleted).

## The tools

| file | evidence |
|---|---|
| **`01_turnbased_transcript.py`** | head-to-head winner: **213 words / 6% mid-sentence ends** in 40 s of two-speaker room audio; durable log in `logs/`; selftest 4/4 |
| **`02_turnbased_transcript_structured.py`** | same engine, readable dialogue paragraphs inferred from questions, reply cues, and longer pauses; no timestamps or invented speaker labels; selftest 10/10 |

Both are wake-free views over the same
`../command_wakeword/02_turnbased_command.py` capture, calibration,
endpointing, and authoritative transcription functions. They differ only
after text is committed: raw turn lines versus inferred dialogue paragraphs.

## Segmentation benchmark (JFK 120 s, medium.en, scored vs whole-file decode)

| strategy | WER | mid-sentence cuts | RTF |
|---|---|---|---|
| fixed 3 s windows | 7.2% | **28%** | 0.13× |
| VAD turns (this folder's gate) | 8.1% | **7%** | 0.15× |

Fixed windows lose at the boundaries, not the words — that is what
"cut off mid-word" was. Four files decoding on a forced 3 s timer moved to
`../stt_streaming/` as the cadence streamers they are.

## Final ranked scorecard (live, two-speaker room audio)

| rank | file | words | mid-sentence | verdict |
|---|---|---|---|---|
| 1 | 01_turnbased_transcript.py | 213/40s | 6% | **keep** |
| 2 | 02_turnbased_transcript_structured.py | (same engine) | — | **keep** |
| 3 | pywhispercpp_microphone_refactored.py | 22/40s, mostly "(clicking)" | 100% | archived — beat once, collapsed in rematch |
| 4 | microphone_vad_with_logging.py | transcribed, buried in logger spam | — | archived — redundant |
| 5 | kotoro_realtime_print_improved.py | 0 transcripts (crash fixed, still silent) | — | archived — broken |
| 6–9 | 01, 02, simple VAD ×2 | 0 transcripts after two fix rounds | — | archived — deaf; port, don't patch |

## PRODUCTION VERDICT — 2026-08-31 (large-v3-turbo, normalized WER, fair harness)

| stream | TB WER | model ceiling | gap |
|---|---|---|---|
| clean210 | **2.78%** | 2.78% | **+0.0** |
| clean576 | **1.18%** | 1.18% | **+0.0** |
| AMI (gain-normalized) | **23.2%** | ~26.5%* | **beats it** |

*isolated-utterance decode; not a true ceiling for conversational fragments.

**The turn-based mechanism MEETS its production bar (≤ ceiling+0.5) on every
stream** — ceiling-exact on clean speech, best-in-session on conversation,
robust to gap profile (stress ≈ natural). Three earlier "failures" were all
harness bugs: synthetic gaps, a prompt cascade (since reverted), and
calibration measuring speech as the noise floor.

**One deployment requirement discovered:** the engine's absolute energy
floor (0.012) sits above quiet sources — AMI headset audio (rms 0.002–0.006)
went 92.8% WER until input gain was staged to ~0.05. Production deployments
MUST normalize input gain, or the floor should become calibration-relative
(the Silero opener already guards against noise opening turns). <1% absolute
WER is not attainable: the model floor is 1.18–2.78% on clean speech.

**Final setup (2026-08-31), both files:** large-v3-turbo · Silero opener · 0.055 cap · no cross-turn prompting.
