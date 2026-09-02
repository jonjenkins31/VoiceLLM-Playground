# command_wakeword — wake word + command apps

Rebuilt 2026-08-31: each numbered app is a **faithful copy of a verified base
pipeline** plus one marked wake/command section. Same fuzzy matcher everywhere
(prefix + name ≥ 0.78 similarity, misheard-name rescues: yeager→jaeger etc.).
Re-vendor from the base when it improves; the divergence sections are marked
in-file.

None speak — per DUPLEX.md that makes them simplex; add TTS and a mic-pause
discipline to graduate one to half duplex.

## The three pipelines (base → command file)

| file | faithful base | the ONLY divergence | selftest |
|---|---|---|---|
| `04_turnbased_command_transcript.py` | `../stt_turnbased/01_turnbased_transcript.py` — production-verified turn ears (large-v3-turbo, Silero opener, 0.055 cap, AGC, system-default mic; ceiling-exact WER, see that README) | wake-aware `render_line`: "Command: «wake» rest (phrase score)" vs dim "Ignored (no wake)" | 5/5 |
| `05_turnbased_command_transcript_structured.py` | `../stt_turnbased/02_turnbased_transcript_structured.py` — full LLM context layer: speaker ID + confidence, HOLDING state, prosody/disfluency/latch/audio-health, JSONL sidecar | the annotator's existing `addressed` field promoted to a block boundary: an addressed turn closes the open block, flushes itself immediately as `"addressed command"` (ending any HOLD), and renders with a COMMAND TO AGENT header | 16/16 |
| `06_streaming_command.py` | `../stt_streaming/01_streaming_transcript.py` — the monotonic commit-and-trim engine + StreamGovernor (the specialist, not the default — see that README's verdict) | committed sentences pass through `label_commit`: `[ CMD … ] <- phrase score`. Only COMMITS are labeled, never the pending tail, so a CMD label never retracts — a wake hit mid-turn is already safe to act on | 14/14 |

**Which to use:** 04 for plain command capture (best WER). 05 when the agent
needs the structured record — its JSONL rows carry `boundary ==
"addressed command"` plus the full turn context, and the HOLDING rule stops
it responding while the user is still explaining. 06 only when mid-turn
command detection matters more than WER.

## Not yet migrated

| file | capture | status |
|---|---|---|
| `01_Home_Assistant_Command.py` | own loop: calibrated RMS windows + 0.5 s buffer | works; should re-vendor 04's base section — second copy of the same ears without the loud-room cap |
| `03_smart_home_assistant.py` | own loop: WebRTC+energy dual gate | verified live; same recommendation, third copy |

Every gate bug otherwise gets fixed three times — which is exactly what
happened the week deafness was fixed separately in 03, in the transcript
wrappers, and worked around in the demo.

## History

- `02_turnbased_command.py` (ancestor of 04/05's wake layer) archived
  2026-08-31: functionally identical to 04 — one purpose, one file.
- The old 04-vs-06 head-to-head (JFK, medium.en: 13.1% vs 14.0% WER, +75
  preview passes) measured the PRE-rebuild files and was retired with them —
  do not attribute those numbers to the current pipelines. Current verdicts
  live in the base folders' READMEs (`../stt_turnbased/`, `../stt_streaming/`).
- Superseded precursors (`Home_Assistant.py`, `Command_type1.py`,
  `smarthome old.py`) live in `../_archive/`.
