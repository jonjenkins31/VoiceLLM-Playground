# Omni Full-Duplex GUI (local, in-process) — BOTH pipelines

The local answer to the official Omni Full-Duplex web demo
(https://minicpmo45.modelbest.cn/omni): one PySide6 window, no server, and a
**selectable engine** at the top:

| engine | what runs | output |
|---|---|---|
| MiniCPM-o 4.5 | in-process ctypes engine, model decides LISTEN/SPEAK at 1Hz | text + its own voice |
| Jaeger · built-in tower | gemma-4-E4B's own audio tower via MLX (`jaeger_agent_omni`) — sealed donor, baseline | text only |
| Jaeger · OWNED seam | MiniCPM's Whisper encoder → OUR trained adapter → Gemma (`gemma-backbone/mlx_audio_streaming.py`) — **the strategic track**: we own the junction, new heads graft here | ledger transcript today; replies/voice as the seam grows |

`OWNED_ADAPTER=<path.npz>` trials a candidate adapter (e.g. the sparse
vox1375 merge) without touching the promoted production default.

The GUI owns NO model — it is a front-end over those two engines.
**INPUT on the left** (camera, mic or paced file replay, system-prompt text) —
**OUTPUT on the right** (decisions/turns, conversation, metrics). Bottom bar
mirrors the official demo: Force Listen · Pause · Stop · ● Start · Rec
(Rec saves the exact session mic PCM to `runtime/capture_*.wav`).

## Status: native duplex WORKS

Confirmed 2026-08-20 via `--selftest`: a 5s spoken question pushed at
wall-clock pace, then silence — the model chose SPEAK on its own, answered
("Paris.", text + voice), and went back to listening. Burst-fed audio never
triggers SPEAK: **real-time pacing is required.** Decision latency ~150–280ms
per 1s frame on M1 Max.

## Run

```bash
../../.venv/bin/python omni_duplex_gui.py              # the GUI
../../.venv/bin/python omni_duplex_gui.py --check      # no-model sanity (fast)
../../.venv/bin/python omni_duplex_gui.py --selftest 25  # real engine, headless
```

Needs: the 12GB GGUF at `~/models/MiniCPM-o-4_5-gguf/`, and the shim —
`bash "../Minicpm 4.5o /native/build.sh"` (which needs llama.cpp-omni built,
see that script's header).

## What to know before testing

* Engine load is slow (~12GB); watch the status line. All llama.cpp spam goes
  to `runtime/engine.log`.
* Text input rides in as the session system prompt (the engine's duplex API
  has no per-frame text channel) — applied when you press Start.
* "Send video" runs the vision encoder: one 448px JPEG per 1s frame.
* No AEC in this GUI — leave "mute mic while assistant speaks" ON with
  speakers, or use headphones and turn it off for true talk-over.
* If the engine falls behind realtime the queued seconds are shown, and
  anything dropped is counted on screen — never silently.
