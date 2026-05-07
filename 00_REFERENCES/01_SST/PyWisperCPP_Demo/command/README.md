# `command.py` — Simple Wake Word + Command Demo (pywhispercpp)

A minimal Python voice assistant built on **pywhispercpp**. It listens for a wake word (e.g., “Okay Whisper”), then captures and transcribes your command with **early-stop VAD** so it feels snappy. It also includes a tiny **command router** for demo actions (time, date, hello, status).

---

## Features

- **Two-step flow:** Wake → Command
- **Dynamic windows:** Early stop on **trailing silence** for both wake and command phases
- **Robust wake detection:** Token-window scan (punctuation tolerant) + optional fuzzy similarity
- **Quick resets:**
  - If you only say the wake phrase, skip command capture (optional)
  - If there’s **no speech** after wake, abort quickly
- **Clean logging:** Toggle `[HEARD]`, `[HEARD CLEAN]`, `[COMMAND]`, `[RESULT]`, timestamps
- **Demo actions:** Regex-matched responses (time/date/hello/status). Easy to extend

---

## Requirements

pip install pywhispercpp sounddevice numpy

- **macOS:** Grant microphone permission to your terminal/IDE.
- **Linux:** You may need portaudio/ALSA/PulseAudio configured (handled by sounddevice).

---

## Run

python3 command.py

Optional: set your input device by editing CONFIG["CAPTURE_ID"] (use -1 for default).

---

## Key Configuration

Edit the CONFIG dict at the top of command.py.

CONFIG = {
  # --- Model & Performance ---
  "MODEL_NAME": "medium.en",
  "N_THREADS": 4,

  # --- Audio ---
  "CAPTURE_ID": -1,      # input device id (-1 = default)

  # --- Transcription ---
  "LANGUAGE": "en",
  "TEMPERATURE": 0.4,

  # --- VAD / Early Stop (Command) ---
  "VAD_FRAME_MS": 200,
  "COMMAND_MIN_MS": 700,
  "COMMAND_MAX_MS": 8000,
  "COMMAND_SILENCE_MS": 700,

  # --- Wake Window Early Stop ---
  "PROMPT_MIN_MS": 400,
  "PROMPT_MAX_MS": 3000,
  "PROMPT_SILENCE_MS": 400,

  # --- Wake Word ---
  "WAKE_WORD": "Okay Whisper",
  "WAKE_WORD_SIMILARITY": 0.7,
  "WAKE_ALIASES": ["okay whisper","ok whisper","hey whisper","whisper"],
  "WAKE_REQUIRE_AT_START": False,
  "WAKE_MAX_TOKENS": 10,

  # --- Wake-only / No-speech quick reset ---
  "WAKE_ONLY_QUICK_RESET": True,
  "WAKE_ONLY_RESPONSE": "Yes?",
  "NO_SPEECH_RESET_MS": 400,

  # --- Output & Logging ---
  "PRINT": {
    "HEARD_RAW":   True,
    "HEARD_CLEAN": True,
    "COMMAND":     True,
    "RESULTS":     True,
    "DEBUG":       False,
    "TIMESTAMPS":  True,
    "TIME_FORMAT": "%H:%M:%S.%f"
  },
}

---

### Tuning Tips

- **Snappier:** lower PROMPT_SILENCE_MS to 300–350, NO_SPEECH_RESET_MS to 300
- **Noisy room:** increase VAD_FRAME_MS to 300 and COMMAND_SILENCE_MS to ~900–1100
- **Speak fast?** keep COMMAND_MIN_MS ~600–700 to avoid truncation

---

## Example Session

Wake-only (fast reset):

16:28:56.091 [LISTENING] Say the wake word to begin...
16:28:57.338 [INFO] Speech detected, processing...
16:28:57.740 [HEARD] 'Okay, Whisper.'
16:28:57.740 [HEARD CLEAN] 'Okay, whisper.'
16:28:57.740 [WAKE WORD] 'Okay Whisper' detected (score=1.00, stt=312 ms)
16:28:57.740 [ACTION] Yes?
16:28:57.740 [LISTENING] Say the wake word to begin...

Wake + command:

[WAKE WORD] 'Okay Whisper' detected (score=1.00, stt=305 ms)
[LISTENING] For your command...
[HEARD] 'Okay whisper, what time is it?'
[HEARD CLEAN] 'Okay whisper what time is it?'
[COMMAND] 'what time is it?'
[ACTION] 16:29:12
[RESULT] Action executed (stt=920 ms)

---

## Adding Your Own Commands

In the file, find the SIMPLE COMMAND ACTIONS (DEMO) section:

COMMAND_RULES = [
  (re.compile(r"\b(what time is it|what's the time|current time)\b", re.IGNORECASE),
   lambda: datetime.now().strftime("%H:%M:%S")),
  # add more…
]

Example:

def lights_on():
    # your hardware call here (MQTT/serial/etc.)
    return "Lights turned on."

COMMAND_RULES.append(
  (re.compile(r"\b(turn (the )?lights on)\b", re.IGNORECASE), lights_on)
)

---

## Troubleshooting

- **No mic input / errors**
  - Set CONFIG["CAPTURE_ID"] to the correct device index.
  - macOS: System Settings → Privacy & Security → Microphone → allow Terminal/IDE.
- **Wake not detected**
  - Add your phrasing to WAKE_ALIASES.
  - Set WAKE_REQUIRE_AT_START=True if you only want wake at the start.
- **Still laggy**
  - Lower PROMPT_SILENCE_MS and COMMAND_SILENCE_MS.
  - Turn on PRINT.DEBUG to see whether early stop hit “silence” or “max”.
- **Over-eager cutoffs**
  - Increase PROMPT_MIN_MS/COMMAND_MIN_MS by ~100–200 ms.

---

## Notes

- VAD is energy-based (RMS) for simplicity. If your environment is very noisy, consider calibrating the RMS threshold or swapping in a proper VAD (e.g., WebRTC VAD).
- Works best with English (medium.en). Use other models if needed (update MODEL_NAME).
