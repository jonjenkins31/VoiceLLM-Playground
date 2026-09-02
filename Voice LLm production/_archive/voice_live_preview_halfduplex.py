#!/usr/bin/env python3
"""Home-command half-duplex with provisional live medium.en transcription.

Press Run; there are no arguments. This is the controlled live-STT twin of
``voice_halfduplex.py``. Both use the same microphone calibration,
510 ms endpoint, medium.en model, Gemma response path, and Kokoro voice. This
entry point changes only the provisional live-transcription switch.

The same medium.en model produces the preview and the authoritative final
transcript. Preview text is display-only and may revise. Endpointing preempts
speculative work; only the complete-turn result is committed or sent to Gemma.
"""

from __future__ import annotations

import voice_halfduplex as app


def main() -> int:
    app.LIVE_STT = True
    app.MODE_LABEL = "PREVIEW-STREAMING HALF-DUPLEX [H1]"
    return app.main()


if __name__ == "__main__":
    raise SystemExit(main())
