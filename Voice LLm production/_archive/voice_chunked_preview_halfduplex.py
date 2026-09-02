#!/usr/bin/env python3
"""Home-command half-duplex using the Live_Mic demo preview cadence.

Press Run; there are no arguments. The two reference files
``Live_Mic_Transcription.py`` and ``Live_Mic_transcribe_demo2.py`` implement
the same transcription loop: accumulate the current phrase, decode it when a
roughly two-second recording chunk arrives, and replace the provisional line.

This controlled variant ports that useful behavior without importing the
demo's default-microphone bug or treating its three-second phrase timer as an
authoritative commit. It retains the C920, calibrated RMS capture, 510 ms
endpoint, one medium.en model, and complete-turn final transcription. Only the
preview cadence changes from 550 ms snapshots to two-second chunks.
"""

from __future__ import annotations

import voice_halfduplex as app


def main() -> int:
    app.LIVE_STT = True
    app.PREVIEW_INTERVAL_S = 2.0
    app.PREVIEW_MIN_SECONDS = 0.35
    app.PREVIEW_LABEL = "Live-Mic cumulative 2 s chunks"
    app.MODE_LABEL = "CHUNKED-PREVIEW HALF-DUPLEX [H1B]"
    return app.main()


if __name__ == "__main__":
    raise SystemExit(main())
