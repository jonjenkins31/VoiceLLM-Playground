pre-structured_voice_halfduplex.cpython-311.pyc — bytecode of the 726-line pre-2026-08-31 voice_halfduplex.py (imported the monolith, C920 mic, medium.en). Source was untracked and rewritten in place; this pyc is the recoverable artifact.

2026-09-01 — the pre-ladder demos, superseded by numbered apps 01–04:
- voice_preview_stream_halfduplex.py — the 2670-line monolith; its LLM/TTS/wake/policy sections are VENDORED into 01–04 (docstrings that say "vendored from voice_preview_stream_halfduplex" mean this file)
- voice_quasi_fullduplex.py — AEC/AudioIO/barge source, vendored into 03/04
- voice_fullduplex.py — old full duplex, superseded by 04 (streaming engine + drift anchor)
- voice_live_preview_halfduplex.py / voice_chunked_preview_halfduplex.py — stubs that set LIVE_STT/MODE_LABEL globals on the OLD voice_halfduplex; broken since the rebuild (those globals no longer exist)
- turntaking_test.py — standalone turn-taking/addressing mic experiment; subsumed by the structured annotator (02/03/04 and command 05)
- tests/ (six suites) — imported the monoliths above; run_tests.sh now runs the four apps' selftests instead. tests/results/ (measurement provenance) stays in place.
