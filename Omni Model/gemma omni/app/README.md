# Full-duplex app

Two complete pipelines behind one interface, on the same mic and the same
turn-taking, so the comparison is of the models and nothing else.

    gemmaomni   mic -> whisper encoder -> our adapter -> Gemma-4 E4B -> Kokoro
    minicpm     mic -> MiniCPM-o 4.5 native (own tower + Qwen)      -> Kokoro

## Run

    python app/duplex_app.py --selftest                    # no mic, no models
    python app/duplex_app.py --backend gemmaomni --file X.wav   # one turn
    python app/duplex_app.py --backend minicpm   --file X.wav
    python app/duplex_app.py --backend gemmaomni           # live microphone

Useful flags: `--no-tts`, `--silence-ms`, `--bargein-threshold`,
`--instruction`, `--node`.

## What it exercises that the benchmarks do not

Every WER number in this project came from pre-segmented clips read off disk.
Nothing decided when a turn started or ended, nothing heard the agent's own
voice, and nothing had to keep up in real time. This runs those parts.

**Endpointing** is energy-based on 20 ms frames — deliberately simple, because
we have no VAD node and a plain gate is more honest than pretending to one.
Thresholds round UP to whole frames: 500 ms against 20 ms frames silently
becomes 480 ms otherwise, shortening every turn invisibly.

**Barge-in** feeds the agent's own playback to the perception heads as the
`self_speech` flag, so "someone interrupted me" is separable from "that is my
own voice" without acoustic echo cancellation. Measured 81.4% F1 on real AMI
overlap. This is the first place it runs live.

## The asymmetry, on purpose

MiniCPM is a sealed stack: it cannot expose per-frame overlap, speaker change
or turn-end, so `perceive()` returns nothing and barge-in falls back to
energy. GemmaOmni reports all three because the seam is ours. That difference
is a reason the comparison is worth running, not a defect in the harness.

## Measured, file mode, same clips

    q03  gemmaomni 1021 ms  "The capital of France is Paris."
         minicpm   1291 ms  "The capital of France is Paris."
    q07  gemmaomni 1549 ms  "Five times five is twenty-five."
         minicpm   1246 ms  "Five times five is twenty five."

Full loop with speech out: 597 ms to answer, 2.66 s to speak.

## Not built

No neural VAD, no signal-level AEC, no persistent KV cache across turns. The
causal trunk recomputes attention over the whole prefix per chunk — O(n^2) in
turn length, fine for short turns, unproven over five minutes. Do not read a
long-session result from this without fixing that first.
