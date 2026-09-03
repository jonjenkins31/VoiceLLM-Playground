# gemma omni v2 — parallel + series, like neurons

V1 (`../gemma omni`) proved the series channel: stock Whisper encoder → a
trained adapter → frozen Gemma. Its flaw, found while building the cascaded
voice family: the paralinguistic context (speaker, still-speaking, wake) was
bolted BEHIND the transcription layer — recovered from a representation that
had already discarded it, with rigid downstream logic.

V2 is the multi-stream refinement. Two channels run from the same audio:

    SERIES   (semantic):  audio ──▶ whisper ──▶ adapter ──▶ Gemma
    PARALLEL (paraling.): audio ──▶ frame-rate NN heads ──▶ fusion ──▶ Gemma
                                    · speaker embedding / ID
                                    · turn state (speaking, end-of-turn)
                                    · wake spotting BY WAVEFORM, not text
                                      (one-shot enrollment: match embeddings
                                       against enrolled templates — no STT,
                                       no mishearing, no hallucinated wakes)

They converge at fusion, which will feed Gemma through its OWN small
projection (separate context tokens), so each channel trains independently
— the neuron picture: converging pathways, not a premixed signal.

## Nodes

Same contract as v1 (`node.json` manifest, `runtime.py:build`, own weights),
plus a `stats/` dir per node — every session appends what the node measured
about itself. All v0 runtimes are HAND-CODED baselines vendored from the
measured voice family (fingerprint = the drift-anchor-benchmarked v2;
turn state = the live-verified endpoint family). Each is the yardstick its
trained replacement must beat, and each folder is where those weights land.

| node | slot | rate | v0 status |
|---|---|---|---|
| para-speaker-embed-v0 | para_perception | frame (0.6 s cadence) | hand-coded fingerprint + centroids; centroids persist in weights/ |
| para-turn-state-v0 | para_perception | frame (30 ms) | energy envelope + end-of-turn pressure |
| para-wake-spotter-v0 | para_perception | frame (0.3 s cadence) | query-by-example template match; `--enroll` is ONE-SHOT; ceiling stated in manifest |
| semantic-whisper-v0 | audio_perception | utterance | pywhispercpp large-v3-turbo, endpointed by turn-state |
| fusion-context-v0 | fusion | utterance | fused record + [context:] line; the separate-adapter seam |

## Run

    python run_v2.py --selftest            # no models, no audio
    python run_v2.py --enroll jaeger x.wav # one-shot wake enrollment
    python run_v2.py --wav session.wav     # deterministic full pipeline
    python run_v2.py --mic                 # live

## Training story

The structured voice family logs (speaker, holding, addressed, prosody,
boundary + outcomes) are the labeled supervision for every para head; the
wake and speaker heads share one contrastive embedding when trained. The v1
training stack (`../gemma omni/training/`) is the machinery; these folders
are where each head\'s weights, config, and stats live so they can be
trained, evaluated, and promoted independently.


## 2026-09-02 — the graph converses

Ten nodes now: the three series channels (whisper, mmproj vision, typed
text), the three para heads, fusion (+wpm/+energy for graph-evidence
guards), llm-gemma, tts-kokoro, and the 48 kHz AEC duplex device.

    python run_v2.py --converse half            # mic closed while speaking
    python run_v2.py --converse quasi --barge stop  # open mic + AEC + barge
    python run_v2.py --converse full            # + streaming: live forming
                                                #   preview, mid-turn commits
    python run_v2.py --enroll jaeger clip.wav   # one-shot waveform wake

The duplex ladder mirrors the cascade family (01/03/04) tier for tier, so
the omni graph and the multimodal baseline are compared like for like.

Beat-the-baseline gates live in WHITEPAPER.md — the trained heads replace
the v0s row by row, never before clearing their number.


## The training side lives here now — v1 dissolved 2026-09-02

Standalone and independent, per design: v1's entire model training stack MIGRATED
in — core/ (model internals + node registry), training/, eval/, tests/,
docs/, research/, native_runtime/, the trained nodes (stream-bargein-93h:
3.136% WER, 81% barge F1 — weight hashes verified post-move), checkpoints/
(21 GB, gitignored), benchmark_results/, artifacts/. The registry now
speaks all three node kinds; `nodes/profiles.json` gained `agent-graph-v0`
(the ten v0 nodes on, trained trained nodes off until they clear their
gates). v1's superseded app layer is in `../_archive/`. One folder, one
model program: training produces a node → its gate clears → the graph mounts it.


## 2026-09-02 — the NN path IS the app now

`--converse` defaults to `--semantic nn`: audio → whisper ENCODER → trained
adapter → **Gemma decodes** — no text seam, no whisper decoder. Smoke-run
on this machine: a 4.0 s utterance transcribed verbatim in 3.68 s
(front-end 1.42 s, TTFT 1.67 s), `SMOKE-OK`. The v0 whisper-text node is
relabeled `text_fallback_only` (`--semantic text`) and disabled in the
`agent-graph-v0` profile; the trained node is enabled. The output side
(reply text → Kokoro) remains the known cascade seam — that is the next
trained replacement, per the whitepaper.


## 2026-09-02 (later) — one Gemma, direct reply

`--converse` now defaults to `--reply nn`: the SAME model that receives
the audio embeddings answers them in one generation (HEARD + REPLY),
probed at 1.4–1.6 s warm turns / 0.44 s TTFT vs ~5.5 s for the two-Gemma
cascade. The GGUF Gemma loads lazily only for typed/image turns. The only
text seam left is reply → Kokoro.
