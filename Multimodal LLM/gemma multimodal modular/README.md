# gemma multimodal modular — the merge-prep twin

The SAME agent as `../gemma_multimodal.py`, decomposed into the structure
the real repos use (see `../../Omni Model/gemma omni`): every capability is
a NODE — like regions of a brain — each with its manifest, runtime, weights
and stats. `core/` holds shared policy and the orchestrator; `app/` runs it.

**Sync contract:** the single file stays canonical (the GUI drives it; the
family re-vendors from it). This twin tracks it by re-decomposition and
must pass the SAME selftest; parity is behavioral, verified by the shared
checks and the real-model probes.

## Nodes of the agent

    nodes/stt-whisper/       speech -> text (turbo, ceiling-exact turn path)
    nodes/stt-streaming/     streaming ASR: monotonic commits, DriftAnchor,
                             per-commit speaker labels (full-duplex mode)
    nodes/audio-duplex-io/   48 kHz AEC duplex device, barge, floor policy
    nodes/llm-gemma/         the language core + rolling conversation log
                             (its ONLY memory — there is no other)
    nodes/vision-mmproj/     image projector; composes image+text content
    nodes/tts-kokoro/        text -> 24 kHz speech chunks

    core/policy.py           wake roster, completeness, closure, follow-up,
                             Silero, model paths
    core/context.py          annotator, HOLDING, guards, [context:] line
    core/events.py           the Event contract
    core/engine.py           the orchestrator wiring the nodes
    app/run_multimodal.py    CLI: --audio plain|structured|quasi|full,
                             --barge, --selftest, --wav

The half/quasi/full duplex selection is the AUDIO PIPELINE choice
(`--audio`); vision and text flow identically through every mode.
