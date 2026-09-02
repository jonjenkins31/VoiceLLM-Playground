# Multimodal LLM

Text, vision and audio in — text and audio out — from **several separate
models joined by a plain text channel**.

That last clause is the whole distinction. Three folders in this repo look
similar from the outside and answer different questions:

| | inputs | outputs | models | folder |
|---|---|---|---|---|
| **Voice LLM** | audio | audio | cascade | `Voice LLm production` |
| **Multimodal** | text · vision · audio | text · audio | several, joined by **text** | this folder |
| **Omnimodal** | text · vision · audio | text · audio | **one** unified model | `Omni Model` |

Voice LLM is one channel: half-duplex and full-duplex tests of an
audio-centric assistant. This folder is that work taken one step further —
more input types, still independent models. `Omni Model` replaces the text
channel between them with a shared embedding space.

Multimodal and omnimodal accept the same inputs and produce the same outputs.
**Keeping them in separate folders is what makes them comparable**: any
difference you measure is the architecture, not the app.

## Files

    gemma_multimodal.py    THE APP (2026-09-01): one engine, text + vision +
                           audio in, text + audio out. Ears selectable among
                           the four live-verified voice pipelines — in the
                           GUI as Half / Quasi / Full duplex buttons, in the
                           CLI as --audio plain|structured|quasi|full. Full
                           duplex applies to EVERY input: typed text during
                           agent speech barges per the floor policy, images
                           attach mid-speech and ride the next turn.
                           This is the cascade the omni models must beat.
    multimodal_gui.py      the window (--check · --audio X · --selftest)

The classic engines (gemma_halfduplex.py, gemma_fullduplex.py) are in
`_archive/` — the halfduplex file is gemma_multimodal's vendored ancestor.

Neither engine imports Qt, so the code the window drives is the same code the
terminal and the tests drive.

```
IN   text   ──┐
     vision ──┼──>  Whisper ─ text ─ Gemma ─ text ─ Kokoro  ──>  OUT  text
     audio  ──┘                                                       audio
```

## Running it

```bash
python multimodal_gui.py             # the window
python multimodal_gui.py --check     # are the models and devices present?

python gemma_halfduplex.py          # the same engine, from a terminal
python gemma_halfduplex.py --wav f.wav
python gemma_halfduplex.py --selftest    # policy + wiring, no models loaded
```

The engine has no Qt import on purpose: the code the window drives is the same
code the terminal and the tests drive, so a GUI-only bug has nowhere to hide.

## Self-contained on purpose

This folder imports **nothing** from anywhere else in the repo. The turn-taking
policy — the wake roster, the environment gate, sentence completeness, closers,
and the contextual follow-up window — is vendored into `gemma_halfduplex.py` as
47 definitions lifted by dependency closure from
`voice_halfduplex.py`, under a marked section.

It is a copy, not an import, and that is deliberate. These apps exist to be
compared, so no folder may be able to change another one's behaviour by
accident. Copy this directory anywhere and it runs:

```bash
cp -R "Multimodal LLM" /tmp/x && cd /tmp/x && python gemma_halfduplex.py --selftest
```

The cost is real and worth stating: a policy fix has to be applied in both
places. The benefit is that neither app can break the other, and either can be
moved, copied or deleted without consulting the rest of the repo.

## Duplex — strict definitions in [../DUPLEX.md](../DUPLEX.md)

The two engine buttons select **different pipelines**, not one pipeline with a
flag, so switching needs a restart.

| | `gemma_halfduplex.py` | `gemma_fullduplex.py` |
|---|---|---|
| mic while speaking | closed | open, with AEC |
| interruptible | no | yes |
| transcribes while speaking | no | **yes** |
| structure | one loop | 5 workers on an event bus |
| owns the audio device | no — feed it frames | **yes** — see below |

The third row is the whole difference — and the strict grade is worth
stating plainly: **under the "when does the LLM learn what you are saying"
test, `gemma_fullduplex.py` is quasi with overlapped ASR, not cascaded full
duplex.** The recogniser transcribes during your turn (that is the fast
reply), but the LLM only sees text after the endpoint fires. Cascaded needs
monotonic streaming ASR or speculative LLM rollback; native (Moshi-class)
sidesteps the text channel entirely — the GemmaOmni bet.

### Why full duplex owns the microphone

Acoustic echo cancellation needs the played samples as a **sample-aligned
reference inside the same callback that captures**. That is why
`gemma_fullduplex.py` opens its own duplex stream and why its `push_audio()`
accepts frames and ignores them, saying so once. A caller feeding its own audio
would be handing the canceller a signal it has no reference for, and the agent
would hear itself. The engine emits `mic` events so a GUI can still draw what
it hears.

`gemma_halfduplex.py` has no such constraint — with the mic closed while
speaking there is no echo to cancel, so it takes whatever frames you give it.

## Not yet verified

Vision loads (`mmproj-gemma-4-E4B-it-BF16.gguf` attaches, `--check` confirms
it) but no image has been sent through it and scored. Everything else here has
been exercised headless; the acoustic behaviour of full duplex in a real room
has not.


## Where the baseline stands vs the MiniCPM-o 4.5 omni reference (2026-09-02)

Probed end-to-end with real models (scratchpad mm_probe*.py); MiniCPM
figures from `../Omni Model/Minicpm 4.5o /README.md`, measured on this
machine. Unmeasured cells say so.

| | gemma_multimodal (this app) | MiniCPM-o 4.5 (omni reference) |
|---|---|---|
| architecture | cascade: turbo → text → Gemma E4B → text → Kokoro; seams are text | true omni: APM embeddings → Qwen3-8B → hidden states → CosyVoice2 |
| text in + memory | PROBED: name+number recalled across turns (rolling 8-exchange history) | rounds via server; memory unmeasured here |
| vision in | PROBED: mmproj sees a red square; image memory is TEXT-ONLY (model forgets shown images — stated limitation) | model supports vision; unexercised in the voice client |
| voice in→out | PROBED: wake → reply → follow-up with memory, turns split at 500 ms | works, turn-based client |
| time-to-first-audio | ≈2.0–2.6 s typical (500 ms endpoint + turbo decode + think ~0.7–0.8 s + Kokoro) | **~1.6 s** (700 ms hangover + 650 ms first token + CPU vocoder) |
| duplex ceiling | cascaded full duplex WORKING (streaming ears, barge ~360 ms, floor policy; sim 5/5 + live) | native full duplex: plumbing verified, **model has not yet chosen to speak** (LISTEN×13 headless) |
| tone/prosody | reconstructed: [context:] line (speaker, pitch, wpm, holding) | native — in the embeddings, no reconstruction needed |
| turn-taking safety | HOLDING, self-voice rejection, hallucination + garble guards — all live-verified | the model's own turn-taking head; unproven in this repo |
| STT accuracy lineage | ceiling-exact turn path (2.78/1.18% clean WER, measured) | no text seam to measure; e2e WER unmeasured here |

Honest summary: the omni is ~0.5–1 s faster to first audio and carries tone
natively — that is the architecture bet paying out. The cascade currently
has the broader WORKING surface: all three inputs probed, conversation
memory probed, four duplex tiers functional, and a turn-taking safety layer
the omni lacks. The omni's flagship capability (native full duplex) does
not yet function here. The baseline earns its name: every row it claims is
measured, and the omni must beat it row by row.
