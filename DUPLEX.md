# Duplex — the strict definitions

One vocabulary for the whole repo. The test is not what the microphone does —
it is **when the LLM learns what you are saying.**

| Mode | Mic during output | LLM receives input during your speech | What it is |
|---|---|---|---|
| **Half duplex** | paused | no | strict turn-taking; nothing to echo-cancel |
| **Quasi full duplex** | open (AEC) | no | barge-in: it can *detect* you mid-reply and stop — but turns are still endpointed before anything reaches the LLM |
| **Cascaded full duplex** | open (AEC) | **yes** | streaming ASR commits stable tokens → LLM consumes them while you are still talking → streaming TTS can answer while input continues |
| **Native full duplex** | open | native audio states | one model receives and generates audio concurrently (Moshi-class); it can say "mhm" without stopping listening |

Open microphone and interruption alone = **quasi**. Continuous reliable
information flowing into the LLM = **cascaded**. Most shipped voice AI is
quasi described as full.

## Where our apps actually sit

| app | grade | why |
|---|---|---|
| `Voice LLm production/voice_halfduplex.py` | half | mic paused during TTS; the reference implementation |
| `Voice LLm production/voice_quasi_fullduplex.py` | quasi | AEC + barge-in, one sequential loop |
| `Voice LLm production/voice_fullduplex.py` | **quasi, with overlapped ASR** | the recogniser transcribes *during* your turn (734 ms to reply), but the LLM only sees text after the endpoint fires |
| `Multimodal LLM/gemma_halfduplex.py` | half | same lifecycle as the reference, plus vision |
| `Multimodal LLM/gemma_fullduplex.py` | **quasi, with overlapped ASR** | vendored from `voice_fullduplex.py`; same grade for the same reason |
| `Omni Model/` (GemmaOmni) | aiming at native | audio enters the LLM as embeddings, not text |

Honest consequence of the strict test: **nothing in this repo is cascaded
full duplex yet.** The filenames say "fullduplex" because they are the fullest
duplex of their folder; this table is the grade that counts.

## Why the cascade stalls at quasi — the Whisper problem

Our live Whisper text is *provisional*: the preview rewrites itself as more
audio arrives. Feeding every changing hypothesis to Gemma would have it
reasoning from words Whisper later deletes. Crossing into cascaded requires
one of:

1. **Monotonic streaming ASR** — an ASR that commits stable tokens it never
   revises, so the LLM can consume them as they appear. (The
   `IncrementalTranscriber` / `SentenceCommitter` machinery in
   `voice_halfduplex.py` is a step here: it commits sentence-by-sentence with
   a stability rule, measured in `tests/results/jfk_2026-08-20/`.)
2. **Speculative LLM with rollback** — let the LLM run on provisional text
   and replay from the divergence point whenever ASR revises. (The
   generation-tracking in `voice_fullduplex.py` — new generation invalidates
   in-flight work — is the cancel half of this; the replay half does not
   exist yet.)

Native full duplex sidesteps the problem: no text channel, no revisions —
which is the GemmaOmni bet.

## The STT reference folders (`00_REFERENCES/01_SST/PyWisperCPP_Demo/`)

Duplex is a property of a CONVERSATION — it needs two directions. An STT demo
has one: audio in, text out. Nothing speaks, so it has no duplex at all. What
an STT style determines is **which duplex tier you can build with it**:

| folder | how it hears | duplex tier it feeds |
|---|---|---|
| `stt_turnbased/` | whole turn, then decode | **half and quasi** — both hear in turns; quasi differs only in keeping the mic open |
| `stt_streaming/` | continuously, while you talk | **cascaded full** — feed its commits to the LLM mid-turn and that IS the tier |
| `command_wakeword/` | turn-based, plus a wake word and command routing | **simplex + actions** — they act (time, date, status) but never speak, so no duplex word applies. Add TTS and they graduate to half duplex |

Two traps the names avoid: turn-based is not half duplex — it is the EAR half
duplex (and quasi) are built from. And streaming STT is not "streaming half
duplex" — it is the upgrade path OUT of quasi, blocked only by monotonic
commitment (see glossary).

## Glossary — the words the table leans on

- **simplex** — one direction only. A mic-to-text demo is simplex; so is a
  TTS demo alone. Duplex words need TWO directions to exist at all — half
  vs full is only about whether the two can happen at the same time
  (walkie-talkie vs telephone). This is why the `stt_*` folders carry no
  duplex word: there is nothing there to alternate with.
- **endpointed** — the system waits for the *end-point* of your turn (a run
  of silence) before decoding or acting. Endpointed turns are what cap a
  system at quasi: however open the microphone is, the LLM learns nothing
  until you stop.
- **barge-in** — you speak while it is speaking, and it stops. Detection
  only: cutting TTS needs no understanding of what you said.
- **AEC** — acoustic echo cancellation: subtract what the speakers are
  playing from what the microphone hears, using the played samples as a
  reference. The price of an open mic; half duplex needs none.
- **provisional vs monotonic** — provisional ASR text may rewrite itself as
  more audio arrives (Whisper's live preview does). Monotonic ASR commits
  tokens it never revises. Cascaded full duplex requires monotonic commits,
  or an LLM prepared to roll back.


## Duplex vs floor policy (sharpened 2026-09-01)

Two orthogonal axes, routinely conflated:

- **Duplex** is CAPABILITY: is audio flowing both ways at once? Full duplex
  means the recogniser runs while the agent speaks — by definition, always.
  It does not mean the agent stops talking when you do.
- **Floor policy** is BEHAVIOR: given that it hears you, does it yield?
  Barge-in/yield is a policy layered on the capability (`--barge
  stop|continue` today; an LLM per-reply interruptibility tag tomorrow).

A quasi app in `continue` mode hears you only as level (detection without
understanding — its tier ceiling). A full-duplex app in `continue` mode
keeps transcribing your words while it finishes its sentence — that is the
tier difference, and no floor policy changes it.
