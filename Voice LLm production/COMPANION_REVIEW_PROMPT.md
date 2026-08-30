# Review prompt — voice_companion_sequential_halfduplex.py

Paste everything below the line into the other agent.

---

Review, test and improve `voice_companion_sequential_halfduplex.py`. It is an
always-on voice companion for a room that is ALSO used for other things: a
television, music, other people talking. It should answer me and ignore
everything else.

## What it must do

1. **Never answer what was not said to it.** A false wake — talking over your
   conversation, answering the TV — is far worse than a miss, because a miss
   just makes you repeat yourself. Tune for PRECISION and say which way you
   tuned.
2. **Know immediately when addressed**, and give feedback in under a second so
   the user knows they were heard.
3. **Wait for a finished sentence.** Do not answer half a question. A pause to
   think is not the end of a turn.
4. **Stay in conversation.** After a reply, the user may continue without the
   wake phrase. The window is contextual, not a fixed timer.
5. **Close on goodbye.** Conversation is a state; "bye" ends it.

## Architecture — five stages, one question each

    1. HEAR        is there voice?                 (VAD)
    2. CATEGORISE  silence / environment / self / speech
    3. STATE       forming, or committed?
    4. CONTEXT     was it addressed to me?
    5. RESPOND     answer, or log and stay quiet

Only `speech` + `committed` + `addressed` reaches the LLM. Everything else is
still heard and LOGGED — an agent that silently discards the room is
indistinguishable from a broken one.

Every bug in this file's history was two stages collapsed into one. The worst
was proximity folded into stage 1, which made a quiet syllable end a turn.
Keep the stages separate.

## Already tested (all passing)

    wake matching        11/11   incl. "hay jaeger", "a jaeger" (misheard
                                 prefix, perfect name), and the negatives
                                 "the computer crashed", "my computer is slow"
    environment gate      6/6    (clapping)/(clicking)/[MUSIC] never reach LLM
    completion           7/7     "I was thinking about" waits; "that's it" does not
    closers              10/10   "bye" closes; "by the way..." does not
    follow-up window      4/4    15s fresh, 27s if agent asked, 36s deep, cap 45s
    five-stage routing    6/6    incl. forming-text blocked, self-audio blocked

Measured, not assumed:

    STT on synthesised "Hey Jaeger, ...", clean and with noise:
      base.en          heard "Yeager"/"Yaeger" in 2 of 6
      large-v3-turbo   heard "Jaeger" correctly in 6 of 6

    VAD on 4s signals:
                       WebRTC    Silero
      real speech        96%       98%
      clapping          100%        0%
      typing            100%        0%
      room hiss         100%        0%

## The three things I would do next

**1. Replace WebRTC VAD with Silero.** The table above is the whole argument.
WebRTC calls clapping "speech" 100% of the time, which is why Whisper was ever
handed clapping to transcribe and why `(clapping)` appeared as user turns. The
ONNX model is already on disk at
`~/models/gemma-audio-adapter/silero_vad_16k_op15.onnx`, and
`Omni Model/gemma omni/core/mlx_audio_streaming.py` already implements it with
hysteresis (0.30 to open, 0.125 to stay) — copy that approach.

Then DELETE the machinery that exists only to work around WebRTC: the energy
gate inside `_is_speech`, and possibly the word-stall timer. A fix that is no
longer needed is not free; it is something that will confuse someone later.

**2. Find out why turns fragment.** A real session logged:

    Ignored (no wake): Can you hear me?
    Ignored (no wake): Googles.
    Ignored (no wake): Go.

"Can you hear me?" is the SECOND HALF of "hey jaeger, can you hear me?" — the
turn was split, so the wake word landed in one fragment and the command in
another. That is an endpointing failure, and it is a better explanation of the
missed wakes than the wake matcher is. Reproduce it before changing the
matcher.

**3. Verify in a real room.** Everything above is synthesised audio and unit
tests. Nothing has been tested with a live microphone.

## How to test turn-taking without the LLM

`turntaking_test.py` in this folder: no LLM, no TTS, loads instantly, shows a
live level meter and prints exactly when it decides a turn ended and why.
Use it for anything endpointing-related; do not iterate through the full app.

## Acceptance — behavioural, not unit tests

  * TV playing two minutes, nobody addressing it — how many times did it
    speak? Target zero.
  * Say the wake phrase from across the room — heard? How long to feedback?
  * Speak a sentence with a 1.5s pause in the middle — did it wait, or answer
    half of it?
  * Ask, get an answer, reply after 20s WITHOUT the wake phrase — still in
    conversation?
  * Say "bye", then talk normally — did it stay quiet?

## Ground rules

  * **Do not modify the two files with parentheses in their names.** They are
    frozen reference points recording the before/after of the turn-taking
    behaviour. I destroyed them once with a `*.py` glob and had to reverse it
    by hand — target files explicitly.
  * **Check call sites, not definitions.** Two apps in this folder contained
    complete wake-gate code that was never invoked, so the gate existed on
    paper while every TV line reached the LLM.
  * **Verify before claiming.** If you say a fix works, show the run.
  * Report what you did NOT do.
