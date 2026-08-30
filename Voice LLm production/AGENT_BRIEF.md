# Brief: what the always-on voice agent must actually do

Paste everything below the line into the other agent.

---

You have copies of the Voice-LLM apps in your directory. Review them against
the behaviour described here and make them all meet it. Where an app already
does part of this, say so rather than rewriting it.

## The product, in one paragraph

An always-on companion sitting in a room that is ALSO used for other things —
a television, music, other people talking, someone on a phone call. It listens
continuously. When I address it, it knows immediately and answers. We then
hold a conversation like two people would, and it does not fall out of that
conversation just because I paused to think. It never replies to speech that
was not aimed at it.

## The five behaviours, in priority order

### 1. It must not answer things that were not said to it
This is the one that decides whether the thing is usable. A false wake — the
agent talking over your conversation, or answering the television — is far
worse than a miss, because a miss just makes you repeat yourself. Tune every
threshold for PRECISION, not accuracy, and say which direction you tuned.

Cheap layers first, so nothing expensive runs on the TV:
  * loudness / proximity — you sit near the mic, the television does not
  * non-speech rejection — `[MUSIC]`, `[BLANK_AUDIO]` are not utterances
  * addressee test — wake phrase, or evidence the turn was aimed at us

### 2. When I do address it, it knows IMMEDIATELY
Not after a full transcription of a ten-second sentence. Detection of "this is
for me" should happen on the first pass, and the acknowledgment should be
sub-second.

### 3. I must get fast feedback that I was heard
The gap between "I stopped talking" and "something happened" is where a voice
app feels broken. If the reply needs three seconds, something must happen in
under one: a short tone, a visible state change, streamed partial text —
anything that distinguishes "thinking" from "did not hear you". Silence for
ten seconds is a failure even if the eventual answer is perfect.

### 4. The conversation does not time out while it is alive
A fixed cutoff is wrong. Once we are talking, I should be able to keep talking
without re-addressing it, and a pause to think must not end the exchange.
Treat the window as a SOFT, CONTEXTUAL default, not a hard number:

  * never expire while I am mid-sentence — the deadline is about when I
    START, not when I finish
  * extend it when the agent just asked ME a question; an answer is owed
  * extend it as the exchange deepens — two people mid-topic resume slower
  * bound it, so an abandoned room eventually goes quiet again

Reference implementation in `voice_companion_sequential_halfduplex.py`:
`followup_window(turns, agent_asked)` yields 15 s for a fresh statement, 27 s
when the agent asked a question, 36 s deep in an exchange, capped at 45 s.

### 5. Barge-in: I can interrupt it
If I start talking while it is speaking, it stops and listens. It must not
hear its OWN voice and treat that as an interruption — either cancel the echo,
or tell the model which frames are its own playback.

## What "done" looks like

Behavioural, not unit tests. For each app, report:

  * TV / radio playing for two minutes with nobody addressing it — how many
    times did it speak? Target zero.
  * Say the wake phrase from across the room — did it hear you? How long
    until you got feedback?
  * Ask it something, let it answer, then reply WITHOUT the wake phrase after
    a 20-second pause — are you still in the conversation?
  * Interrupt it mid-reply — did it stop?
  * Two people talking near it about something else — did it stay quiet?

## Ground rules

* **Different implementations are fine.** These apps have different
  architectures (sequential loop vs event bus with worker threads). Meet the
  behaviour in each one's own idiom; do not force them into a shared
  abstraction.
* **Check before claiming.** A file can contain wake-gate code and never call
  it — that happened in two of these apps, so the gate existed on paper and
  every TV line reached the LLM. Grep for CALL SITES, not for definitions.
* **Report what you did not do.** An honest gap is more useful than a claim
  that does not survive the room.
* Say which app you would ship, and why.

---

## Appendix: state of the four apps as of this brief

All four now have the addressee gate wired, a contextual follow-up window, and
level gating. Two of them did not until recently:

| app | notes |
|---|---|
| `voice_companion_sequential_halfduplex.py` | Google-Home style; mic pauses while speaking; most complete |
| `voice_sequential_fullduplex.py` | same brain + AEC, can be interrupted |
| `voice_concurrent_fullduplex.py` | 7 workers on an event bus, lowest latency; gate was NEVER CALLED until it was wired into `_on_asr_final` |
| `voice_sequential_fullduplex_variant.py` | compact sequential AEC/barge-in variant; obsolete unwired worker scaffolding removed |

Wake roster is deliberately broad for demos — 105 phrases from 5 prefixes
("ok", "okay", "hey", "yo", "hi") and 21 names including google, siri, alexa,
jarvis, computer, gemini, claude. Every phrase is TWO words on purpose: bare
names fire on "the google results were wrong" and "my computer crashed".
`WAKE_MATCH_THRESHOLD = 0.78` — raise toward 0.85 if the TV trips it.

Untested by me: none of this has been run with a live microphone in a real
room. Every claim above is from reading code and exercising the gate on text.
