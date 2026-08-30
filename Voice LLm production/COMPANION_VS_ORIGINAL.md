# Companion vs frozen original half-duplex

Measured 2026-08-29 on the same Apple M1 Max and local model files.

Retired frozen references (measured before deletion):

- `voice_sequential_halfduplex(original_when i do stop talking it doenst submit).py`
  — SHA-256 `4be915d39a25718550a911fe37253548116dea0205176f8cf64f0aac29dea190`
- `voice_sequential_halfduplex(doesnt wait to lisetn).py`
  — SHA-256 `37a963829adb5d834eda4537991200686cf2989f43de5da97c4633cb4ce37fb5`

Their executable snapshots were removed after the companion became canonical.
The immutable call-site counts and measurements below remain regression data in
`tests/compare_companion_original.py`; the test no longer imports obsolete apps.

Candidate:
`voice_companion_sequential_halfduplex.py`

## Verdict

The companion is materially better for the actual room-assistant objective:
false-wake precision, speech admission, wake recognition, transcript accuracy,
turn integrity, explicit routing, conversation closure, audit logging, and
repeatability. It also removes duplicate endpoint inference and prevents room
speech from renewing an expired conversation.

It does **not** dominate the original in every isolated metric. Turbo STT uses
more memory and more compute than Base, Silero costs more per audio frame than
WebRTC, and the deliberate anti-fragmentation pause adds endpoint latency. Those
costs buy measured correctness. Calling them free improvements would make this
comparison misleading.

## Measured comparison

| Property | Frozen original | Companion | Result |
|---|---:|---:|---|
| Main-loop STT wrapper call sites | 3 | 0 | Companion |
| Main-loop wake-match call sites | 4 | 2 | Companion |
| STT contexts | 1 | 1 | Tie |
| STT model | Base English | Large-v3 Turbo | Accuracy/compute tradeoff |
| 12-clip clean-speech WER | 0.98% | 0.49% | Companion |
| Mean offline decode, 12 clips | 0.138 s | 0.542 s | Original |
| 5.56 s clip decode, warm mean | 0.086 s | 0.553 s | Original |
| Model load | 0.164 s | 0.737 s | Original |
| Startup calibration before listening | 1.5 s | none | Companion |
| Load + mandatory calibration | 1.664 s | 0.737 s | Companion by 0.927 s |
| Peak process RSS in isolated STT run | ~342 MB | ~1.94 GB | Original |
| Real-speech VAD-positive frames | 83.8% | 90.8% | Companion |
| Hiss VAD-positive frames | 100.0% | 0.0% | Companion |
| Clap VAD-positive frames | 29.3% | 0.0% | Companion |
| VAD compute per 30 ms frame | ~5.8 µs | ~118 µs | Original locally |
| Incomplete-pause endpoint | ~0.7 s | 1.8 s | Intentional tradeoff |
| Survives a 1.5 s thinking pause | no | yes | Companion |
| Wake-boundary false positive `hey sirius` | wakes | rejected | Companion |
| Garbled prefix `hay/a jaeger` | missed | accepted | Companion |
| Contextual windows | 15/27/36/45 s | 15/27/36/45 s | Tie |
| Follow-up cutoff | renewed by every detected voice event | fixed at acoustic turn start | Companion |
| Explicit goodbye closure | absent / helper never called | called before response work | Companion |
| Goodbye generation | ordinary LLM request | deterministic, no LLM call | Companion |
| Trigger retained/highlighted/logged | absent from context | retained | Companion |
| Capture while LLM thinks | captured then discarded | suppressed | Companion |
| Identical-input VAD repeatability | exact | exact | Tie |

## Live goodbye failure and correction

The 2026-08-29 room log captured the reported failure rather than requiring a
guess. The committed farewell was `Okay, thanks. Bye. Thank you.`. The old
whole-utterance matcher normalized that to six words and rejected it because
its fallback accepted at most five. No `conversation_closed` event followed.
`Who are you?` was then accepted as a contextual follow-up about 53 seconds
later.

Two independent faults made that possible. Closure matching is now
sentence-aware and recognizes exact committed STT variants such as `goodbye`,
`good bye`, and `good buy` while rejecting reports such as `I said goodbye to
her`. Separately, each acoustic turn now carries its original start timestamp;
it qualifies only if that timestamp precedes the unchanged deadline. Detected
room speech cannot move the deadline. A recognized farewell closes state and
clears history before a deterministic `Goodbye.` response, so it skips the LLM
and subsequent ordinary speech again requires the highlighted wake phrase.

The original's addressed turn can perform a finalized preview decode and then a
second Base decode in `main()`. The companion consumes its endpoint-finalized
Turbo transcript directly. Even after removing that duplicate, one Turbo pass
is slower than two warm Base passes on the measured clip (~0.553 s versus
~0.172 s). The accuracy difference is measurable: 0.49% versus 0.98% WER on
the checked-in 205-word LibriSpeech set, plus the previously observed wake-word
failures with Base.

Silero is about 20x slower per frame, but its ~0.12 ms cost is only 0.4% of a
30 ms audio frame. In exchange, it prevents hiss and clap events from opening
turns and triggering far more expensive rolling STT work. It is therefore more
efficient at the system level for non-speech room noise, though WebRTC remains
cheaper as an isolated function call.

## Alternatives measured

`large-v3-turbo-q5_0` preserved 0.49% WER and reduced peak RSS to ~807 MB, but
was slower (0.650 s warm on the single clip and 0.822 s mean over the 12-clip
run), so it does not dominate full Turbo.

Base with a wake-biased initial prompt recovered 6/6 stressed synthetic wakes
with 0/12 false wakes on unrelated speech and 0/15 on hiss/clap signals. Its
command WER regressed to 2.44%. Keeping Base for wake preview and Turbo for final
commands would reduce background-TV compute but add a second resident model
and an addressed-turn decode. That is a valid optional profile, not a universal
improvement over the precision-first default.

## Still requiring a live room

- Two minutes of actual TV with zero spoken replies.
- Across-room wake recall and measured time to visual feedback.
- Natural 1.5-second thinking pauses.
- Twenty-second contextual follow-up.
- Goodbye followed by ordinary room conversation.

The automated comparison is `tests/compare_companion_original.py`.
