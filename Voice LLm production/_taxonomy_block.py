# ══ section: audio_pipeline.py ═══════════════════════════════════════════════
"""How a person handles a room, in the order a person does it.

    1. HEAR        audio arrives; how loud, and is it voice?
    2. CATEGORISE  what KIND of sound is this?
    3. STATE       how settled is what I heard — still forming, or finished?
    4. CONTEXT     was that addressed to ME?
    5. RESPOND     answer it, or log it and stay quiet.

Every bug in this pipeline was a stage collapsed into another one:

  * proximity folded into HEAR, so a quiet syllable ended a turn
  * addressing folded into CATEGORISE, so the television had to be made
    inaudible instead of merely unanswered
  * STATE skipped entirely, so half a sentence was treated as a whole one

Each function below does exactly one of the five steps and returns something
the next step consumes. If a decision needs data from two stages, it belongs
in the later one — never inside the earlier.
"""


class Sound:
    """Step 2 output: what KIND of sound was that."""
    SILENCE = "silence"          # nothing above the room floor
    ENVIRONMENT = "environment"  # clapping, typing, music, rain
    SELF = "self"                # our own playback, back through the mic
    SPEECH = "speech"            # a human voice — WHOSE is not asked here


class State:
    """Step 3 output: how settled is the transcript."""
    FORMING = "forming"          # still being transcribed; may change
    COMMITTED = "committed"      # settled; safe to act on


class Reply:
    """Step 5 output: what we actually do."""
    ANSWER = "answer"            # the only path to the language model
    LOG_ONLY = "log_only"        # heard, recorded, deliberately not answered


DISPLAY = {
    Sound.SILENCE:     "·  silence",
    Sound.ENVIRONMENT: "~  environment",
    Sound.SELF:        "<  self",
    Sound.SPEECH:      ">  speech",
}


# ── 1. HEAR ──────────────────────────────────────────────────────────────────
def hear(frame, *, is_voiced: bool, level: float) -> dict:
    """Raw perception only. No judgement about who or what.

    `is_voiced` comes from the VAD and answers ONLY 'is this speech'. Level is
    carried along but deliberately NOT used here — proximity is a step-4
    question, and asking it here is what cut people off mid-sentence.
    """
    return {"voiced": bool(is_voiced), "level": float(level)}


# ── 2. CATEGORISE ────────────────────────────────────────────────────────────
def categorise(heard: dict, text: str = "", *, is_self: bool = False,
               event_test=None) -> str:
    """What kind of sound. Never who it was for.

    Whisper is the second opinion here: it labels non-speech honestly as
    "(clapping)", "[MUSIC]", "(sighs)". When the VAD says voice but the words
    are empty brackets, the words win — a transcript of nothing is not speech.
    """
    if is_self:
        return Sound.SELF
    words = (text or "").strip()
    if words and event_test is not None and event_test(words):
        return Sound.ENVIRONMENT
    if words:
        return Sound.SPEECH
    return Sound.SPEECH if heard["voiced"] else Sound.SILENCE


# ── 3. STATE ─────────────────────────────────────────────────────────────────
def state_of(text: str, *, endpointed: bool) -> str:
    """Finished, or still arriving?

    `endpointed` is the turn detector's verdict. Acting on FORMING text is how
    half a question gets answered, so nothing downstream may skip this.
    """
    return State.COMMITTED if (endpointed and (text or "").strip()) else State.FORMING


# ── 4. CONTEXT ───────────────────────────────────────────────────────────────
def addressed_to_me(text: str, *, wake_hit: bool = False,
                    in_conversation: bool = False,
                    near: bool = True) -> bool:
    """Was that for me?

    Three independent ways to be addressed, any of which suffices:
      * the wake phrase was spoken
      * we are already mid-conversation and they simply kept talking
      * (future) the directedness head says the prosody was device-aimed

    `near` is where proximity finally belongs: the television is speech, is
    committed, and is still not for us.
    """
    if not (text or "").strip():
        return False
    if not near:
        return False
    return bool(wake_hit or in_conversation)


# ── 5. RESPOND ───────────────────────────────────────────────────────────────
def decide(sound: str, state: str, addressed: bool) -> str:
    """The one place that says what happens. Everything else only informs it."""
    if sound == Sound.SPEECH and state == State.COMMITTED and addressed:
        return Reply.ANSWER
    return Reply.LOG_ONLY
