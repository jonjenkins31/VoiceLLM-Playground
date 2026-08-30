"""Checks transcript categorisation and wake matching for the companion."""
import sys
from pathlib import Path
PROD = Path(__file__).resolve().parents[1]          # production/
sys.path.insert(0, str(PROD))

import numpy as np

from voice_companion_sequential_halfduplex import (
    find_wake, is_non_speech, speech_level,
)

SR, FRAME = 16000, 480


def tone(seconds, amp):
    t = np.arange(int(SR * seconds)) / SR
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


# -- non-speech markers ------------------------------------------------------
for t in ["[BLANK_AUDIO]", "(clicking)", "(keyboard clicking)", "[typing sounds]",
          "*sighs*", "(click).", "", "  ", "[BLANK_AUDIO] (clicking)"]:
    assert is_non_speech(t), f"should be filtered: {t!r}"
for t in ["Bye.", "hey jaeger what time is it", "(laughs) yes I am here"]:
    assert not is_non_speech(t), f"should reach the LLM: {t!r}"

# -- level: the whole reason we use a percentile, not plain RMS --------------
# A short close-up word buried in hangover padding must still outscore long
# quiet room noise. Plain RMS gets this backwards.
near_word = np.concatenate([tone(0.4, 0.30), np.zeros(int(SR * 1.6), np.float32)])
far_room = tone(2.0, 0.02)
assert speech_level(near_word, FRAME) > speech_level(far_room, FRAME), "near-field must win"
assert float(np.sqrt(np.mean(near_word ** 2))) < 0.15, "plain RMS really is dragged down"
assert speech_level(np.zeros(0, np.float32), FRAME) == 0.0
assert speech_level(tone(0.01, 0.5), FRAME) > 0.0, "sub-frame audio still measurable"

# -- wake matching -----------------------------------------------------------
ok, rest = find_wake("hey jaeger what time is it")
assert ok and rest == "what time is it", rest
ok, rest = find_wake("Okay, Yeager!")          # phonetic miss + punctuation
assert ok and rest == "", rest
ok, rest = find_wake("so I said hey Jager turn the lights on")
assert ok and rest == "turn the lights on", rest
for t in ["hay jaeger what time is it", "a jaeger what time is it"]:
    ok_, rest_ = find_wake(t)
    assert ok_ and rest_ == "what time is it", (t, rest_)
for t in ["and then he left the room", "hey there", "the assistant said no",
          "jaeger", "the jaeger moved", "hey sirius is bright"]:
    assert not find_wake(t)[0], f"TV dialogue must not wake it: {t!r}"

# Demo wake names: easy triggers for new users…
for t in ["hey robot what time is it", "ok google turn it up", "hey siri",
          "okay computer do the thing", "hey jarvis"]:
    ok_, rest_ = find_wake(t)
    assert ok_, f"demo wake phrase must trigger: {t!r}"
# …but the fuzzy match is PREFIX-ANCHORED: 'the computer' must not wake it,
# even though whole-phrase fuzz scores it ~0.84 against 'hey computer'.
for t in ["the computer said no", "he bought a robot yesterday",
          "she asked google about it", "a computer was on the desk"]:
    assert not find_wake(t)[0], f"ordinary speech must not wake it: {t!r}"

print("ok")
