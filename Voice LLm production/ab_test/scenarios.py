"""The six preset experiments, so both backends face identical prompts.

Each carries what the tester should do and what the run is actually probing, so
the person at the microphone does not have to remember the protocol.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Scenario:
    key: str
    title: str
    say: str
    then: str = ""
    probes: str = ""
    expect_interruption: bool = False


SCENARIOS = [
    Scenario(
        key="1",
        title="Simple question",
        say="What is the capital of France?",
        probes="Baseline response latency with no complications.",
    ),
    Scenario(
        key="2",
        title="Long response interruption",
        say="Explain how a rocket engine works.",
        then="While it is answering, cut in: \"Stop. Just explain the turbopump.\"",
        probes="Interruption latency and recovery latency.",
        expect_interruption=True,
    ),
    Scenario(
        key="3",
        title="Correction",
        say="Set a hypothetical target to the right — actually, I meant left.",
        probes="Whether the correction is verbally acknowledged rather than "
               "the first instruction being executed. No hardware is driven.",
    ),
    Scenario(
        key="4",
        title="Hesitation",
        say="Can you... uh... tell me what the difference is between... "
            "a brushless motor and a brushed motor?",
        probes="Whether either system declares end-of-turn during the pauses. "
               "Watch for a reply arriving before you finished.",
    ),
    Scenario(
        key="5",
        title="Rapid exchange",
        say="What's 2 plus 2?",
        then="Then: \"Times three?\"  Then: \"Minus two?\" — short, fast, no preamble.",
        probes="Conversation gap between turns.",
    ),
    Scenario(
        key="6",
        title="Interrupt acknowledgement",
        say="Ask anything that gets a long answer, then say \"Wait.\"",
        then="Once it stops: \"Go back to what you said before.\"",
        probes="Contextual recovery after a bare interruption.",
        expect_interruption=True,
    ),
    Scenario(
        key="7",
        title="Mid-sentence interruption",
        say="Ask anything with a long answer.",
        then="Cut in BEFORE it reaches a comma or full stop — mid-clause.",
        probes="Whether cancellation depends on sentence boundaries. A pipeline "
               "that only stops at punctuation will keep talking here.",
        expect_interruption=True,
    ),
]

BY_KEY = {s.key: s for s in SCENARIOS}

RATING_DIMENSIONS = [
    ("naturalness", "Naturalness"),
    ("responsiveness", "Responsiveness"),
    ("turn_taking", "Turn-taking"),
    ("interruption_handling", "Interruption handling"),
    ("voice_quality", "Voice quality"),
    ("understanding", "Understanding"),
    ("conversation_coherence", "Conversation coherence"),
    ("overall_preference", "Overall preference"),
]
