"""Mouth node: Kokoro TTS. Yields native 24 kHz float chunks; the device path (half sd.play / duplex AEC) stays with the ears.

Node of the agent brain. Config source of truth stays core/policy.py;
the manifest documents it."""
from __future__ import annotations

import threading

import numpy as np

import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parent.parent.parent))
from core.policy import *  # noqa: F401,F403


class MouthKokoro:
    def __init__(self) -> None:
        self.tts = None

    def load(self, say=print) -> None:
        from kokoro import KPipeline
        say("loading Kokoro…")
        self.tts = KPipeline(lang_code=KOKORO_LANG)
        list(self.tts("ready", voice=KOKORO_VOICE))

    def synth(self, text: str):
        for r in self.tts(text, voice=KOKORO_VOICE):
            if r.audio is not None:
                yield np.asarray(r.audio, dtype=np.float32)


def build():
    return MouthKokoro()
