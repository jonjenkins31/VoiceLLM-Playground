"""STT node: Whisper large-v3-turbo, whole-utterance authoritative decode.

Node of the agent brain. Config source of truth stays core/policy.py;
the manifest documents it."""
from __future__ import annotations

import threading

import numpy as np

import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parent.parent.parent))
from core.policy import *  # noqa: F401,F403


class SttWhisper:
    def __init__(self) -> None:
        self.model = None
        self._lock = threading.Lock()   # preview and final share one model

    def load(self, say=print) -> None:
        from pywhispercpp.model import Model
        say(f"loading Whisper {STT_MODEL}…")
        self.model = Model(STT_MODEL, print_realtime=False,
                           print_progress=False)
        try:
            self.model.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32),
                                  language="en")
        except Exception:
            pass

    def transcribe(self, audio) -> str:
        with self._lock:
            return " ".join(s.text for s in self.model.transcribe(
                np.asarray(audio, dtype=np.float32).reshape(-1),
                language="en")).strip()


def build():
    return SttWhisper()
