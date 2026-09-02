"""Vision node: Gemma's mmproj projector; composes image+text message content.

Node of the agent brain. Config source of truth stays core/policy.py;
the manifest documents it."""
from __future__ import annotations

import threading

import numpy as np

import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parent.parent.parent))
from core.policy import *  # noqa: F401,F403


class VisionMmproj:
    def __init__(self) -> None:
        self.ready = False
        self.handler = None

    def load(self, want: bool, say=print):
        if not want:
            return None
        if MMPROJ.is_file():
            from llama_cpp.llama_chat_format import Gemma4ChatHandler
            say(f"loading vision projector {MMPROJ.name}…")
            self.handler = Gemma4ChatHandler(clip_model_path=str(MMPROJ),
                                             verbose=False)
            self.ready = True
        else:
            say(f"no vision projector at {MMPROJ} — text and audio only")
        return self.handler

    @staticmethod
    def content(user_text: str, image_uri):
        if image_uri is None:
            return user_text
        return [{"type": "image_url", "image_url": {"url": image_uri}},
                {"type": "text", "text": user_text or "What do you see?"}]


def build():
    return VisionMmproj()
