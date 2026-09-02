"""Brain node: Gemma E4B + the rolling conversation log (its ONLY memory).

Node of the agent brain. Config source of truth stays core/policy.py;
the manifest documents it."""
from __future__ import annotations

import threading

import numpy as np

import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parent.parent.parent))
from core.policy import *  # noqa: F401,F403


class BrainGemma:
    MAX_TOKENS = 160
    MAX_MESSAGES = 16               # 8 exchanges

    def __init__(self) -> None:
        self.llm = None
        self.history: list[dict] = []

    def load(self, chat_handler=None, say=print) -> None:
        from llama_cpp import Llama
        say(f"loading {LLM_MODEL_PATH.name}…")
        kw = dict(model_path=str(LLM_MODEL_PATH), n_ctx=4096,
                  n_gpu_layers=-1, verbose=False)
        if chat_handler is not None:
            kw["chat_handler"] = chat_handler
        self.llm = Llama(**kw)
        self.llm.create_chat_completion(
            messages=[{"role": "user", "content": "hi"}], max_tokens=1)

    def answer(self, content, system: str) -> str:
        out = self.llm.create_chat_completion(
            messages=[{"role": "system", "content": system},
                      *self.history,
                      {"role": "user", "content": content}],
            max_tokens=self.MAX_TOKENS, temperature=0.7)
        return (out["choices"][0]["message"]["content"] or "").strip()

    def remember(self, user_text: str, reply: str) -> None:
        """There is no built-in memory: the log IS the context."""
        self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": reply})
        if len(self.history) > self.MAX_MESSAGES:
            self.history = self.history[-self.MAX_MESSAGES:]

    def clear(self) -> None:
        self.history.clear()


def build():
    return BrainGemma()
