"""The interface the UI talks to. It knows nothing about Whisper, Kokoro,
llama.cpp, or MiniCPM.

This abstraction is deliberately the shape that could later become Jaeger's
speech/conversation interface, so keep it free of anything backend-specific.
"""

from __future__ import annotations

import abc
import numpy as np


class VoiceBackend(abc.ABC):
    """A realtime voice conversation engine.

    Contract:
      * push_audio may be called from the mic thread and must not block on
        inference. Buffer and return.
      * audio output is delivered through subscribe_audio_output as float32
        @24kHz, in generation order.
      * interrupt() must stop audible speech as fast as the backend can manage,
        and is expected to be called *while* the backend is speaking.
    """

    label: str = "backend"
    #: Whether this backend can process incoming audio while it is speaking.
    #: The whole experiment turns on this being honestly reported.
    full_duplex: bool = False
    #: True when the backend pushes to the speaker itself (it owns playback
    #: buffering/backpressure). The host then records emitted audio but must not
    #: play it again, or every phrase is heard twice.
    manages_own_playback: bool = False

    def __init__(self) -> None:
        self._audio_cb = None
        self._event_cb = None

    @abc.abstractmethod
    async def start(self) -> None:
        """Load models and become ready. May take tens of seconds."""

    @abc.abstractmethod
    async def stop(self) -> None:
        """Release models and threads."""

    @abc.abstractmethod
    async def push_audio(self, pcm_chunk: np.ndarray) -> None:
        """Feed 16kHz float32 mono microphone audio."""

    @abc.abstractmethod
    async def interrupt(self) -> None:
        """Barge-in: stop speaking now, abandon the in-flight response."""

    @abc.abstractmethod
    async def reset_conversation(self) -> None:
        """Clear dialogue history without reloading models."""

    def subscribe_audio_output(self, callback) -> None:
        """callback(pcm_float32_24k, generation) — called from a worker thread."""
        self._audio_cb = callback

    def subscribe_events(self, callback) -> None:
        """callback(event_name, **data) — timing and lifecycle notifications."""
        self._event_cb = callback

    # -- helpers for subclasses --------------------------------------------
    def _emit_audio(self, pcm: np.ndarray, generation: int = 0) -> None:
        if self._audio_cb is not None:
            self._audio_cb(pcm, generation)

    def _emit(self, name: str, **data) -> None:
        if self._event_cb is not None:
            self._event_cb(name, **data)

    # -- optional ----------------------------------------------------------
    async def on_turn_end(self, audio: np.ndarray) -> None:
        """Called by the app when the shared turn detector sees end-of-turn.

        Turn-based backends do their work here. A genuinely full-duplex backend
        can ignore it, since it decides for itself when to respond.
        """

    def status(self) -> str:
        return "READY"

    # -- spec-named aliases -------------------------------------------------
    # The benchmark spec names these initialize/start_session/request_interrupt/
    # reset/shutdown and adds subscribe_text. They are aliases rather than a
    # rename so nothing already written against start/stop/interrupt breaks.
    async def initialize(self) -> None:
        await self.start()

    async def start_session(self) -> None:
        await self.reset_conversation()

    async def request_interrupt(self) -> None:
        await self.interrupt()

    async def reset(self) -> None:
        await self.reset_conversation()

    async def shutdown(self) -> None:
        await self.stop()

    def subscribe_audio(self, callback) -> None:
        self.subscribe_audio_output(callback)

    def subscribe_text(self, callback) -> None:
        """callback(who, text) for transcript lines."""
        self._text_cb = callback

    def _emit_text(self, who: str, text: str) -> None:
        cb = getattr(self, "_text_cb", None)
        if cb is not None:
            cb(who, text)
