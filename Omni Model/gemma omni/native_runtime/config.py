"""Configuration for the Jaeger native-omni engine."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


DEFAULT_MODEL_PATH = str(Path.home() / "models" / "gemma-4-e4b-it-mlx-full")


class GemmaOmniConfig(BaseModel):
    """Settings shared by the standalone runner and JaegerOS factory."""

    model_config = ConfigDict(extra="forbid")

    model_path: str = Field(
        DEFAULT_MODEL_PATH,
        description="Local MLX Gemma-4 E4B directory containing the audio tower.",
    )
    system_prompt: str = Field(
        "You are a helpful voice assistant. Answer in one short sentence. "
        "When a <speech_transcript> follows the audio, use it for exact words "
        "while still using the original audio for tone, timing, and intent.",
        description="Prompt wrapped around every audio turn.",
    )
    max_new_tokens: int = Field(
        48, ge=1, le=1024,
        description="Short voice-answer cap; bounds missed-EOS latency.",
    )
    stt_model: str = Field(
        "base.en",
        description="Authoritative streaming transcript model.",
    )
    stt_device: Literal["metal", "cpu"] = Field(
        "metal",
        description="Whisper placement; Metal is the production M1 profile.",
    )
    decode_every_s: float = Field(2.0, gt=0.0)
    first_decode_s: float = Field(
        1.0, gt=0.0,
        description="First speculative ASR pass, hidden under short speech.",
    )
    packet_ms: int = Field(
        30,
        ge=20,
        le=1000,
        description="Input packet size; always-listening VAD requires 30 ms.",
    )
    pre_roll_ms: int = Field(300, ge=0, le=5000)
    turn_timeout_s: float = Field(180.0, gt=0.0)
    frame_interval_s: float = Field(5.0, ge=1.0)
    max_lag_s: float = Field(0.5, gt=0.0)
    warmup: bool = True
    require_metal: bool = Field(
        True,
        description="Refuse native Gemma startup when the MLX Metal backend is unavailable.",
    )

    @field_validator("model_path")
    @classmethod
    def expand_model_path(cls, value: str) -> str:
        return str(Path(value).expanduser())


__all__ = ["DEFAULT_MODEL_PATH", "GemmaOmniConfig"]
