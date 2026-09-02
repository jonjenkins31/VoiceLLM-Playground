"""Shared helpers for Faster-Whisper examples.

These defaults are tuned for realtime experiments on Apple Silicon:
`compute_type="int8_float16"` for speed/quality, `vad_filter=True` for
batch/file work, and small wrapper functions so example files stay readable.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
import sys

import numpy as np
from faster_whisper import BatchedInferencePipeline, WhisperModel


@dataclass(frozen=True)
class TranscriptSegment:
    start: float
    end: float
    text: str


def build_model(
    model_name: str,
    *,
    device: str = "auto",
    compute_type: str = "int8_float16",
    fallback_compute_types: tuple[str, ...] = ("int8", "float32"),
    cpu_threads: int = 0,
    num_workers: int = 1,
) -> WhisperModel:
    """Load a Faster-Whisper model.

    `int8_float16` is a good M-series target, but CTranslate2 can reject it
    when `device="auto"` lands on a CPU backend. In that case, fall back to
    CPU-friendly compute types instead of making every example crash at launch.
    """
    compute_types = (compute_type,) + tuple(
        candidate for candidate in fallback_compute_types if candidate != compute_type
    )
    last_error: Exception | None = None

    for candidate in compute_types:
        try:
            model = WhisperModel(
                model_name,
                device=device,
                compute_type=candidate,
                cpu_threads=cpu_threads,
                num_workers=num_workers,
            )
        except ValueError as exc:
            last_error = exc
            if "compute type" not in str(exc).lower():
                raise
            print(
                f"[faster-whisper] compute_type={candidate!r} unavailable for "
                f"device={device!r}; trying next option.",
                file=sys.stderr,
                flush=True,
            )
            continue

        if candidate != compute_type:
            print(
                f"[faster-whisper] using compute_type={candidate!r} "
                f"instead of requested {compute_type!r}.",
                file=sys.stderr,
                flush=True,
            )
        return model

    if last_error is not None:
        raise last_error
    raise RuntimeError("No Faster-Whisper compute types were attempted.")


def transcribe_segments(
    model: WhisperModel,
    audio: str | Path | np.ndarray,
    *,
    language: str = "en",
    beam_size: int = 1,
    vad_filter: bool = True,
    condition_on_previous_text: bool = False,
) -> list[TranscriptSegment]:
    segments, _info = model.transcribe(
        str(audio) if isinstance(audio, Path) else audio,
        language=language,
        beam_size=beam_size,
        vad_filter=vad_filter,
        condition_on_previous_text=condition_on_previous_text,
    )
    return [
        TranscriptSegment(seg.start, seg.end, seg.text.strip())
        for seg in segments
        if seg.text.strip()
    ]


def transcribe_text(
    model: WhisperModel,
    audio: str | Path | np.ndarray,
    *,
    language: str = "en",
    beam_size: int = 1,
    vad_filter: bool = True,
    condition_on_previous_text: bool = False,
) -> str:
    return segments_text(
        transcribe_segments(
            model,
            audio,
            language=language,
            beam_size=beam_size,
            vad_filter=vad_filter,
            condition_on_previous_text=condition_on_previous_text,
        )
    )


def transcribe_batched_segments(
    model: WhisperModel,
    audio: str | Path,
    *,
    language: str = "en",
    batch_size: int = 8,
    vad_filter: bool = True,
) -> list[TranscriptSegment]:
    """Use Faster-Whisper's batch path for offline file benchmarks."""
    pipeline = BatchedInferencePipeline(model=model)
    segments, _info = pipeline.transcribe(
        str(audio),
        language=language,
        batch_size=batch_size,
        vad_filter=vad_filter,
    )
    return [
        TranscriptSegment(seg.start, seg.end, seg.text.strip())
        for seg in segments
        if seg.text.strip()
    ]


def segments_text(segments: Iterable[TranscriptSegment]) -> str:
    return " ".join(seg.text for seg in segments if seg.text).strip()


def segments_lines(segments: Iterable[TranscriptSegment]) -> str:
    return "\n".join(seg.text for seg in segments if seg.text).strip()


def write_txt(segments: Iterable[TranscriptSegment], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(segments_lines(segments) + "\n", encoding="utf-8")
    return path


def warm_model(model: WhisperModel, *, language: str = "en") -> None:
    """Prime lazy model paths so the first real phrase is less surprising."""
    audio = np.zeros(16000, dtype=np.float32)
    try:
        transcribe_text(model, audio, language=language, vad_filter=False)
    except Exception:
        # Some builds are fussy about silence. The load itself still succeeded.
        pass
