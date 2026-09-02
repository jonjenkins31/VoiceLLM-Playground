"""Shared helper functions for the pywhispercpp examples.

Purpose:
    Keep model construction, transcript formatting, and output-file writing in
    one place so each example can stay small and focused on its experiment.

How to use:
    This file is imported by the examples. It is not usually launched directly.

Best for:
    Common pywhispercpp setup, segment-to-text helpers, and TXT/SRT/VTT/CSV
    output handling.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from pywhispercpp.model import Model, Segment
from pywhispercpp.utils import output_csv, output_srt, output_txt, output_vtt


OUTPUT_WRITERS = {
    "txt": output_txt,
    "srt": output_srt,
    "vtt": output_vtt,
    "csv": output_csv,
}


def build_model(
    model_name: str,
    *,
    language: str = "en",
    n_threads: int | None = None,
    translate: bool = False,
    single_segment: bool = False,
    no_context: bool = True,
    print_timestamps: bool = False,
) -> Model:
    params = {
        "language": language,
        "translate": translate,
        "single_segment": single_segment,
        "no_context": no_context,
        "print_progress": False,
        "print_realtime": False,
        "print_timestamps": print_timestamps,
    }
    if n_threads is not None:
        params["n_threads"] = n_threads
    return Model(model_name, **params)


def segments_text(segments: Iterable[Segment]) -> str:
    return " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()


def segments_lines(segments: Iterable[Segment]) -> str:
    return "\n".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()


def write_outputs(segments: list[Segment], output_base: Path, formats: list[str]) -> list[Path]:
    written: list[Path] = []
    output_base.parent.mkdir(parents=True, exist_ok=True)

    for fmt in formats:
        path = output_base.with_suffix(f".{fmt}")
        writer = OUTPUT_WRITERS[fmt]
        writer(segments, str(path))
        written.append(path)

    return written
