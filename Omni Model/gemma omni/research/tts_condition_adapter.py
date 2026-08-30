#!/usr/bin/env python3
"""Gemma -> MiniCPM speech-condition adapter and distillation utilities.

MiniCPM's native speech path does not consume Qwen hidden states alone.  Its
condition for each text token is::

    emb_text(qwen_token_id) + normalize(projector(qwen_hidden_state))

The 768-wide result is what the frozen TTS Talker consumes.  Jaeger's single
adapter therefore predicts that *complete* condition from Gemma's normalized
2560-wide final state.  This also removes the false assumption that Gemma and
Qwen token ids share a vocabulary.

This file is deliberately standalone.  It has no dependency on the read-only
``jaeger_agent_omni`` reference package and can be imported by collection,
training, and runtime code.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

GEMMA_HIDDEN = 2560
SPEECH_CONDITION = 768
CONTROL_DIM = 16


def read_native_matrix(path: str | Path, expected_width: int | None = None) -> np.ndarray:
    """Read llama.cpp-omni's ``[int32 rows, int32 cols, float32 data]`` dump."""
    path = Path(path)
    with path.open("rb") as handle:
        header = handle.read(8)
        if len(header) != 8:
            raise ValueError(f"truncated native matrix header: {path}")
        rows, cols = struct.unpack("<ii", header)
        if rows <= 0 or cols <= 0:
            raise ValueError(f"invalid native matrix shape {(rows, cols)}: {path}")
        if expected_width is not None and cols != expected_width:
            raise ValueError(
                f"native matrix width {cols}, expected {expected_width}: {path}"
            )
        values = np.fromfile(handle, dtype="<f4")
    expected = rows * cols
    if values.size != expected:
        raise ValueError(
            f"native matrix has {values.size} floats, expected {expected}: {path}"
        )
    return values.reshape(rows, cols)


def align_by_character_overlap(
    source: np.ndarray,
    source_offsets: list[tuple[int, int]],
    target_offsets: list[tuple[int, int]],
) -> np.ndarray:
    """Resample token features without assuming two tokenizers split alike.

    Each target token receives the overlap-weighted mean of source-token
    features over the original string.  Empty/special spans use the nearest
    source token by character-center distance.  The operation is deterministic
    and preserves exact values when both tokenizations have identical spans.
    """
    source = np.asarray(source, dtype=np.float32)
    if source.ndim != 2 or len(source) != len(source_offsets):
        raise ValueError("source rows and source_offsets must have equal length")
    if not target_offsets:
        return np.empty((0, source.shape[1]), dtype=np.float32)

    src_centers = np.asarray([(a + b) / 2 for a, b in source_offsets], np.float32)
    output = np.empty((len(target_offsets), source.shape[1]), dtype=np.float32)
    for row, (ta, tb) in enumerate(target_offsets):
        weights = np.asarray(
            [max(0, min(tb, sb) - max(ta, sa)) for sa, sb in source_offsets],
            dtype=np.float32,
        )
        if float(weights.sum()) == 0.0:
            center = (ta + tb) / 2
            output[row] = source[int(np.argmin(np.abs(src_centers - center)))]
        else:
            output[row] = (source * weights[:, None]).sum(0) / weights.sum()
    return output


def build_adapter(residual_dim: int = 256, control_dim: int = CONTROL_DIM):
    """Construct the small MLX adapter lazily so data tools need only NumPy.

    The frozen Gemma state already carries causal linguistic context.  A
    normalized linear path learns the dominant cross-model map; a small GELU
    residual captures nonlinear mismatch.  Optional continuous voice and
    performance controls enter through FiLM, keeping cloning/style inside the
    same adapter rather than creating a text side channel.
    """
    import mlx.core as mx
    import mlx.nn as nn

    class GemmaSpeechConditionAdapter(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_norm = nn.RMSNorm(GEMMA_HIDDEN)
            self.linear = nn.Linear(GEMMA_HIDDEN, SPEECH_CONDITION, bias=True)
            self.residual_down = nn.Linear(GEMMA_HIDDEN, residual_dim, bias=True)
            self.residual_up = nn.Linear(residual_dim, SPEECH_CONDITION, bias=False)
            self.control = (
                nn.Linear(control_dim, SPEECH_CONDITION * 2, bias=True)
                if control_dim
                else None
            )

        def __call__(self, hidden, controls=None):
            hidden = self.input_norm(hidden)
            condition = self.linear(hidden)
            condition = condition + self.residual_up(
                nn.gelu(self.residual_down(hidden))
            )
            if self.control is not None:
                if controls is None:
                    controls = mx.zeros((*hidden.shape[:-1], control_dim))
                elif controls.ndim == hidden.ndim - 1:
                    controls = mx.expand_dims(controls, axis=-2)
                film = self.control(controls)
                scale, shift = mx.split(film, 2, axis=-1)
                condition = condition * (1.0 + 0.1 * mx.tanh(scale)) + shift
            return condition

    return GemmaSpeechConditionAdapter()


def _self_check() -> None:
    source = np.arange(3 * 2, dtype=np.float32).reshape(3, 2)
    same = align_by_character_overlap(source, [(0, 2), (2, 4), (4, 5)],
                                      [(0, 2), (2, 4), (4, 5)])
    np.testing.assert_array_equal(same, source)
    split = align_by_character_overlap(source, [(0, 2), (2, 4), (4, 5)],
                                       [(0, 4), (4, 5)])
    np.testing.assert_allclose(split[0], (source[0] + source[1]) / 2)
    np.testing.assert_array_equal(split[1], source[2])
    adapter = build_adapter()
    import mlx.core as mx
    out = adapter(mx.zeros((1, 3, GEMMA_HIDDEN)))
    assert out.shape == (1, 3, SPEECH_CONDITION)
    mx.eval(out)
    print("tts_condition_adapter: alignment and MLX shape checks passed")


if __name__ == "__main__":
    _self_check()
