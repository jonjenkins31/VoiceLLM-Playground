"""Small offline stand-ins used by the legacy projector-path self-check."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class StubConfig:
    hidden_size: int
    vocab_size: int
    num_hidden_layers: int


@dataclass
class StubOutput:
    logits: torch.Tensor | None
    hidden_states: tuple = ()
    last_hidden_state: torch.Tensor | None = None


class StubAudioEncoder(nn.Module):
    """50 fps waveform encoder with the interface the projector path uses."""

    def __init__(self, audio_dim: int = 64, frame_rate: int = 50):
        super().__init__()
        self.audio_dim = audio_dim
        self.frame_rate = frame_rate
        self.proj = nn.Linear(1, audio_dim)
        self.block = nn.TransformerEncoderLayer(
            d_model=audio_dim,
            nhead=4,
            dim_feedforward=audio_dim * 2,
            batch_first=True,
            dropout=0.0,
        )

    def forward(self, waveform: torch.Tensor) -> StubOutput:
        _, n_samples = waveform.shape
        n_frames = max(1, round(n_samples / 16000 * self.frame_rate))
        frames = torch.nn.functional.adaptive_avg_pool1d(
            waveform.unsqueeze(1), n_frames
        ).transpose(1, 2)
        return StubOutput(logits=None,
                          last_hidden_state=self.block(self.proj(frames)))


class StubBackbone(nn.Module):
    """Tiny causal LM exposing embedding and inputs-embeds entry points."""

    def __init__(self, hidden_size: int = 96, vocab_size: int = 128,
                 n_layers: int = 2):
        super().__init__()
        self.config = StubConfig(hidden_size, vocab_size, n_layers)
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=hidden_size,
                nhead=4,
                dim_feedforward=hidden_size * 2,
                batch_first=True,
                dropout=0.0,
            )
            for _ in range(n_layers)
        ])
        self.lm_head = nn.Linear(hidden_size, vocab_size)

    def get_input_embeddings(self):
        return self.embed

    def forward(self, inputs_embeds=None, input_ids=None,
                output_hidden_states: bool = False, **_):
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("need inputs_embeds or input_ids")
            inputs_embeds = self.embed(input_ids)
        hidden = inputs_embeds
        states = [hidden]
        causal = nn.Transformer.generate_square_subsequent_mask(
            hidden.shape[1], device=hidden.device
        )
        for layer in self.layers:
            hidden = layer(hidden, src_mask=causal)
            states.append(hidden)
        return StubOutput(
            logits=self.lm_head(hidden),
            hidden_states=tuple(states) if output_hidden_states else (),
            last_hidden_state=hidden,
        )


__all__ = ["StubAudioEncoder", "StubBackbone", "StubConfig", "StubOutput"]
