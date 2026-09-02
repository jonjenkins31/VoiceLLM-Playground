#!/usr/bin/env python3
"""Room + noise augmentation — turn clean read speech into room-realistic audio.

Why this matters more than another read-speech corpus: the measured gap is
ACOUSTIC, not linguistic. The same adapter scores 7.94% on clean LibriSpeech
and 16.67% on a real room capture. Convolving clean speech with a room impulse
response and mixing in real noise reproduces that condition in training, which
multiplies the value of every hour we already hold.

Sources (licence-checked — see DATA.md; only CC0/CC-BY/Apache may train a
shipped adapter):
    RIRs      OpenSLR-28  Apache 2.0    room impulse responses
    MUSAN     OpenSLR-17  CC BY 4.0     noise / music / babble

Augmentation runs BEFORE the Whisper encoder, so it is applied at precompute
time:

    python gemmaomni_train.py precompute --local <dir> --split train100aug \
        --augment --augment-snr 5,20 --device cpu

Self-check (no corpora needed):  python augment.py --selftest
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np

RIR_ROOT = Path.home() / "datasets/augment/RIRS_NOISES"
MUSAN_ROOT = Path.home() / "datasets/augment/musan"
SAMPLE_RATE = 16000


class Augmenter:
    """Reverb (RIR convolution) + additive noise at a sampled SNR.

    Deliberately simple and deterministic per seed: no spec-augment, no speed
    perturbation. Those change the label-to-audio alignment or the speaker
    identity, and we have a speaker head planned at this seam.
    """

    def __init__(self, rir_root: Path = RIR_ROOT, musan_root: Path = MUSAN_ROOT,
                 snr_range: tuple[float, float] = (5.0, 20.0),
                 reverb_prob: float = 0.5, noise_prob: float = 0.7,
                 seed: int = 0) -> None:
        self.rng = random.Random(seed)
        self.snr_range = snr_range
        self.reverb_prob = reverb_prob
        self.noise_prob = noise_prob
        self.rirs = sorted(rir_root.rglob("*.wav")) if rir_root.exists() else []
        noise_dirs = [musan_root / "noise", musan_root / "music"]
        self.noises = [p for d in noise_dirs if d.exists()
                       for p in sorted(d.rglob("*.wav"))]
        self.available = bool(self.rirs or self.noises)

    # -- pieces ------------------------------------------------------------
    @staticmethod
    def _rms(x: np.ndarray) -> float:
        return float(np.sqrt(np.mean(np.square(x))) + 1e-9)

    def _read(self, path: Path, want: int | None = None) -> np.ndarray:
        import soundfile as sf
        pcm, rate = sf.read(str(path), dtype="float32")
        if pcm.ndim > 1:
            pcm = pcm[:, 0]
        if rate != SAMPLE_RATE and pcm.size:
            idx = np.linspace(0, pcm.size - 1,
                              int(pcm.size * SAMPLE_RATE / rate))
            pcm = pcm[idx.astype(int)].astype(np.float32)
        if want and pcm.size:
            if pcm.size < want:                      # tile short noise clips
                pcm = np.tile(pcm, int(np.ceil(want / pcm.size)))
            start = self.rng.randrange(0, max(1, pcm.size - want + 1))
            pcm = pcm[start:start + want]
        return pcm.astype(np.float32)

    def reverb(self, speech: np.ndarray) -> np.ndarray:
        if not self.rirs:
            return speech
        rir = self._read(self.rirs[self.rng.randrange(len(self.rirs))])
        if rir.size < 8:
            return speech
        rir = rir / (np.max(np.abs(rir)) + 1e-9)
        wet = np.convolve(speech, rir)[: speech.size]
        # keep the original loudness so the SNR mix below stays meaningful
        return (wet * (self._rms(speech) / self._rms(wet))).astype(np.float32)

    def add_noise(self, speech: np.ndarray, snr_db: float) -> np.ndarray:
        if not self.noises:
            return speech
        noise = self._read(self.noises[self.rng.randrange(len(self.noises))],
                           want=speech.size)
        if noise.size < speech.size:
            return speech
        scale = self._rms(speech) / (self._rms(noise) * (10 ** (snr_db / 20)))
        return (speech + noise * scale).astype(np.float32)

    # -- the one call precompute uses --------------------------------------
    def __call__(self, speech: np.ndarray) -> tuple[np.ndarray, dict]:
        out = np.asarray(speech, dtype=np.float32).reshape(-1)
        applied = {"reverb": False, "snr_db": None}
        if self.rirs and self.rng.random() < self.reverb_prob:
            out = self.reverb(out)
            applied["reverb"] = True
        if self.noises and self.rng.random() < self.noise_prob:
            snr = self.rng.uniform(*self.snr_range)
            out = self.add_noise(out, snr)
            applied["snr_db"] = round(snr, 1)
        peak = float(np.max(np.abs(out)) + 1e-9)
        if peak > 1.0:                                # never clip into the encoder
            out = out / peak
        return out, applied


def _selftest() -> int:
    """Runs without any corpus: checks the maths on synthetic signals."""
    rng = np.random.default_rng(0)
    speech = rng.normal(size=SAMPLE_RATE * 3).astype(np.float32) * 0.1
    aug = Augmenter(rir_root=Path("/nonexistent"), musan_root=Path("/nonexistent"))
    out, applied = aug(speech)
    assert out.shape == speech.shape, "no-corpus path must be a passthrough"
    assert not applied["reverb"] and applied["snr_db"] is None

    # SNR maths with a synthetic noise bank
    class Fake(Augmenter):
        def _read(self, path, want=None):
            n = rng.normal(size=want or SAMPLE_RATE).astype(np.float32)
            return n
    fake = Fake(rir_root=Path("/nonexistent"), musan_root=Path("/nonexistent"))
    fake.noises = [Path("fake.wav")]
    for target in (0.0, 10.0, 20.0):
        noisy = fake.add_noise(speech, target)
        noise_only = noisy - speech
        measured = 20 * np.log10(fake._rms(speech) / fake._rms(noise_only))
        assert abs(measured - target) < 1.0, f"SNR off: {measured:.1f} vs {target}"
    # reverb preserves loudness and length
    fake.rirs = [Path("fake.wav")]
    wet = fake.reverb(speech)
    assert wet.shape == speech.shape
    assert abs(fake._rms(wet) / fake._rms(speech) - 1.0) < 0.05
    print("augment selftest: passthrough, SNR maths (0/10/20 dB), "
          "reverb loudness+length — all pass")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--report", action="store_true",
                    help="show what augmentation material is on disk")
    args = ap.parse_args()
    if args.selftest:
        return _selftest()
    aug = Augmenter()
    print(f"RIRs   {len(aug.rirs):6d} files under {RIR_ROOT}")
    print(f"noise  {len(aug.noises):6d} files under {MUSAN_ROOT}")
    print("available" if aug.available else
          "NOT available — download OpenSLR-28 (RIRs) and OpenSLR-17 (MUSAN)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
