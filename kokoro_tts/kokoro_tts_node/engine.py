"""
kokoro_tts_node/engine.py

Model engine abstraction for Kokoro TTS.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import re
import time
import warnings
from typing import Generator, Optional, Protocol

import numpy as np

from .audio import normalize_pcm
from .config import KokoroTTSConfig


warnings.filterwarnings(
    "ignore",
    message="dropout option adds dropout after all but last recurrent layer.*",
    category=UserWarning,
)
warnings.filterwarnings(
    "ignore",
    message="`torch.nn.utils.weight_norm` is deprecated.*",
    category=FutureWarning,
)
warnings.filterwarnings(
    "ignore",
    message="An output with one or more elements was resized since it had shape.*",
    category=UserWarning,
)


@dataclass(frozen=True)
class SynthesisResult:
    pcm: np.ndarray
    sample_rate: int
    voice: str
    device: str
    latency_ms: float


class TTSEngine(Protocol):
    model_loaded: bool
    resolved_device: str

    def load(self) -> tuple[bool, str]:
        ...

    def unload(self) -> None:
        ...

    def synthesize(self, text: str) -> Optional[SynthesisResult]:
        ...

    def stream(self, text: str) -> Generator[np.ndarray, None, None]:
        ...


def _inference_context():
    try:
        import torch

        return torch.inference_mode()
    except ImportError:
        return nullcontext()


class KokoroEngine:
    """Kokoro KPipeline-backed TTS engine."""

    def __init__(self, config: KokoroTTSConfig) -> None:
        self.config = config
        self.pipeline = None
        self.model_loaded = False
        self.resolved_device = config.device
        self.config_path: str | None = None
        self.model_path: str | None = None

    def load(self) -> tuple[bool, str]:
        if self.config.engine != "kokoro":
            self.pipeline = None
            self.model_loaded = False
            return False, f"unsupported engine: {self.config.engine}"

        self.resolved_device = self._resolve_device()
        try:
            from kokoro import KPipeline
            from kokoro.model import KModel

            self.config_path, self.model_path = self._resolve_model_assets()
            model = KModel(
                repo_id=self.config.repo_id,
                config=self.config_path,
                model=self.model_path,
            ).to(self.resolved_device).eval()
            self.pipeline = KPipeline(
                lang_code=self.config.lang_code,
                device=self.resolved_device,
                model=model,
                repo_id=self.config.repo_id,
            )
            self.model_loaded = True
            return True, f"model loaded on {self.resolved_device} from HF cache"
        except ImportError:
            self.pipeline = None
            self.model_loaded = False
            return False, "kokoro not installed — stub mode active"
        except Exception as e:
            self.pipeline = None
            self.model_loaded = False
            return False, str(e)

    def unload(self) -> None:
        self.pipeline = None
        self.model_loaded = False
        self.config_path = None
        self.model_path = None

    def synthesize(self, text: str) -> Optional[SynthesisResult]:
        text = self.prepare_text(text)
        if not text:
            return None

        started = time.time()
        chunks = list(self.stream(text))
        latency_ms = (time.time() - started) * 1000
        if not chunks:
            return None
        return SynthesisResult(
            pcm=np.concatenate(chunks),
            sample_rate=self.config.sample_rate,
            voice=self.config.voice,
            device=self.resolved_device,
            latency_ms=latency_ms,
        )

    def stream(self, text: str) -> Generator[np.ndarray, None, None]:
        text = self.prepare_text(text)
        if not text:
            return

        if self.pipeline is None:
            yield np.zeros(int(self.config.sample_rate * 0.5), dtype=np.float32)
            return

        with _inference_context():
            generator = self.pipeline(
                text,
                voice=self.config.voice,
                speed=1.0,
            )
            for _, _, audio in generator:
                if audio is not None:
                    yield normalize_pcm(audio)

    def prepare_text(self, text: str) -> str:
        text = re.sub(r"\s+", " ", text).strip()
        if not text or not self.config.normalize_text:
            return text
        if text[-1] not in ".!?;:":
            return f"{text}."
        return text

    def _resolve_device(self) -> str:
        requested = self.config.device
        if requested != "auto":
            return requested

        try:
            import torch
        except ImportError:
            return "cpu"

        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"

    def _resolve_model_assets(self) -> tuple[str, str]:
        from huggingface_hub import hf_hub_download
        from kokoro.model import KModel

        model_filename = KModel.MODEL_NAMES[self.config.repo_id]
        common_args = {
            "repo_id": self.config.repo_id,
            "cache_dir": self.config.hf_cache_dir,
            "local_files_only": self.config.hf_local_files_only,
        }
        config_path = hf_hub_download(filename="config.json", **common_args)
        model_path = hf_hub_download(filename=model_filename, **common_args)
        return config_path, model_path
