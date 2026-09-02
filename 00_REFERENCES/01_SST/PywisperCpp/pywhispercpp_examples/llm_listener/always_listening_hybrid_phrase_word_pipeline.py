"""Always-listening hybrid phrase/word transcription pipeline for future LLM use.

Purpose:
    Keep listening continuously like a person in a noisy room, maintain a
    current phrase buffer, repeatedly update a live transcript from that buffer,
    and advance committed context with only the new words that have not already
    been committed. This combines the proven live_sounddevice_windowed_tempwav.py
    phrase-buffer behavior with karaoke-style progress tracking.

How to use:
    Edit the play-button settings below, press the IDE play button, and let it
    listen to TV or room audio. Say a wake phrase such as "okay whisper, what
    did they just say?" to see the command/context package that would go to an
    LLM. LM Studio is disabled by default.

Best for:
    Testing the always-listening transcription pipeline before attaching an
    LLM. Missing speech is treated as worse than doing extra transcription work.
"""

from __future__ import annotations

import json
import queue
import re
import shutil
import sys
import time
from collections import deque
from difflib import SequenceMatcher
from pathlib import Path
from textwrap import wrap

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pywhispercpp.constants as constants
import requests
import sounddevice as sd

from pywhispercpp_examples.common import build_model, segments_text


# ---------------------------------------------------------------------------
# Play-button settings
# ---------------------------------------------------------------------------

# STT.
MODEL = "medium.en"
LANGUAGE = "en"
THREADS = None
INPUT_DEVICE = None

# Continuous listening.
BLOCK_MS = 100
PHRASE_TIMEOUT_SECONDS = 3.0
MAX_PHRASE_SECONDS = 16.0
TRANSCRIBE_EVERY_SECONDS = 1.2
MIN_TRANSCRIBE_SECONDS = 1.0
POST_PADDING_MS = 250

# Simple activity detection. This mirrors live_sounddevice_windowed_tempwav.py:
# audio is continuously buffered, activity refreshes the phrase timer, and the
# phrase buffer resets when activity has been quiet long enough.
ENERGY_THRESHOLD = 0.008
DUPLICATE_SIMILARITY = 0.92

# Word-progress committing.
COMMITTED_WORD_MEMORY = 280
MIN_NEW_COMMIT_WORDS = 2
MAX_COMMIT_WORDS_PER_PASS = 24
WORD_CURSOR_MIN_OVERLAP_WORDS = 2

# Console dashboard.
SHOW_TWO_COLUMN_DASHBOARD = True
DASHBOARD_REFRESH_SECONDS = 0.4
LIVE_HISTORY_LINES = 8
COMMITTED_HISTORY_LINES = 12
SHOW_ENTRY_SEPARATORS = True

# Directed-command detection.
WAKE_PHRASES = [
    "okay whisper",
    "ok whisper",
    "hey whisper",
    "whisper",
    "computer",
    "assistant",
]
ALLOW_NATURAL_COMMANDS_WITHOUT_WAKE = False
NATURAL_COMMAND_PATTERNS = [
    r"^(can you|could you|would you|please)\b",
    r"^(tell me|show me|explain|summarize|search for)\b",
    r"\bwhat did (they|he|she|it|the person) (say|mean)\b",
]
COMMAND_COOLDOWN_SECONDS = 5.0
SEND_RECENT_ROOM_CONTEXT = True
RECENT_CONTEXT_COMMITS = 6

# LM Studio OpenAI-compatible endpoint.
ENABLE_LM_STUDIO = False
LM_STUDIO_API_URL = "http://localhost:1234/v1/chat/completions"
LM_STUDIO_MODELS_DIR = Path.home() / ".lmstudio" / "models"
LM_STUDIO_MODEL_FILE = (
    LM_STUDIO_MODELS_DIR
    / "lmstudio-community"
    / "Llama-3.2-3B-Instruct-GGUF"
    / "Llama-3.2-3B-Instruct-Q4_K_M.gguf"
)
SEND_MODEL_IN_PAYLOAD = True
LM_STUDIO_MODEL = str(LM_STUDIO_MODEL_FILE)
LM_STUDIO_TEMPERATURE = 0.4
LM_STUDIO_MAX_TOKENS = 500
LM_STUDIO_TIMEOUT_SECONDS = 120

SYSTEM_PROMPT = (
    "You are a local voice assistant in a noisy room. The transcript may contain "
    "TV audio, background speech, transcription mistakes, and commands directed "
    "at you. Answer the user's directed command naturally and concisely. When "
    "recent room context is provided, use it only if it helps."
)

OUTPUT_LOG = Path("outputs/always_listening_hybrid_phrase_word_pipeline.jsonl")


def compact_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def clean_text(text: str) -> str:
    return re.sub(r"[^a-z0-9\s]", " ", text.lower()).strip()


def text_words(text: str) -> list[str]:
    return clean_text(text).split()


def transcript_word_pairs(text: str) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for match in re.finditer(r"[A-Za-z0-9']+", text):
        original = match.group(0)
        cleaned = clean_text(original)
        if cleaned:
            pairs.append((cleaned, original))
    return pairs


def similarity(left: str, right: str) -> float:
    if not left or not right:
        return 0.0
    return SequenceMatcher(None, clean_text(left), clean_text(right)).ratio()


def transcript_text(result) -> str:
    if isinstance(result, str):
        return result.strip()
    return segments_text(result)


def extract_command(transcript: str) -> str | None:
    cleaned = clean_text(transcript)
    if not cleaned:
        return None

    for phrase in sorted(WAKE_PHRASES, key=len, reverse=True):
        phrase_clean = clean_text(phrase)
        index = cleaned.find(phrase_clean)
        if index >= 0:
            command = cleaned[index + len(phrase_clean):]
            return compact_spaces(command) or transcript.strip()

    if ALLOW_NATURAL_COMMANDS_WITHOUT_WAKE:
        for pattern in NATURAL_COMMAND_PATTERNS:
            if re.search(pattern, cleaned):
                return transcript.strip()

    return None


class LMStudioClient:
    def __init__(self) -> None:
        if ENABLE_LM_STUDIO and SEND_MODEL_IN_PAYLOAD and not LM_STUDIO_MODEL_FILE.exists():
            print(f"Warning: LM Studio model file was not found: {LM_STUDIO_MODEL_FILE}")

    def ask(self, command: str, recent_context: str) -> str:
        user_content = command
        if SEND_RECENT_ROOM_CONTEXT and recent_context:
            user_content = (
                "Recent room transcript context:\n"
                f"{recent_context}\n\n"
                "Directed user command:\n"
                f"{command}"
            )

        payload = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            "temperature": LM_STUDIO_TEMPERATURE,
            "max_tokens": LM_STUDIO_MAX_TOKENS,
        }
        if SEND_MODEL_IN_PAYLOAD and LM_STUDIO_MODEL:
            payload["model"] = LM_STUDIO_MODEL

        response = requests.post(
            LM_STUDIO_API_URL,
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=LM_STUDIO_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"].strip()


class AlwaysListeningRoomListener:
    def __init__(self) -> None:
        self.sample_rate = constants.WHISPER_SAMPLE_RATE
        self.block_size = int(self.sample_rate * BLOCK_MS / 1000)
        self.max_phrase_chunks = max(1, int(MAX_PHRASE_SECONDS * 1000 / BLOCK_MS))
        self.min_transcribe_samples = int(self.sample_rate * MIN_TRANSCRIBE_SECONDS)
        self.padding_samples = int(self.sample_rate * POST_PADDING_MS / 1000)

        self.audio_queue: queue.Queue[np.ndarray] = queue.Queue()
        self.phrase_chunks: deque[np.ndarray] = deque(maxlen=self.max_phrase_chunks)
        self.committed_transcripts: deque[str] = deque(maxlen=50)
        self.live_transcripts: deque[str] = deque(maxlen=LIVE_HISTORY_LINES)
        self.status_lines: deque[str] = deque(maxlen=6)
        self.committed_words: deque[str] = deque(maxlen=COMMITTED_WORD_MEMORY)
        self.commit_count = 0
        self.live_count = 0
        self.current_live_text = ""
        self.last_live_text = ""
        self.last_committed_text = ""
        self.last_activity_time = time.monotonic()
        self.last_commit_time = time.monotonic()
        self.last_command_time = 0.0

        print(f"Loading STT model: {MODEL}")
        self.model = build_model(
            MODEL,
            language=LANGUAGE,
            n_threads=THREADS,
            single_segment=True,
            no_context=True,
        )
        self.llm = LMStudioClient()

    def add_status(self, message: str) -> None:
        self.status_lines.append(message)
        if not SHOW_TWO_COLUMN_DASHBOARD:
            print(message)

    @staticmethod
    def wrapped_lines(items: list[str] | deque[str], width: int, limit: int, prefix: str = "") -> list[str]:
        lines: list[str] = []
        for item in items:
            wrapped = wrap(
                item,
                width=width,
                initial_indent=prefix,
                subsequent_indent=" " * len(prefix),
                replace_whitespace=False,
            ) or [prefix.rstrip()]
            lines.extend(wrapped)
            if SHOW_ENTRY_SEPARATORS:
                lines.append("")
        if lines and lines[-1] == "":
            lines.pop()
        return lines[-limit:]

    def render_dashboard(self) -> None:
        if not SHOW_TWO_COLUMN_DASHBOARD:
            return

        terminal_width = shutil.get_terminal_size((120, 30)).columns
        column_gap = 4
        column_width = max(32, (terminal_width - column_gap) // 2)
        live_lines = self.wrapped_lines(
            self.live_transcripts,
            column_width,
            LIVE_HISTORY_LINES,
            prefix="~ ",
        )
        first_commit_number = self.commit_count - len(self.committed_transcripts) + 1
        committed_items = [
            f"{number:02d}. {text}"
            for number, text in enumerate(self.committed_transcripts, start=first_commit_number)
        ]
        committed_lines = self.wrapped_lines(
            committed_items,
            column_width,
            COMMITTED_HISTORY_LINES,
            prefix="# ",
        )
        body_rows = max(len(live_lines), len(committed_lines), 1)

        print("\033[2J\033[H", end="")
        print("Always-listening hybrid phrase/word transcription pipeline")
        print(f"LM Studio enabled: {ENABLE_LM_STUDIO} | Wake phrases: {', '.join(WAKE_PHRASES)}")
        print("Press Ctrl+C to stop.\n")
        print(f"{'LIVE ROLLING TRANSCRIPT':<{column_width}}{' ' * column_gap}COMMITTED CONTEXT")
        print(f"{'-' * column_width}{' ' * column_gap}{'-' * column_width}")

        for index in range(body_rows):
            live = live_lines[index] if index < len(live_lines) else ""
            committed = committed_lines[index] if index < len(committed_lines) else ""
            print(f"{live:<{column_width}}{' ' * column_gap}{committed:<{column_width}}")

        if self.status_lines:
            print("\nSTATUS")
            print("-" * min(terminal_width, 80))
            for line in self.status_lines:
                print(line)
        sys.stdout.flush()

    def audio_callback(self, indata, frames, time_info, status) -> None:
        if status:
            self.add_status(f"audio warning: {status}")
        if frames:
            self.audio_queue.put(indata.copy())

    def drain_audio(self) -> None:
        while not self.audio_queue.empty():
            chunk = self.audio_queue.get()
            mono = chunk[:, 0].astype(np.float32).reshape(-1)
            self.phrase_chunks.append(mono)
            if float(np.sqrt(np.mean(np.square(mono)))) >= ENERGY_THRESHOLD:
                self.last_activity_time = time.monotonic()

    def current_phrase_audio(self) -> np.ndarray | None:
        chunks = list(self.phrase_chunks)
        if not chunks:
            return None
        audio = np.concatenate(chunks).astype(np.float32)
        if audio.size < self.min_transcribe_samples:
            return None
        padding = np.zeros(self.padding_samples, dtype=np.float32)
        return np.concatenate([audio, padding])

    def transcribe_current_phrase(self) -> str:
        audio = self.current_phrase_audio()
        if audio is None:
            return ""
        return transcript_text(self.model.transcribe(audio))

    def phrase_is_ready_to_commit(self, now: float) -> bool:
        if not self.phrase_chunks:
            return False
        phrase_seconds = len(self.phrase_chunks) * BLOCK_MS / 1000
        quiet_seconds = now - self.last_activity_time
        return quiet_seconds >= PHRASE_TIMEOUT_SECONDS or phrase_seconds >= MAX_PHRASE_SECONDS

    def new_words_since_commit(self, text: str) -> list[str]:
        candidate_pairs = transcript_word_pairs(text)
        candidate_words = [cleaned for cleaned, _ in candidate_pairs]
        original_words = [original for _, original in candidate_pairs]
        if not candidate_words:
            return []

        committed_words = list(self.committed_words)
        if not committed_words:
            return original_words[:MAX_COMMIT_WORDS_PER_PASS]

        max_overlap = min(len(committed_words), len(candidate_words))
        for size in range(max_overlap, WORD_CURSOR_MIN_OVERLAP_WORDS - 1, -1):
            if committed_words[-size:] == candidate_words[:size]:
                return original_words[size:size + MAX_COMMIT_WORDS_PER_PASS]

        for start in range(len(candidate_words)):
            max_size = min(len(committed_words), len(candidate_words) - start)
            for size in range(max_size, WORD_CURSOR_MIN_OVERLAP_WORDS - 1, -1):
                if committed_words[-size:] == candidate_words[start:start + size]:
                    begin = start + size
                    return original_words[begin:begin + MAX_COMMIT_WORDS_PER_PASS]

        return original_words[:MAX_COMMIT_WORDS_PER_PASS]

    def commit_new_words(self, text: str, now: float) -> None:
        new_words = self.new_words_since_commit(text)
        if len(new_words) < MIN_NEW_COMMIT_WORDS:
            return
        self.commit_text(" ".join(new_words), now)

    def reset_phrase_buffer(self) -> None:
        self.phrase_chunks.clear()
        self.current_live_text = ""

    def commit_text(self, text: str, now: float) -> None:
        text = compact_spaces(text)
        if not text:
            return
        if similarity(text, self.last_committed_text) >= DUPLICATE_SIMILARITY:
            return
        self.commit_count += 1
        self.committed_transcripts.append(text)
        self.last_committed_text = text
        self.last_commit_time = now
        self.committed_words.extend(text_words(text))
        self.add_status(f"committed: {text}")

    def recent_context(self) -> str:
        return "\n".join(list(self.committed_transcripts)[-RECENT_CONTEXT_COMMITS:])

    def maybe_handle_command(self, text: str, now: float) -> None:
        if now - self.last_command_time < COMMAND_COOLDOWN_SECONDS:
            return

        command = extract_command(text)
        if not command:
            return

        self.last_command_time = now
        context = self.recent_context()
        self.add_status(f"llm command candidate: {command}")
        if context:
            self.add_status("recent room context is attached")

        if not ENABLE_LM_STUDIO:
            self.add_status("LM Studio disabled. Command/context package was logged.")
            self.log_exchange(text, command, context, answer="")
            return

        try:
            answer = self.llm.ask(command, context)
        except requests.RequestException as exc:
            self.add_status(f"LM Studio request failed: {exc}")
            self.add_status("Check that LM Studio's local server is running.")
            return

        self.add_status(f"assistant: {answer}")
        self.log_exchange(text, command, context, answer)

    def log_exchange(self, transcript: str, command: str, context: str, answer: str) -> None:
        if not OUTPUT_LOG:
            return
        OUTPUT_LOG.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "transcript": transcript,
            "command": command,
            "recent_context": context,
            "answer": answer,
        }
        with OUTPUT_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=True) + "\n")

    def start(self) -> None:
        self.add_status("Pipeline started.")
        self.render_dashboard()

        with sd.InputStream(
            samplerate=self.sample_rate,
            blocksize=self.block_size,
            channels=1,
            dtype="float32",
            device=INPUT_DEVICE,
            callback=self.audio_callback,
        ):
            try:
                next_transcribe_at = time.monotonic() + TRANSCRIBE_EVERY_SECONDS
                next_dashboard_at = time.monotonic()
                while True:
                    self.drain_audio()
                    now = time.monotonic()

                    if now >= next_transcribe_at:
                        text = self.transcribe_current_phrase()
                        if text and similarity(text, self.last_live_text) < DUPLICATE_SIMILARITY:
                            self.live_count += 1
                            self.last_live_text = text
                            self.current_live_text = text
                            self.live_transcripts.append(f"{self.live_count:02d}. {text}")

                        if text:
                            self.commit_new_words(text, now)

                        if self.phrase_is_ready_to_commit(now):
                            self.reset_phrase_buffer()

                        self.maybe_handle_command(text, now)
                        next_transcribe_at = now + TRANSCRIBE_EVERY_SECONDS

                    if now >= next_dashboard_at:
                        self.render_dashboard()
                        next_dashboard_at = now + DASHBOARD_REFRESH_SECONDS

                    time.sleep(0.05)
            except KeyboardInterrupt:
                self.add_status("Stopped.")
                self.render_dashboard()
                print()


def main() -> None:
    AlwaysListeningRoomListener().start()


if __name__ == "__main__":
    main()
