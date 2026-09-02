"""Human-style overlapping-memory transcription pipeline for future LLM use.

Purpose:
    Test an always-listening transcription design that behaves less like a
    start/stop recorder and more like human short-term hearing. It keeps a
    rolling audio memory, repeatedly transcribes overlapping recent windows,
    advances a committed word timeline, and detects command-shaped speech
    without requiring an LLM connection.

How to use:
    Edit the play-button settings below, press the IDE play button, and let it
    listen to TV or room audio. Say a wake phrase such as "okay whisper, what
    did they just say?" to see the command package that would go to an LLM.

Best for:
    Noisy-room and TV tests where missing speech is worse than extra compute.
    This is heavier than VAD segmentation, but it should preserve more context.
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
import sounddevice as sd

from pywhispercpp_examples.common import build_model, segments_text


# ---------------------------------------------------------------------------
# Play-button settings
# ---------------------------------------------------------------------------

# STT.
MODEL = "base.en"
LANGUAGE = "en"
THREADS = None
INPUT_DEVICE = None

# Continuous overlapping memory.
BLOCK_MS = 100
AUDIO_MEMORY_SECONDS = 28.0
TRANSCRIBE_WINDOW_SECONDS = 8.0
TRANSCRIBE_EVERY_SECONDS = 1.0
POST_PADDING_MS = 250

# Timeline committing.
COMMITTED_WORD_MEMORY = 320
MIN_NEW_COMMIT_WORDS = 2
MAX_COMMIT_WORDS_PER_PASS = 28
MIN_OVERLAP_WORDS = 2
NO_OVERLAP_REPLAY_SIMILARITY = 0.88
NO_OVERLAP_STABLE_REPEATS = 2
NO_OVERLAP_STABLE_SIMILARITY = 0.86
LIVE_DUPLICATE_SIMILARITY = 0.94
IGNORE_TRANSCRIPT_PATTERNS = [
    r"^\[?\s*inaudible\s*\]?$",
    r"^\[?\s*silence\s*\]?$",
]

# Activity/status only. Audio capture is never gated by this.
ENERGY_THRESHOLD = 0.008

# Console dashboard.
SHOW_DASHBOARD = True
DASHBOARD_REFRESH_SECONDS = 0.35
LIVE_HISTORY_LINES = 9
COMMITTED_HISTORY_LINES = 14
STATUS_LINES = 6

# Command detection. No LLM is called in this test file.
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
RECENT_CONTEXT_COMMITS = 8

OUTPUT_LOG = Path("outputs/human_style_overlapping_memory_pipeline.jsonl")


def compact_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def clean_text(text: str) -> str:
    return re.sub(r"[^a-z0-9\s]", " ", text.lower()).strip()


def similarity(left: str, right: str) -> float:
    if not left or not right:
        return 0.0
    return SequenceMatcher(None, clean_text(left), clean_text(right)).ratio()


def transcript_word_pairs(text: str) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for match in re.finditer(r"[A-Za-z0-9']+", text):
        original = match.group(0)
        cleaned = clean_text(original)
        if cleaned:
            pairs.append((cleaned, original))
    return pairs


def cleaned_words(text: str) -> list[str]:
    return [cleaned for cleaned, _ in transcript_word_pairs(text)]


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


class HumanStyleOverlappingMemoryPipeline:
    def __init__(self) -> None:
        self.sample_rate = constants.WHISPER_SAMPLE_RATE
        self.block_size = int(self.sample_rate * BLOCK_MS / 1000)
        self.max_audio_chunks = max(1, int(AUDIO_MEMORY_SECONDS * 1000 / BLOCK_MS))
        self.window_chunks = max(1, int(TRANSCRIBE_WINDOW_SECONDS * 1000 / BLOCK_MS))
        self.padding_samples = int(self.sample_rate * POST_PADDING_MS / 1000)

        self.audio_queue: queue.Queue[np.ndarray] = queue.Queue()
        self.audio_memory: deque[np.ndarray] = deque(maxlen=self.max_audio_chunks)
        self.live_transcripts: deque[str] = deque(maxlen=LIVE_HISTORY_LINES)
        self.committed_transcripts: deque[str] = deque(maxlen=80)
        self.status_lines: deque[str] = deque(maxlen=STATUS_LINES)
        self.committed_words: deque[str] = deque(maxlen=COMMITTED_WORD_MEMORY)

        self.live_count = 0
        self.commit_count = 0
        self.last_live_text = ""
        self.last_committed_text = ""
        self.pending_no_overlap_text = ""
        self.pending_no_overlap_repeats = 0
        self.last_command_time = 0.0
        self.last_activity_time = time.monotonic()

        print(f"Loading STT model: {MODEL}")
        self.model = build_model(
            MODEL,
            language=LANGUAGE,
            n_threads=THREADS,
            single_segment=True,
            no_context=True,
        )

    def add_status(self, message: str) -> None:
        self.status_lines.append(message)
        if not SHOW_DASHBOARD:
            print(message)

    @staticmethod
    def wrapped_lines(items: list[str] | deque[str], width: int, limit: int, prefix: str) -> list[str]:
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
            lines.append("")
        if lines and lines[-1] == "":
            lines.pop()
        return lines[-limit:]

    def render_dashboard(self) -> None:
        if not SHOW_DASHBOARD:
            return

        terminal_width = shutil.get_terminal_size((120, 30)).columns
        column_gap = 4
        column_width = max(34, (terminal_width - column_gap) // 2)
        live_lines = self.wrapped_lines(self.live_transcripts, column_width, LIVE_HISTORY_LINES, "~ ")
        first_commit_number = self.commit_count - len(self.committed_transcripts) + 1
        committed_items = [
            f"{number:02d}. {text}"
            for number, text in enumerate(self.committed_transcripts, start=first_commit_number)
        ]
        committed_lines = self.wrapped_lines(
            committed_items,
            column_width,
            COMMITTED_HISTORY_LINES,
            "# ",
        )

        print("\033[2J\033[H", end="")
        print("Human-style overlapping-memory transcription pipeline")
        print(f"Window: {TRANSCRIBE_WINDOW_SECONDS:.1f}s every {TRANSCRIBE_EVERY_SECONDS:.1f}s")
        print(f"Wake phrases: {', '.join(WAKE_PHRASES)}")
        print("Press Ctrl+C to stop.\n")
        print(f"{'LIVE OVERLAPPING WINDOW':<{column_width}}{' ' * column_gap}COMMITTED WORD TIMELINE")
        print(f"{'-' * column_width}{' ' * column_gap}{'-' * column_width}")

        rows = max(len(live_lines), len(committed_lines), 1)
        for index in range(rows):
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
            self.audio_memory.append(mono)
            if float(np.sqrt(np.mean(np.square(mono)))) >= ENERGY_THRESHOLD:
                self.last_activity_time = time.monotonic()

    def current_audio_window(self) -> np.ndarray | None:
        chunks = list(self.audio_memory)[-self.window_chunks:]
        if not chunks:
            return None
        audio = np.concatenate(chunks).astype(np.float32)
        if audio.size < self.sample_rate:
            return None
        padding = np.zeros(self.padding_samples, dtype=np.float32)
        return np.concatenate([audio, padding])

    def transcribe_current_window(self) -> str:
        audio = self.current_audio_window()
        if audio is None:
            return ""
        return transcript_text(self.model.transcribe(audio))

    @staticmethod
    def ignored_transcript(transcript: str) -> bool:
        cleaned = compact_spaces(transcript)
        return any(re.search(pattern, cleaned, re.IGNORECASE) for pattern in IGNORE_TRANSCRIPT_PATTERNS)

    def stable_no_overlap_words(self, transcript: str, candidate_original: list[str]) -> list[str]:
        if similarity(transcript, self.pending_no_overlap_text) >= NO_OVERLAP_STABLE_SIMILARITY:
            self.pending_no_overlap_repeats += 1
            if len(cleaned_words(transcript)) >= len(cleaned_words(self.pending_no_overlap_text)):
                self.pending_no_overlap_text = transcript
        else:
            self.pending_no_overlap_text = transcript
            self.pending_no_overlap_repeats = 1

        if self.pending_no_overlap_repeats >= NO_OVERLAP_STABLE_REPEATS:
            self.pending_no_overlap_text = ""
            self.pending_no_overlap_repeats = 0
            return candidate_original[:MAX_COMMIT_WORDS_PER_PASS]
        return []

    def new_words_since_commit(self, transcript: str) -> list[str]:
        if self.ignored_transcript(transcript):
            return []

        pairs = transcript_word_pairs(transcript)
        candidate_clean = [cleaned for cleaned, _ in pairs]
        candidate_original = [original for _, original in pairs]
        if not candidate_clean:
            return []

        committed = list(self.committed_words)
        if not committed:
            return candidate_original[:MAX_COMMIT_WORDS_PER_PASS]

        matcher = SequenceMatcher(None, committed, candidate_clean, autojunk=False)
        committed_candidate_indexes: set[int] = set()
        for block in matcher.get_matching_blocks():
            if block.size >= MIN_OVERLAP_WORDS:
                committed_candidate_indexes.update(range(block.b, block.b + block.size))

        if committed_candidate_indexes:
            self.pending_no_overlap_text = ""
            self.pending_no_overlap_repeats = 0
            new_words: list[str] = []
            for index, original in enumerate(candidate_original):
                if index not in committed_candidate_indexes:
                    new_words.append(original)
                    if len(new_words) >= MAX_COMMIT_WORDS_PER_PASS:
                        break
            return new_words

        recent_context = " ".join(list(self.committed_transcripts)[-RECENT_CONTEXT_COMMITS:])
        if similarity(transcript, recent_context) >= NO_OVERLAP_REPLAY_SIMILARITY:
            return []
        return self.stable_no_overlap_words(transcript, candidate_original)

    def commit_new_words(self, transcript: str) -> None:
        new_words = self.new_words_since_commit(transcript)
        if len(new_words) < MIN_NEW_COMMIT_WORDS:
            return

        text = compact_spaces(" ".join(new_words))
        if not text or similarity(text, self.last_committed_text) >= LIVE_DUPLICATE_SIMILARITY:
            return

        self.commit_count += 1
        self.committed_transcripts.append(text)
        self.committed_words.extend(cleaned_words(text))
        self.last_committed_text = text
        self.add_status(f"committed: {text}")

    def recent_context(self) -> str:
        return "\n".join(list(self.committed_transcripts)[-RECENT_CONTEXT_COMMITS:])

    def maybe_handle_command(self, transcript: str) -> None:
        now = time.monotonic()
        if now - self.last_command_time < COMMAND_COOLDOWN_SECONDS:
            return

        command = extract_command(transcript)
        if not command:
            return

        self.last_command_time = now
        self.add_status(f"llm command candidate: {command}")
        context = self.recent_context()
        if context:
            self.add_status("recent committed context is attached")
        self.log_command(transcript, command, context)

    def log_command(self, transcript: str, command: str, context: str) -> None:
        if not OUTPUT_LOG:
            return
        OUTPUT_LOG.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "live_transcript": transcript,
            "command": command,
            "recent_context": context,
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
                        transcript = self.transcribe_current_window()
                        if (
                            transcript
                            and not self.ignored_transcript(transcript)
                            and similarity(transcript, self.last_live_text) < LIVE_DUPLICATE_SIMILARITY
                        ):
                            self.live_count += 1
                            self.last_live_text = transcript
                            self.live_transcripts.append(f"{self.live_count:02d}. {transcript}")

                        if transcript:
                            self.commit_new_words(transcript)
                            self.maybe_handle_command(transcript)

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
    HumanStyleOverlappingMemoryPipeline().start()


if __name__ == "__main__":
    main()
