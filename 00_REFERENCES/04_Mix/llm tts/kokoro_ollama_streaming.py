#!/usr/bin/env python3
"""
kokoro_ollama_streaming.py — Real-time Streaming Ollama + Kokoro TTS

Features:
- Real-time LLM streaming (token by token)
- Chunked TTS synthesis (speak as LLM generates)
- Human-like conversation flow
- Status indicators for LLM generation and TTS speaking
- Both GUI and console modes
- No waiting for complete responses

This creates a more natural conversation experience where:
1. LLM starts generating immediately
2. TTS begins speaking as soon as complete sentences/phrases are ready
3. Both continue in parallel for long responses
4. Status indicators show what's happening

Prereqs:
  pip install ollama kokoro sounddevice numpy
  (for GUI) pip install PySide6 markdown

Examples:
# Console mode
  python kokoro_ollama_streaming.py

  # To use GUI, set GUI.ENABLE = True in CONFIG and run the script.
"""

from __future__ import annotations

# =============================================================================
# CONFIGURATION
# =============================================================================
CONFIG = {
    # ================= LLM =================
    "LLM": {
        "MODEL_NAME": "gemma3:12b",
        "SYSTEM_PROMPT": (
            "You are a helpful assistant. Reply conversationally and clearly. "
            "Keep responses natural and flowing. Avoid emojis, astrisks and markdown."
        ),
        "STREAM": False,                 # Always stream for real-time experience
        "OPTIONS": {                    # common Ollama options
            # "temperature": 0.7,
            # "top_p": 0.9,
            # "top_k": 40,
            # "repeat_penalty": 1.1,
        },
        "DEBUG_STREAMING": True,
        "PRINT_TELEMETRY": True,        # LLM timing/size prints
    },

    # =============== SEGMENTS =============
    "SEGMENTS": {
        "DISPLAY_MODE": "segments",     # Options: "clean", "debug", "raw", "segments"
        "PRINT_STREAM_TEXT": True,       # print raw streamed text as it arrives
        "PRINT_INLINE_SEGMENTS": False,  # print [n] 'segment' lines inline during stream
        "PRINT_SEGMENT_SUMMARY": True,   # print final "Collected segments" list at end
        "SEGMENT_MODE": "newline",      # one of: "newline", "punct", "both"
        "SEGMENT_PUNCTUATION": ".!?",   # punctuation boundaries if mode is 'punct' or 'both'
        "REMOVE_BRACKETS": True,        # Strip text inside (), [], {}
        "REMOVE_ASTERISKS": True,       # Strip markdown asterisks like *text* or **text**
    },

    # ================= TTS =================
    "TTS": {
        "LANG_CODE": "a",               # Use 'en' for English or 'a' if your Kokoro pack expects it
        "VOICE": "af_heart",            # Default voice for Kokoro
        "SAMPLE_RATE": 24000,            # Kokoro returns 24k samples
        "DEVICE": None,                  # sounddevice playback device index or None for default
        "START_ENABLED": True,           # console mode: start unmuted
        "PLAYBACK_ENABLED": True,       # if False, synthesize but don't actually play
        "SENTENCE_ENDINGS": ".!?",      # (kept for compatibility)
        "PRINT_TELEMETRY": False,         # TTS prints
        "PREBUFFER_SEC": 0.3,             # Seconds to buffer before playback starts
        "FADE_MS": 5,                     # Fade in/out duration in milliseconds
    },

    # ================= GUI =================
    "GUI": {
        "ENABLE": False,                 # Start PySide6 GUI if True; else console
        "WINDOW_TITLE": "Streaming Ollama + Kokoro Chat",
        "WINDOW_WIDTH": 700,
        "WINDOW_HEIGHT": 800,
        "SPEAK_DEFAULT": True,           # initial state of "Speak replies" checkbox
        "PRINT_STATUS": False,           # Show status indicators in GUI
    },
}

# =============================================================================
# Imports
# =============================================================================
import sys
import time
import threading
import queue
import re
import os
import shutil
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import ollama
import sounddevice as sd
from kokoro import KPipeline
import torch

# Lazy GUI imports (done inside ChatBotGUI) to avoid requiring PySide6 in console mode

# =============================================================================
# Streaming LLM Client (Ollama)
# =============================================================================
class StreamingLLMClient:
    def __init__(
        self,
        model: str,
        system: Optional[str] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.model = model
        self.options = options or {}
        self.history: List[Dict[str, str]] = []
        if system:
            self.history.append({"role": "system", "content": system})
        self._ensure_ready()

    def _ensure_ready(self) -> None:
        try:
            self.client = ollama.Client()
            _ = self.client.list()
        except Exception as e:
            raise RuntimeError(
                "Could not reach the Ollama server. Please start Ollama."
            ) from e
        try:
            self.client.show(model=self.model)
        except Exception:
            pass

    def set_system(self, system: Optional[str]) -> None:
        self.history = []
        if system:
            self.history.append({"role": "system", "content": system})

    def clear_history(self) -> None:
        sys_msg = next((m for m in self.history if m["role"] == "system"), None)
        self.history = []
        if sys_msg:
            self.history.append(sys_msg)

    def stream_ask(self, prompt: str, callback=None, display=None) -> str:
        """Stream prompt with history; emit clean, numbered segments."""
        messages = list(self.history) + [{"role": "user", "content": prompt}]

        full_response: List[str] = []
        collected_segments: List[str] = []
        segment_counter = 0
        buffer = ""  # running buffer of not-yet-emitted text

        # Build boundary detection based on config
        seg_mode = CONFIG["SEGMENTS"].get("SEGMENT_MODE", "both").lower()
        puncts = re.escape(CONFIG["SEGMENTS"].get("SEGMENT_PUNCTUATION", ".!?"))
        if seg_mode == "newline":
            boundary_regex = re.compile(r"\n")
        elif seg_mode == "punct":
            boundary_regex = re.compile(rf"([{puncts}])(\s+|$)")
        else:  # both
            boundary_regex = re.compile(rf"([{puncts}])(\s+|$)|\n")

        def pop_segments_from_buffer(buf: str) -> Tuple[List[str], str]:
            """Return (segments_found, remainder_buffer)."""
            segs: List[str] = []
            last = 0
            for m in boundary_regex.finditer(buf):
                end = m.end()
                seg = buf[last:end].strip()
                if seg:
                    segs.append(seg)
                last = end
            remainder = buf[last:]
            return segs, remainder

        def _clean_segment(s: str) -> str:
            s = s.strip()
            if CONFIG["SEGMENTS"].get("REMOVE_BRACKETS", False):
                # Remove bracketed asides like (text), [text], {text}
                s = re.sub(r"\s*[\(\[\{][^\)\]\}]*[\)\]\}]\s*", " ", s)
                s = re.sub(r"\s{2,}", " ", s)
            if CONFIG["SEGMENTS"].get("REMOVE_ASTERISKS", False):
                # Remove **bold** or *italic* while keeping inner text
                s = re.sub(r"\*{1,2}([^*\n]+)\*{1,2}", r"\1", s)
                # Remove any remaining stray asterisks
                s = s.replace("*", "")
            return s.strip()

        print(f"\n<{self.model}>: ", end="", flush=True)

        try:
            t0 = time.perf_counter()
            stream = self.client.chat(
                model=self.model,
                messages=messages,
                stream=True,
                options=self.options or None,
            )

            for chunk in stream:
                piece = chunk.get("message", {}).get("content", "")
                if not piece:
                    continue

                full_response.append(piece)
                buffer += piece

                # Display raw stream per mode
                if CONFIG["SEGMENTS"]["DISPLAY_MODE"] == "raw":
                    print(f"\n[RAW] {repr(chunk)}")
                    print(piece, end="", flush=True)
                elif CONFIG["SEGMENTS"]["DISPLAY_MODE"] == "debug":
                    print(piece, end="", flush=True)
                    print(f"\n[{len(piece)} chars] {repr(piece)}", end="", flush=True)
                else:
                    # "segments" or "clean": optionally print streamed text as it arrives
                    if CONFIG["SEGMENTS"].get("PRINT_STREAM_TEXT", True):
                        print(piece, end="", flush=True)

                # Extract any complete segments from buffer and emit them
                segs, buffer = pop_segments_from_buffer(buffer)
                for seg in segs:
                    seg = _clean_segment(seg)
                    if not seg:
                        continue
                    segment_counter += 1
                    collected_segments.append(seg)
                    if (
                        CONFIG["SEGMENTS"]["DISPLAY_MODE"] == "segments"
                        and CONFIG["SEGMENTS"].get("PRINT_INLINE_SEGMENTS", True)
                    ):
                        print(f"\n[{segment_counter}] '{seg}'", flush=True)
                    if callback:
                        callback(segment_counter, seg, piece, full_response)

            # After stream ends, flush any remaining text as a final segment (no special label)
            remainder = _clean_segment(buffer)
            if remainder:
                segment_counter += 1
                collected_segments.append(remainder)
                if (
                    CONFIG["SEGMENTS"]["DISPLAY_MODE"] == "segments"
                    and CONFIG["SEGMENTS"].get("PRINT_INLINE_SEGMENTS", True)
                ):
                    print(f"\n[{segment_counter}] '{remainder}'", flush=True)
                if callback:
                    callback(segment_counter, remainder, "", full_response)

            if (
                collected_segments
                and CONFIG["SEGMENTS"]["DISPLAY_MODE"] == "segments"
                and CONFIG["SEGMENTS"].get("PRINT_SEGMENT_SUMMARY", True)
            ):
                print("\n" + "─" * 40)
                print("Collected segments:")
                for i, seg in enumerate(collected_segments, 1):
                    print(f"  [{i}] {seg}")

            dt = time.perf_counter() - t0
            if CONFIG["LLM"]["PRINT_TELEMETRY"]:
                print(f"\n[LLM] Generated in {dt:.2f}s, {len(''.join(full_response))} chars")

        except KeyboardInterrupt:
            print("\n[LLM] Interrupted.")

        answer = "".join(full_response)
        self.history.append({"role": "user", "content": prompt})
        self.history.append({"role": "assistant", "content": answer})
        return answer

# =============================================================================
# Streaming TTS Client (Kokoro)
# =============================================================================
class StreamingKokoroTTS:
    def __init__(
        self,
        lang_code: str,
        voice: str,
        sample_rate: int = 24000,
        device: Optional[int] = None,
    ) -> None:
        import sounddevice as sd
        self.lang_code = lang_code
        self.voice = voice
        self.sample_rate = sample_rate
        self.device = device
        self.speaking = False
        self.text_queue = queue.Queue()   # FIFO of text segments to synthesize
        self.audio_queue = queue.Queue()  # FIFO of ready audio chunks to play
        self.stop_flag = False

        # Device selection logic
        if torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"
        print(f"[+] Using device: {device}")

        t0 = time.perf_counter()
        self.pipeline = KPipeline(lang_code=self.lang_code, device=device)
        dt = time.perf_counter() - t0
        if CONFIG["TTS"]["PRINT_TELEMETRY"]:
            print(f"[TTS] Kokoro pipeline ready in {dt:.2f}s (lang={self.lang_code}, voice={self.voice})")

        # Create persistent OutputStream for playback
        self.stream = sd.OutputStream(samplerate=self.sample_rate,
                                      channels=1,
                                      dtype='float32',
                                      device=self.device)
        self.stream.start()

        # Start synthesis and playback workers (FIFO)
        self.synth_thread = threading.Thread(target=self._synth_loop, daemon=True)
        self.playback_thread = threading.Thread(target=self._audio_playback_loop, daemon=True)
        self.synth_thread.start()
        self.playback_thread.start()

    def set_voice(self, voice: str) -> None:
        self.voice = voice

    def _audio_playback_loop(self) -> None:
        """Play audio chunks strictly FIFO; never interrupt a segment."""
        import time
        import numpy as np
        while not self.stop_flag:
            try:
                audio = self.audio_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                self.speaking = True
                if CONFIG["TTS"]["PLAYBACK_ENABLED"]:
                    if CONFIG["TTS"].get("PRINT_TELEMETRY", False):
                        print("[TTS] ▶ play seg")
                    # Apply fade in/out
                    fade_ms = CONFIG["TTS"]["FADE_MS"]
                    if fade_ms > 0:
                        fade_len = int(fade_ms / 1000.0 * self.sample_rate)
                        if fade_len > 0 and len(audio) >= fade_len:
                            fade_in = np.linspace(0, 1, fade_len)
                            fade_out = np.linspace(1, 0, fade_len)
                            audio[:fade_len] *= fade_in
                            audio[-fade_len:] *= fade_out
                    # Prebuffer delay
                    time.sleep(CONFIG["TTS"]["PREBUFFER_SEC"])
                    self.stream.write(audio.astype('float32'))
                    if CONFIG["TTS"].get("PRINT_TELEMETRY", False):
                        print("[TTS] ✔ done seg")
                else:
                    # Simulate playback time
                    time.sleep(max(len(audio) / float(self.sample_rate), 0.01))
                self.speaking = False
            except Exception as e:
                print(f"[TTS] Playback error: {e}")
                self.speaking = False

    def _synth_loop(self) -> None:
        """Continuously synthesize queued text into audio, FIFO."""
        while not self.stop_flag:
            try:
                txt = self.text_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            txt = (txt or "").strip()
            if not txt:
                continue
            try:
                if CONFIG["TTS"].get("PRINT_TELEMETRY", False):
                    print(f"[TTS] enqueue synth: {len(txt)} chars")
                generator = self.pipeline(txt, voice=self.voice)
                chunks = []
                for _, _, audio_chunk in generator:
                    chunks.append(audio_chunk)
                if chunks:
                    audio = torch.cat(chunks).cpu().numpy()
                    self.audio_queue.put(audio)
            except Exception as e:
                print(f"[TTS] Synthesis error: {e}")
                # Push a tiny silence to avoid stalling playback side
                self.audio_queue.put(np.zeros(1, dtype=np.float32))

    def speak_chunk(self, text: str, display=None) -> None:
        """Queue a text chunk for synthesis & playback (FIFO)."""
        txt = (text or "").strip()
        if not txt:
            return
        self.text_queue.put(txt)

    def speak_segment(self, seq: int, text: str, display=None) -> None:
        """Compatibility wrapper: segment id ignored; order is FIFO."""
        self.speak_chunk(text, display)

    def begin_session(self) -> None:
        """Flush any previous-turn items; next segments will start fresh."""
        try:
            with self.text_queue.mutex:
                self.text_queue.queue.clear()
            with self.audio_queue.mutex:
                self.audio_queue.queue.clear()
        except Exception:
            pass
        self.speaking = False

    def is_speaking(self) -> bool:
        """Check if TTS is currently speaking."""
        return self.speaking or not self.audio_queue.empty() or not self.text_queue.empty()

    def stop_speaking(self) -> None:
        """Stop current TTS playback."""
        try:
            with self.text_queue.mutex:
                self.text_queue.queue.clear()
            with self.audio_queue.mutex:
                self.audio_queue.queue.clear()
        except Exception:
            pass
        try:
            self.stream.stop()
            self.stream.start()
        except Exception:
            pass

    def close(self):
        try:
            self.stream.stop()
            self.stream.close()
        except Exception:
            pass

# =============================================================================
# Split Terminal Display
# =============================================================================
class SplitTerminalDisplay:
    def __init__(self):
        self.terminal_width = shutil.get_terminal_size().columns
        self.llm_width = self.terminal_width // 2 - 2
        self.tts_width = self.terminal_width // 2 - 2
        self.llm_buffer = []
        self.tts_buffer = []
        self.current_llm_line = ""
        self.current_tts_line = ""
        
    def clear_screen(self):
        os.system('cls' if os.name == 'nt' else 'clear')
        
    def print_header(self):
        llm_header = "LLM Stream".center(self.llm_width)
        tts_header = "TTS Status".center(self.tts_width)
        separator = "│"
        print(f"{llm_header} {separator} {tts_header}")
        print("─" * self.llm_width + "┼" + "─" * self.tts_width)
        
    def add_llm_text(self, text: str):
        """Add text to LLM stream (left side)"""
        self.current_llm_line += text
        # Check if we need to wrap to new line
        if len(self.current_llm_line) >= self.llm_width:
            self.llm_buffer.append(self.current_llm_line[:self.llm_width])
            self.current_llm_line = self.current_llm_line[self.llm_width:]
            
    def add_tts_text(self, text: str):
        """Add text to TTS status (right side)"""
        self.tts_buffer.append(text)
        # Keep only last few lines to avoid overflow
        if len(self.tts_buffer) > 8:
            self.tts_buffer = self.tts_buffer[-8:]
            
    def refresh_display(self, force=False):
        """Refresh the split terminal display"""
        # Only refresh every few characters to reduce flickering
        if not force and len(self.current_llm_line) < 20:
            return
            
        self.clear_screen()
        self.print_header()
        
        # Calculate how many lines we can show
        max_lines = shutil.get_terminal_size().lines - 15  # Leave more space for input
        
        # Prepare LLM lines
        llm_lines = self.llm_buffer.copy()
        if self.current_llm_line:
            llm_lines.append(self.current_llm_line)
            
        # Prepare TTS lines
        tts_lines = self.tts_buffer.copy()
        
        # Pad shorter side
        max_llm_lines = len(llm_lines)
        max_tts_lines = len(tts_lines)
        max_display_lines = min(max(max_llm_lines, max_tts_lines), max_lines)
        
        for i in range(max_display_lines):
            llm_content = llm_lines[i] if i < len(llm_lines) else ""
            tts_content = tts_lines[i] if i < len(tts_lines) else ""
            
            # Pad and format
            llm_padded = llm_content.ljust(self.llm_width)
            tts_padded = tts_content.ljust(self.tts_width)
            
            print(f"{llm_padded} │ {tts_padded}")
            
    def clear_buffers(self):
        """Clear both buffers"""
        self.llm_buffer = []
        self.tts_buffer = []
        self.current_llm_line = ""
        self.current_tts_line = ""

# =============================================================================
# Console interactive loop
# =============================================================================


def interactive_loop(llm: StreamingLLMClient, tts: StreamingKokoroTTS, tts_enabled: bool) -> None:
    print(f"--- Streaming LLM+TTS Interactive ({llm.model}) ---")
    if any(m["role"] == "system" for m in llm.history):
        sys_msg = next(m for m in llm.history if m["role"] == "system")
        print(f"[system] {sys_msg['content']}")
    print("Commands: /exit /quit /clear /voice <id> /mute /unmute /system <text> /stop /segments_inline on|off /segments_summary on|off /streamtext on|off /segments_mode newline|punct|both /segments_punct <chars> /segments_rmbrackets on|off /segments_rmasters on|off")
    print(f"TTS Speaking: {'ON' if CONFIG['TTS']['PLAYBACK_ENABLED'] else 'OFF'}")

    def tts_callback(seg_id: int, text_chunk: str, new_token: str, full_response: List[str]) -> None:
        """Callback for streaming LLM to trigger TTS on natural break points."""
        if not tts_enabled:
            return
        # The text_chunk is already a complete sentence/paragraph from smart chunking
        if text_chunk and text_chunk.strip():
            tts.speak_segment(seg_id, text_chunk, None)

    while True:
        try:
            user_in = input("\n> You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not user_in:
            continue

        # Commands
        low = user_in.lower()
        if low in ("/exit", "/quit", "exit", "quit"):
            print("Goodbye!")
            break
        if low == "/clear":
            llm.clear_history()
            print("[history cleared]")
            continue
        if low.startswith("/voice "):
            new_voice = user_in.split(" ", 1)[1].strip()
            tts.set_voice(new_voice)
            print(f"[TTS] Voice set to: {new_voice}")
            continue
        if low == "/mute":
            tts_enabled = False
            print("[TTS] Muted")
            continue
        if low == "/unmute":
            tts_enabled = True
            print("[TTS] Unmuted")
            continue
        if low == "/stop":
            tts.stop_speaking()
            print("[TTS] Stopped")
            continue
        if low.startswith("/system "):
            new_sys = user_in.split(" ", 1)[1].strip()
            llm.set_system(new_sys or None)
            print("[LLM] System prompt updated")
            continue

        if low.startswith("/segments_inline "):
            val = user_in.split(" ", 1)[1].strip().lower() in ("on", "true", "1", "yes")
            CONFIG["SEGMENTS"]["PRINT_INLINE_SEGMENTS"] = val
            print(f"[SEGMENTS] Inline segments = {'ON' if val else 'OFF'}")
            continue

        if low.startswith("/segments_summary "):
            val = user_in.split(" ", 1)[1].strip().lower() in ("on", "true", "1", "yes")
            CONFIG["SEGMENTS"]["PRINT_SEGMENT_SUMMARY"] = val
            print(f"[SEGMENTS] Summary list = {'ON' if val else 'OFF'}")
            continue

        if low.startswith("/streamtext "):
            val = user_in.split(" ", 1)[1].strip().lower() in ("on", "true", "1", "yes")
            CONFIG["SEGMENTS"]["PRINT_STREAM_TEXT"] = val
            print(f"[STREAM] Raw stream text = {'ON' if val else 'OFF'}")
            continue

        if low.startswith("/segments_mode "):
            mode = user_in.split(" ", 1)[1].strip().lower()
            if mode not in ("newline", "punct", "both"):
                print("[SEGMENTS] Invalid mode. Use: newline | punct | both")
            else:
                CONFIG["SEGMENTS"]["SEGMENT_MODE"] = mode
                print(f"[SEGMENTS] Mode = {mode}")
            continue

        if low.startswith("/segments_punct "):
            chars = user_in.split(" ", 1)[1]
            CONFIG["SEGMENTS"]["SEGMENT_PUNCTUATION"] = chars
            print(f"[SEGMENTS] Punctuation boundaries = {repr(chars)}")
            continue

        if low.startswith("/segments_rmbrackets "):
            val = user_in.split(" ", 1)[1].strip().lower() in ("on", "true", "1", "yes")
            CONFIG["SEGMENTS"]["REMOVE_BRACKETS"] = val
            print(f"[SEGMENTS] Remove bracketed asides = {'ON' if val else 'OFF'}")
            continue
        if low.startswith("/segments_rmasters "):
            val = user_in.split(" ", 1)[1].strip().lower() in ("on", "true", "1", "yes")
            CONFIG["SEGMENTS"]["REMOVE_ASTERISKS"] = val
            print(f"[SEGMENTS] Remove markdown asterisks = {'ON' if val else 'OFF'}")
            continue

        # Start a fresh TTS session before next turn
        tts.begin_session()
        # LLM → TTS (streaming)
        answer = llm.stream_ask(user_in, tts_callback, None)
        # Wait for any remaining TTS to finish
        while tts.is_speaking():
            time.sleep(0.1)

# =============================================================================
# GUI implementation (optional)
# =============================================================================
class StreamingLLMWorker:
    def __init__(self, llm: StreamingLLMClient, tts: StreamingKokoroTTS, user_text: str) -> None:
        self.llm = llm
        self.tts = tts
        self.user_text = user_text
        self.reply: str = ""
        self.elapsed: float = 0.0
        self.is_generating = False

    def run(self) -> None:
        self.is_generating = True
        start_time = time.time()

        def tts_callback(seg_id: int, text_chunk: str, new_token: str, full_response: List[str]) -> None:
            """Callback for streaming LLM to trigger TTS on natural break points."""
            if text_chunk and text_chunk.strip():
                self.tts.speak_segment(seg_id, text_chunk, None)  # No display in GUI mode for now

        try:
            self.tts.begin_session()
            self.reply = self.llm.stream_ask(self.user_text, tts_callback)
            self.elapsed = time.time() - start_time
        except Exception as e:
            self.reply = f"Error: {str(e)}"
            self.elapsed = 0.0
        finally:
            self.is_generating = False


class StreamingChatBotGUI:
    """Light wrapper that builds and runs the PySide6 GUI when enabled."""
    def __init__(self, llm: StreamingLLMClient, tts: StreamingKokoroTTS) -> None:
        # Lazy import so console users don't need PySide6 installed
        from PySide6.QtCore import QThread, QObject, Signal, QTimer
        from PySide6.QtGui import QTextCursor
        from PySide6.QtWidgets import (
            QApplication, QWidget, QVBoxLayout, QHBoxLayout, QTextEdit,
            QLineEdit, QPushButton, QLabel, QCheckBox, QSizePolicy
        )
        import markdown

        self.QApplication = QApplication
        self.QThread = QThread
        self.QObject = QObject
        self.Signal = Signal
        self.QTextCursor = QTextCursor
        self.QWidget = QWidget
        self.QVBoxLayout = QVBoxLayout
        self.QHBoxLayout = QHBoxLayout
        self.QTextEdit = QTextEdit
        self.QLineEdit = QLineEdit
        self.QPushButton = QPushButton
        self.QLabel = QLabel
        self.QCheckBox = QCheckBox
        self.QSizePolicy = QSizePolicy
        self.QTimer = QTimer
        self.markdown = markdown

        self.llm = llm
        self.tts = tts
        self.tts_enabled = CONFIG["GUI"]["SPEAK_DEFAULT"]
        self.current_response = ""

        # Build UI
        self.app = self.QApplication(sys.argv)
        self.win = self.QWidget()
        self.win.setWindowTitle(CONFIG["GUI"]["WINDOW_TITLE"])
        self.win.resize(CONFIG["GUI"]["WINDOW_WIDTH"], CONFIG["GUI"]["WINDOW_HEIGHT"])

        # Status bar
        status_layout = self.QHBoxLayout()
        self.status_label = self.QLabel("Ready")
        self.status_label.setStyleSheet("color: green; font-weight: bold;")
        status_layout.addWidget(self.status_label)
        status_layout.addStretch(1)
        
        # Voice controls
        status_layout.addWidget(self.QLabel("Voice:"))
        self.voice_box = self.QLineEdit(CONFIG["TTS"]["VOICE"])
        status_layout.addWidget(self.voice_box)
        self.chk_speak = self.QCheckBox("Speak replies")
        self.chk_speak.setChecked(self.tts_enabled)
        status_layout.addWidget(self.chk_speak)
        self.btn_clear = self.QPushButton("Clear")
        status_layout.addWidget(self.btn_clear)
        self.btn_stop = self.QPushButton("Stop TTS")
        status_layout.addWidget(self.btn_stop)

        self.chat = self.QTextEdit()
        self.chat.setReadOnly(True)
        self.chat.setLineWrapMode(self.QTextEdit.WidgetWidth)
        self.chat.setSizePolicy(self.QSizePolicy.Expanding, self.QSizePolicy.Expanding)

        bottom = self.QHBoxLayout()
        self.input = self.QLineEdit()
        self.input.setPlaceholderText("Type a message and press Enter…")
        self.btn_send = self.QPushButton("Send")
        bottom.addWidget(self.input)
        bottom.addWidget(self.btn_send)

        root = self.QVBoxLayout()
        root.addLayout(status_layout)
        root.addWidget(self.chat)
        root.addLayout(bottom)
        self.win.setLayout(root)

        # Signals
        self.btn_clear.clicked.connect(self.clear_chat)
        self.btn_stop.clicked.connect(self.stop_tts)
        self.btn_send.clicked.connect(self.handle_send)
        self.input.returnPressed.connect(self.handle_send)
        self.chk_speak.stateChanged.connect(self._on_speak_toggle)

        # Status update timer
        self.status_timer = self.QTimer()
        self.status_timer.timeout.connect(self.update_status)
        self.status_timer.start(100)  # Update every 100ms

        self._append_plain("Connected. Ask me anything.")

    def update_status(self) -> None:
        """Update status bar with current state."""
        status_parts = []
        
        if hasattr(self, 'worker') and self.worker.is_generating:
            status_parts.append("⚡ Generating")
        
        if self.tts.is_speaking():
            status_parts.append("🔊 Speaking")
        
        if not status_parts:
            status_parts.append("Ready")
        
        status_text = " | ".join(status_parts)
        self.status_label.setText(status_text)
        
        # Update colors
        if "Generating" in status_text:
            self.status_label.setStyleSheet("color: blue; font-weight: bold;")
        elif "Speaking" in status_text:
            self.status_label.setStyleSheet("color: orange; font-weight: bold;")
        else:
            self.status_label.setStyleSheet("color: green; font-weight: bold;")

    def _append_plain(self, text: str) -> None:
        self.chat.moveCursor(self.QTextCursor.End)
        self.chat.insertPlainText(text + "\n")
        self.chat.moveCursor(self.QTextCursor.End)

    def _append_user(self, text: str) -> None:
        self.chat.append(f"<b>User:</b> {text}")

    def _append_assistant_placeholder(self) -> None:
        self.chat.append("<br><b>Assistant:</b> <i>...thinking...</i>")

    def _replace_last_line(self, text: str, elapsed: float) -> None:
        cursor = self.chat.textCursor()
        cursor.movePosition(self.QTextCursor.End)

        if cursor.block().length() == 1:
            cursor.movePosition(self.QTextCursor.Up)

        cursor.select(self.QTextCursor.BlockUnderCursor)
        html = self.markdown.markdown(text)
        cursor.insertHtml(
            f"<br><br><b>Assistant:</b>{html}<i><small>⏱ {elapsed:.2f} seconds</small></i><br><br>"
        )
        
        self.chat.ensureCursorVisible()

    def _on_speak_toggle(self, state: int) -> None:
        self.tts_enabled = bool(state)

    def clear_chat(self) -> None:
        self.llm.clear_history()
        self.chat.clear()
        self._append_plain("History cleared.")

    def stop_tts(self) -> None:
        self.tts.stop_speaking()
        self._append_plain("[TTS] Stopped speaking")

    def handle_send(self) -> None:
        user_text = self.input.text().strip()
        if not user_text:
            return
        self.input.clear()
        self._append_user(user_text)
        self._append_assistant_placeholder()

        # Run LLM in a background QThread
        self.worker = StreamingLLMWorker(self.llm, self.tts, user_text)
        self.thread = self.QThread()

        def _work():
            self.worker.run()
        self.thread.run = _work  # type: ignore[attr-defined]

        def _done():
            reply = self.worker.reply or ""
            elapsed = self.worker.elapsed
            if reply.startswith("Error: "):
                self.chat.append(f"<b>Error:</b> {reply[7:]}")
            else:
                self._replace_last_line(reply, elapsed)
            self.thread.quit()
            self.thread.wait()

        self.thread.finished.connect(_done)
        self.thread.start()

    def run(self) -> int:
        self.win.show()
        return self.app.exec()

# =============================================================================
# Entrypoint
# =============================================================================

def main() -> None:
    options = dict(CONFIG["LLM"]["OPTIONS"]) if CONFIG["LLM"].get("OPTIONS") else {}

    # Determine GUI mode from config only
    gui_mode = CONFIG["GUI"]["ENABLE"]

    # Initialize engines
    llm = StreamingLLMClient(
        model=CONFIG["LLM"]["MODEL_NAME"],
        system=CONFIG["LLM"]["SYSTEM_PROMPT"],
        options=options,
    )
    tts = StreamingKokoroTTS(
        lang_code=CONFIG["TTS"]["LANG_CODE"],
        voice=CONFIG["TTS"]["VOICE"],
        sample_rate=CONFIG["TTS"]["SAMPLE_RATE"],
    )

    if gui_mode:
        try:
            app = StreamingChatBotGUI(llm, tts)
        except Exception as e:
            print(f"[GUI Error] {e}\nFalling back to console mode.")
            gui_mode = False
        else:
            raise SystemExit(app.run())

    # Console mode
    tts_enabled = bool(CONFIG["TTS"].get("START_ENABLED", True))
    interactive_loop(llm, tts, tts_enabled)


if __name__ == "__main__":
    main()
