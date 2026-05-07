#!/usr/bin/env python3
"""
kokoro_ollama_unified.py — Unified Ollama + Kokoro TTS with GUI and Console modes

Features:
- Uses the ollama Python library (no manual HTTP)
- Class-based architecture: LLMClient, KokoroTTS, LLMWorker, ChatBotGUI
- GUI can be enabled/disabled via CONFIG or CLI flags
- Console interactive mode when GUI is disabled
- Markdown rendering in GUI mode
- Comprehensive configuration options
- Real-time streaming in console mode
- Voice switching and TTS controls

Prereqs:
  pip install ollama kokoro sounddevice numpy
  (for GUI) pip install PySide6 markdown

Examples:
  # Console mode
  python kokoro_ollama_unified.py
  python kokoro_ollama_unified.py -p "Explain local LLM pros and cons"

  # GUI mode
  python kokoro_ollama_unified.py --gui
"""

from __future__ import annotations

# =============================================================================
# CONFIGURATION
# =============================================================================
CONFIG = {
    # --- Mode ---
    "ENABLE_GUI": False,                # Set True to start the PySide6 GUI; False = console CLI

    # --- LLM ---
    "MODEL_NAME": "gemma3:12b",
    "SYSTEM_PROMPT": ("You are a helpful assistant. Reply conversationally and clearly. "
                      "Keep it short unless asked to elaborate. Avoid emojis and markdown."),
    "STREAM": True,                    # stream tokens to console while generating (console mode)
    "OPTIONS": {                       # common Ollama options; set to {} to use defaults
        # "temperature": 0.6,
        # "top_p": 0.9,
        # "top_k": 40,
        # "repeat_penalty": 1.1,
        # "seed": 1234,
    },

    # --- TTS ---
    "TTS_LANG_CODE": "a",              # Use 'en' for English or 'a' if your Kokoro pack expects it
    "TTS_VOICE": "af_heart",           # Default voice for Kokoro
    "TTS_SAMPLE_RATE": 24000,          # Kokoro returns 24k samples; keep this unless you know otherwise
    "TTS_DEVICE": None,                # sounddevice playback device index or None for default
    "TTS_ENABLED": True,               # runtime toggle for console mode (/mute, /unmute)

    # --- GUI (only used if ENABLE_GUI or --gui)
    "WINDOW_TITLE": "Ollama + Kokoro Chat",
    "WINDOW_WIDTH": 600,
    "WINDOW_HEIGHT": 720,
    "GUI_SPEAK_DEFAULT": True,         # initial state of "Speak replies" checkbox

    # --- General ---
    "PRINT_TELEMETRY": True,
}

# =============================================================================
# Imports
# =============================================================================
import argparse
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np
import ollama
import sounddevice as sd
from kokoro import KPipeline
import torch

# Lazy GUI imports (done inside ChatBotGUI) to avoid requiring PySide6 in console mode

# =============================================================================
# LLM Client (Ollama)
# =============================================================================
class LLMClient:
    def __init__(
        self,
        model: str,
        system: Optional[str] = None,
        stream: bool = True,
        options: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.model = model
        self.stream = stream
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

    def ask(self, prompt: str) -> str:
        """Send prompt with history; print streaming output (console); return full assistant answer."""
        messages = list(self.history) + [{"role": "user", "content": prompt}]

        if self.stream:
            print(f"\n<{self.model}>: ", end="", flush=True)
            full: List[str] = []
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
                    if piece:
                        full.append(piece)
                        print(piece, end="", flush=True)
                dt = time.perf_counter() - t0
                print()
                if CONFIG["PRINT_TELEMETRY"]:
                    print(f"[LLM] Generated in {dt:.2f}s, {len(''.join(full))} chars")
            except KeyboardInterrupt:
                print("\n[LLM] Interrupted.")
            answer = "".join(full)
        else:
            t0 = time.perf_counter()
            resp = self.client.chat(
                model=self.model,
                messages=messages,
                stream=False,
                options=self.options or None,
            )
            answer = resp.get("message", {}).get("content", "")
            dt = time.perf_counter() - t0
            print(f"\n<{self.model}>: {answer}\n")
            if CONFIG["PRINT_TELEMETRY"]:
                print(f"[LLM] Generated in {dt:.2f}s, {len(answer)} chars")

        self.history.append({"role": "user", "content": prompt})
        self.history.append({"role": "assistant", "content": answer})
        return answer

# =============================================================================
# TTS Client (Kokoro)
# =============================================================================
class KokoroTTS:
    def __init__(
        self,
        lang_code: str,
        voice: str,
        sample_rate: int = 24000,
        device: Optional[int] = None,
    ) -> None:
        self.lang_code = lang_code
        self.voice = voice
        self.sample_rate = sample_rate
        self.device = device
        
        # Device selection logic from original kokoro_ollama.py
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
        if CONFIG["PRINT_TELEMETRY"]:
            print(f"[TTS] Kokoro pipeline ready in {dt:.2f}s (lang={self.lang_code}, voice={self.voice})")

    def set_voice(self, voice: str) -> None:
        self.voice = voice

    def speak(self, text: str) -> None:
        if not text.strip():
            return
        try:
            t0 = time.perf_counter()
            generator = self.pipeline(text, voice=self.voice)
            audio_chunks = []
            for _, _, audio_chunk in generator:
                audio_chunks.append(audio_chunk)
            audio = torch.cat(audio_chunks).cpu().numpy()
            dt = time.perf_counter() - t0
            if CONFIG["PRINT_TELEMETRY"]:
                print(f"[TTS] Synth in {dt:.2f}s, {len(audio)} samples")
            sd.default.device = self.device
            sd.play(audio, samplerate=self.sample_rate)
            sd.wait()
        except Exception as e:
            print(f"[TTS] Error during synthesis/playback: {e}")

# =============================================================================
# Console interactive loop
# =============================================================================

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Unified Demo: Ollama LLM → Kokoro TTS (GUI optional).")
    p.add_argument("-p", "--prompt", default="", help="Single-shot prompt (omit to enter interactive mode).")
    p.add_argument("-m", "--model", default=CONFIG["MODEL_NAME"], help="Ollama model (e.g., gemma3:12b).")
    p.add_argument("--system", default=CONFIG["SYSTEM_PROMPT"], help="System prompt.")
    p.add_argument("--no-stream", action="store_true", help="Disable streaming print from LLM in console mode.")

    # Generation options
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--repeat-penalty", type=float, default=None)
    p.add_argument("--seed", type=int, default=None)

    # TTS
    p.add_argument("--tts-lang", default=CONFIG["TTS_LANG_CODE"], help="Kokoro language code (e.g., en).")
    p.add_argument("--tts-voice", default=CONFIG["TTS_VOICE"], help="Kokoro voice id (e.g., af_heart).")
    p.add_argument("--tts-rate", type=int, default=CONFIG["TTS_SAMPLE_RATE"], help="Playback sample rate.")
    p.add_argument("--mute", action="store_true", help="Start with TTS muted in console mode.")

    # GUI toggle (overrides CONFIG)
    p.add_argument("--gui", action="store_true", help="Force GUI mode on.")
    p.add_argument("--no-gui", action="store_true", help="Force GUI mode off.")
    return p


def collect_options(args: argparse.Namespace) -> Dict[str, Any]:
    opts: Dict[str, Any] = dict(CONFIG["OPTIONS"]) if CONFIG["OPTIONS"] else {}
    if args.temperature is not None:
        opts["temperature"] = args.temperature
    if args.top_p is not None:
        opts["top_p"] = args.top_p
    if args.top_k is not None:
        opts["top_k"] = args.top_k
    if args.repeat_penalty is not None:
        opts["repeat_penalty"] = args.repeat_penalty
    if args.seed is not None:
        opts["seed"] = args.seed
    return opts


def interactive_loop(llm: LLMClient, tts: KokoroTTS, tts_enabled: bool) -> None:
    print(f"--- LLM+TTS Interactive ({llm.model}) ---")
    if any(m["role"] == "system" for m in llm.history):
        sys_msg = next(m for m in llm.history if m["role"] == "system")
        print(f"[system] {sys_msg['content']}")
    print("Commands: /exit /quit /clear /voice <id> /mute /unmute /system <text>")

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
            print(f"[TTS] Voice set to '{new_voice}'")
            continue
        if low == "/mute":
            tts_enabled = False
            print("[TTS] Muted")
            continue
        if low == "/unmute":
            tts_enabled = True
            print("[TTS] Unmuted")
            continue
        if low.startswith("/system "):
            new_sys = user_in.split(" ", 1)[1].strip()
            llm.set_system(new_sys or None)
            print(f"[LLM] System prompt set.")
            continue

        # LLM → TTS
        answer = llm.ask(user_in)
        if CONFIG["TTS_ENABLED"] and tts_enabled:
            try:
                tts.speak(answer)
            except Exception as e:
                print(f"[TTS] Error during synthesis/playback: {e}")

# =============================================================================
# GUI implementation (optional)
# =============================================================================
class LLMWorker:
    def __init__(self, llm: LLMClient, user_text: str) -> None:
        self.llm = llm
        self.user_text = user_text
        self.reply: Optional[str] = None
        self.elapsed: float = 0.0

    def run(self) -> None:
        try:
            start_time = time.time()
            self.reply = self.llm.ask(self.user_text)
            self.elapsed = time.time() - start_time
        except Exception as e:
            self.reply = f"Error: {str(e)}"
            self.elapsed = 0.0




class ChatBotGUI:
    """Light wrapper that builds and runs the PySide6 GUI when enabled."""
    def __init__(self, llm: LLMClient, tts: KokoroTTS) -> None:
        # Lazy import so console users don't need PySide6 installed
        from PySide6.QtCore import QThread, QObject, Signal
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
        self.markdown = markdown

        self.llm = llm
        self.tts = tts
        self.tts_enabled = CONFIG["GUI_SPEAK_DEFAULT"]

        # Build UI
        self.app = self.QApplication(sys.argv)
        self.win = self.QWidget()
        self.win.setWindowTitle(CONFIG["WINDOW_TITLE"])
        self.win.resize(CONFIG["WINDOW_WIDTH"], CONFIG["WINDOW_HEIGHT"])

        top = self.QHBoxLayout()
        top.addWidget(self.QLabel(f"Model: {self.llm.model}"))
        top.addStretch(1)
        top.addWidget(self.QLabel("Voice:"))
        self.voice_box = self.QLineEdit(CONFIG["TTS_VOICE"])
        top.addWidget(self.voice_box)
        self.chk_speak = self.QCheckBox("Speak replies")
        self.chk_speak.setChecked(self.tts_enabled)
        top.addWidget(self.chk_speak)
        self.btn_clear = self.QPushButton("Clear")
        top.addWidget(self.btn_clear)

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
        root.addLayout(top)
        root.addWidget(self.chat)
        root.addLayout(bottom)
        self.win.setLayout(root)

        # Signals
        self.btn_clear.clicked.connect(self.clear_chat)
        self.btn_send.clicked.connect(self.handle_send)
        self.input.returnPressed.connect(self.handle_send)
        self.chk_speak.stateChanged.connect(self._on_speak_toggle)

        self._append_plain("Connected. Ask me anything.")

    # ---- UI helpers ----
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

        # The 'append' method can leave the cursor on a new, empty line.
        # We check if the current block is empty and move up if it is.
        if cursor.block().length() == 1: # An empty block has a length of 1 (\n)
            cursor.movePosition(self.QTextCursor.Up)

        # Select the placeholder line and replace it with the final response.
        cursor.select(self.QTextCursor.BlockUnderCursor)
        html = self.markdown.markdown(text)
        cursor.insertHtml(
            f"<br><br><b>Assistant:</b>{html}<i><small>⏱ {elapsed:.2f} seconds</small></i><br><br>"
        )
        
        # Ensure the chat view scrolls down to the new message.
        self.chat.ensureCursorVisible()

    # ---- Actions ----
    def _on_speak_toggle(self, state: int) -> None:
        self.tts_enabled = bool(state)

    def clear_chat(self) -> None:
        self.llm.clear_history()
        self.chat.clear()
        self._append_plain("History cleared.")

    def handle_send(self) -> None:
        user_text = self.input.text().strip()
        if not user_text:
            return
        self.input.clear()
        self._append_user(user_text)
        self._append_assistant_placeholder()

        # Run LLM in a background QThread
        self.worker = LLMWorker(self.llm, user_text)
        self.thread = self.QThread()

        def _work():
            self.worker.run()
        self.thread.run = _work  # type: ignore[attr-defined]

        def _done():
            reply = self.worker.reply or ""
            elapsed = self.worker.elapsed
            if reply.startswith("Error: "):
                self.handle_error(reply[7:])  # Remove "Error: " prefix
            else:
                self.handle_response(reply, elapsed)
            self.thread.quit()
            self.thread.wait()

        self.thread.finished.connect(_done)
        self.thread.start()

    def handle_response(self, reply: str, elapsed: float) -> None:
        self._replace_last_line(reply, elapsed)
        if self.chk_speak.isChecked() and self.tts_enabled:
            self.tts.set_voice(self.voice_box.text().strip() or CONFIG["TTS_VOICE"]) 
            try:
                self.tts.speak(reply)
            except Exception as e:
                self._append_plain(f"[TTS Error] {e}")
        self.thread.quit()
        self.thread.wait()

    def handle_error(self, error_message: str) -> None:
        self.chat.append(f"<b>Error:</b> {error_message}")
        self.thread.quit()
        self.thread.wait()

    def run(self) -> int:
        self.win.show()
        return self.app.exec()

# =============================================================================
# Entrypoint
# =============================================================================

def main() -> None:
    args = build_arg_parser().parse_args()
    options = collect_options(args)

    # Determine GUI mode
    gui_mode = CONFIG["ENABLE_GUI"]
    if args.gui:
        gui_mode = True
    if args.no_gui:
        gui_mode = False

    # Initialize engines
    llm = LLMClient(
        model=args.model,
        system=args.system,
        stream=not args.no_stream,
        options=options,
    )
    tts = KokoroTTS(
        lang_code=args.tts_lang,
        voice=args.tts_voice,
        sample_rate=args.tts_rate,
    )

    if gui_mode:
        try:
            app = ChatBotGUI(llm, tts)
        except Exception as e:
            print(f"[GUI Error] {e}\nFalling back to console mode.")
            gui_mode = False
        else:
            raise SystemExit(app.run())

    # Console mode
    tts_enabled = not args.mute
    if args.prompt:
        print(f"> You: {args.prompt}\n")
        answer = llm.ask(args.prompt)
        if CONFIG["TTS_ENABLED"] and tts_enabled:
            try:
                tts.speak(answer)
            except Exception as e:
                print(f"[TTS] Error during synthesis/playback: {e}")
    else:
        interactive_loop(llm, tts, tts_enabled)


if __name__ == "__main__":
    main()
