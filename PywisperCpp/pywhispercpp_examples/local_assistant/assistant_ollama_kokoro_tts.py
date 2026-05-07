"""Ollama assistant with Kokoro TTS.

Author: Jonathan Jenkins
Date: 2025-06-20

Purpose:
    A standalone Python GUI that sends user input to Ollama's local LLM 
    server via HTTP and returns responses in a conversational format. Replies 
    are also spoken aloud using Kokoro TTS.

How to use:
    Edit the play-button settings below, make sure Ollama is running, then
    press the IDE play button.

Requirements:
    - Ollama running locally with a model loaded (port 11434)
    - Python 3.10 or 3.11
    - Packages: requests, PySide6, kokoro, sounddevice, scipy, markdown, beautifulsoup4
"""

import sys
import requests
import sounddevice as sd
import numpy as np
from scipy.io.wavfile import write
from PySide6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QTextEdit,
    QLineEdit, QPushButton, QLabel
)
from PySide6.QtGui import QTextCursor
from PySide6.QtCore import QThread, Signal, QObject
from kokoro import KPipeline
import markdown
import time


# Play-button settings
WINDOW_TITLE = "Ollama Chatbot"
WINDOW_SIZE = (500, 600)
KOKORO_LANG_CODE = "a"
API_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "gemma3:12b"


class LLMWorker(QObject):
    finished = Signal(str, float)
    error = Signal(str)

    def __init__(self, conversation, query_func):
        super().__init__()
        self.conversation = conversation
        self.query_func = query_func

    def run(self):
        try:
            start_time = time.time()
            reply = self.query_func(self.conversation)
            elapsed = time.time() - start_time
            self.finished.emit(reply, elapsed)
        except Exception as e:
            self.error.emit(str(e))

class ChatBotApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(WINDOW_TITLE)
        self.resize(*WINDOW_SIZE)

        # GUI Elements
        self.chat_history = QTextEdit()
        self.chat_history.setReadOnly(True)
        self.input_box = QLineEdit()
        self.send_button = QPushButton("Send")
        self.send_button.clicked.connect(self.handle_send)
        self.input_box.returnPressed.connect(self.handle_send)

        # Layout
        layout = QVBoxLayout()
        layout.addWidget(QLabel("Chat with your local LLM:"))
        layout.addWidget(self.chat_history)
        layout.addWidget(self.input_box)
        layout.addWidget(self.send_button)
        self.setLayout(layout)

        # Initialize Kokoro TTS pipeline
        self.pipeline = KPipeline(lang_code=KOKORO_LANG_CODE)  # English voice

        # Ollama API settings
        self.api_url = API_URL
        self.headers = {"Content-Type": "application/json"}
        self.system_prompt = {
            "role": "system",
            "content": (
                "You are a helpful assistant. Reply conversationally and clearly. "
                "Keep it short unless asked to elaborate. Avoid emojis and markdown."
            )
        }        
        self.conversation = [self.system_prompt]

    def handle_send(self):
        user_input = self.input_box.text().strip()
        if not user_input:
            return

        self.conversation.append({"role": "user", "content": user_input})
        self.chat_history.append(f"<b>User:</b> {user_input}")
        self.input_box.clear()
        self.chat_history.append("<br><b>Assistant:</b> <i>...thinking...</i>")

        QApplication.processEvents()

        self.worker = LLMWorker(self.conversation.copy(), self.query_llm)
        self.thread = QThread()
        self.worker.moveToThread(self.thread)
        self.worker.finished.connect(self.handle_response)
        self.worker.error.connect(self.handle_error)
        self.thread.started.connect(self.worker.run)
        self.thread.start()

    def handle_response(self, assistant_reply, elapsed):
        # FIX: This function now overwrites the "..." placeholder instead of appending.
        cursor = self.chat_history.textCursor()
        cursor.movePosition(QTextCursor.End)

        # The 'append' method can leave the cursor on a new, empty line.
        # We check if the current block is empty and move up if it is.
        if cursor.block().length() == 1: # An empty block has a length of 1 (\n)
            cursor.movePosition(QTextCursor.Up)

        # Select the placeholder line and replace it with the final response.
        cursor.select(QTextCursor.BlockUnderCursor)
        html = markdown.markdown(assistant_reply)
        cursor.insertHtml(
            f"<br><br><b>Assistant:</b>{html}<i><small>⏱ {elapsed:.2f} seconds</small></i><br><br>"
        )
        
        # Ensure the chat view scrolls down to the new message.
        self.chat_history.ensureCursorVisible()

        self.conversation.append({"role": "assistant", "content": assistant_reply})
        self.speak_text(assistant_reply)
        self.thread.quit()
        self.thread.wait()


    def handle_error(self, error_message):
        self.chat_history.append(f"<b>Error:</b> {error_message}")
        self.thread.quit()
        self.thread.wait()

    def query_llm(self, messages):
        payload = {
            "model": OLLAMA_MODEL,
            "messages": messages,
            "stream": False
        }
        res = requests.post(self.api_url, json=payload, headers=self.headers)
        res.raise_for_status()
        return res.json()["message"]["content"]

    def speak_text(self, text, voice="af_heart"):
        try:
            results = list(self.pipeline(text, voice=voice))
            if not results:
                print("TTS Error: No audio data returned from pipeline.")
                return
            audio = np.concatenate([r.audio for r in results])
            sd.play(audio, 24000)
        except Exception as e:
            print("TTS Error:", e)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    chatbot = ChatBotApp()
    chatbot.show()
    sys.exit(app.exec())
