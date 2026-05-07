"""LM Studio assistant with Kokoro TTS.

Author: Jonathan Jenkins
Date: 2025-06-20

Purpose:
    A standalone Python GUI that sends user input to LM Studio's local LLM 
    server via HTTP and returns responses in a conversational format. Replies 
    are also spoken aloud using Kokoro TTS.

How to use:
    Edit the play-button settings below, make sure LM Studio is running, then
    press the IDE play button.

Requirements:
    - LM Studio running locally with a model loaded (port 1234)
    - Python 3.10 or 3.11
    - Packages: requests, PySide6, kokoro, sounddevice, scipy, markdown
"""

import sys
from pathlib import Path

import requests
import sounddevice as sd
import numpy as np
from scipy.io.wavfile import write
from PySide6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QTextEdit,
    QLineEdit, QPushButton, QLabel
)
from kokoro import KPipeline
import markdown


# Play-button settings
WINDOW_TITLE = "LM Studio Chatbot"
WINDOW_SIZE = (500, 600)
KOKORO_LANG_CODE = "a"
API_URL = "http://localhost:1234/v1/chat/completions"
LM_STUDIO_MODELS_DIR = Path.home() / ".lmstudio" / "models"
LM_STUDIO_MODEL_FILE = (
    LM_STUDIO_MODELS_DIR
    / "lmstudio-community"
    / "Llama-3.2-3B-Instruct-GGUF"
    / "Llama-3.2-3B-Instruct-Q4_K_M.gguf"
)

# LM Studio's server must have a model loaded. This field asks LM Studio to use
# the downloaded model file above. If your LM Studio server rejects path-style
# model ids, set SEND_MODEL_IN_PAYLOAD = False and load the model in LM Studio.
SEND_MODEL_IN_PAYLOAD = True
LM_STUDIO_MODEL = str(LM_STUDIO_MODEL_FILE)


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

        # Layout
        layout = QVBoxLayout()
        layout.addWidget(QLabel("Chat with your local LLM:"))
        layout.addWidget(self.chat_history)
        layout.addWidget(self.input_box)
        layout.addWidget(self.send_button)
        self.setLayout(layout)

        # Initialize Kokoro TTS pipeline
        self.pipeline = KPipeline(lang_code=KOKORO_LANG_CODE)  # English voice

        # LM Studio API settings
        self.api_url = API_URL
        self.headers = {"Content-Type": "application/json"}
        if SEND_MODEL_IN_PAYLOAD and not LM_STUDIO_MODEL_FILE.exists():
            self.chat_history.append(f"<b>Warning:</b> Model file not found: {LM_STUDIO_MODEL_FILE}")
        self.system_prompt = {
            "role": "system",
            "content": (
                "You are a TTS engine. Format responses for natural spoken output:\n"
                "- No asterisks or markdown\n"
                "- No emoji\n"
                "- Write like you're talking, like a real person\n"
                "- Keep it shorter unless asked to elaborate\n"
                "- Avoid lists and excessive structure unless the user asks"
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

        try:
            assistant_reply = self.query_llm(self.conversation)
            if assistant_reply:
                html = markdown.markdown(assistant_reply)
                self.chat_history.append(f"<b>Assistant:</b><br>{html}")
                self.conversation.append({"role": "assistant", "content": assistant_reply})
                self.speak_text(assistant_reply)
        except Exception as e:
            self.chat_history.append(f"<b>Error:</b> {e}")

    def query_llm(self, messages):
        payload = {
            "messages": messages,
            "temperature": 0.7,
            "max_tokens": 500
        }
        if SEND_MODEL_IN_PAYLOAD and LM_STUDIO_MODEL:
            payload["model"] = LM_STUDIO_MODEL
        res = requests.post(self.api_url, json=payload, headers=self.headers)
        res.raise_for_status()
        data = res.json()
        return data['choices'][0]['message']['content']

    def speak_text(self, text, voice="af_heart"):
        try:
            results = list(self.pipeline(text, voice=voice))
            audio = np.concatenate([r.audio for r in results])
            sd.play(audio, 24000)
        except Exception as e:
            print("TTS Error:", e)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    chatbot = ChatBotApp()
    chatbot.show()
    sys.exit(app.exec())
