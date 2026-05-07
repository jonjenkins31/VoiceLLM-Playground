#
# A command-line interface (CLI) application to interact with the 
# Gemma 3 12B model using Ollama's HTTP API.
#
# This script allows for interactive chat sessions directly from your terminal.
# It streams the model's response for a real-time, conversational feel.
#
# --- Prerequisites ---
# 1. Python 3.6+
# 2. Ollama installed and the server application running.
# 3. The 'gemma3:12b' model pulled via the command:
#    ollama pull gemma3:12b
# 4. The 'requests' Python library installed:
#    pip install requests
#
# --- Usage ---
#
#   python llm.py
#
import requests
import json

# Ollama API configuration
OLLAMA_URL = "http://localhost:11434"
MODEL_NAME = "gemma3:12b"

def chat(prompt):
    try:
        print(f"Sending prompt to '{MODEL_NAME}':")
        print(f"-> {prompt}\n")

        response = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": MODEL_NAME,
                "messages": [{"role": "user", "content": prompt}],
                "stream": True
            },
            timeout=60
        )
        response.raise_for_status()
        print("Gemma: ", end="", flush=True)
        for line in response.iter_lines(decode_unicode=True):
            if line:
                try:
                    part = json.loads(line)
                    content = part.get("message", {}).get("content", "")
                    print(content, end="", flush=True)
                except Exception as parse_err:
                    print(f"\n[Error parsing chunk]: {parse_err}")
        print()  # newline after full message
    except Exception as e:
        print(f"\nAn error occurred: {e}")
        print("Please ensure the Ollama application is running and the model is available.")

def main():
    print("🔮 Gemma 3 12B CLI (local via Ollama HTTP API)")
    print("Type 'exit' to quit.\n")
    while True:
        prompt = input("You: ").strip()
        if prompt.lower() == "exit":
            break
        if prompt:
            chat(prompt)

if __name__ == "__main__":
    main()
