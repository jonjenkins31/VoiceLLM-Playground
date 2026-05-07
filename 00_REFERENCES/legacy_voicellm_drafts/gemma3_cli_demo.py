#
# A command-line interface (CLI) application to interact with the 
# Gemma 3 12B model using Ollama.
#
# This script allows for both single-shot prompts and interactive chat
# sessions directly from your terminal. It streams the model's response
# for a real-time, conversational feel.
#
# --- Prerequisites ---
# 1. Python 3.6+
# 2. Ollama installed and the server application running.
# 3. The 'gemma3:12b' model pulled via the command:
#    ollama pull gemma3:12b
# 4. The 'ollama' Python library installed:
#    pip install ollama
#
# --- Usage ---
#
# For a single question:
#   python gemma3_cli_demo.py "Your prompt goes here"
#
# Example:
#   python gemma3_cli_demo.py "What are the main advantages of using a local LLM?"
#
# For an interactive chat session:
#   python gemma3_cli_demo.py
#

import ollama
import sys
import argparse

# --- Configuration ---
# The specific model we are demonstrating.
# Make sure you have pulled this model in Ollama.
MODEL_NAME = "gemma3:12b"

def run_chat_app(prompt: str):
    """
    Sends a user's prompt to the specified Ollama model and streams the
    response back to the console.

    Args:
        prompt: The user's input string to send to the model.
    """
    if not prompt:
        print("Error: No prompt provided. Please provide a message to send.")
        sys.exit(1)

    print(f"\n> You: {prompt}\n")
    print(f"<{MODEL_NAME}>: ", end="", flush=True)

    try:
        # The main interaction with the Ollama library.
        # 'stream=True' is essential for the live, character-by-character response.
        stream = ollama.chat(
            model=MODEL_NAME,
            messages=[{'role': 'user', 'content': prompt}],
            stream=True,
        )

        # Iterate through the stream of response chunks and print them.
        for chunk in stream:
            response_piece = chunk['message']['content']
            print(response_piece, end='', flush=True)
        
        # Print two newlines to separate the full response from the next prompt.
        print("\n")

    except Exception as e:
        # This block catches potential errors, such as the Ollama server
        # not running or the specified model being unavailable.
        print(f"\n\n[ERROR] An error occurred: {e}")
        print(f"Please ensure the Ollama application is running and you have pulled the model with:")
        print(f"ollama pull {MODEL_NAME}")
        sys.exit(1)

def main():
    """
    Parses command-line arguments and controls the application flow,
    allowing for either a single-shot prompt or an interactive mode.
    """
    parser = argparse.ArgumentParser(
        description=f"A simple CLI to chat with the Ollama model: '{MODEL_NAME}'."
    )
    # The 'prompt' argument is optional. If not provided, the app
    # will enter interactive mode.
    parser.add_argument(
        "prompt",
        type=str,
        nargs='?', 
        default="",
        help="The prompt to send to the language model."
    )
    args = parser.parse_args()

    # If a prompt is provided as a command-line argument, run it once.
    if args.prompt:
        run_chat_app(args.prompt)
    # Otherwise, start an interactive chat loop.
    else:
        print("--- Gemma 3 12B Interactive Chat ---")
        print("Enter your prompt below. Type 'exit' or press Ctrl+C to quit.")
        while True:
            try:
                user_input = input("\n> You: ")
                if user_input.lower().strip() == 'exit':
                    print("Exiting chat. Goodbye!")
                    break
                if user_input.strip():
                   run_chat_app(user_input.strip())
            except KeyboardInterrupt:
                print("\nExiting chat. Goodbye!")
                break

if __name__ == "__main__":
    main()