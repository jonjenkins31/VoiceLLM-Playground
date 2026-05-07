#!/usr/bin/env python3
"""
Ollama Chat CLI — with history, streaming toggle, model options, and JSONL logging.

Features
- Single-shot or interactive chat
- In-memory conversation history (per run)
- Optional system prompt
- Adjustable model/options: --model, --temperature, --top-p, --top-k, --repeat-penalty, --seed
- Streaming on/off: --no-stream
- JSONL logging of all turns: --log path/to/file.jsonl
- Startup checks with clear errors
- Friendly ctrl+c handling, /clear and /exit commands in interactive mode

Prereqs
- pip install ollama
- ollama running locally and model pulled (e.g., `ollama pull gemma3:12b`)

Examples
- Single-shot:
    python ollama_cli.py "What's the advantage of local LLMs?"
- Interactive:
    python ollama_cli.py
- With options:
    python ollama_cli.py -m gemma3:12b --temperature 0.6 --system "Be concise."
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional

import ollama

DEFAULT_MODEL = "gemma3:12b"

# ----------------------------
# Utilities
# ----------------------------
def iso_now() -> str:
    return datetime.utcnow().isoformat(timespec="seconds") + "Z"

def ensure_ollama_ready(model: str) -> None:
    """
    Basic readiness check: server reachable and model available (or at least server listing works).
    Raises RuntimeError with a helpful message if anything looks off.
    """
    try:
        _ = ollama.list()  # will raise if daemon is not reachable
    except Exception as e:
        raise RuntimeError(
            "Could not reach the Ollama server. Make sure the Ollama app/daemon is running."
        ) from e

    # Optional: try a lightweight model show to see if it's present
    # If it fails, just suggest pulling.
    try:
        ollama.show(model=model)
    except Exception:
        # Don't hard-fail; the chat call will still give a clearer message.
        pass

def write_jsonl(path: str, record: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

# ----------------------------
# Chat Engine
# ----------------------------
class ChatSession:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        system: Optional[str] = None,
        options: Optional[Dict[str, Any]] = None,
        log_path: Optional[str] = None,
        stream: bool = True,
    ) -> None:
        self.model = model
        self.system = system
        self.options = options or {}
        self.log_path = log_path
        self.stream = stream
        self.history: List[Dict[str, str]] = []
        if self.system:
            self.history.append({"role": "system", "content": self.system})

    def _log(self, kind: str, payload: Dict[str, Any]) -> None:
        if not self.log_path:
            return
        write_jsonl(
            self.log_path,
            {
                "ts": iso_now(),
                "type": kind,
                "model": self.model,
                "stream": self.stream,
                "options": self.options,
                **payload,
            },
        )

    def _build_messages(self, user_prompt: str) -> List[Dict[str, str]]:
        msgs = list(self.history)
        msgs.append({"role": "user", "content": user_prompt})
        return msgs

    def ask(self, user_prompt: str) -> str:
        """
        Send a prompt with current history; return the assistant's full text.
        Also handles streaming output to stdout if enabled.
        """
        messages = self._build_messages(user_prompt)
        self._log("user_turn", {"prompt": user_prompt, "messages_len": len(messages)})

        try:
            if self.stream:
                print(f"\n<{self.model}>: ", end="", flush=True)
                full: List[str] = []
                stream = ollama.chat(
                    model=self.model,
                    messages=messages,
                    stream=True,
                    options=self.options or None,
                )
                try:
                    for chunk in stream:
                        piece = chunk.get("message", {}).get("content", "")
                        if piece:
                            full.append(piece)
                            print(piece, end="", flush=True)
                except KeyboardInterrupt:
                    # Graceful stop of the generator; return what we got so far.
                    print("\n[Interrupted]")
                answer = "".join(full)
                print()  # newline after completion
            else:
                resp = ollama.chat(
                    model=self.model,
                    messages=messages,
                    stream=False,
                    options=self.options or None,
                )
                answer = resp.get("message", {}).get("content", "")
                print(f"\n<{self.model}>: {answer}\n")

        except Exception as e:
            msg = (
                f"\n[ERROR] {e}\n"
                f"Ensure the Ollama server is running and the model is available, e.g.:\n"
                f"  ollama pull {self.model}\n"
            )
            print(msg, file=sys.stderr)
            self._log("error", {"error": str(e)})
            return ""

        # Update history & logs
        self.history.append({"role": "user", "content": user_prompt})
        self.history.append({"role": "assistant", "content": answer})

        self._log("assistant_turn", {"response": answer, "messages_len": len(self.history)})
        return answer

# ----------------------------
# CLI Interface
# ----------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Chat with an Ollama model from your terminal (history, streaming, logging)."
    )
    p.add_argument("prompt", nargs="?", default="", help="Single-shot prompt. If omitted, enters interactive mode.")
    p.add_argument("-m", "--model", default=DEFAULT_MODEL, help=f"Model name (default: {DEFAULT_MODEL})")
    p.add_argument("--system", default=None, help="System prompt to steer behavior.")
    p.add_argument("--log", dest="log_path", default=None, help="Write JSONL logs to this path.")
    p.add_argument("--no-stream", action="store_true", help="Disable streaming output (print full response at end).")

    # Generation options commonly supported by Ollama
    p.add_argument("--temperature", type=float, default=None, help="Sampling temperature, e.g. 0.7")
    p.add_argument("--top-p", type=float, default=None, help="Top-p nucleus sampling, e.g. 0.9")
    p.add_argument("--top-k", type=int, default=None, help="Top-k sampling cutoff, e.g. 40")
    p.add_argument("--repeat-penalty", type=float, default=None, help="Repetition penalty, e.g. 1.1")
    p.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")

    return p

def collect_options(args: argparse.Namespace) -> Dict[str, Any]:
    opts: Dict[str, Any] = {}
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

def interactive_loop(session: ChatSession) -> None:
    print(f"--- Interactive Chat ({session.model}) ---")
    if session.system:
        print(f"[system] {session.system}")
    print("Type your message. Commands: /exit, /quit, /clear")

    while True:
        try:
            user_input = input("\n> You: ").strip()
        except EOFError:
            print("\nExiting.")
            break
        except KeyboardInterrupt:
            print("\nExiting.")
            break

        if not user_input:
            continue

        # Commands
        lower = user_input.lower()
        if lower in ("/exit", "/quit", "exit", "quit"):
            print("Goodbye!")
            break
        if lower == "/clear":
            session.history = []
            if session.system:
                session.history.append({"role": "system", "content": session.system})
            print("[history cleared]")
            continue

        session.ask(user_input)

def main() -> None:
    args = build_arg_parser().parse_args()
    options = collect_options(args)

    try:
        ensure_ollama_ready(args.model)
    except RuntimeError as e:
        print(f"[Startup Error] {e}", file=sys.stderr)
        sys.exit(1)

    session = ChatSession(
        model=args.model,
        system=args.system,
        options=options,
        log_path=args.log_path,
        stream=not args.no_stream,
    )

    if args.prompt:
        # Single-shot
        print(f"> You: {args.prompt}\n")
        session.ask(args.prompt)
    else:
        # Interactive
        interactive_loop(session)

if __name__ == "__main__":
    main()