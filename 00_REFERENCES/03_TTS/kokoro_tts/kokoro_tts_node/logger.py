"""
kokoro_tts_node/logger.py

Structured logger for Jaeger nodes.
Wraps standard logging with ANSI colors and formatted output.
"""

import logging
import sys
import time
from typing import Optional

# ANSI color codes
CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
DIM = "\033[90m"
RESET = "\033[0m"


class JaegerLogger:
    def __init__(
        self,
        node_id: str,
        no_color: bool = False,
        log_path: Optional[str] = None,
    ):
        self.node_id = node_id
        self.no_color = no_color
        self.logger = logging.getLogger(node_id)
        self.logger.setLevel(logging.INFO)
        self.logger.handlers = []

        if log_path:
            fh = logging.FileHandler(log_path)
            fh.setFormatter(logging.Formatter("[%(asctime)s] [%(name)s] [%(levelname)s]  %(message)s", datefmt="%H:%M:%S"))
            self.logger.addHandler(fh)

    def _timestamp(self) -> str:
        return time.strftime("%H:%M:%S")

    def _print(self, level: str, msg: str, color: str) -> None:
        ts = self._timestamp()
        
        # Terminal output
        if self.no_color:
            print(f"[{ts}] [{self.node_id}] [{level}]  {msg}")
        else:
            # Colorize the level part
            print(f"{DIM}[{ts}] [{self.node_id}]{RESET} {color}[{level}]{RESET}  {msg}")

        # File output
        if self.logger.handlers:
            # Map levels
            lvl = logging.INFO
            if level == "WARN": lvl = logging.WARNING
            elif level == "ERROR": lvl = logging.ERROR
            elif level == "DEBUG": lvl = logging.DEBUG
            self.logger.log(lvl, msg)

    def boot(self, msg: str) -> None:
        self._print("BOOT", msg, CYAN)

    def info(self, msg: str) -> None:
        self._print("INFO", msg, RESET)

    def ok(self, msg: str) -> None:
        self._print("OK", msg, GREEN)

    def warn(self, msg: str) -> None:
        self._print("WARN", msg, YELLOW)

    def error(self, msg: str) -> None:
        self._print("ERROR", msg, RED)

    def debug(self, msg: str) -> None:
        # Only print debug if specifically requested? 
        # The prompt says "only shown if DEBUG env var is set", 
        # but for simplicity let's stick to simple printing or check an env var.
        # However, typically debug is hidden. The prompt implies we should support it.
        # Let's assume we print it if it's called, or maybe check os.environ.
        import os
        if os.environ.get("DEBUG"):
            self._print("DEBUG", msg, DIM)

    def section(self, title: str) -> None:
        if self.no_color:
            print(f"--- {title} ---")
        else:
            print(f"{DIM}── {title} ────────────────────────────────{RESET}")
        
        if self.logger.handlers:
            self.logger.info(f"--- {title} ---")

    def kv(self, key: str, val: str) -> None:
        # key right aligned to 10 chars
        k_str = f"{key:>10}"
        msg = f"{k_str} : {val}"
        
        ts = self._timestamp()
        if self.no_color:
             print(f"[{ts}] [{self.node_id}] [INFO]  {msg}")
        else:
             print(f"{DIM}[{ts}] [{self.node_id}]{RESET} [{RESET}INFO{RESET}]  {DIM}{k_str} :{RESET} {val}")

        if self.logger.handlers:
            self.logger.info(msg)

    def box(self, lines: list[str]) -> None:
        for line in lines:
            print(line)
            if self.logger.handlers:
                self.logger.info(line)
