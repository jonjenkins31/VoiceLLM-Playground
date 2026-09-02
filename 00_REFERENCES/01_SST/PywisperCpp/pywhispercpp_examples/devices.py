"""Microphone device listing helper.

Purpose:
    Print the input/output devices visible to PortAudio through sounddevice.
    Use the listed device ids to set INPUT_DEVICE in the live, stream, and
    command examples when the default microphone is not the one you want.

How to use:
    Press the IDE play button, or run: python pywhispercpp_examples/devices.py

Best for:
    Finding the correct macOS microphone device id before running realtime STT.
"""

from __future__ import annotations

import sounddevice as sd


def main() -> None:
    """List PortAudio devices for use with --input-device."""
    print(sd.query_devices())


if __name__ == "__main__":
    main()
