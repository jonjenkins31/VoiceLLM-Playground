#! python3.7
"""Live mic transcription with PAUSE-AWARE formatting.

A transcript is not a string of words, it is a record of someone talking —
and people talk in bursts. The raw stream had one break tier (a 3 s gap made
a new list entry) but rendered everything as run-together text, so a breath,
a pause to think, and walking away for a minute all looked identical.

Two tiers, both measured from real silence between audio arrivals:

    gap > phrase_timeout     (3 s)   new LINE      — same thought, next breath
    gap > paragraph_timeout  (8 s)   new PARAGRAPH — new thought, stamped with
                                                     the clock time and the
                                                     length of the silence

Lines wrap at a readable width instead of scrolling off the terminal.

If everything still runs together, the microphone never reports silence:
the energy floor of the room is above the threshold, so the recorder thinks
someone is always talking. The startup line prints the calibrated threshold —
if your quiet room shows a big number, raise --energy_threshold above it.

    python Live_Mic_transcribe_demo2.py
    python Live_Mic_transcribe_demo2.py --paragraph_timeout 12 --width 100
    python Live_Mic_transcribe_demo2.py --selftest        # no mic, no model
"""

import argparse
import os
import textwrap
import numpy as np
from datetime import datetime, timedelta
from queue import Queue
from time import sleep
from sys import platform


# ── transcript structure ─────────────────────────────────────────────────
class Transcript:
    """Paragraphs of lines, split by how long the speaker was silent.

    Pure bookkeeping — no audio, no model — so the formatting rules can be
    tested without a microphone, which is what --selftest does.
    """

    def __init__(self, phrase_timeout: float, paragraph_timeout: float):
        self.phrase_timeout = phrase_timeout
        self.paragraph_timeout = paragraph_timeout
        self.paragraphs = [{"stamp": datetime.now(), "gap": 0.0, "lines": [""]}]

    def observe_gap(self, gap: float, now: datetime) -> bool:
        """Apply a silence of `gap` seconds. Returns True if the running
        phrase buffer should be reset (any tier fired)."""
        if gap > self.paragraph_timeout:
            self.paragraphs.append({"stamp": now, "gap": gap, "lines": [""]})
            return True
        if gap > self.phrase_timeout:
            self.paragraphs[-1]["lines"].append("")
            return True
        return False

    def update_current(self, text: str) -> None:
        """The still-forming phrase replaces the tail line, never appends."""
        self.paragraphs[-1]["lines"][-1] = text

    def render(self, width: int = 88) -> str:
        out = []
        for i, para in enumerate(self.paragraphs):
            if i:
                # the silence itself is information — show how long it was
                out.append("")
                out.append(f"        · · ·  {para['gap']:.0f}s pause  · · ·")
                out.append("")
            out.append(f"[{para['stamp']:%H:%M:%S}]")
            for line in para["lines"]:
                if not line:
                    continue
                out.extend(textwrap.wrap(line, width=width) or [""])
        return "\n".join(out)


def selftest() -> int:
    """The formatting rules, exercised with fake gaps. No mic, no model."""
    t = Transcript(phrase_timeout=3.0, paragraph_timeout=8.0)
    now = datetime.now()

    t.update_current("hello there this is the first thought")
    assert not t.observe_gap(1.0, now), "a breath must not break anything"
    t.update_current("hello there this is the first thought still going")

    assert t.observe_gap(4.0, now), "a 4s gap makes a new line"
    assert len(t.paragraphs) == 1 and len(t.paragraphs[0]["lines"]) == 2
    t.update_current("a second sentence in the same paragraph")

    assert t.observe_gap(12.0, now + timedelta(seconds=12)), \
        "a 12s gap makes a new paragraph"
    assert len(t.paragraphs) == 2 and t.paragraphs[1]["gap"] == 12.0
    t.update_current("a brand new topic after walking away")

    wide = t.render(width=500)          # content checks on unwrapped text
    assert "12s pause" in wide, "the pause length must be visible"
    assert wide.count("[") == 2, "each paragraph carries one timestamp"
    assert "first thought still going" in wide and "brand new topic" in wide
    r = t.render(width=40)
    assert max(len(l) for l in r.splitlines()) <= 40, "wrap respects width"
    print(r)
    print("\nselftest: all formatting rules hold")
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="medium.en", help="Model to use (e.g., tiny, base.en, small, medium.en, large)")
    parser.add_argument("--energy_threshold", default=1000, help="Energy level for mic to detect.", type=int)
    parser.add_argument("--record_timeout", default=2, help="How real time the recording is in seconds.", type=float)
    parser.add_argument("--phrase_timeout", default=3, help="Silence that starts a new LINE in the transcript.", type=float)
    parser.add_argument("--paragraph_timeout", default=8, help="Silence that starts a new PARAGRAPH, with a timestamp.", type=float)
    parser.add_argument("--width", default=88, help="Wrap column for the rendered transcript.", type=int)
    parser.add_argument("--selftest", action="store_true", help="Exercise the formatting rules without mic or model.")
    if 'linux' in platform:
        parser.add_argument("--default_microphone", default='pulse', help="Default microphone name for SpeechRecognition. Run this with 'list' to view available Microphones.", type=str)
    args = parser.parse_args()

    if args.selftest:
        raise SystemExit(selftest())

    import speech_recognition as sr
    from pywhispercpp.model import Model

    phrase_time = None
    data_queue = Queue()
    phrase_bytes = bytes()
    recorder = sr.Recognizer()
    recorder.energy_threshold = args.energy_threshold
    recorder.dynamic_energy_threshold = False

    if 'linux' in platform:
        mic_name = args.default_microphone
        if not mic_name or mic_name == 'list':
            print("Available microphone devices are: ")
            for index, name in enumerate(sr.Microphone.list_microphone_names()):
                print(f"Microphone with name \"{name}\" found")
            return
        else:
            for index, name in enumerate(sr.Microphone.list_microphone_names()):
                if mic_name in name:
                    source = sr.Microphone(sample_rate=16000, device_index=index)
                    break
    else:
        source = sr.Microphone(sample_rate=16000)

    model_name = args.model
    print(f"Loading pywhispercpp model: {model_name}")
    audio_model = Model(model_name)

    transcript = Transcript(args.phrase_timeout, args.paragraph_timeout)

    with source:
        recorder.adjust_for_ambient_noise(source)
    # adjust_for_ambient_noise OVERWRITES the threshold with what it measured.
    # Print it: when a "quiet" room shows a large number, that is why no gap
    # is ever detected and the transcript runs together.
    print(f"calibrated energy threshold: {recorder.energy_threshold:.0f} "
          f"(silence is only silence below this)")

    def record_callback(_, audio: sr.AudioData) -> None:
        data_queue.put(audio.get_raw_data())

    recorder.listen_in_background(source, record_callback, phrase_time_limit=args.record_timeout)

    print("Model loaded.\n")

    while True:
        try:
            now = datetime.now()
            if not data_queue.empty():
                if phrase_time is not None:
                    gap = (now - phrase_time).total_seconds()
                    if transcript.observe_gap(gap, now):
                        phrase_bytes = bytes()
                phrase_time = now

                audio_data = b''.join(data_queue.queue)
                data_queue.queue.clear()
                phrase_bytes += audio_data

                # 16-bit PCM -> float32 in [-1, 1], no temp file
                audio_np = np.frombuffer(phrase_bytes, dtype=np.int16).astype(np.float32) / 32768.0

                result = audio_model.transcribe(audio_np)
                if isinstance(result, str):
                    text = result.strip()
                elif isinstance(result, list):
                    text = " ".join(seg.text.strip() for seg in result if seg.text)
                else:
                    text = ""

                transcript.update_current(text)

                os.system('cls' if os.name == 'nt' else 'clear')
                print(transcript.render(args.width))
                print('', end='', flush=True)
            else:
                sleep(0.25)
        except KeyboardInterrupt:
            break

    print("\n\nTranscription:")
    print(transcript.render(args.width))


if __name__ == "__main__":
    main()
