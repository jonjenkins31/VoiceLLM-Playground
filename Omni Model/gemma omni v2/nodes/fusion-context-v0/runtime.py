"""Fusion: where the channels converge. v0 emits the fused record and the
[context:] line; the SEAM is that these records become dedicated context
tokens through a separately trained projection into Gemma."""
import datetime
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


class FusionNode:
    rate = "utterance"

    def __init__(self):
        self.n = 0

    def process(self, inputs, t):
        text = inputs.get("text", "")
        spk = inputs.get("speaker", {})
        turn = inputs.get("turn", {})
        wake = inputs.get("wake")
        dur = max(float(inputs.get("duration_s", 0.0)), 1e-3)
        rec = {
            "text": text,
            "speaker": spk.get("speaker", 0),
            "speaker_conf": spk.get("conf", 0.0),
            "pitch_hz": spk.get("pitch_hz", 0.0),
            "energy_db": spk.get("energy_db", 0.0),
            "wpm": round(len(text.split()) / dur * 60.0, 1),
            "still_speaking": bool(turn.get("in_turn") and
                                   not turn.get("turn_ended")),
            "wake": wake,
            "complete": text.strip().endswith((".", "!", "?")),
            "iso_time": datetime.datetime.now().isoformat(timespec="seconds"),
        }
        bits = [f"speaker=S{rec['speaker']}",
                f"conf={rec['speaker_conf']:.0%}",
                f"pitch={rec['pitch_hz']:.0f}Hz"]
        if wake:
            bits.append(f"wake={wake}")
        if not rec["complete"]:
            bits.append("incomplete")
        rec["context_line"] = "[context: " + " ".join(bits) + "]"
        self.n += 1
        return rec

    def stats(self):
        return {"records": self.n}


def build(cfg=None):
    return FusionNode()
