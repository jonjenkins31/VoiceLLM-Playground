"""Checks for the omni speech-to-speech client. Run: python test_voice_omni.py

Offline checks always run. The round-trip check runs only when llama-omni-server
is up, and says so when it skips — a silent skip would look like a pass.
"""
import shutil
import threading
import time
from pathlib import Path
import sys
from pathlib import Path
PROD = Path(__file__).resolve().parents[1]          # production/
sys.path.insert(0, str(PROD))
sys.path.insert(0, str(PROD.parent / "Omni Model" / "Minicpm 4.5o "))   # voice_omni (the app)


import numpy as np
import soundfile as sf

from voice_omni import OmniClient, WavStreamPlayer, write_chunks, SAMPLE_RATE

TMP = Path("/tmp/voice_omni_selftest")


# -- offline: chunking ------------------------------------------------------
shutil.rmtree(TMP, ignore_errors=True)
TMP.mkdir(parents=True)

audio = np.zeros(int(SAMPLE_RATE * 2.5), dtype=np.float32)
paths = write_chunks(audio, TMP, "t")
assert len(paths) == 3, f"2.5s must split into 3 one-second chunks, got {len(paths)}"
assert [p.name for p in paths] == ["t_0000.wav", "t_0001.wav", "t_0002.wav"], paths
lens = [len(sf.read(p)[0]) for p in paths]
assert lens[:2] == [SAMPLE_RATE, SAMPLE_RATE], lens
assert lens[2] == int(SAMPLE_RATE * 0.5), "the tail chunk must not be padded"

# A turn shorter than one chunk still produces exactly one file.
assert len(write_chunks(np.zeros(800, dtype=np.float32), TMP, "short")) == 1
assert write_chunks(np.zeros(0, dtype=np.float32), TMP, "empty") == []

# -- offline: player stops on the engine's completion flag ------------------
# Regression guard: the flag is the only end-of-speech signal. Without it the
# player waits for a wav index that never arrives and blocks the next turn.
watch = TMP / "watch"
watch.mkdir()
sf.write(watch / "wav_0.wav", np.full(2400, 0.1, dtype=np.float32), 24000)
(watch / "generation_done.flag").touch()

played = []
stop = threading.Event()


class Recording(WavStreamPlayer):
    def run(self):
        import sounddevice
        sounddevice.play = lambda a, **k: played.append(len(a))
        sounddevice.wait = lambda *a, **k: None
        super().run()


p = Recording(watch, stop)
p.start()
p.join(timeout=10)
assert not p.is_alive(), "player must exit once generation_done.flag is set"
assert played == [2400], f"player must play the one wav present, got {played}"
assert p.first_audio_at is not None

# Half-duplex contract: a muted recorder must drop frames — this is what
# prevents the assistant hearing its own voice and replying to itself forever.
from voice_omni import TurnRecorder, PersistentPlayer
import numpy as _np3
rec_chk = TurnRecorder.__new__(TurnRecorder)   # no audio device needed
rec_chk.muted = True
rec_chk.q = __import__("queue").Queue()
TurnRecorder._cb(rec_chk, _np3.zeros((480, 1), _np3.float32), 480, None, None)
assert rec_chk.q.empty(), "muted recorder must not capture"
rec_chk.muted = False
TurnRecorder._cb(rec_chk, _np3.zeros((480, 1), _np3.float32), 480, None, None)
assert not rec_chk.q.empty(), "unmuted recorder must capture"
# And the player must be a single persistent stream, not sd.play per chunk.
src = (Path(__file__).resolve().parents[2] / "Omni Model" / "Minicpm 4.5o " / "voice_omni.py").read_text()
assert "class PersistentPlayer" in src
assert src.count("sd.play(audio") <= 1, \
    "per-chunk sd.play churns CoreAudio (PaErrorCode -9986); only the test " \
    "fallback may use it"
print("half-duplex + persistent player ok")
print("offline checks ok")


# -- online: full round trip, only if the server is up ----------------------
c = OmniClient(output_dir=TMP / "out")
if not c.health():
    print("SKIPPED round-trip: no llama-omni-server on 127.0.0.1:8081")
    raise SystemExit(0)

ref = PROD.parent / "Omni Model" / "Minicpm 4.5o " / "assets/question.wav"
if not ref.exists():
    print(f"SKIPPED round-trip: no sample audio at {ref}")
    raise SystemExit(0)

c.output_dir.mkdir(parents=True, exist_ok=True)
c.init()
c.round_dir().mkdir(parents=True, exist_ok=True)

t0 = time.perf_counter()
c.prefill(ref)
player = Recording(c.round_dir(), stop)
player.start()
text = "".join(c.decode())
player.join(timeout=120)

assert text.strip(), "decode produced no text — check the server was started with -c"
wavs = sorted(c.round_dir().glob("wav_*.wav"), key=lambda q: int(q.stem.split("_")[1]))
assert wavs, "no speech generated"
total = sum(len(sf.read(w)[0]) / sf.read(w)[1] for w in wavs)
assert total > 0.3, f"speech suspiciously short: {total:.2f}s"
assert player.first_audio_at, "player never played anything"

print(f"round-trip ok: {text.strip()!r}")
print(f"  first audio {player.first_audio_at - t0:.2f}s, {len(wavs)} wavs, {total:.2f}s speech")
