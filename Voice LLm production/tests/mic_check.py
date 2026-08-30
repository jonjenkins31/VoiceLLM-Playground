#!/usr/bin/env python3
"""Microphone check and live monitor.

    ../.venv/bin/python tests/mic_check.py --list      show input devices
    ../.venv/bin/python tests/mic_check.py --monitor   live meter, Ctrl-C to stop
    ../.venv/bin/python tests/mic_check.py             guided check + verdict
    ../.venv/bin/python tests/mic_check.py --device 3

Levels are shown in dBFS because that is the unit every audio tool uses:
0 dBFS is digital full scale, and quieter signals are negative. As a rough map,
-60 is a treated room, -45 a quiet office, -30 an audible hum or fan, -12 is
normal close speech, and above -3 you are near clipping.

What actually matters for the voice apps is not the floor but the **gap**
between your speech and your silence. Roughly 20 dB is workable, 30 dB is
comfortable, under 12 dB and the gate will struggle no matter how it is tuned.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
import webrtcvad

# Runs from anywhere: put production/ on the path so the apps resolve.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from voice_companion_sequential_halfduplex import (
    MAX_SPEECH_RMS, MIN_SPEECH_RMS, NOISE_MARGIN, speech_level)

RATE = 16000
FRAME_MS = 30
FRAME = RATE * FRAME_MS // 1000

# Band edges for "what is it picking up". Telephony voice band is 300-3400 Hz;
# mains hum and rumble sit below it, hiss and fan noise above.
BANDS = [("hum/rumble <150Hz", 0, 150),
         ("voice 150-1k", 150, 1000),
         ("voice 1k-3.4k", 1000, 3400),
         ("hiss >3.4k", 3400, 8000)]


def dbfs(rms: float) -> float:
    return 20 * np.log10(max(rms, 1e-9))


def band_energy(frame: np.ndarray) -> list[float]:
    """Fraction of energy in each band. Says what the mic is hearing."""
    x = frame.reshape(-1)
    if x.size < 64:
        return [0.0] * len(BANDS)
    spec = np.abs(np.fft.rfft(x * np.hanning(x.size))) ** 2
    freqs = np.fft.rfftfreq(x.size, 1 / RATE)
    total = spec.sum() or 1.0
    return [float(spec[(freqs >= lo) & (freqs < hi)].sum() / total)
            for _, lo, hi in BANDS]


def meter(level_db: float, width: int = 34) -> str:
    # -60 dBFS to 0 dBFS across the bar.
    frac = np.clip((level_db + 60) / 60, 0, 1)
    n = int(frac * width)
    return "█" * n + "·" * (width - n)


def open_stream(device):
    return sd.InputStream(samplerate=RATE, channels=1, dtype="float32",
                          blocksize=FRAME, device=device)


def monitor(device) -> int:
    """Continuous meter. Separates quiet frames from loud ones automatically."""
    vad = webrtcvad.Vad(3)
    quiet: list[float] = []
    loud: list[float] = []
    bands = np.zeros(len(BANDS))
    n_band = 0
    clipped = 0
    voiced = total = 0
    peak = 0.0
    t0 = time.perf_counter()

    print(f"device: {sd.query_devices(device, 'input')['name']}")
    print("monitoring — talk, go quiet, make noise. Ctrl-C to stop.\n")
    print(f"{'dBFS':>7}  {'meter':<34}  {'VAD':<6} {'what it is hearing'}")

    with open_stream(device) as stream:
        try:
            while True:
                frame, over = stream.read(FRAME)
                if over:
                    print("\n  [overflow — capture falling behind]", file=sys.stderr)
                lvl = speech_level(frame, FRAME)
                pk = float(np.abs(frame).max())
                peak = max(peak, lvl)
                if pk >= 0.99:
                    clipped += 1
                pcm = (frame[:, 0] * 32767).clip(-32768, 32767).astype(np.int16).tobytes()
                is_voice = vad.is_speech(pcm, RATE)
                total += 1
                voiced += int(is_voice)
                (loud if is_voice else quiet).append(lvl)

                b = band_energy(frame)
                bands += b
                n_band += 1
                dominant = BANDS[int(np.argmax(b))][0]

                sys.stdout.write(
                    f"\r{dbfs(lvl):7.1f}  {meter(dbfs(lvl))}  "
                    f"{'VOICE' if is_voice else '  -  ':<6} {dominant:<20}")
                sys.stdout.flush()
        except KeyboardInterrupt:
            pass

    dur = time.perf_counter() - t0
    print("\n")
    print(f"── {dur:.0f}s, {total} frames ──")
    q = float(np.median(quiet)) if quiet else 0.0
    l = float(np.median(loud)) if loud else 0.0
    print(f"silence floor (median of non-voice) : {dbfs(q):7.1f} dBFS   (rms {q:.5f})")
    if loud:
        print(f"speech level  (median of voice)     : {dbfs(l):7.1f} dBFS   (rms {l:.5f})")
        print(f"peak                                : {dbfs(peak):7.1f} dBFS")
        print(f"\nSEPARATION: {dbfs(l) - dbfs(q):.1f} dB between speech and silence")
        gap = dbfs(l) - dbfs(q)
        if gap >= 30:
            print("  comfortable — the gate will work with any sane setting")
        elif gap >= 18:
            print("  workable — this is fine for the voice apps")
        else:
            print("  tight — the gate will be fragile. Move closer to the mic,")
            print("  raise preamp gain, or reduce the constant noise source.")
    else:
        print("no voiced frames were detected — say something during monitoring")

    if clipped:
        print(f"\nCLIPPING: {clipped} frames hit full scale — turn the preamp DOWN")
    print(f"\nwhat the mic is hearing overall:")
    for (name, _, _), share in zip(BANDS, bands / max(n_band, 1)):
        print(f"  {name:<20} {'▇' * int(share * 40):<40} {share*100:4.1f}%")
    print(f"\nVAD called {voiced}/{total} frames speech "
          f"({100*voiced/max(total,1):.0f}%)")

    thr = min(max(q * NOISE_MARGIN, MIN_SPEECH_RMS), MAX_SPEECH_RMS)
    print(f"\nthe voice apps would gate at {thr:.5f} rms ({dbfs(thr):.1f} dBFS)")
    if loud and l < thr:
        print(f"  your speech ({l:.5f}) is BELOW that — pass --threshold "
              f"{round(l * 0.4, 4)} to the app")
    elif loud:
        print("  your speech clears it comfortably")
    return 0


def guided(device, seconds: float) -> int:
    vad = webrtcvad.Vad(3)
    calib: list[float] = []
    peak = 0.0
    voiced = total = 0

    print(f"device: {sd.query_devices(device, 'input')['name']}")
    print("\nStay quiet for 2s while the floor is measured…", flush=True)
    with open_stream(device) as stream:
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 2.0:
            frame, _ = stream.read(FRAME)
            calib.append(speech_level(frame, FRAME))

        floor = float(np.median(calib)) if calib else 0.0
        threshold = min(max(floor * NOISE_MARGIN, MIN_SPEECH_RMS), MAX_SPEECH_RMS)
        print(f"floor      {dbfs(floor):7.1f} dBFS  (rms {floor:.5f})")
        print(f"gate       {dbfs(threshold):7.1f} dBFS  (rms {threshold:.5f})")
        print(f"\nNow talk normally for {seconds:.0f}s.\n")

        t0 = time.perf_counter()
        while time.perf_counter() - t0 < seconds:
            frame, _ = stream.read(FRAME)
            lvl = speech_level(frame, FRAME)
            peak = max(peak, lvl)
            pcm = (frame[:, 0] * 32767).clip(-32768, 32767).astype(np.int16).tobytes()
            is_voice = vad.is_speech(pcm, RATE)
            total += 1
            voiced += int(is_voice)
            sys.stdout.write(
                f"\r{dbfs(lvl):7.1f} dBFS  {meter(dbfs(lvl))}  "
                f"{'VOICE' if is_voice else '  -  ':<6} "
                f"{'ADMIT' if lvl >= threshold else 'reject':<7}")
            sys.stdout.flush()

    print("\n")
    print(f"peak while talking : {dbfs(peak):7.1f} dBFS  (rms {peak:.5f})")
    print(f"gate threshold     : {dbfs(threshold):7.1f} dBFS  (rms {threshold:.5f})")
    print(f"VAD speech frames  : {voiced}/{total}\n")
    if peak < 1e-4:
        print("VERDICT: almost no signal. Wrong device, muted input, or the")
        print("  terminal lacks mic permission (Settings → Privacy → Microphone).")
    elif peak < threshold:
        print("VERDICT: mic works, the GATE is rejecting you.")
        print(f"  Run the app with --threshold {round(peak * 0.4, 4)}")
    elif voiced == 0:
        print("VERDICT: level fine, VAD saw no speech — try VAD_AGGRESSIVENESS 2.")
    else:
        print("VERDICT: capture chain healthy. Any silence is downstream.")
    print("\nFor a fuller picture including what the noise consists of:")
    print("  mic_check.py --monitor")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--monitor", action="store_true",
                    help="live meter with band analysis, runs until Ctrl-C")
    ap.add_argument("--device", type=int, default=None)
    ap.add_argument("--seconds", type=float, default=20.0)
    args = ap.parse_args()

    if args.list:
        print(sd.query_devices())
        print(f"\ndefault input index: {sd.default.device[0]}")
        return 0
    return monitor(args.device) if args.monitor else guided(args.device, args.seconds)


if __name__ == "__main__":
    raise SystemExit(main())
