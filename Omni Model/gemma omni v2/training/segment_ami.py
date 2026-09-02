#!/usr/bin/env python3
"""Cut the local AMI Mix-Headset meetings into training clips. No audio download.

~20 hours of AMI `*.Mix-Headset.wav` already sit in ~/datasets/ami, but only
3.8 hours of AMI exists in encoded form, which forced the domain mixer to
repeat meeting clips 4x. The word-level annotations (a 22 MB download) supply
exact timings for every speaker, so the local audio can be segmented directly.

Two datasets fall out of ONE parse, and the second is the more interesting:

  ami_clean    stretches where a single speaker is active. Spontaneous speech
               — disfluencies, false starts, spelled acronyms — with an exact
               reference. This is the material the 34.47% AMI failure is made
               of, and the failure was diagnosed BROAD, so this is the lever.

  ami_overlap  stretches where two or more speakers genuinely overlap, with
               per-frame labels at 25 Hz. Real multi-party barge-in, replacing
               synthetic two-speaker mixes built by summing LibriSpeech
               readers. Synthetic overlap has no interruption dynamics: real
               talkers cut in at turn boundaries, hesitate, and back off.

A note on what Mix-Headset means. It is the MIXED track, so during overlap the
audio contains everyone. A single speaker's words are therefore only a valid
reference when nobody else is talking — which is precisely why the clean set
is filtered on overlap and the overlapped set is labelled rather than
transcribed. Emitting one speaker's text over mixed audio would teach the
model to ignore voices it can plainly hear.

    python training/segment_ami.py --max-seconds 12
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))
from paths import CACHE, AMI_ANNOTATIONS, AMI_AUDIO  # noqa: E402
ANNOT = AMI_ANNOTATIONS / "extracted/words"
AUDIO = AMI_AUDIO
SR = 16000
FRAME_HZ = 25.0
NITE = "{http://nite.sourceforge.net/}"


def normalise(text: str) -> str:
    text = text.replace("&#39;", "'").lower()
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_words(meeting: str) -> dict[str, list[tuple[float, float, str]]]:
    """Per-speaker (start, end, word), skipping punctuation and untimed tokens."""
    out: dict[str, list] = defaultdict(list)
    for path in sorted(ANNOT.glob(f"{meeting}.*.words.xml")):
        speaker = path.name.split(".")[1]
        try:
            root = ET.parse(path).getroot()
        except ET.ParseError:
            continue
        for w in root.iter():
            if not w.tag.endswith("w") or w.get("punc") == "true":
                continue
            s, e = w.get("starttime"), w.get("endtime")
            if s is None or e is None or not (w.text or "").strip():
                continue
            out[speaker].append((float(s), float(e), w.text.strip()))
    for speaker in out:
        out[speaker].sort()
    return out


def group(words, max_s: float, gap_s: float, min_s: float):
    """Group a speaker's words into utterances split on pauses."""
    utts, cur = [], []
    for start, end, text in words:
        if cur and (start - cur[-1][1] > gap_s or end - cur[0][0] > max_s):
            if cur[-1][1] - cur[0][0] >= min_s:
                utts.append(cur)
            cur = []
        cur.append((start, end, text))
    if cur and cur[-1][1] - cur[0][0] >= min_s:
        utts.append(cur)
    return utts


def overlap_seconds(a0: float, a1: float, others) -> float:
    """Total time in [a0,a1] where any other speaker is talking."""
    spans = []
    for s, e in others:
        lo, hi = max(a0, s), min(a1, e)
        if hi > lo:
            spans.append((lo, hi))
    if not spans:
        return 0.0
    spans.sort()
    total, cur_s, cur_e = 0.0, *spans[0]
    for s, e in spans[1:]:
        if s > cur_e:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    return total + (cur_e - cur_s)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--max-seconds", type=float, default=12.0)
    ap.add_argument("--min-seconds", type=float, default=1.0)
    ap.add_argument("--gap", type=float, default=0.5)
    ap.add_argument("--clean-max-overlap", type=float, default=0.05,
                    help="a 'clean' clip may have at most this fraction of "
                         "another voice; above it the reference is a lie")
    ap.add_argument("--limit-meetings", type=int, default=0)
    args = ap.parse_args()

    if not ANNOT.is_dir():
        raise SystemExit(f"annotations missing: {ANNOT}")
    meetings = sorted({p.stem.split(".")[0] for p in AUDIO.glob("*.Mix-Headset.wav")})
    if args.limit_meetings:
        meetings = meetings[: args.limit_meetings]
    print(f"{len(meetings)} meetings with local Mix-Headset audio")

    clean_dir = CACHE / "ami_clean"
    ov_dir = CACHE / "ami_overlap"
    for d in (clean_dir, ov_dir):
        (d / "audio").mkdir(parents=True, exist_ok=True)

    clean_rows, ov_rows = [], []
    stats = defaultdict(float)
    for mi, meeting in enumerate(meetings, 1):
        wav = AUDIO / f"{meeting}.Mix-Headset.wav"
        if not wav.is_file():
            continue
        by_speaker = load_words(meeting)
        if not by_speaker:
            continue
        pcm, sr = sf.read(wav, dtype="float32")
        if pcm.ndim > 1:
            pcm = pcm[:, 0]
        if sr != SR:
            idx = np.linspace(0, len(pcm) - 1, int(len(pcm) * SR / sr))
            pcm = pcm[idx.astype(int)].astype(np.float32)

        spans = {s: [(a, b) for a, b, _ in w] for s, w in by_speaker.items()}
        for speaker, words in by_speaker.items():
            others = [sp for s, v in spans.items() if s != speaker for sp in v]
            for utt in group(words, args.max_seconds, args.gap, args.min_seconds):
                a0, a1 = utt[0][0], utt[-1][1]
                dur = a1 - a0
                ov = overlap_seconds(a0, a1, others)
                frac = ov / max(1e-6, dur)
                lo, hi = int(a0 * SR), int(a1 * SR)
                if hi > len(pcm) or hi - lo < SR * args.min_seconds:
                    continue
                clip = pcm[lo:hi]
                text = normalise(" ".join(w for _, _, w in utt))
                if not text:
                    continue
                cid = hashlib.sha256(
                    f"{meeting}{speaker}{a0:.2f}".encode()).hexdigest()[:12]

                if frac <= args.clean_max_overlap:
                    out = clean_dir / "audio" / f"{cid}.wav"
                    sf.write(out, clip, SR)
                    clean_rows.append({
                        "id": cid, "audio": str(out), "text": text,
                        "seconds": round(dur, 2), "speaker": f"{meeting}.{speaker}",
                        "meeting": meeting, "domain": "meeting",
                        "source": "ami-mix-headset", "license": "CC-BY-4.0"})
                    stats["clean_s"] += dur
                elif frac >= 0.15:
                    n = max(1, int(round(dur * FRAME_HZ)))
                    lab = np.zeros(n, dtype=np.int8)
                    for s, e in others:
                        x0, x1 = max(a0, s), min(a1, e)
                        if x1 > x0:
                            lab[int((x0 - a0) * FRAME_HZ):
                                int(np.ceil((x1 - a0) * FRAME_HZ))] = 1
                    out = ov_dir / "audio" / f"{cid}.wav"
                    sf.write(out, clip, SR)
                    # the heads need every label, not only overlap: a head
                    # trainer that KeyErrors on a missing key is an annoyance,
                    # but one that defaults it to zeros trains the head to
                    # never fire, which is worse and silent.
                    change = np.zeros(n, dtype=np.int8)
                    active = np.zeros(n, dtype=np.int8)
                    for s2, e2 in others:
                        x0, x1 = max(a0, s2), min(a1, e2)
                        if x1 > x0:
                            active[int((x0 - a0) * FRAME_HZ):
                                   int(np.ceil((x1 - a0) * FRAME_HZ))] = 1
                    change[1:] = (active[1:] != active[:-1]).astype(np.int8)
                    turn_end = np.zeros(n, dtype=np.int8)
                    turn_end[-1] = 1                      # this speaker stops here
                    for s2, e2 in others:                 # and each interjection ends
                        if a0 <= e2 <= a1:
                            turn_end[min(n - 1, int((e2 - a0) * FRAME_HZ))] = 1
                    ov_rows.append({
                        "id": cid, "audio": str(out), "seconds": round(dur, 2),
                        "speaker": f"{meeting}.{speaker}", "meeting": meeting,
                        "overlap": lab.tolist(), "frames": n,
                        "speaker_change": change.tolist(),
                        "turn_end": turn_end.tolist(),
                        # AMI contains no agent playback; the flag is real, and
                        # really zero, rather than absent
                        "self_speech": [0] * n,
                        "overlap_fraction": round(frac, 3),
                        "text": text, "source": "ami-mix-headset-overlap",
                        "note": "reference covers ONE speaker only; mixed audio "
                                "contains others. Use for overlap labels, not WER.",
                        "license": "CC-BY-4.0"})
                    stats["ov_s"] += dur
        print(f"  [{mi}/{len(meetings)}] {meeting}: "
              f"clean {stats['clean_s']/3600:.2f}h  overlap {stats['ov_s']/3600:.2f}h",
              flush=True)

    for rows, d, what in ((clean_rows, clean_dir, "clean"),
                          (ov_rows, ov_dir, "overlap")):
        with (d / "manifest.jsonl").open("w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        hrs = sum(r["seconds"] for r in rows) / 3600
        print(f"\n{what}: {len(rows)} clips, {hrs:.2f}h -> {d/'manifest.jsonl'}")
    print("\nNeither set is encoded yet — run precompute with --node when the "
          "GPU is free.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
