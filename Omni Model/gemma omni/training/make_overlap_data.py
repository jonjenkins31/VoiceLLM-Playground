#!/usr/bin/env python3
"""Synthesise two-speaker audio with EXACT frame labels for the heads.

The perception heads need per-frame ground truth for speaker change, overlap
and turn end. Hand-annotating that is expensive and AMI's annotations are a
separate parser project — but mixing two single-speaker clips at a chosen
offset gives every label for free and exactly:

    speaker_change   frame where the second talker starts / the first stops
    overlap          frames where both are active (the BARGE-IN case)
    turn_end         final frames of each talker's span

LibriSpeech gives 744 distinct speakers here, so pairs are effectively
unlimited and always genuinely different voices. Scenarios mirror the
behaviours the agent must tell apart:

    sequential    A finishes, B starts        (clean turn handoff)
    barge_in      B starts while A speaks     (interruption -> policy decision)
    backchannel   short B inside a long A     ("mm-hmm" -> do NOT yield)

Labels are computed in AUDIO samples then converted to the adapter's 25 Hz
pooled-frame grid, so they line up with head outputs frame for frame.

    python make_overlap_data.py --count 4000 --out overlap_train
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))
from paths import CACHE  # noqa: E402

SR = 16000
FRAME_HZ = 25.0            # pooled-frame rate: 50 Hz encoder / POOL 2


def frames_for(n_samples: int) -> int:
    return max(1, int(round(n_samples / SR * FRAME_HZ)))


def load(path: str, limit_s: float = 12.0):
    pcm, sr = sf.read(path, dtype="float32")
    if pcm.ndim > 1:
        pcm = pcm[:, 0]
    if sr != SR:
        idx = np.linspace(0, len(pcm) - 1, int(len(pcm) * SR / sr))
        pcm = pcm[idx.astype(int)].astype(np.float32)
    return pcm[: int(SR * limit_s)]


def mix(a: np.ndarray, b: np.ndarray, scenario: str, rng: random.Random):
    """Return (audio, spans) where spans mark each talker's sample range."""
    if scenario == "sequential":
        gap = int(SR * rng.uniform(0.15, 0.6))
        out = np.concatenate([a, np.zeros(gap, np.float32), b])
        return out, [(0, len(a), "A"), (len(a) + gap, len(out), "B")]

    if scenario == "barge_in":
        # B interrupts partway through A; both audible in the overlap
        start = int(len(a) * rng.uniform(0.4, 0.75))
        total = max(len(a), start + len(b))
        out = np.zeros(total, np.float32)
        out[: len(a)] += a
        out[start: start + len(b)] += b * rng.uniform(0.7, 1.0)
        return out, [(0, len(a), "A"), (start, start + len(b), "B")]

    if scenario == "self_echo":
        # The AGENT is talking (speaker A) and its own voice leaks into the
        # mic. A second HUMAN voice may or may not join. This is the case that
        # makes naive barge-in useless: without knowing which frames are its
        # own output, the agent reads every one of its own replies as an
        # interruption. Labels mark A as SELF, so overlap counts only B.
        attenuated = a * rng.uniform(0.25, 0.6)      # echo is quieter than direct
        if rng.random() < 0.5:
            # pure self-echo: nobody else is speaking -> overlap must be 0
            return attenuated, [(0, len(a), "SELF")]
        start = int(len(a) * rng.uniform(0.35, 0.8))
        total = max(len(a), start + len(b))
        out = np.zeros(total, np.float32)
        out[: len(a)] += attenuated
        out[start: start + len(b)] += b
        return out, [(0, len(a), "SELF"), (start, start + len(b), "B")]

    # backchannel: a short B utterance inside a long A
    short = b[: int(SR * rng.uniform(0.3, 0.9))]
    start = int(len(a) * rng.uniform(0.3, 0.7))
    out = np.array(a, copy=True)
    end = min(len(out), start + len(short))
    out[start:end] += short[: end - start] * rng.uniform(0.4, 0.7)
    return out, [(0, len(a), "A"), (start, end, "B")]


def attributed(spans, ra: dict, rb: dict) -> tuple[str, list]:
    """Who said what, in the order they started speaking.

    The mixes already know this exactly — two known clips summed at a chosen
    offset — but until now that knowledge was thrown away: both transcripts
    were concatenated into one string, so the model could only ever learn
    "the words present somewhere in this audio" and never "speaker 1 said X
    while speaker 2 said Y". Frame labels can teach that SOMETHING changed;
    only attributed text can teach WHO.

    SELF spans are the agent's own playback and are labelled as such rather
    than numbered, because "me" is a different question from "which guest".
    """
    text_of = {"A": ra.get("text", ""), "B": rb.get("text", ""),
               "SELF": ra.get("text", "")}
    id_of = {"A": ra.get("speaker"), "B": rb.get("speaker"), "SELF": "SELF"}
    label, nxt = {}, 1
    segments = []
    for start, end, who in sorted(spans, key=lambda x: x[0]):
        if who not in label:
            label[who] = "AGENT" if who == "SELF" else f"SPEAKER {nxt}"
            if who != "SELF":
                nxt += 1
        segments.append({"speaker": label[who], "speaker_id": id_of[who],
                         "start_s": round(start / SR, 2),
                         "end_s": round(end / SR, 2),
                         "text": (text_of[who] or "").strip().lower()})
    rendered = " ".join(f"{seg['speaker']}: {seg['text']}"
                        for seg in segments if seg["text"])
    return rendered, segments


def labels_for(spans, n_samples: int):
    """Per-frame labels on the 25 Hz grid, plus the self-speech flag.

    `overlap` counts SIMULTANEOUS VOICES INCLUDING THE AGENT'S OWN:

        agent alone                 1 voice   -> 0   (hearing itself: not a barge-in)
        human alone                 1 voice   -> 0   (normal listening)
        agent + human               2 voices  -> 1   (THE barge-in case)
        two humans                  2 voices  -> 1

    An earlier version excluded SELF from the count entirely. That silently
    redefined overlap as "two HUMANS talking", which is never true in a
    self-echo clip — so the head scored a meaningless perfect zero on those
    clips and, far worse, would stay silent while a human interrupted the
    agent. That is precisely the event barge-in exists to catch.

    Counting self makes the flag load-bearing rather than decorative: with two
    voices present the model must decide whether the extra one is its own
    playback (do not fire) or somebody else (fire), and `self_speech` is the
    only evidence that separates them.
    """
    n = frames_for(n_samples)
    active = np.zeros((2, n), dtype=np.int8)
    self_speech = np.zeros(n, dtype=np.int8)
    key = {"A": 0, "B": 1}
    for s, e, who in spans:
        f0, f1 = frames_for(s) - 1, frames_for(e)
        lo, hi = max(0, f0), min(n, f1)
        if who == "SELF":
            self_speech[lo:hi] = 1
        else:
            active[key[who], lo:hi] = 1
    overlap = ((active.sum(axis=0) + self_speech) > 1).astype(np.int8)
    # speaker change: frame where the set of active talkers changes identity
    dominant = np.where(active[1] > active[0], 1, 0)
    change = np.zeros(n, dtype=np.int8)
    change[1:] = (dominant[1:] != dominant[:-1]).astype(np.int8)
    # turn end: last active frame of each span
    turn_end = np.zeros(n, dtype=np.int8)
    for s, e, _ in spans:
        f = min(n - 1, max(0, frames_for(e) - 1))
        turn_end[f] = 1
    # 0 = nobody, 1 = first talker, 2 = second, 3 = both. A head trained on
    # this learns identity; one trained on `speaker_change` alone can only
    # learn that a boundary occurred, which is why that head stalled at F1 37%.
    speaker_index = np.zeros(n, dtype=np.int8)
    speaker_index[active[0] > 0] = 1
    speaker_index[active[1] > 0] = 2
    speaker_index[(active[0] > 0) & (active[1] > 0)] = 3
    return {"overlap": overlap.tolist(), "speaker_change": change.tolist(),
            "turn_end": turn_end.tolist(), "self_speech": self_speech.tolist(),
            "speaker_index": speaker_index.tolist(), "frames": n}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--count", type=int, default=2000)
    ap.add_argument("--split", default="train100")
    ap.add_argument("--out", default="overlap_train")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    src = [json.loads(l) for l in
           (CACHE / args.split / "manifest.jsonl")
           .read_text().splitlines() if l.strip()]
    src = [r for r in src if r.get("audio") and r.get("text")]
    by_spk: dict[str, list] = {}
    for r in src:
        by_spk.setdefault(r.get("speaker", "?"), []).append(r)
    speakers = [s for s, v in by_spk.items() if v]
    print(f"{len(src)} source clips, {len(speakers)} speakers")
    if len(speakers) < 2:
        raise SystemExit("need >=2 speakers")

    out_dir = CACHE / args.out
    (out_dir / "audio").mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    scenarios = ["sequential", "barge_in", "backchannel", "self_echo"]
    written = 0
    with (out_dir / "manifest.jsonl").open("w") as fh:
        for i in range(args.count):
            sa, sb = rng.sample(speakers, 2)          # always different voices
            ra, rb = rng.choice(by_spk[sa]), rng.choice(by_spk[sb])
            scen = scenarios[i % len(scenarios)]
            try:
                a, b = load(ra["audio"]), load(rb["audio"])
            except Exception:
                continue
            if len(a) < SR or len(b) < SR:
                continue
            audio, spans = mix(a, b, scen, rng)
            attr_text, segments = attributed(spans, ra, rb)
            if len(audio) > SR * 20:
                continue
            wav = out_dir / "audio" / f"mix_{i:06d}.wav"
            sf.write(wav, audio, SR)
            row = {"id": f"mix_{i:06d}", "audio": str(wav), "scenario": scen,
                   "speakers": [sa, sb], "seconds": round(len(audio) / SR, 2),
                   "text": f"{ra['text']} {rb['text']}".strip(),
                   "attributed_text": attr_text,
                   "segments": segments,
                   **labels_for(spans, len(audio))}
            fh.write(json.dumps(row) + "\n")
            written += 1
            if written % 250 == 0:
                print(f"  {written}/{args.count}", flush=True)
    print(f"wrote {written} mixes -> {out_dir/'manifest.jsonl'}")
    print("scenarios: sequential / barge_in / backchannel, exact frame labels")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
