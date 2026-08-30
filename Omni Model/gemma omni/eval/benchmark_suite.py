#!/usr/bin/env python3
"""Run the full shared gate battery against one of our nodes.

Until now every number we quoted came from LibriSpeech dev-clean, which is
read audiobook speech and close to what we trained on. The parallel effort
maintains a wider battery on dedicated evaluation caches, and their AMI result
for our own 93 h keypoint (34.47% WER on meeting audio, against ~5% on
dev-clean) shows exactly how much a single-domain number can flatter a model.

This runs OUR architecture over THEIR evaluation splits. The data is shared so
comparisons are matched; the loader is ours because our checkpoints carry
perception heads their loader would reject.

Three things it refuses to do:

  * evaluate on a gate this model trained on — `leakage_audit.py` runs first
    and leaked gates are dropped, not merely annotated. A held-out number
    computed on training clips fails in the flattering direction;
  * accept a corpus that has silently drifted — each gate declares its exact
    reference-word count and a mismatch aborts, so "the eval got easier" can
    never masquerade as "the model got better";
  * touch the lockbox without an explicit one-shot opt-in.

WER gates consume the cached encoder features directly, which means they run
the identical arrays the other agent used and skip the Whisper encoder
entirely. cases12 is different: it is a free-running spoken-question gate and
needs the whole pipeline from PCM.

    python benchmark_suite.py --node stock-whisper-medium-stream-bargein-93h
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT))
from paths import SHARED_DATA, RESULTS as _R  # noqa: E402
import wer  # noqa: E402

SHARED = SHARED_DATA
CASES12 = Path.home() / "GITHUB/jaeger_agent_omni/research/cases12"
# cases12 audio is a SHARED read-only benchmark asset; results are ours and
# stay in this repo. We never write into another project's tree.
RESULTS = _R

# gate -> (cache/split, clips, exact reference words expected)
# Counts are computed with core/wer.py (contractions kept whole) and match the
# parallel effort's on 4 of 5 gates exactly; mindsvox differs by 1 word in
# 9,736, a single token, not corpus drift.
# The word counts come from the parallel effort's locked harness; keeping them
# identical is what makes the two projects' numbers comparable at all.
GATES = {
    "devclean64":     ("stock-whisper-medium-eval-v1/devclean", 64, 955),
    "mindsvox591":    ("stock-whisper-medium-eval-v1/mindsvox_validation", 591, 9735),
    "ami64":          ("stock-whisper-medium-expanded-v1/ami5_train_validation", 64, 673),
    "clean360val128": ("stock-whisper-medium-clean360-v1/clean360_validation", 128, 2821),
    "novelvox128":    ("stock-whisper-medium-voxpopuli33-v1/voxpopuli33_validation", 128, 2826),
    "trainother64":   ("stock-whisper-medium-expanded-v1/train_other_validation", 64, 1143),
}
LOCKBOX = ("stock-whisper-medium-lockbox-v1/test_clean_lockbox", 2603, None)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def leaked_gates() -> set[str]:
    """Ask the audit which gates this model trained on. Never guess."""
    audit = ROOT / "eval" / "leakage_audit.py"
    if not audit.is_file():
        raise SystemExit(f"REFUSING: leakage audit missing at {audit}. A guard "
                         "that cannot run must stop the run, not pass it.")
    proc = subprocess.run([sys.executable, str(audit)],
                          capture_output=True, text=True)
    # exit 0 = clean, 1 = leaks found; anything else means it did not complete,
    # and an audit that did not complete is not an audit that passed.
    if proc.returncode not in (0, 1):
        raise SystemExit(f"REFUSING: leakage audit failed (rc={proc.returncode})\n"
                         f"{proc.stderr.strip()[:400]}")
    if "AUDIT" not in proc.stdout:
        raise SystemExit("REFUSING: leakage audit produced no verdict line.")
    out = set()
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) > 1 and parts[1] == "LEAK":
            out.add(parts[0])
    print(proc.stdout.rstrip())
    return out


def load_rows(rel: str, limit: int) -> list[dict]:
    """Rows with feature paths resolved.

    The shared manifests store `features/xxx.npy` relative to their own split
    directory, so a path taken at face value resolves against the caller's cwd
    and fails — or worse, silently finds a different file.
    """
    split_dir = SHARED / rel
    rows = [json.loads(l) for l in
            (split_dir / "manifest.jsonl").read_text().splitlines() if l.strip()]
    for r in rows:
        f = r.get("feature")
        if f and not Path(f).is_absolute():
            r["feature"] = str((split_dir / f).resolve())
    return rows[:limit]


def run_wer_gate(transcriber, mas, rows, expect_words: int | None, label: str):
    """Score one gate from cached features — no encoder in the loop."""
    edits = words = 0
    per_clip = []
    real_front_end = transcriber.front_end
    started = time.time()
    for i, row in enumerate(rows):
        feat = np.load(row["feature"]).astype(np.float32)
        # feed the cached encoder states straight in: identical arrays to the
        # other agent's run, and the encoder cannot introduce a difference
        transcriber.front_end = lambda _w, _f=feat: _f
        # TOKEN BUDGET, set from measured speech rate rather than intuition.
        # The old cap allowed 2.8*1.6 = 4.48 tokens/s, which is ~3.4 words/s.
        # dev-clean's median is 2.38 words/s so read speech never noticed;
        # AMI's MEDIAN is 3.33 and its p95 is 5.37, so meeting clips were cut
        # off mid-sentence and scored as errors. 27% of all clips across the
        # gates exceed the old budget. Measured p99 is 5.91 words/s ~ 7.7
        # tok/s; 12 tok/s leaves headroom while still bounding runaway output,
        # and the floor of 24 protects very short clips.
        transcriber.max_tokens = max(24, min(
            getattr(transcriber, "_base_max_tokens", 256),
            int(row.get("seconds", 5) * 12)))
        hyp, _ = transcriber.transcribe(np.zeros(1600, np.float32))
        ref = wer.words(row["text"])
        e = wer.distance(ref, wer.words(hyp))
        edits += e
        words += len(ref)
        per_clip.append({"id": row["id"], "reference": row["text"],
                         "hypothesis": hyp.strip(), "edits": e,
                         "reference_words": len(ref),
                         "seconds": row.get("seconds")})
        if (i + 1) % 64 == 0:
            print(f"    {label} {i+1}/{len(rows)} running "
                  f"{100.0*edits/max(1,words):.2f}%", flush=True)
    transcriber.front_end = real_front_end

    if expect_words is not None and words != expect_words:
        raise SystemExit(
            f"REFUSING {label}: {words} reference words, expected "
            f"{expect_words}. The corpus drifted; a changed eval set makes "
            f"this number incomparable to every previous run.")
    return {"wer": edits / max(1, words), "edits": edits,
            "reference_words": words, "n": len(rows),
            "elapsed_s": round(time.time() - started, 1),
            "rows": per_clip}


_NUM = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
        "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
        "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
        "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
        "eighteen": "18", "nineteen": "19", "twenty": "20", "thirty": "30",
        "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70",
        "eighty": "80", "ninety": "90", "hundred": "100"}


def _canon(text: str) -> str:
    """Compare answers by meaning, not by spelling.

    A naive substring test scored 3 correct answers wrong: "twenty-five" for
    "twenty five", "24 hours" for "twenty four", "0 degrees Celsius" for
    "zero degrees celsius". The model was right every time and the scorer was
    measuring orthography. Numbers are folded to digits and compound number
    words joined, so all three forms agree.
    """
    import re as _re
    t = _re.sub(r"[^a-z0-9 ]+", " ", (text or "").lower())
    toks = [_NUM.get(w, w) for w in t.split()]
    # "20" + "5" (from twenty-five) reads as 25
    out, i = [], 0
    while i < len(toks):
        if (i + 1 < len(toks) and toks[i].isdigit() and toks[i + 1].isdigit()
                and len(toks[i]) > len(toks[i + 1]) and int(toks[i]) % 10 == 0):
            out.append(str(int(toks[i]) + int(toks[i + 1])))
            i += 2
        else:
            out.append(toks[i])
            i += 1
    return " ".join(out)


def run_cases12(transcriber, node_id: str, qa_prompt):
    """Free-running spoken QA — the whole pipeline, from PCM.

    This gate must NOT carry the transcription instruction. With it applied the
    model transcribes "What is the capital of France?" instead of answering it,
    and scores 0/12 while behaving perfectly.
    """
    import soundfile as sf

    qa_prompt()          # swap the transcription instruction for a QA one

    cases = json.loads((CASES12 / "cases.json").read_text())
    rows, correct, times = [], 0, []
    for case in cases:
        wav = CASES12 / f"{case['key']}.wav"
        if not wav.is_file():
            continue
        pcm, _ = sf.read(wav, dtype="float32")
        if pcm.ndim > 1:
            pcm = pcm[:, 0]
        t0 = time.perf_counter()
        reply, _ = transcriber.transcribe(pcm)
        ms = (time.perf_counter() - t0) * 1000
        low = _canon(reply)
        ok = any(_canon(a) in low for a in case["answers"])
        correct += int(ok)
        times.append(ms)
        rows.append({"case": case["key"], "ok": ok, "ms": ms,
                     "reply": reply.strip()})
    return {"n": len(rows), "correct": correct,
            "median_ms": float(np.median(times)) if times else None,
            "rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--node", default="stock-whisper-medium-stream-bargein-93h")
    ap.add_argument("--label", default=None)
    ap.add_argument("--adapter", default=None,
                    help="score a CANDIDATE adapter with this node's encoder, "
                         "before it has earned its own node. The node still "
                         "supplies the encoder, so the pairing stays honest.")
    ap.add_argument("--gates", default="all",
                    help="comma-separated gate names, or 'all'")
    ap.add_argument("--skip-cases12", action="store_true")
    ap.add_argument("--lockbox", action="store_true",
                    help="ONE-SHOT: spend the test-clean lockbox on this "
                         "candidate. Only for a model already selected.")
    ap.add_argument("--force-gpu", action="store_true")
    args = ap.parse_args()

    if os.environ.get("JAEGER_GPU_WINDOW") != "YES" and not args.force_gpu:
        raise SystemExit("REFUSING: set JAEGER_GPU_WINDOW=YES only when the "
                         "GPU is assigned to this agent.")

    from node_registry import discover, verify_weights
    node = discover(ROOT / "nodes")[args.node]
    if args.adapter:
        adapter_path = Path(args.adapter).resolve()
        if not adapter_path.is_file():
            raise SystemExit(f"no such adapter: {adapter_path}")
    else:
        verify_weights(node)
        adapter_path = node.local_path(node.manifest["adapter"]["path"])
    label = args.label or f"{args.node}-{time.strftime('%Y%m%d')}"
    print(f"node {args.node}\nadapter {adapter_path.name}", flush=True)

    print("\n=== leakage preflight ===")
    leaked = leaked_gates()

    wanted = ([] if not args.gates.strip()
              else list(GATES) if args.gates == "all"
              else [g for g in args.gates.split(",") if g.strip()])
    todo = []
    for gate in wanted:
        if gate not in GATES:
            raise SystemExit(f"unknown gate {gate}")
        if gate in leaked:
            print(f"\nDROPPING {gate}: this model trained on it — a number "
                  f"here would be invalid, not merely optimistic.")
            continue
        todo.append(gate)

    from gpu_guard import refuse_gpu_contention
    refuse_gpu_contention(args.force_gpu)
    import gemmaomni_adapter as ca
    import mlx_audio_streaming as mas

    spec = node.encoder_spec()
    t = ca.CleanroomTranscriber(
        adapter_path,
        encoder={"source": spec["source"], "output_dim": spec["output_dim"]})
    t.prepare_worker()
    t._base_max_tokens = t.max_tokens
    def set_instruction(text: str):
        rendered = t.tokenizer.apply_chat_template(
            [{"role": "user", "content": mas.AUDIO_MARKER + text}],
            tokenize=False, add_generation_prompt=True)
        pre, suf = rendered.split(mas.AUDIO_MARKER, 1)
        t.prefix_ids = t.tokenizer.encode(pre, add_special_tokens=False)
        t.suffix_ids = t.tokenizer.encode(suf, add_special_tokens=False)

    def set_qa_prompt():
        set_instruction("Answer the spoken question in one short sentence.")

    # WER gates: the same task instruction the matched evaluation used
    set_instruction("Transcribe the audio exactly. Reply with the transcript only.")

    RESULTS.mkdir(parents=True, exist_ok=True)
    digest = sha256(adapter_path)
    summary = {}

    def emit(gate: str, payload: dict, split_rel: str):
        doc = {"adapter": str(adapter_path), "adapter_sha256": digest,
               "node": args.node, "encoder": spec["id"],
               "split": split_rel.split("/")[-1],
               "id_file": str(SHARED / split_rel / "manifest.jsonl"),
               "architecture": node.manifest["adapter"]["architecture"],
               **payload}
        (RESULTS / f"{label}-{gate}.json").write_text(json.dumps(doc, indent=2))

    for gate in todo:
        rel, n, expect = GATES[gate]
        rows = load_rows(rel, n)
        print(f"\n=== {gate}: {len(rows)} clips ===", flush=True)
        res = run_wer_gate(t, mas, rows, expect, gate)
        emit(gate, res, rel)
        summary[gate] = res["wer"]
        print(f"  {gate}: WER {100*res['wer']:.3f}%  "
              f"({res['edits']} edits / {res['reference_words']} words)")

    if not args.skip_cases12:
        print("\n=== cases12 (free-running spoken QA) ===", flush=True)
        res = run_cases12(t, args.node, set_qa_prompt)
        emit("cases12", res, "research/cases12")
        summary["cases12"] = f"{res['correct']}/{res['n']}"
        print(f"  cases12: {res['correct']}/{res['n']} correct, "
              f"median {res['median_ms']:.0f} ms")

    if args.lockbox:
        rel, n, _ = LOCKBOX
        print(f"\n=== LOCKBOX (one-shot, {n} clips) ===", flush=True)
        res = run_wer_gate(t, mas, load_rows(rel, n), None, "lockbox")
        emit("testclean2603", res, rel)
        summary["lockbox_test_clean"] = res["wer"]
        print(f"  lockbox: WER {100*res['wer']:.3f}%")

    print("\n=== SUMMARY ===")
    for gate, value in sorted(summary.items(),
                              key=lambda kv: kv[1] if isinstance(kv[1], float) else -1):
        print(f"  {gate:18s} "
              f"{f'{100*value:.3f}%' if isinstance(value, float) else value}")

    # SPREAD is the headline for a model meant to work across domains. A good
    # mean hides a domain the model cannot handle, and an assistant is judged
    # by its worst common case, not its average one.
    wers = [v for v in summary.values() if isinstance(v, float)]
    if len(wers) > 1:
        spread = 100 * (max(wers) - min(wers))
        print(f"\n  best {100*min(wers):.2f}%   worst {100*max(wers):.2f}%   "
              f"SPREAD {spread:.1f} pts")
        print(f"  mean {100*sum(wers)/len(wers):.2f}%   "
              f"worst-case is what a user actually hits")
    print(f"\nresults -> {RESULTS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
