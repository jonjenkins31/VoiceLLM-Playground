#!/usr/bin/env python3
"""Turn a pooled WER into a diagnosis.

A single pooled number answers "how good" and refuses to answer "why", and the
two failure shapes it hides are opposite in every way that matters:

  * BROAD  — most clips are somewhat wrong. The model genuinely does not
    handle the domain; the fix is training data.
  * NARROW — most clips are fine and a few are catastrophic (a hallucinated
    paragraph against a six-word reference can exceed 100% WER on its own).
    The fix is a length guard or a decode blocker, and adding training data
    would waste a week.

Same pooled WER, opposite remedies. So this reports the per-clip distribution,
concentration (what share of all errors the worst 10% of clips contribute),
and the specific worst offenders — then names which shape it sees.

Also breaks results down by duration and speaker, because "short clips fail"
and "two speakers fail" are both common and both invisible in a pooled mean.

Reads the result JSONs written by benchmark_suite.py, and equally the
parallel effort's files — the schemas agree on what matters (`rows` with a
reference, a hypothesis, and an edit count).

    python eval/analyze_results.py <result.json> [more.json ...]
    python eval/analyze_results.py --dir benchmark_results
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def words(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]+", " ", (text or "").lower()).split()


def per_clip(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        ref = r.get("reference") or r.get("ref") or ""
        hyp = r.get("hypothesis") or r.get("hyp") or r.get("reply") or ""
        n = r.get("reference_words") or len(words(ref))
        if not n:
            continue
        edits = r.get("edits")
        if edits is None:
            # the parallel effort reports a per-clip WER fraction instead of an
            # edit count; recover edits so both schemas analyse identically
            w = r.get("wer")
            if w is None:
                continue
            edits = int(round(float(w) * n))
        out.append({"id": r.get("id", "?"), "wer": 100.0 * edits / n,
                    "edits": edits, "n": n, "ref": ref, "hyp": hyp,
                    "seconds": r.get("seconds"), "speaker": r.get("speaker")})
    return out


def describe(name: str, clips: list[dict]) -> None:
    if not clips:
        print(f"\n{name}: no per-clip rows")
        return
    wers = np.array([c["wer"] for c in clips])
    edits = np.array([c["edits"] for c in clips])
    total_edits, total_words = int(edits.sum()), sum(c["n"] for c in clips)
    pooled = 100.0 * total_edits / max(1, total_words)

    order = np.argsort(-edits)
    top10 = order[: max(1, len(clips) // 10)]
    concentration = 100.0 * edits[top10].sum() / max(1, total_edits)
    exact = int((edits == 0).sum())

    print(f"\n{'='*72}\n{name}")
    print(f"  pooled WER      {pooled:6.2f}%   ({total_edits} edits / {total_words} words)")
    print(f"  per-clip WER    median {np.median(wers):6.2f}%   "
          f"p90 {np.percentile(wers,90):6.2f}%   max {wers.max():7.2f}%")
    print(f"  exact clips     {exact}/{len(clips)} ({100*exact/len(clips):.0f}%)")
    print(f"  worst 10% of clips carry {concentration:.0f}% of all errors")

    # the diagnosis: broad degradation or a few catastrophes?
    median = float(np.median(wers))
    if concentration > 60 and median < pooled * 0.6:
        shape = ("NARROW — a few clips dominate. Look at the offenders below "
                 "before adding data; a decode/length guard may fix most of it.")
    elif median > pooled * 0.8:
        shape = ("BROAD — the typical clip is about as wrong as the average. "
                 "This is a genuine domain gap; training data is the lever.")
    else:
        shape = "MIXED — both a domain gap and some catastrophic clips."
    print(f"  shape: {shape}")

    # hallucination check: hypothesis far longer than reference
    runaway = [c for c in clips if c["hyp"] and len(words(c["hyp"])) > 2 * c["n"] + 5]
    if runaway:
        print(f"  runaway outputs {len(runaway)}/{len(clips)} clips emit >2x the "
              f"reference length — hallucination, not mistranscription")

    for bucket, lo, hi in (("< 3 s", 0, 3), ("3-8 s", 3, 8), ("> 8 s", 8, 1e9)):
        sel = [c for c in clips if c.get("seconds") and lo <= c["seconds"] < hi]
        if len(sel) >= 3:
            e = sum(c["edits"] for c in sel)
            w = sum(c["n"] for c in sel)
            print(f"  {bucket:8s} {len(sel):4d} clips  WER {100.0*e/max(1,w):6.2f}%")

    speakers: dict[str, list[dict]] = {}
    for c in clips:
        if c.get("speaker"):
            speakers.setdefault(str(c["speaker"]), []).append(c)
    if len(speakers) > 2:
        rates = {s: 100.0 * sum(x["edits"] for x in v) / max(1, sum(x["n"] for x in v))
                 for s, v in speakers.items() if len(v) >= 2}
        if len(rates) > 2:
            best = min(rates.values())
            worst = max(rates.values())
            print(f"  across {len(rates)} speakers: best {best:.1f}%  "
                  f"worst {worst:.1f}%  spread {worst-best:.1f} pts")

    print("  worst clips:")
    for i in order[:3]:
        c = clips[int(i)]
        print(f"    {c['wer']:6.1f}%  ({c['edits']}/{c['n']} words)  {c['id']}")
        print(f"        ref: {c['ref'][:88]}")
        print(f"        hyp: {c['hyp'][:88]}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--dir", type=Path, default=None,
                    help="analyse every *.json in a directory")
    args = ap.parse_args()

    paths = list(args.files)
    if args.dir:
        paths += sorted(args.dir.glob("*.json"))
    if not paths:
        paths = sorted((ROOT / "benchmark_results").glob("*.json"))
    if not paths:
        raise SystemExit("no result files given")

    summary = []
    for path in paths:
        try:
            doc = json.loads(path.read_text())
        except Exception as exc:
            print(f"{path.name}: unreadable ({exc})")
            continue
        rows = doc.get("rows") or doc.get("per_clip") or []
        clips = per_clip(rows)
        describe(f"{path.stem}   [{doc.get('split', '?')}]", clips)
        if clips:
            e = sum(c["edits"] for c in clips)
            w = sum(c["n"] for c in clips)
            summary.append((path.stem, 100.0 * e / max(1, w), len(clips)))

    if len(summary) > 1:
        print(f"\n{'='*72}\nACROSS GATES (the number a single split cannot give you)")
        for name, wer, n in sorted(summary, key=lambda x: -x[1]):
            print(f"  {wer:7.2f}%  {n:5d} clips  {name}")
        vals = [w for _, w, _ in summary]
        print(f"\n  best {min(vals):.2f}%  worst {max(vals):.2f}%  "
              f"spread {max(vals)-min(vals):.1f} pts across domains")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
