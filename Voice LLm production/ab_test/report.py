#!/usr/bin/env python3
"""Benchmark report across recorded sessions.

    python report.py                 # every session in results/
    python report.py --out report.md

Reads only what was written to disk, so a report can be regenerated later and
never depends on a live process. Missing measurements are printed as "—" rather
than as zeros: the whole point of the experiment is which numbers exist.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"

LABELS = {"A0": "Legacy sequential", "A1": "Legacy concurrent", "B": "MiniCPM-o 4.5"}
ORDER = ["A0", "A1", "B"]


def load_sessions(root: Path) -> list[dict]:
    out = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        meta_f, met_f = d / "metadata.json", d / "metrics.json"
        if not (meta_f.exists() and met_f.exists()):
            continue
        s = {"dir": d.name, "meta": json.loads(meta_f.read_text()),
             "metrics": json.loads(met_f.read_text())}
        r = d / "ratings.json"
        s["ratings"] = json.loads(r.read_text()) if r.exists() else None
        out.append(s)
    return out


def _median(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    n = len(xs)
    return xs[n // 2] if n % 2 else round((xs[n // 2 - 1] + xs[n // 2]) / 2, 1)


def _fmt(v, suffix=""):
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.0f}{suffix}" if suffix == " ms" else f"{v:.2f}{suffix}"
    return f"{v}{suffix}"


def aggregate(sessions: list[dict]) -> dict:
    by = defaultdict(lambda: defaultdict(list))
    for s in sessions:
        b = s["meta"].get("backend")
        if b not in LABELS:
            continue
        summ = s["metrics"].get("summary", {})
        for k in ("median_response_latency_ms", "median_perceived_latency_ms",
                  "median_endpoint_cost_ms", "median_interruption_latency_ms",
                  "median_recovery_latency_ms", "median_conversation_gap_ms",
                  "median_dead_air_ms"):
            by[b][k].append(summ.get(k))
        by[b]["failures"].append(s["metrics"].get("failure_total", 0))
        by[b]["cold_start_s"].append(s["meta"].get("cold_start_seconds"))
        sysrun = s["meta"].get("system_during_run") or {}
        by[b]["peak_rss_gb"].append(sysrun.get("peak_process_rss_gb"))
        by[b]["cpu_pct"].append(sysrun.get("mean_process_cpu_pct"))
        attr = s["metrics"].get("interruption_attribution", {})
        by[b]["model_barge_in"].append(attr.get("model_level_barge_in_demonstrated", False))
        by[b]["app_cancels"].append(attr.get("app_playback_cancellations", 0))
        by[b]["full_duplex"].append(s["meta"].get("full_duplex", False))
        if s["ratings"]:
            for dim, val in (s["ratings"].get("scores") or {}).items():
                by[b][f"score_{dim}"].append(val)
        by[b]["n_sessions"].append(1)
    return by


def render(sessions: list[dict]) -> str:
    by = aggregate(sessions)
    present = [b for b in ORDER if b in by]
    if not present:
        return "No sessions with both metadata.json and metrics.json found.\n"

    L: list[str] = ["# Jaeger Realtime Voice Benchmark", ""]
    L.append(f"Sessions analysed: {len(sessions)}")
    hw = sessions[0]["meta"].get("hardware", {})
    L.append(f"Machine: {hw.get('cpu', '?')}, {hw.get('ram_gb', '?')} GB, "
             f"{hw.get('inference_backend', '?')}")
    L.append("")

    rows = [
        ("Sessions", "n_sessions", lambda v: str(sum(x for x in v if x))),
        ("Cold start (s)", "cold_start_s", lambda v: _fmt(_median(v))),
        ("Response latency (ms)", "median_response_latency_ms", lambda v: _fmt(_median(v), " ms")),
        ("Perceived latency (ms)", "median_perceived_latency_ms", lambda v: _fmt(_median(v), " ms")),
        ("Endpoint cost (ms)", "median_endpoint_cost_ms", lambda v: _fmt(_median(v), " ms")),
        ("Barge-in stop (ms)", "median_interruption_latency_ms", lambda v: _fmt(_median(v), " ms")),
        ("Recovery (ms)", "median_recovery_latency_ms", lambda v: _fmt(_median(v), " ms")),
        ("Turn gap (ms)", "median_conversation_gap_ms", lambda v: _fmt(_median(v), " ms")),
        ("Dead air (ms)", "median_dead_air_ms", lambda v: _fmt(_median(v), " ms")),
        ("Peak RSS (GB)", "peak_rss_gb", lambda v: _fmt(_median(v))),
        ("Mean CPU (%)", "cpu_pct", lambda v: _fmt(_median(v))),
        ("Failures", "failures", lambda v: str(sum(x for x in v if x))),
        ("Full duplex", "full_duplex", lambda v: "yes" if any(v) else "no"),
        ("Model-level barge-in", "model_barge_in", lambda v: "yes" if any(v) else "no"),
        ("App-level cancels", "app_cancels", lambda v: str(sum(x for x in v if x))),
    ]

    L.append("| Metric | " + " | ".join(f"{b} {LABELS[b]}" for b in present) + " |")
    L.append("| --- | " + " | ".join("---" for _ in present) + " |")
    for title, key, fmt in rows:
        L.append(f"| {title} | " + " | ".join(fmt(by[b][key]) for b in present) + " |")

    score_keys = sorted({k for b in present for k in by[b] if k.startswith("score_")})
    if score_keys:
        L += ["", "## Subjective (1-10, blind)", "",
              "| Dimension | " + " | ".join(present) + " |",
              "| --- | " + " | ".join("---" for _ in present) + " |"]
        for k in score_keys:
            L.append(f"| {k[6:].replace('_', ' ').title()} | "
                     + " | ".join(_fmt(_median(by[b].get(k, []))) for b in present) + " |")
    else:
        L += ["", "## Subjective", "", "_No ratings recorded yet — run with `--blind`._"]

    L += ["", "## Answers", ""]

    a0 = _median(by.get("A0", {}).get("median_response_latency_ms", []))
    a1 = _median(by.get("A1", {}).get("median_response_latency_ms", []))
    b = _median(by.get("B", {}).get("median_response_latency_ms", []))

    def q(n, text):
        L.append(f"**{n}.** {text}")

    if a0 and a1:
        d = a0 - a1
        word = "faster" if d > 0 else "slower"
        q(1, f"A0 → A1 (architecture only, identical models): "
             f"{a0:.0f} ms → {a1:.0f} ms — **{abs(d):.0f} ms {word}** "
             f"({abs(100*d/a0):.0f}%). This is the gain from concurrency alone.")
    else:
        q(1, "A0 → A1: not measurable yet — need recorded sessions for both.")

    if a1 and b:
        d = a1 - b
        word = "faster" if d > 0 else "slower"
        q(2, f"A1 → B (model change, against the *optimised* cascade): "
             f"{a1:.0f} ms → {b:.0f} ms — **{abs(d):.0f} ms {word}** "
             f"({abs(100*d/a1):.0f}%). Comparing B against A0 instead would "
             f"overstate MiniCPM by crediting it with A1's concurrency work.")
    else:
        q(2, "A1 → B: not measurable yet.")

    model_bi = any(by.get("B", {}).get("model_barge_in", []))
    duplex = any(by.get("B", {}).get("full_duplex", []))
    q(3, "Did MiniCPM understand speech while generating speech? "
         + ("Yes — model_continued_receiving_audio recorded during playback."
            if duplex else
            "Not demonstrated. Sessions ran simplex, so audio was not ingested "
            "during playback at all."))
    q(4, "Did model-level barge-in work? "
         + ("Yes — model_detected_interruption recorded." if model_bi else
            "**No.** No model_detected_interruption event was ever recorded. "
            "Any stop observed was application-level cancellation."))
    app_cancels = sum(x for x in by.get("B", {}).get("app_cancels", []) if x)
    q(5, f"Did application-level playback cancellation work? "
         + (f"Yes — {app_cancels} cancellations recorded." if app_cancels else
            "Not exercised in these sessions."))

    if score_keys and "score_overall_preference" in score_keys:
        best = max(present, key=lambda x: _median(by[x].get("score_overall_preference", [])) or -1)
        q(6, f"Most natural by blind score: **{best} — {LABELS[best]}**.")
    else:
        q(6, "Most natural: no blind ratings recorded yet.")

    fails = {x: sum(v for v in by[x]["failures"] if v) for x in present}
    q(7, f"Most reliable: **{min(fails, key=fails.get)}** "
         f"(failure counts: {fails}).")
    q(8, "Recommendation: insufficient data — this line is filled in from "
         "measurements, not novelty. Run blind sessions across all three "
         "backends first."
      if not score_keys or not (a0 and a1 and b) else
      "Recommendation: see the latency table and blind scores above; prefer the "
      "backend that wins on measured latency AND blind preference, not the newest.")

    L.append("")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if not args.results.exists():
        print(f"no results directory at {args.results}")
        return 1
    text = render(load_sessions(args.results))
    if args.out:
        args.out.write_text(text)
        print(f"wrote {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
