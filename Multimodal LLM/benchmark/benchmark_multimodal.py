#!/usr/bin/env python3
"""Matched text, vision, memory, speech, latency, and audio-output benchmark.

Run Gemma's canonical or modular engine, score any conforming result file, or
compare two agents without requiring them to share an implementation.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import math
import os
import platform
import re
import statistics
import struct
import sys
import time
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MM_ROOT = HERE.parent
CASES_PATH = HERE / "cases.json"
DEFAULT_AUDIO = (Path.home() / "GITHUB/jaeger_agent_omni/research/cases12")
RESULTS = HERE / "results"
ASSETS = HERE / "assets"
TTS_RATE = 24000


def _json(path: Path):
    return json.loads(path.read_text())


def _canon(text: str) -> str:
    numbers = {
        "zero": "0", "one": "1", "two": "2", "three": "3",
        "four": "4", "five": "5", "six": "6", "seven": "7",
        "eight": "8", "nine": "9", "ten": "10", "seventeen": "17",
        "twenty": "20", "thirty": "30", "forty": "40",
    }
    words = re.sub(r"[^a-z0-9 ]+", " ", (text or "").lower()).split()
    words = [numbers.get(w, w) for w in words]
    out, i = [], 0
    while i < len(words):
        if (i + 1 < len(words) and words[i].isdigit()
                and words[i + 1].isdigit()
                and int(words[i]) >= 20 and int(words[i]) % 10 == 0
                and int(words[i + 1]) < 10):
            out.append(str(int(words[i]) + int(words[i + 1])))
            i += 2
        else:
            out.append(words[i])
            i += 1
    return " ".join(out)


def _matches(text: str, groups: list[list[str]], exact: str | None = None) -> bool:
    got = _canon(text)
    if exact is not None:
        return got == _canon(exact)
    padded = f" {got} "
    return all(any(f" {_canon(alias)} " in padded for alias in group)
               for group in groups)


def _edit_distance(a: list[str], b: list[str]) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        nxt = [i]
        for j, y in enumerate(b, 1):
            nxt.append(min(nxt[-1] + 1, row[j] + 1,
                           row[j - 1] + (x != y)))
        row = nxt
    return row[-1]


def _png(width: int, height: int, pixels: bytes) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(
            ">I", zlib.crc32(body) & 0xFFFFFFFF)
    rows = b"".join(b"\x00" + pixels[y * width * 3:(y + 1) * width * 3]
                    for y in range(height))
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2,
                                          0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b""))


def _generated_images() -> dict[str, bytes]:
    w = h = 256

    def canvas():
        return bytearray([255] * (w * h * 3))

    red = canvas()
    for y in range(64, 192):
        for x in range(64, 192):
            i = (y * w + x) * 3
            red[i:i + 3] = bytes((220, 25, 35))

    blue = canvas()
    for cx, cy in ((64, 128), (128, 128), (192, 128)):
        for y in range(cy - 25, cy + 26):
            for x in range(cx - 25, cx + 26):
                if (x - cx) ** 2 + (y - cy) ** 2 <= 25 ** 2:
                    i = (y * w + x) * 3
                    blue[i:i + 3] = bytes((25, 85, 220))
    return {
        "red_square": _png(w, h, bytes(red)),
        "three_blue_circles": _png(w, h, bytes(blue)),
    }


def prepare_assets() -> dict:
    ASSETS.mkdir(parents=True, exist_ok=True)
    made = {}
    for name, data in _generated_images().items():
        path = ASSETS / f"{name}.png"
        path.write_bytes(data)
        made[name] = {"path": str(path.relative_to(HERE)),
                      "sha256": hashlib.sha256(data).hexdigest()}
    packet = {
        "benchmark": _json(CASES_PATH)["benchmark"],
        "cases_file": "cases.json",
        "generated_assets": made,
        "result_contract": {
            "required_per_case": ["id", "modality", "response", "error"],
            "optional_per_case": ["transcript", "total_ms", "first_audio_ms",
                                  "audio_samples", "audio_rate"],
            "notes": "Set error to null on success. Times begin when the input is submitted."
        },
    }
    (HERE / "benchmark_packet.json").write_text(json.dumps(packet, indent=2) + "\n")
    return packet


def _load_engine_class(which: str):
    if which == "single":
        path = MM_ROOT / "gemma_multimodal.py"
        name = "benchmark_gemma_single"
        sys.path.insert(0, str(MM_ROOT))
    else:
        root = MM_ROOT / "gemma multimodal modular"
        path = root / "core/engine.py"
        name = "benchmark_gemma_modular"
        sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.GemmaMultimodal


class Recorder:
    def __init__(self):
        self.events = []
        self.started = 0.0

    def reset(self):
        self.events = []
        self.started = time.perf_counter()

    def __call__(self, event):
        self.events.append((time.perf_counter(), event))

    def result(self, case: dict, modality: str, error=None) -> dict:
        assistant = [e.text for _, e in self.events if e.kind == "assistant"]
        live = [e.text for _, e in self.events
                if e.kind == "live" and e.text and not e.text.endswith(" ▌")]
        audio = [np.asarray(e.data).reshape(-1) for _, e in self.events
                 if e.kind == "audio" and e.data is not None]
        first_audio = next((t for t, e in self.events if e.kind == "audio"), None)
        return {
            "id": case["id"], "modality": modality,
            "response": assistant[-1] if assistant else "",
            "transcript": live[0] if modality == "spoken" and live else None,
            "total_ms": round((time.perf_counter() - self.started) * 1000, 2),
            "first_audio_ms": (round((first_audio - self.started) * 1000, 2)
                               if first_audio is not None else None),
            "audio_samples": sum(x.size for x in audio), "audio_rate": TTS_RATE,
            "error": str(error) if error else None,
        }


def _clear_history(engine) -> None:
    history = getattr(engine, "_history", None)
    if history is not None:
        history.clear()


def _data_uri(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def _read_wav(path: Path) -> np.ndarray:
    import soundfile as sf
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio[:, 0]
    if sr != 16000:
        old = np.arange(audio.size, dtype=np.float64)
        new = np.linspace(0, max(0, audio.size - 1),
                          int(audio.size * 16000 / sr))
        audio = np.interp(new, old, audio).astype(np.float32)
    return np.asarray(audio, np.float32)


def run_engine(which: str, suite: str, audio_dir: Path, output: Path) -> dict:
    cases = _json(CASES_PATH)
    prepare_assets()
    include = {"text", "memory", "vision", "spoken"}
    if suite == "quick":
        include.remove("spoken")
    rec = Recorder()
    Engine = _load_engine_class(which)
    engine = Engine(on_event=rec, want_vision="vision" in include,
                    play=False, audio_mode="plain")
    t0 = time.perf_counter()
    engine.load()
    load_ms = (time.perf_counter() - t0) * 1000
    rows = []

    def capture(case, modality, action):
        _clear_history(engine)
        rec.reset()
        error = None
        try:
            action()
        except Exception as exc:  # a failed case belongs in the result file
            error = f"{type(exc).__name__}: {exc}"
        row = rec.result(case, modality, error)
        rows.append(row)
        mark = "DONE" if not error else "ERROR"
        print(f"  {mark:<5} {case['id']:<28} {row['total_ms']:>9.0f} ms  "
              f"{row['response'][:70]}", flush=True)

    try:
        if "text" in include:
            for case in cases["text"]:
                capture(case, "text", lambda c=case: engine.send_text(c["prompt"]))
        if "memory" in include:
            for case in cases["memory"]:
                _clear_history(engine)
                engine.send_text(case["setup"])
                rec.reset()
                error = None
                try:
                    engine.send_text(case["prompt"])
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                rows.append(rec.result(case, "memory", error))
        if "vision" in include:
            for case in cases["vision"]:
                name = case["asset"].split(":", 1)[1]
                uri = _data_uri(ASSETS / f"{name}.png")
                capture(case, "vision",
                        lambda c=case, u=uri: (engine.attach_image(u),
                                               engine.send_text(c["prompt"])))
        if "spoken" in include:
            for case in cases["spoken"]:
                wav = audio_dir / case["wav"]
                if not wav.is_file():
                    rows.append({"id": case["id"], "modality": "spoken",
                                 "response": "", "transcript": None,
                                 "total_ms": None, "first_audio_ms": None,
                                 "audio_samples": 0, "audio_rate": TTS_RATE,
                                 "error": f"missing fixture: {wav}"})
                    continue
                audio = _read_wav(wav)

                def spoken_action(a=audio):
                    engine._started = time.time()
                    engine._followup_deadline = time.time() + 60
                    engine._on_turn(a)
                capture(case, "spoken", spoken_action)
    finally:
        shutdown = getattr(engine, "shutdown", None)
        if shutdown:
            shutdown()

    result = {
        "schema": "multimodal-agent-result-v1",
        "benchmark": cases["benchmark"],
        "engine": f"gemma-{which}", "suite": suite,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "load_ms": round(load_ms, 2), "cases": rows,
        "configuration": {"audio_mode": "plain", "play": False,
                          "temperature": 0.7, "max_tokens": 160},
        "environment": {"python": sys.version.split()[0],
                        "platform": platform.platform(),
                        "machine": platform.machine()},
    }
    result["summary"] = score_result(result, cases)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def score_result(result: dict, cases=None) -> dict:
    cases = cases or _json(CASES_PATH)
    definitions = {c["id"]: (modality, c)
                   for modality in ("text", "memory", "vision", "spoken")
                   for c in cases[modality]}
    by_modality = {}
    total_ok = total = errors = audio_ok = 0
    spoken_edits = spoken_words = 0
    for row in result.get("cases", []):
        if row.get("id") not in definitions:
            continue
        modality, case = definitions[row["id"]]
        ok = not row.get("error") and _matches(
            row.get("response", ""), case["answer_groups"], case.get("exact"))
        row["correct"] = bool(ok)
        total += 1
        total_ok += int(ok)
        errors += int(bool(row.get("error")))
        audio_ok += int((row.get("audio_samples") or 0) > 0)
        bucket = by_modality.setdefault(modality, {"correct": 0, "n": 0,
                                                   "first_audio_ms": [],
                                                   "total_ms": []})
        bucket["correct"] += int(ok)
        bucket["n"] += 1
        for key in ("first_audio_ms", "total_ms"):
            if row.get(key) is not None and math.isfinite(float(row[key])):
                bucket[key].append(float(row[key]))
        if modality == "spoken" and row.get("transcript"):
            ref = _canon(case["transcript"]).split()
            hyp = _canon(row["transcript"]).split()
            spoken_edits += _edit_distance(ref, hyp)
            spoken_words += len(ref)
    clean = {}
    for modality, values in by_modality.items():
        clean[modality] = {
            "correct": values["correct"], "n": values["n"],
            "accuracy": round(values["correct"] / max(1, values["n"]), 4),
            "median_first_audio_ms": (round(statistics.median(values["first_audio_ms"]), 2)
                                      if values["first_audio_ms"] else None),
            "median_total_ms": (round(statistics.median(values["total_ms"]), 2)
                                if values["total_ms"] else None),
        }
    return {
        "correct": total_ok, "n": total,
        "task_accuracy": round(total_ok / max(1, total), 4),
        "errors": errors,
        "audio_output_coverage": round(audio_ok / max(1, total), 4),
        "spoken_wer": (round(spoken_edits / spoken_words, 4)
                       if spoken_words else None),
        "by_modality": clean,
    }


def _fmt(value, suffix=""):
    return "—" if value is None else f"{value:,.2f}{suffix}"


def report(result: dict) -> str:
    s = score_result(result)
    lines = [f"# {result.get('engine', 'agent')} — multimodal benchmark",
             "", f"- Accuracy: **{s['correct']}/{s['n']} ({s['task_accuracy']:.1%})**",
             f"- Runtime errors: **{s['errors']}**",
             f"- Audio-output coverage: **{s['audio_output_coverage']:.1%}**",
             f"- Spoken-input WER: **{_fmt(s['spoken_wer'] * 100 if s['spoken_wer'] is not None else None, '%')}**",
             f"- Model load: **{_fmt(result.get('load_ms'), ' ms')}**", "",
             "| Modality | Correct | Accuracy | Median first audio | Median total |",
             "|---|---:|---:|---:|---:|"]
    for modality, m in s["by_modality"].items():
        lines.append(f"| {modality} | {m['correct']}/{m['n']} | {m['accuracy']:.1%} | "
                     f"{_fmt(m['median_first_audio_ms'], ' ms')} | "
                     f"{_fmt(m['median_total_ms'], ' ms')} |")
    return "\n".join(lines) + "\n"


def compare(a: dict, b: dict) -> str:
    sa, sb = score_result(a), score_result(b)
    lines = ["# Multimodal agent comparison", "",
             "Accuracy is the primary result. Latency is a tie-breaker only when "
             "the agents differ by at most one correct case.", "",
             "| Metric | " + a.get("engine", "baseline") + " | "
             + b.get("engine", "candidate") + " |",
             "|---|---:|---:|",
             f"| Correct | {sa['correct']}/{sa['n']} | {sb['correct']}/{sb['n']} |",
             f"| Task accuracy | {sa['task_accuracy']:.1%} | {sb['task_accuracy']:.1%} |",
             f"| Runtime errors | {sa['errors']} | {sb['errors']} |",
             f"| Spoken WER | {_fmt(sa['spoken_wer'] * 100 if sa['spoken_wer'] is not None else None, '%')} | {_fmt(sb['spoken_wer'] * 100 if sb['spoken_wer'] is not None else None, '%')} |",
             f"| Audio coverage | {sa['audio_output_coverage']:.1%} | {sb['audio_output_coverage']:.1%} |",
             f"| Model load | {_fmt(a.get('load_ms'), ' ms')} | {_fmt(b.get('load_ms'), ' ms')} |",
             "", "## Per-case differences", ""]
    ar = {r["id"]: r for r in a.get("cases", [])}
    br = {r["id"]: r for r in b.get("cases", [])}
    definitions = {c["id"]: c for k in ("text", "memory", "vision", "spoken")
                   for c in _json(CASES_PATH)[k]}
    for cid in sorted(set(ar) | set(br)):
        case = definitions.get(cid)
        if not case:
            continue
        ao = _matches(ar.get(cid, {}).get("response", ""), case["answer_groups"], case.get("exact"))
        bo = _matches(br.get(cid, {}).get("response", ""), case["answer_groups"], case.get("exact"))
        if ao != bo or ar.get(cid, {}).get("error") or br.get(cid, {}).get("error"):
            lines.append(f"- `{cid}`: {a.get('engine', 'A')}={'pass' if ao else 'fail'}, "
                         f"{b.get('engine', 'B')}={'pass' if bo else 'fail'}")
    if lines[-1] == "":
        lines.append("- No correctness differences.")
    return "\n".join(lines) + "\n"


def validate() -> int:
    cases = _json(CASES_PATH)
    ids = [c["id"] for key in ("text", "memory", "vision", "spoken")
           for c in cases[key]]
    assert len(ids) == len(set(ids)), "case IDs must be unique"
    packet = prepare_assets()
    assert len(packet["generated_assets"]) == 2
    for meta in packet["generated_assets"].values():
        assert (HERE / meta["path"]).read_bytes().startswith(b"\x89PNG")
    demo = {"engine": "contract-demo", "load_ms": 1,
            "cases": [{"id": "text_math", "modality": "text",
                       "response": "45", "error": None,
                       "audio_samples": 100, "first_audio_ms": 2,
                       "total_ms": 3}]}
    scored = score_result(demo, cases)
    assert scored["correct"] == 1 and scored["n"] == 1
    print(f"PASS: {len(ids)} unique cases; assets and result scorer valid")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("validate")
    sub.add_parser("prepare")
    run = sub.add_parser("run")
    run.add_argument("--engine", choices=("single", "modular"), default="modular")
    run.add_argument("--suite", choices=("quick", "full"), default="full")
    run.add_argument("--audio-dir", type=Path, default=DEFAULT_AUDIO)
    run.add_argument("--output", type=Path)
    score = sub.add_parser("score")
    score.add_argument("result", type=Path)
    score.add_argument("--output", type=Path)
    comp = sub.add_parser("compare")
    comp.add_argument("baseline", type=Path)
    comp.add_argument("candidate", type=Path)
    comp.add_argument("--output", type=Path)
    args = ap.parse_args()
    if args.command == "validate":
        return validate()
    if args.command == "prepare":
        print(json.dumps(prepare_assets(), indent=2))
        return 0
    if args.command == "run":
        out = args.output or (RESULTS / f"gemma_{args.engine}_{args.suite}_{time.strftime('%Y%m%d_%H%M%S')}.json")
        result = run_engine(args.engine, args.suite, args.audio_dir, out)
        rendered = report(result)
        report_path = out.with_suffix(".md")
        report_path.write_text(rendered)
        print("\n" + rendered)
        print(f"Raw result: {out}")
        print(f"Summary: {report_path}")
        return 0 if result["summary"]["errors"] == 0 else 2
    if args.command == "score":
        text = report(_json(args.result))
        if args.output:
            args.output.write_text(text)
            print(args.output)
        else:
            print(text, end="")
        return 0
    text = compare(_json(args.baseline), _json(args.candidate))
    if args.output:
        args.output.write_text(text)
        print(args.output)
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    rc = main()
    # llama.cpp's Metal backend can assert from its process-global static
    # destructor after every result has been flushed. The GUI uses the same
    # boundary. This is deliberately after main(): files, engine shutdown,
    # reports, and exception handling have all completed.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)
