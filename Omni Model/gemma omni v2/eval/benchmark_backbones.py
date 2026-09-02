#!/usr/bin/env python3
"""Fair, process-isolated MiniCPM-o Qwen-vs-Gemma backbone benchmark.

The simplex phase forces an answer from identical reference/question audio and
measures load, audio prefill, decode, text quality, repetition, and generated
WAVs.  The optional duplex phase invokes the real wall-clock-paced GUI selftest
and measures native LISTEN/SPEAK decisions.  Capability gates are deliberately
reported beside speed: missing or wrong speech is never treated as a win.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import re
import resource
import shutil
import statistics
import subprocess
import sys
import threading
import time
from collections import Counter
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parents[1]
FULL_DUPLEX = REPO / "Omni Model" / "Full Duplex APP"
GUI = FULL_DUPLEX / "omni_duplex_gui.py"
VENV_PYTHON = REPO / ".venv" / "bin" / "python"
ORIGINAL = Path.home() / "models/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-Q8_0.gguf"
HYBRID = Path.home() / "models/gemma-omni-yolo/gemma-4-E4B-it-Q4_K_M.gguf"
MODELS = {"original": ORIGINAL, "hybrid": HYBRID}
QUESTION = REPO / "Omni Model" / "Minicpm 4.5o " / "assets" / "question.wav"
REFERENCE = REPO / "Omni Model" / "Minicpm 4.5o " / "assets" / "ref_english.wav"
DEFAULT_RESULTS = ROOT / "benchmark-results"


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def repetition_fraction(text: str, n: int = 4) -> float:
    tokens = words(text)
    grams = [tuple(tokens[i : i + n]) for i in range(max(0, len(tokens) - n + 1))]
    if not grams:
        return 0.0
    return 1.0 - len(set(grams)) / len(grams)


def compact_text(text: str, limit: int = 100) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def component_manifest(llm: Path) -> dict:
    root = llm.parent
    components = {
        "llm": llm,
        "audio": root / "audio/MiniCPM-o-4_5-audio-F16.gguf",
        "vision": root / "vision/MiniCPM-o-4_5-vision-F16.gguf",
        "tts": root / "tts/MiniCPM-o-4_5-tts-F16.gguf",
        "tts_projector": root / "tts/MiniCPM-o-4_5-projector-F16.gguf",
        "token2wav": root / "token2wav-gguf",
    }
    result = {}
    for name, path in components.items():
        resolved = path.resolve() if path.exists() else path
        result[name] = {
            "path": str(path),
            "resolved": str(resolved),
            "exists": path.exists(),
            "bytes": resolved.stat().st_size if resolved.exists() else None,
        }
    return result


def peak_rss_mb() -> float:
    # macOS reports ru_maxrss in bytes (Linux reports KiB).
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value / (1024 * 1024) if sys.platform == "darwin" else value / 1024


def wav_summary(root: Path) -> dict:
    import soundfile as sf

    paths = sorted(root.rglob("wav_*.wav"))
    readable = 0
    duration = 0.0
    total_bytes = 0
    for path in paths:
        total_bytes += path.stat().st_size
        try:
            info = sf.info(path)
            duration += info.frames / info.samplerate
            readable += 1
        except Exception:
            pass
    return {
        "wav_count": len(paths),
        "readable_wav_count": readable,
        "audio_duration_s": duration,
        "audio_bytes": total_bytes,
    }


def wait_for_audio_settle(root: Path, timeout_s: float) -> bool:
    """Wait for the asynchronous TTS writer's explicit completion marker."""
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        if any(root.rglob("generation_done.flag")):
            return True
        time.sleep(0.05)
    return False


def worker(args) -> int:
    """Run one simplex case. All engine chatter is redirected to its own log."""
    result_path = args.result
    run_dir = result_path.parent
    output_dir = run_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    engine_log = run_dir / "engine.log"
    result = {
        "model": args.model_name,
        "model_path": str(args.model_path),
        "phase": "simplex",
        "ok": False,
        "components": component_manifest(args.model_path),
    }

    log_fd = os.open(engine_log, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    saved_stdout, saved_stderr = os.dup(1), os.dup(2)
    os.dup2(log_fd, 1)
    os.dup2(log_fd, 2)
    os.close(log_fd)
    engine = None
    watcher_stop = threading.Event()
    first_audio = {"at": None}

    def watch_audio():
        while not watcher_stop.wait(0.01):
            if any(p.stat().st_size > 44 for p in output_dir.rglob("wav_*.wav")):
                first_audio["at"] = time.perf_counter()
                return

    try:
        sys.path.insert(0, str(FULL_DUPLEX))
        os.environ["OMNI_LLM_GGUF"] = str(args.model_path)
        import omni_duplex_gui as gui

        started = time.perf_counter()
        engine = gui.OmniNative(
            args.model_path,
            output_dir,
            media_type=gui.MEDIA_AUDIO,
            language="en",
            duplex=False,
        )
        after_load = time.perf_counter()

        prompt_mode = "engine_qwen_english"
        if args.model_name == "hybrid":
            setter = getattr(engine.lib, "omni_c_set_system_prompt")
            setter.restype = None
            setter.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            setter(
                engine.ctx,
                (
                    "You are a helpful English voice assistant. The audio is the user "
                    "speaking to you. Answer their question briefly in English."
                    "<end_of_turn>\n<start_of_turn>user\n"
                ).encode(),
            )
            prompt_mode = "gemma_native_outer_prompt_engine_inner_fragments"

        t0 = time.perf_counter()
        engine.lib.omni_c_stream_prefill(engine.ctx, str(REFERENCE).encode(), 0)
        after_ref = time.perf_counter()
        prefill_ok = engine.lib.omni_c_stream_prefill(
            engine.ctx, str(QUESTION).encode(), 1
        )
        after_question = time.perf_counter()
        if not prefill_ok:
            raise RuntimeError("question prefill failed")

        watcher = threading.Thread(target=watch_audio, daemon=True)
        watcher.start()
        decode_start = time.perf_counter()
        decode_ok = engine.lib.omni_c_stream_decode(
            engine.ctx, str(output_dir).encode(), 0
        )
        decode_end = time.perf_counter()
        if not decode_ok:
            raise RuntimeError("decode failed")

        # Wait for the asynchronous TTS writer when available. A failed hybrid
        # TTS should return false/empty rather than fabricate zero latency.
        drain_start = time.perf_counter()
        drain_ok = False
        try:
            drain = engine.lib.omni_c_drain_audio
            drain.restype = ctypes.c_int
            drain.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
            drain_ok = bool(drain(engine.ctx, args.drain_timeout * 1000, 800))
        except AttributeError:
            pass
        drain_end = time.perf_counter()

        # drain_audio synchronizes the native audio queue, but Token2Wav writes
        # its file on a later worker.  Do not score voice until that file has
        # either stabilized or the explicit settle timeout has elapsed.
        audio_settled = wait_for_audio_settle(output_dir, args.audio_settle_timeout)
        inference_end = time.perf_counter()
        watcher_stop.set()
        watcher.join(timeout=1)

        buffer = ctypes.create_string_buffer(4096)
        fragments = []
        while engine.lib.omni_c_pop_text(engine.ctx, buffer, len(buffer)):
            fragment = buffer.value.decode(errors="replace")
            if not fragment.startswith("__"):
                fragments.append(fragment)
        text = "".join(fragments)
        token_words = words(text)
        template_markers = [
            marker
            for marker in ("<|im_start|>", "<|tts_bos|>", "<start_of_turn>", "<|im_end|>")
            if marker in text
        ]
        audio = wav_summary(output_dir)
        keyword_pass = args.expected_answer.lower() in text.lower()
        audio_pass = audio["readable_wav_count"] > 0 and audio["audio_duration_s"] > 0
        result.update(
            {
                "ok": True,
                "prompt_mode": prompt_mode,
                "load_s": after_load - started,
                "reference_prefill_s": after_ref - t0,
                "question_prefill_s": after_question - after_ref,
                "decode_s": decode_end - decode_start,
                "drain_s": drain_end - drain_start,
                "audio_settle_s": inference_end - drain_end,
                "audio_settled": audio_settled,
                "total_inference_s": inference_end - t0,
                "first_audio_s": (
                    first_audio["at"] - decode_start if first_audio["at"] is not None else None
                ),
                "decode_ok": bool(decode_ok),
                "drain_ok": drain_ok,
                "text": text,
                "text_preview": compact_text(text),
                "text_chunks": len(fragments),
                "word_count": len(token_words),
                "unique_word_ratio": (
                    len(set(token_words)) / len(token_words) if token_words else 0.0
                ),
                "repetition_4gram_fraction": repetition_fraction(text),
                "template_markers": template_markers,
                "expected_answer": args.expected_answer,
                "semantic_pass": keyword_pass,
                "audio_pass": audio_pass,
                "usable_pass": keyword_pass and audio_pass and not template_markers,
                "peak_rss_mb": peak_rss_mb(),
                **audio,
            }
        )
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["peak_rss_mb"] = peak_rss_mb()
    finally:
        watcher_stop.set()
        if engine is not None:
            try:
                engine.close()
            except Exception:
                pass
        os.dup2(saved_stdout, 1)
        os.dup2(saved_stderr, 2)
        os.close(saved_stdout)
        os.close(saved_stderr)
        result_path.write_text(json.dumps(result, indent=2) + "\n")
    return 0 if result.get("ok") else 1


def run_worker(model_name: str, model_path: Path, run_dir: Path, args) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    result_path = run_dir / "simplex.json"
    command = [
        str(VENV_PYTHON),
        str(Path(__file__).resolve()),
        "--worker",
        "--model-name",
        model_name,
        "--model-path",
        str(model_path),
        "--result",
        str(result_path),
        "--expected-answer",
        args.expected_answer,
        "--drain-timeout",
        str(args.drain_timeout),
        "--audio-settle-timeout",
        str(args.audio_settle_timeout),
    ]
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            command,
            cwd=FULL_DUPLEX,
            text=True,
            capture_output=True,
            timeout=args.timeout,
        )
        if not result_path.exists():
            return {
                "model": model_name,
                "phase": "simplex",
                "ok": False,
                "error": f"worker exited {completed.returncode} without a result",
                "stderr": completed.stderr[-2000:],
            }
        result = json.loads(result_path.read_text())
        result["worker_returncode"] = completed.returncode
        result["process_wall_s"] = time.perf_counter() - started
        return result
    except subprocess.TimeoutExpired:
        return {
            "model": model_name,
            "phase": "simplex",
            "ok": False,
            "timeout": True,
            "process_wall_s": time.perf_counter() - started,
            "error": f"exceeded {args.timeout}s watchdog",
        }


def run_duplex(model_name: str, model_path: Path, run_dir: Path, args) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["OMNI_LLM_GGUF"] = str(model_path)
    command = [str(VENV_PYTHON), str(GUI), "--selftest", str(args.duplex_seconds)]
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            command,
            cwd=FULL_DUPLEX,
            env=env,
            text=True,
            capture_output=True,
            timeout=args.timeout,
        )
        wall = time.perf_counter() - started
        output = completed.stdout + completed.stderr
        (run_dir / "duplex_console.txt").write_text(output)
        live_log = FULL_DUPLEX / "runtime/engine.log"
        if live_log.exists():
            shutil.copy2(live_log, run_dir / "duplex_engine.log")
        decision_ms = [
            float(value)
            for value in re.findall(r"\[(?:SPEAK |listen)\]\s+([0-9.]+)ms", output)
        ]
        speak_lines = re.findall(r"\[SPEAK \]\s+[0-9.]+ms\s*(.*)", output)
        summary = re.search(
            r"(\d+) frames pushed .* -> (\d+) listen, (\d+) SPEAK", output
        )
        pushed, listens, speaks = (map(int, summary.groups()) if summary else (0, 0, 0))
        text = " ".join(speak_lines)
        return {
            "model": model_name,
            "phase": "duplex",
            "ok": completed.returncode == 0,
            "returncode": completed.returncode,
            "process_wall_s": wall,
            "frames_pushed": pushed,
            "listen_decisions": listens,
            "speak_decisions": speaks,
            "speak_pass": speaks > 0,
            "decision_median_ms": statistics.median(decision_ms) if decision_ms else None,
            "decision_p95_ms": (
                sorted(decision_ms)[max(0, math.ceil(0.95 * len(decision_ms)) - 1)]
                if decision_ms
                else None
            ),
            "text": text,
            "text_preview": compact_text(text),
            "semantic_pass": args.expected_answer.lower() in text.lower(),
            "repetition_4gram_fraction": repetition_fraction(text),
        }
    except subprocess.TimeoutExpired as exc:
        output = (exc.stdout or "") + (exc.stderr or "")
        if isinstance(output, bytes):
            output = output.decode(errors="replace")
        (run_dir / "duplex_console.txt").write_text(output)
        return {
            "model": model_name,
            "phase": "duplex",
            "ok": False,
            "timeout": True,
            "process_wall_s": time.perf_counter() - started,
            "error": f"exceeded {args.timeout}s watchdog",
        }


def fmt(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}"


def markdown_report(results: list[dict], args, run_root: Path) -> str:
    simplex = [r for r in results if r["phase"] == "simplex"]
    duplex = [r for r in results if r["phase"] == "duplex"]
    lines = [
        "# MiniCPM-o Qwen vs Gemma backbone benchmark",
        "",
        f"Generated: {datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"Identical input: `{QUESTION}`; expected answer keyword: `{args.expected_answer}`.",
        "",
        "A speed number is not a win unless the capability columns also pass.",
        "The original is Q8 (~8.1 GB); the Gemma hybrid is Q4 (~5 GB), so raw",
        "latency is not a precision-matched architecture comparison.",
        "",
    ]
    if simplex:
        lines.extend(
            [
                "## Forced-response simplex",
                "",
                "| Model | Usable | Paris | Voice | Load s | Audio prefill s | Decode s | First WAV s | Peak MB | Rep. | Output |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for row in simplex:
            prefill = (row.get("reference_prefill_s") or 0) + (row.get("question_prefill_s") or 0)
            lines.append(
                "| {model} | {usable} | {semantic} | {audio} | {load} | {prefill} | "
                "{decode} | {first} | {rss} | {rep} | {text} |".format(
                    model=row["model"],
                    usable="yes" if row.get("usable_pass") else "no",
                    semantic="yes" if row.get("semantic_pass") else "no",
                    audio="yes" if row.get("audio_pass") else "no",
                    load=fmt(row.get("load_s")),
                    prefill=fmt(prefill) if row.get("ok") else "—",
                    decode=fmt(row.get("decode_s")),
                    first=fmt(row.get("first_audio_s")),
                    rss=fmt(row.get("peak_rss_mb"), 0),
                    rep=fmt(row.get("repetition_4gram_fraction")),
                    text=compact_text(row.get("text_preview") or row.get("error", ""), 72).replace("|", "\\|"),
                )
            )
    if duplex:
        lines.extend(
            [
                "",
                "## Native full-duplex selftest",
                "",
                "| Model | SPEAK | Paris | Frames | Median decision ms | p95 ms | Wall s | Output |",
                "|---|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for row in duplex:
            lines.append(
                "| {model} | {speak} | {semantic} | {frames} | {median} | {p95} | {wall} | {text} |".format(
                    model=row["model"],
                    speak="yes" if row.get("speak_pass") else "no",
                    semantic="yes" if row.get("semantic_pass") else "no",
                    frames=row.get("frames_pushed", 0),
                    median=fmt(row.get("decision_median_ms"), 0),
                    p95=fmt(row.get("decision_p95_ms"), 0),
                    wall=fmt(row.get("process_wall_s")),
                    text=compact_text(row.get("text_preview") or row.get("error", ""), 72).replace("|", "\\|"),
                )
            )
    lines.extend(
        [
            "",
            "## Component interpretation",
            "",
            "- Vision resolves to the same MiniCPM-o F16 file in both roots.",
            "- Audio uses the same Whisper tower, but the hybrid GGUF has a trained 4096→2560 final projector.",
            "- TTS uses the same MiniCPM-o stack, but hybrid hidden states are not yet semantically aligned and its native loader still has 4096 assumptions.",
            "- The hybrid model root also lacks the original `token2wav-gguf` vocoder directory; link/copy it before scoring synthesized voice.",
            "- Therefore text correctness and speech validity must be closed before comparing conversational quality.",
            "",
            f"Raw JSON and per-run engine logs: `{run_root}`",
            "",
        ]
    )
    return "\n".join(lines)


def check() -> int:
    problems = []
    for name, path in {**MODELS, "question": QUESTION, "reference": REFERENCE, "python": VENV_PYTHON}.items():
        if not path.exists():
            problems.append(f"missing {name}: {path}")
    assert repetition_fraction("a b c d a b c d") > 0
    assert repetition_fraction("a b c") == 0
    if problems:
        print("\n".join(f"CHECK FAIL: {item}" for item in problems))
        return 1
    original = component_manifest(ORIGINAL)
    hybrid = component_manifest(HYBRID)
    print("benchmark_backbones --check ok")
    print("vision shared:", original["vision"]["resolved"] == hybrid["vision"]["resolved"])
    print("audio shared file:", original["audio"]["resolved"] == hybrid["audio"]["resolved"])
    print("tts shared file:", original["tts"]["resolved"] == hybrid["tts"]["resolved"])
    print(
        "token2wav present (original/hybrid):",
        original["token2wav"]["exists"],
        hybrid["token2wav"]["exists"],
    )
    return 0


def orchestrate(args) -> int:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    # Workers run from FULL_DUPLEX because the native shim loads adjacent
    # resources there.  Resolve the result root before spawning them so a
    # caller-supplied relative --output cannot silently split artifacts across
    # two directory trees and make a successful worker look missing.
    run_root = (args.output / stamp).resolve()
    run_root.mkdir(parents=True, exist_ok=False)
    selected = [name.strip() for name in args.models.split(",") if name.strip()]
    unknown = [name for name in selected if name not in MODELS]
    if unknown:
        raise SystemExit(f"unknown models: {', '.join(unknown)}")

    results = []
    phases = {phase.strip() for phase in args.phases.split(",") if phase.strip()}
    unknown_phases = phases - {"simplex", "duplex"}
    if unknown_phases:
        raise SystemExit(f"unknown phases: {', '.join(sorted(unknown_phases))}")
    if "duplex" in phases and not args.duplex_seconds:
        raise SystemExit("the duplex phase requires --duplex-seconds N")

    if "simplex" in phases:
        for name in selected:
            print(f"[{name}] simplex…", flush=True)
            row = run_worker(name, MODELS[name], run_root / name, args)
            results.append(row)
            print(
                f"  ok={row.get('ok')} semantic={row.get('semantic_pass')} "
                f"audio={row.get('audio_pass')} decode={fmt(row.get('decode_s'))}s "
                f"text={compact_text(row.get('text_preview') or row.get('error', ''), 80)!r}",
                flush=True,
            )
    if "duplex" in phases:
        for name in selected:
            print(f"[{name}] duplex {args.duplex_seconds}s wall-clock selftest…", flush=True)
            row = run_duplex(name, MODELS[name], run_root / name, args)
            results.append(row)
            print(
                f"  ok={row.get('ok')} SPEAK={row.get('speak_pass')} "
                f"semantic={row.get('semantic_pass')} median={fmt(row.get('decision_median_ms'), 0)}ms",
                flush=True,
            )

    payload = {
        "schema_version": 1,
        "generated_at": datetime.now().astimezone().isoformat(),
        "question": str(QUESTION),
        "expected_answer": args.expected_answer,
        "results": results,
    }
    json_path = run_root / "results.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n")
    report_path = run_root / "REPORT.md"
    report_path.write_text(markdown_report(results, args, run_root))
    print(f"report: {report_path}")
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", default="original,hybrid")
    p.add_argument("--expected-answer", default="Paris")
    p.add_argument("--timeout", type=int, default=300, help="watchdog seconds per process")
    p.add_argument("--drain-timeout", type=int, default=60)
    p.add_argument("--audio-settle-timeout", type=float, default=15.0)
    p.add_argument(
        "--phases",
        default="simplex",
        help="comma-separated benchmark phases: simplex,duplex",
    )
    p.add_argument(
        "--duplex-seconds",
        type=int,
        default=0,
        help="also run the wall-clock full-duplex selftest for this many seconds",
    )
    p.add_argument("--output", type=Path, default=DEFAULT_RESULTS)
    p.add_argument("--check", action="store_true")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--model-name", choices=sorted(MODELS), help=argparse.SUPPRESS)
    p.add_argument("--model-path", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--result", type=Path, help=argparse.SUPPRESS)
    return p


def main() -> int:
    args = parser().parse_args()
    if args.check:
        return check()
    if args.worker:
        if not args.model_name or not args.model_path or not args.result:
            raise SystemExit("worker requires --model-name, --model-path, and --result")
        return worker(args)
    return orchestrate(args)


if __name__ == "__main__":
    raise SystemExit(main())
