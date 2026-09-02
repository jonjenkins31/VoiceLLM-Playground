#!/usr/bin/env python3
"""Refuse to start while another effort holds the GPU.

Lives in core/ because every stage needs it — training, evaluation and
benchmarking alike — and a guard that some entry points forget to import is
not a guard. It was previously a side-effect of importing the distiller,
which meant an eval script had to import a training module to be safe.

Concurrent Metal work does not merely slow things down, it corrupts
measurements: a 635 ms pipeline once recorded 48,514 ms.
"""
from __future__ import annotations


OTHER_REPO_JOBS = ("stock_whisper_gemma.py", "prepare_paired_audio.py",
                   "omni.py --bench", "training/run.sh", "research/sweep.sh",
                   # added after a 7GB bench.py run went undetected and would
                   # have had its timings corrupted by a concurrent start
                   "dev/benchmark/bench.py", "bench.py", "research/wer_corpus.py",
                   "jaeger_agent_omni.live", "jaeger_agent_omni.omni")


def refuse_gpu_contention(force: bool = False) -> None:
    """Refuse to start while the parallel effort holds the GPU.

    Concurrent Metal work does not just slow things down, it corrupts
    measurements: they recorded a 635 ms pipeline reading 48,514 ms. Their
    trainer already scans for OUR job names; this is the reciprocal check so
    neither side has to remember. Override with --force-gpu.
    """
    import os
    import re
    import subprocess
    try:
        ps = subprocess.run(["ps", "-Ao", "pid=,ppid=,command="],
                            capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return
    mine = {os.getpid(), os.getppid()}
    hits = set()
    for line in ps.splitlines():
        parts = line.split(None, 2)
        if len(parts) < 3:
            continue
        pid, ppid, cmd = parts
        # Skip our own process tree: this function's source lists the job
        # names, so a heredoc or -c invocation carrying it would match itself.
        if int(pid) in mine or int(ppid) in mine:
            continue
        if "refuse_gpu_contention" in cmd or "OTHER_REPO_JOBS" in cmd:
            continue
        # Must be a real interpreter invocation. A bare substring match hit
        # the other agent's IDE process, whose command line carried these job
        # names as pasted prompt TEXT — blocking legitimate work twice.
        if not re.match(r"^(\S*python[0-9.]*|/bin/bash|bash)\s", cmd):
            continue
        for job in OTHER_REPO_JOBS:
            if job in cmd:
                hits.add(job)
    hits = sorted(hits)
    if hits and not force:
        raise SystemExit(
            f"REFUSING to start: the parallel effort appears to be running "
            f"({', '.join(hits)}). Concurrent Metal work corrupts timing and "
            f"WER measurements on this machine. Wait, or pass --force-gpu.")
    if hits:
        print(f"WARNING: running alongside {', '.join(hits)} — timings and "
              f"WER from this run are not comparable", flush=True)

