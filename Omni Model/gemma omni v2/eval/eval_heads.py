#!/usr/bin/env python3
"""Honest head metrics. Frame accuracy lies on sparse events — a head that
never fires scores ~99% on speaker_change. Report precision/recall/F1 against
an always-negative baseline."""
import json, sys
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))
from paths import CACHE, CHECKPOINTS  # noqa: E402
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT))
from streaming_adapter import build_streaming_adapter, HEADS
import mlx.core as mx

rows = [json.loads(l) for l in (CACHE / "overlap_train/manifest.jsonl").read_text().splitlines() if l.strip()]
rows = [r for r in rows if r.get("feature")][-300:]     # tail = least-trained
ck = Path(__file__).resolve().parent / "checkpoints/adapter_streaming_heads.npz"
with np.load(ck, allow_pickle=False) as z: arrays = {k: z[k] for k in z.files}
ad = build_streaming_adapter(int(arrays["hidden"][0]), arrays=arrays, causal=True)

stats = {h: {"tp":0,"fp":0,"fn":0,"tn":0} for h in HEADS}
by_scen = {}
for r in rows:
    feat = np.load(r["feature"]).astype(np.float32)
    _, lg = ad.perceive(mx.array(feat))
    for h in HEADS:
        n = lg[h].shape[0]
        y = np.array(r[h][:n]); p = (np.array(lg[h])[:len(y)] > 0).astype(int)
        s = stats[h]
        s["tp"] += int(((p==1)&(y==1)).sum()); s["fp"] += int(((p==1)&(y==0)).sum())
        s["fn"] += int(((p==0)&(y==1)).sum()); s["tn"] += int(((p==0)&(y==0)).sum())
    if r["scenario"] == "barge_in":
        n = lg["overlap"].shape[0]; y = np.array(r["overlap"][:n])
        p = (np.array(lg["overlap"])[:len(y)] > 0).astype(int)
        d = by_scen.setdefault("barge_in", [0,0])
        d[0] += int(((p==1)&(y==1)).sum()); d[1] += int(y.sum())
print(f"held-out mixes: {len(rows)}\n")
for h in HEADS:
    s = stats[h]; tot = sum(s.values()); pos = s["tp"]+s["fn"]
    prec = s["tp"]/max(1,s["tp"]+s["fp"]); rec = s["tp"]/max(1,pos)
    f1 = 2*prec*rec/max(1e-9,prec+rec)
    print(f"{h:15s} positives {100*pos/tot:5.1f}% of frames")
    print(f"                precision {100*prec:5.1f}%  recall {100*rec:5.1f}%  F1 {100*f1:5.1f}%")
    print(f"                always-negative baseline accuracy would be {100*(tot-pos)/tot:.1f}%\n")
if "barge_in" in by_scen:
    d = by_scen["barge_in"]
    print(f"BARGE-IN detection: {100*d[0]/max(1,d[1]):.1f}% of true overlap frames caught")
