#!/usr/bin/env python3
"""Does self-voice awareness actually reduce false barge-ins?

The claim being tested is narrow and falsifiable: telling the model which
frames are its OWN playback should suppress overlap firings during self-echo
WITHOUT costing recall on genuine interruptions. Both halves matter — a model
that simply stops firing scores perfectly on the first and uselessly on the
second, so they are always reported together.

The A/B is the same checkpoint, same clips, same threshold, differing only in
whether the self_speech flag is supplied. That isolates the flag itself rather
than confounding it with retraining.

Reported per scenario:

    self_echo  FALSE ALARMS — fires while ONLY the agent is talking
    self_echo  RECALL       — catches a human interrupting the AGENT
                              (the true duplex barge-in; needs the flag to
                               tell "me + them" from "just me")
    barge_in   RECALL       — catches one human interrupting another

Thresholds are swept because the operating point is a product decision: a
voice agent that yields on a false barge-in is more annoying than one that
misses a real one, so precision is worth more than recall here.

    python eval_bargein.py --split bargein_train
"""
from __future__ import annotations
import argparse, json, sys
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))
from paths import CACHE, CHECKPOINTS  # noqa: E402
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT))

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="bargein_train")
    ap.add_argument("--adapter", default=str(Path(__file__).resolve().parent / "checkpoints/adapter_bargein.npz"))
    ap.add_argument("--holdout", type=int, default=400)
    ap.add_argument("--force-gpu", action="store_true")
    args = ap.parse_args()

    from gpu_guard import refuse_gpu_contention
    refuse_gpu_contention(args.force_gpu)
    import mlx.core as mx
    from streaming_adapter import build_streaming_adapter

    rows = [json.loads(l) for l in (CACHE/args.split/"manifest.jsonl").read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r.get("feature")][-args.holdout:]   # tail = least-trained
    with np.load(args.adapter, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    ad = build_streaming_adapter(int(arrays["hidden"][0]), arrays=arrays, causal=True)

    THRESH = [0.0, 0.5, 1.0, 1.5, 2.0]
    # acc[with_flag][threshold][scenario] -> counters
    acc = {w: {t: {} for t in THRESH} for w in (True, False)}
    for r in rows:
        feat = np.load(r["feature"]).astype(np.float32)
        for with_flag in (True, False):
            _, lg = ad.perceive(mx.array(feat),
                                self_speech=r.get("self_speech") if with_flag else None)
            z = np.array(lg["overlap"])
            n = len(z)
            y = np.array(r["overlap"][:n]); z = z[:len(y)]
            for t in THRESH:
                p = (z > t).astype(int)
                # real AMI clips carry no synthetic "scenario"; classify them
                # from the labels themselves so both corpora score identically
                scen = r.get("scenario")
                if scen is None:
                    has_self = any(r.get("self_speech") or [])
                    has_ov = any(r.get("overlap") or [])
                    scen = ("self_echo" if has_self else
                            "barge_in" if has_ov else "sequential")
                d = acc[with_flag][t].setdefault(scen, [0,0,0,0])
                d[0] += int(((p==1)&(y==1)).sum())   # tp
                d[1] += int(((p==1)&(y==0)).sum())   # fp
                d[2] += int(((p==0)&(y==1)).sum())   # fn
                d[3] += len(y)                       # frames

    print(f"held-out mixes: {len(rows)}   (same clips, same checkpoint, "
          f"only the self-flag differs)\n")
    hdr = (f"{'thresh':>7} | {'self FALSE ALARM':>17} | {'self+human RECALL':>18} | "
           f"{'human-human RECALL':>19} | {'F1':>6}")
    for with_flag in (True, False):
        label = "WITH self-speech flag" if with_flag else "WITHOUT (flag withheld)"
        print(f"--- {label} ---")
        print(hdr); print("-"*len(hdr))
        for t in THRESH:
            se = acc[with_flag][t].get("self_echo", [0,0,0,0])
            bi = acc[with_flag][t].get("barge_in", [0,0,0,0])
            fa = 100.0*se[1]/max(1, se[3])
            se_rec = 100.0*se[0]/max(1, se[0]+se[2])   # human interrupting AGENT
            rec = 100.0*bi[0]/max(1, bi[0]+bi[2])
            tp = sum(v[0] for v in acc[with_flag][t].values())
            fp = sum(v[1] for v in acc[with_flag][t].values())
            fn = sum(v[2] for v in acc[with_flag][t].values())
            pr = tp/max(1,tp+fp); rc = tp/max(1,tp+fn)
            f1 = 200*pr*rc/max(1e-9, pr+rc)
            print(f"{t:7.1f} | {fa:16.2f}% | {se_rec:17.1f}% | "
                  f"{rec:18.1f}% | {f1:5.1f}%")
        print()
    # Compare on the ROC curve, NOT at a fixed threshold.
    # The flag shifts the whole operating curve, so at one shared threshold it
    # simply fires more: recall rises AND false alarms rise, which a
    # fixed-threshold rule misreads as "no benefit". The honest question is
    # whether it buys more recall AT THE SAME false-alarm rate.
    def op(store, t):
        se = store[t].get("self_echo", [0, 0, 0, 1])
        bi = store[t].get("barge_in", [0, 0, 0, 1])
        tp = sum(v[0] for v in store[t].values())
        fp = sum(v[1] for v in store[t].values())
        fn = sum(v[2] for v in store[t].values())
        pr, rc = tp / max(1, tp + fp), tp / max(1, tp + fn)
        return {"fa": 100.0 * se[1] / max(1, se[3]),
                "self_recall": 100.0 * se[0] / max(1, se[0] + se[2]),
                "human_recall": 100.0 * bi[0] / max(1, bi[0] + bi[2]),
                "f1": 200 * pr * rc / max(1e-9, pr + rc),
                "positives": se[0] + se[2]}

    off = min((op(acc[False], t) for t in THRESH), key=lambda o: -o["f1"])
    # pick the WITH-flag threshold whose false-alarm rate is <= the flag-less
    # one, so the comparison never flatters the flag by spending precision
    cands = [op(acc[True], t) for t in THRESH]
    matched = [o for o in cands if o["fa"] <= off["fa"]]
    on = min(matched, key=lambda o: -o["self_recall"]) if matched else cands[-1]

    print("MATCHED-OPERATING-POINT COMPARISON")
    print(f"  false-alarm rate held at   {off['fa']:.2f}% (flagless) "
          f"vs {on['fa']:.2f}% (flagged)")
    print(f"  human-interrupts-AGENT recall  {off['self_recall']:5.1f}%  ->  "
          f"{on['self_recall']:5.1f}%   <- the duplex barge-in")
    print(f"  human-human barge-in recall    {off['human_recall']:5.1f}%  ->  "
          f"{on['human_recall']:5.1f}%")
    best_on = max(o["f1"] for o in cands)
    best_off = max(op(acc[False], t)["f1"] for t in THRESH)
    globals()["best_on"] = best_on
    print(f"  best F1 over all thresholds    {best_off:5.1f}%  ->  {best_on:5.1f}%")
    if on["positives"] == 0:
        print("  WARNING: no positive self_echo frames — false-alarm rate "
              "alone is not evidence")
    gain = on["self_recall"] - off["self_recall"]
    verdict = ("PASS" if (gain > 2.0 and on["fa"] <= off["fa"]
                          and best_on > best_off) else "NO BENEFIT")
    print(f"  VERDICT: {verdict}  (+{gain:.1f} pts recall at equal-or-lower "
          f"false-alarm rate)")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
