#!/usr/bin/env python3
"""Build a domain-BALANCED training manifest, not a domain-weighted one.

The model scores 3.1% on LibriSpeech dev-clean and 34.5% on AMI meeting audio.
That gap is not an encoder ceiling — whisper-medium's own decoder handles
meeting speech far better — it is a training-distribution artefact. Our pool
is 121.6 hours of almost entirely read audiobook speech, so read audiobook is
what the adapter learned to expect: clean, fluent, single-speaker, close-mic'd.

The obvious fix, pooling every available corpus, does not work. Available at
the 1024-d medium boundary:

    read audiobook (clean360 + train_other)   82.6 h
    room-degraded                             26.3 h
    parliament, accented + spontaneous        11.3 h
    banking intents, short commands            8.2 h
    read multilingual                          4.7 h
    MEETING, multi-party spontaneous           3.8 h   <- the failing domain

Concatenating those makes meeting audio 2.6% of the mix. The gradient would
barely notice it. So clips are sampled to hit a TARGET COMPOSITION instead,
with scarce domains repeated to reach their share.

Repetition is not free and the ceiling is named rather than hidden: repeating
3.8 hours to fill 15% of a 100-hour mix means ~4x repeats, which trains
against those specific rooms and speakers rather than meeting audio in
general. `--max-repeat` caps it, and any domain that cannot reach its target
within the cap is reported as short rather than silently padded. The honest
fix for that is more AMI-like data, which this script cannot conjure.

Leakage is prevented by construction: every id in any evaluation split is
excluded before sampling, so a clip cannot enter training by being in two
corpora under different roots.

    python training/build_domain_mix.py --hours 120 --out domainmix
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))
from paths import CACHE, CHECKPOINTS, SHARED_DATA  # noqa: E402
SHARED = SHARED_DATA

# pool -> (domain, relative path under the shared cache root)
POOLS = {
    "clean360":    ("read",       "stock-whisper-medium-clean360-v1/clean360"),
    "train_other": ("read",       "stock-whisper-medium-expanded-v1/train_other"),
    "room_aug":    ("degraded",   "stock-whisper-medium-room-aug-v1/room_aug"),
    "voxpopuli33": ("spontaneous", "stock-whisper-medium-voxpopuli33-v1/voxpopuli33"),
    "minds":       ("commands",   "stock-whisper-medium-supplemental-v1/mindsvox_train"),
    "fleurs":      ("read",       "stock-whisper-medium-supplemental-v1/fleurs_train"),
    "ami5":        ("meeting",    "stock-whisper-medium-expanded-v1/ami5_train"),
    "ami":         ("meeting",    "stock-whisper-medium-expanded-v1/ami_train"),
    # segmented locally from the AMI Mix-Headset audio already on disk: this
    # is what lifts meeting audio off the 4x repeat cap
    "ami_local":   ("meeting",    "gemmaomni-cache-v1/ami_clean_feat"),
}

# Intuition-set composition, used when no measured baseline is supplied.
TARGET = {"read": 0.40, "degraded": 0.20, "spontaneous": 0.15,
          "meeting": 0.15, "commands": 0.10}

# Which benchmark gate measures which domain. Used by --balance-by-error to
# allocate training data where the model is actually losing, rather than where
# we guessed it might be.
GATE_DOMAIN = {"devclean64": "read", "clean360val128": "read",
               "novelvox128": "spontaneous", "mindsvox591": "commands",
               "ami64": "meeting"}
FLOOR = 0.10        # no domain starves; forgetting is a real cost


def measured_targets(results_dir: Path, floor: float = FLOOR,
                     label: str | None = None):
    """Allocate share proportional to each domain's measured error.

    The first mix was weighted by intuition and produced a 28-point spread:
    5.25% on read audiobook, 33.73% on meetings. Weighting by WER instead
    sends the data where the loss is — meetings get roughly six times read's
    share, because meetings are roughly six times worse.

    The floor is the important half. Driving read speech down to its
    error-proportional 7% would trade one imbalance for its mirror image:
    catastrophic forgetting of the domain we currently win. Tightening the
    spread means lifting the floor, not lowering the ceiling.
    """
    import json as _json
    # Use ONE run, not every file in the directory. Globbing everything
    # averaged the baseline together with the run that was meant to improve on
    # it, so the "measured" error was a blend of two different models and the
    # allocation was computed for a model that does not exist.
    files = sorted(results_dir.glob("*.json"))
    if label:
        files = [f for f in files if f.stem.startswith(label)]
    else:
        labels = {f.stem.rsplit("-", 1)[0] for f in files}
        if labels:
            newest = max(labels, key=lambda L: max(
                (f.stat().st_mtime for f in files if f.stem.startswith(L)),
                default=0))
            files = [f for f in files if f.stem.startswith(newest)]
            print(f"  using results from: {newest}")
    wers, counts = {}, {}
    for f in files:
        gate = f.stem.split("-")[-1]
        domain = GATE_DOMAIN.get(gate)
        if not domain:
            continue
        doc = _json.loads(f.read_text())
        w = doc.get("wer")
        if w is None:
            continue
        wers[domain] = wers.get(domain, 0.0) + float(w)
        counts[domain] = counts.get(domain, 0) + 1
    if not wers:
        return None, {}
    mean = {d: wers[d] / counts[d] for d in wers}
    # domains with no gate (room-degraded) get the average error, so they are
    # neither starved nor privileged by the absence of a measurement
    for d in TARGET:
        mean.setdefault(d, sum(mean.values()) / max(1, len(mean)))
    # A floor is only meaningful if every domain can hold it. n*floor >= 1
    # leaves nothing to allocate by error: at exactly 1.0 the mix is uniform
    # (error weighting silently does nothing) and above 1.0 the redistribution
    # drives the largest share negative.
    n_dom = len(set(TARGET) | set(mean))
    if floor * n_dom >= 1.0:
        raise SystemExit(
            f"--floor {floor} is impossible for {n_dom} domains "
            f"({n_dom} x {floor} = {floor*n_dom:.2f} >= 1.0). "
            f"Use less than {1.0/n_dom:.3f}, or the mix is uniform and the "
            f"error weighting does nothing.")
    total = sum(mean.values())
    raw = {d: v / total for d, v in mean.items()}
    # apply the floor, then renormalise what is left above it
    lifted = {d: max(floor, v) for d, v in raw.items()}
    excess = sum(lifted.values()) - 1.0
    over = {d: v - floor for d, v in lifted.items() if v > floor}
    pool = sum(over.values())
    if excess > 0 and pool > 0:
        for d, headroom in over.items():
            lifted[d] = max(floor, lifted[d] - excess * headroom / pool)
    scale = sum(lifted.values())
    return {d: round(v / scale, 4) for d, v in lifted.items()}, mean


def auto_hours(by_domain, target, max_repeat: int) -> float:
    """Largest total that keeps every domain inside the repeat cap.

    Asking for more hours than the scarce domains can fill does not add
    information, it adds repeats — the same meeting rooms shown over and over.
    Sizing the mix to the scarcest domain buys balance at the cost of raw
    hours, which is the right trade when the failure is distributional.
    """
    limit = float("inf")
    for domain, share in target.items():
        if share <= 0:
            continue
        available = sum(r.get("seconds", 0) for r in by_domain.get(domain, []))
        if available <= 0:
            continue
        limit = min(limit, available * max_repeat / share / 3600)
    return limit if limit < float("inf") else 120.0

# every split a benchmark may score on — excluded before sampling
EVAL_SPLITS = [
    "stock-whisper-medium-eval-v1/devclean",
    "stock-whisper-medium-eval-v1/mindsvox_validation",
    "stock-whisper-medium-expanded-v1/train_other_validation",
    "stock-whisper-medium-expanded-v1/ami5_train_validation",
    "stock-whisper-medium-expanded-v1/ami_train_validation",
    "stock-whisper-medium-clean360-v1/clean360_validation",
    "stock-whisper-medium-voxpopuli33-v1/voxpopuli33_validation",
    "stock-whisper-medium-lockbox-v1/test_clean_lockbox",
]


def base_id(raw: str) -> str:
    """Strip augmentation suffixes so a room-degraded copy matches its source."""
    for marker in ("-room", "-aug", "-noise", "_room", "_aug"):
        if marker in raw:
            raw = raw.split(marker)[0]
    return raw


def read_manifest(rel: str) -> list[dict]:
    """Rows with feature paths made ABSOLUTE.

    Pools store `features/x.npy` relative to their own split directory. A mix
    draws from eight such directories, so relative paths in the output are
    meaningless — they would resolve against whatever cwd the trainer happens
    to have, and fail (or silently load the wrong array).
    """
    split_dir = SHARED / rel
    path = split_dir / "manifest.jsonl"
    if not path.is_file():
        return []
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    for r in rows:
        f = r.get("feature")
        if f and not Path(f).is_absolute():
            r["feature"] = str((split_dir / f).resolve())
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hours", type=float, default=120.0)
    ap.add_argument("--out", default="domainmix")
    ap.add_argument("--max-repeat", type=int, default=4,
                    help="cap on how often a scarce clip may be reused")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--balance-by-error", type=Path, default=None,
                    help="a benchmark_results dir; allocate share by measured "
                         "WER per domain instead of by the fixed TARGET")
    ap.add_argument("--results-label", default=None,
                    help="score only this run's result files")
    ap.add_argument("--floor", type=float, default=FLOOR,
                    help="minimum share for every domain. At 0.10 read speech "
                         "regressed 3.4 pts; raising this trades some of the "
                         "weak-domain gain for retention of the strong one.")
    ap.add_argument("--auto-hours", action="store_true",
                    help="size the mix to the scarcest domain so no domain "
                         "exceeds --max-repeat")
    args = ap.parse_args()

    banned = set()
    for rel in EVAL_SPLITS:
        for row in read_manifest(rel):
            banned.add(base_id(str(row.get("id", ""))))
    print(f"excluded {len(banned)} evaluation clip ids before sampling")

    by_domain: dict[str, list[dict]] = defaultdict(list)
    dropped = 0
    for pool, (domain, rel) in POOLS.items():
        rows = read_manifest(rel)
        kept = []
        for r in rows:
            if not r.get("feature") or not r.get("text"):
                continue
            if base_id(str(r.get("id", ""))) in banned:
                dropped += 1
                continue
            r["pool"], r["domain"] = pool, domain
            kept.append(r)
        by_domain[domain].extend(kept)
        if rows:
            hrs = sum(r.get("seconds", 0) for r in kept) / 3600
            print(f"  {pool:12s} {domain:12s} {len(kept):6d} clips {hrs:6.1f}h")
    if dropped:
        print(f"  dropped {dropped} clips that appear in an evaluation split")

    target = TARGET
    if args.balance_by_error:
        measured, means = measured_targets(args.balance_by_error,
                                           args.floor, args.results_label)
        if measured:
            target = measured
            print("\nallocating by measured error:")
            for d in sorted(means, key=lambda x: -means[x]):
                print(f"  {d:12s} WER {100*means[d]:5.2f}%  -> share "
                      f"{100*target[d]:5.1f}%  (was {100*TARGET.get(d,0):.0f}%)")
        else:
            print("no usable results found; keeping the fixed TARGET")

    hours = args.hours
    if args.auto_hours:
        hours = min(args.hours, auto_hours(by_domain, target, args.max_repeat))
        print(f"\nauto-sized to {hours:.1f}h so no domain exceeds "
              f"{args.max_repeat}x repeats")

    rng = random.Random(args.seed)
    budget = hours * 3600
    selected: list[dict] = []
    report = []
    for domain, share in target.items():
        want_s = budget * share
        pool = by_domain.get(domain, [])
        if not pool:
            report.append((domain, share, 0.0, 0.0, 0))
            continue
        available_s = sum(r.get("seconds", 0) for r in pool)
        repeats = min(args.max_repeat,
                      max(1, int(want_s / max(1.0, available_s)) + 1))
        bag = []
        for _ in range(repeats):
            shuffled = pool[:]
            rng.shuffle(shuffled)
            bag.extend(shuffled)
        got_s, taken = 0.0, 0
        for row in bag:
            if got_s >= want_s:
                break
            selected.append(row)
            got_s += row.get("seconds", 0)
            taken += 1
        report.append((domain, share, got_s / 3600, want_s / 3600, repeats))

    rng.shuffle(selected)
    out_dir = CACHE / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "manifest.jsonl").open("w") as fh:
        for i, row in enumerate(selected):
            # features stay where they are: shared read-only assets, never copied
            fh.write(json.dumps({
                "id": f"{row['pool']}_{i:06d}_{row.get('id','')}",
                "source_id": row.get("id"), "feature": row["feature"],
                "text": row["text"], "seconds": row.get("seconds"),
                "speaker": row.get("speaker"), "pool": row["pool"],
                "domain": row["domain"]}) + "\n")

    total_h = sum(r.get("seconds", 0) for r in selected) / 3600
    print(f"\n{'domain':14s} {'target':>7} {'actual':>8} {'wanted':>8} {'repeat':>7}")
    short = []
    for domain, share, got, want, repeats in report:
        flag = ""
        if got < want * 0.9:
            flag = "  SHORT"
            short.append(domain)
        print(f"{domain:14s} {100*share:6.0f}% {got:7.1f}h {want:7.1f}h "
              f"{repeats:6d}x{flag}")
    print(f"\n{len(selected)} clips, {total_h:.1f}h -> "
          f"{out_dir/'manifest.jsonl'}")
    if short:
        print(f"\nSHORT domains: {short}. They hit the {args.max_repeat}x repeat "
              f"cap before reaching target share — the model will see these "
              f"clips repeatedly rather than seeing more variety. More data in "
              f"these domains is the real fix; repetition is a stopgap.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
