"""Rewrite MiniCPM-o's cross-modal projectors for the Gemma-2560 backbone.

By default the audio projector uses the fitted token-space map.  Once adapter
training has produced a checkpoint, pass ``--adapter PATH`` to splice its
linear2 weight and bias into the GGUF without another composition.
"""
import argparse
import numpy as np
from pathlib import Path
from gguf import GGUFReader, GGUFWriter, GGUFValueType
from gguf.quants import dequantize

SCRATCH = Path(__file__).parent
SRC = Path.home() / "models/MiniCPM-o-4_5-gguf"
DST = Path.home() / "models/gemma-omni-yolo"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("scale", nargs="?", type=float, default=1.0,
                    help="legacy W_fwd rescale (ignored with --adapter)")
parser.add_argument("--adapter", type=Path,
                    help="trained .npz containing weight (2560,4096) and bias (2560,)")
parser.add_argument("--audio-only", action="store_true",
                    help="rewrite only the audio projector (useful for adapter A/B tests)")
args = parser.parse_args()
SCALE = args.scale

W_fwd = np.load(SCRATCH / "W_fwd.npy").astype(np.float32) * SCALE   # 4096->2560
W_rev = np.load(SCRATCH / "W_rev.npy").astype(np.float32)           # 2560->4096

if args.adapter:
    checkpoint = np.load(args.adapter)
    ADAPTER_WEIGHT = checkpoint["weight"].astype(np.float32)
    ADAPTER_BIAS = checkpoint["bias"].astype(np.float32)
    if ADAPTER_WEIGHT.shape != (2560, 4096) or ADAPTER_BIAS.shape != (2560,):
        raise SystemExit(
            f"bad adapter shapes: weight={ADAPTER_WEIGHT.shape}, bias={ADAPTER_BIAS.shape}"
        )
else:
    ADAPTER_WEIGHT = ADAPTER_BIAS = None


def copy_with_transforms(src: Path, dst: Path, transforms: dict) -> None:
    r = GGUFReader(str(src))
    arch = None
    for f in r.fields.values():
        if f.name == "general.architecture":
            arch = f.contents()
    w = GGUFWriter(str(dst), arch or "unknown")
    for f in r.fields.values():
        if f.name in ("general.architecture",) or f.name.startswith("GGUF."):
            continue
        vt = f.types[0]
        if vt == GGUFValueType.ARRAY:
            w.add_array(f.name, f.contents())
        elif vt == GGUFValueType.STRING:
            w.add_string(f.name, f.contents())
        else:
            w.add_key_value(f.name, f.contents(), vt)
    for t in r.tensors:
        if t.name in transforms:
            new = transforms[t.name](
                dequantize(t.data, t.tensor_type).astype(np.float32))
            w.add_tensor(t.name, np.ascontiguousarray(new))
            print(f"  {t.name}: {tuple(int(d) for d in t.shape)} -> {new.shape} (F32)")
        else:
            w.add_tensor(t.name, t.data, raw_shape=t.data.shape,
                         raw_dtype=t.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {dst}")


# audio: final projector output must land in GEMMA space.
# numpy layout is (out, in): linear2 (4096out, 4096in) -> (2560out, 4096in)
(DST / "audio").mkdir(exist_ok=True)
copy_with_transforms(
    SRC / "audio/MiniCPM-o-4_5-audio-F16.gguf",
    DST / "audio/MiniCPM-o-4_5-audio-F16.gguf",
    {
        "audio_projector.linear2.weight": (
            (lambda W: ADAPTER_WEIGHT) if ADAPTER_WEIGHT is not None else (lambda W: W_fwd.T @ W)
        ),
        "audio_projector.linear2.bias": (
            (lambda b: ADAPTER_BIAS) if ADAPTER_BIAS is not None else (lambda b: W_fwd.T @ b)
        ),
    })

# tts: hidden-state consumers must ACCEPT gemma-2560.
# (768out, 4096in) -> (768out, 2560in): old @ P where P maps 2560->4096
if not args.audio_only:
    (DST / "tts").mkdir(exist_ok=True)
    copy_with_transforms(
        SRC / "tts/MiniCPM-o-4_5-tts-F16.gguf",
        DST / "tts/MiniCPM-o-4_5-tts-F16.gguf",
        {
            "projector_semantic.linear1.weight": lambda W: W @ W_rev.T,
            "projector_spk.linear1.weight": lambda W: W @ W_rev.T,
        })
print("surgery done, audio adapter =", args.adapter or f"W_fwd scale {SCALE}")
