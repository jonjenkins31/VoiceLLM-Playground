"""Entry point for the large-v3 streaming node — SCAFFOLD, NOT TRAINED.

Exists so the encoder bake-off is a node swap rather than a code edit. It
refuses to build until an adapter is trained against this encoder's 1280-d
boundary, because the alternative failure is silent: a medium-trained adapter
loaded here would mis-project every frame and surface only as poor WER.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

NODE_ROOT = Path(__file__).resolve().parent
BACKBONE = NODE_ROOT.parent.parent / "core"   # gemmaomni core modules


def manifest() -> dict:
    return json.loads((NODE_ROOT / "node.json").read_text())


def build(*, model_path=None, system=None, device="auto"):
    adapter = NODE_ROOT / manifest()["adapter"]["path"]
    if not adapter.is_file():
        raise RuntimeError(
            f"{manifest()['id']}: no trained adapter yet.\n"
            "Train one against this node's encoder first:\n"
            "    python gemmaomni_train.py precompute --node "
            f"{manifest()['id']} ...\n"
            "A whisper-medium adapter (1024-d) is NOT loadable here (1280-d).")
    sys.path.insert(0, str(BACKBONE))
    import gemmaomni_adapter as ca

    spec = manifest()["encoder"]
    return ca.CleanroomTranscriber(
        adapter_path=adapter, model_path=model_path,
        encoder={"source": spec["id"], "output_dim": spec["output_dim"]},
        system=system)
