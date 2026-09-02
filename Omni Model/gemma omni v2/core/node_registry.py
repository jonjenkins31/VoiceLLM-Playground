#!/usr/bin/env python3
"""Discover, verify and select swappable neural nodes.

A node is one immutable, self-contained capability: a manifest, a local
runtime entry point, a dependency list, and its own weights. Swapping the
Whisper encoder, retraining an adapter, or changing the pooling rate produces
a NEW node rather than mutating an existing one, because every one of those
changes invalidates the trained transfer contract between encoder and adapter.

The manifest schema is deliberately identical to the one in the
`jaeger_agent_omni` repo, so a node folder can be moved between the two
without edits. This file is a separate IMPLEMENTATION of that shared
CONTRACT — the repos do not import each other, and neither is the other's
dependency.

Two rules the registry enforces mechanically rather than by convention:

  * ONE NODE PER SLOT in any enabled profile. Two audio-perception nodes
    cannot be live at once; that is a config error, not a runtime surprise.
  * REJECTED NODES STAY DEAD. A node whose status starts with "rejected" or
    "untrained" can only be enabled by a profile that explicitly opts in with
    `allow_rejected`, so a diagnostic scaffold can never quietly become the
    default.

    python node_registry.py --all              # validate every node
    python node_registry.py --verify           # + hash the weights
    python node_registry.py --profile stream-bargein
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SUPPORTED_KINDS = frozenset({"jaeger_audio_node", "jaeger_neural_node",
                             "jaeger_agent_node"})
REQUIRED_KEYS = {"schema_version", "kind", "id", "slot", "status",
                 "enabled_by_default", "implementation", "consumes", "produces"}
# statuses that may not be enabled without an explicit opt-in
GUARDED_STATUS_PREFIXES = ("rejected", "untrained", "scaffold")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class NodePackage:
    root: Path
    manifest: dict[str, Any]

    @property
    def node_id(self) -> str:
        return str(self.manifest["id"])

    @property
    def slot(self) -> str:
        return str(self.manifest["slot"])

    @property
    def status(self) -> str:
        return str(self.manifest["status"])

    def local_path(self, relative: str) -> Path:
        """Resolve a manifest-declared path, refusing to escape the node.

        A manifest is data, and data that can name `../../etc/passwd` is an
        attack surface. Every declared path must stay inside its own folder.
        """
        path = (self.root / relative).resolve()
        if self.root != path and self.root not in path.parents:
            raise ValueError(f"{self.node_id}: path escapes node folder: {relative}")
        return path

    def encoder_spec(self) -> dict[str, Any]:
        """What the training/inference front end needs to build this encoder.

        This is the flip point. Changing the encoder means pointing at a
        different node, and everything downstream — feature width, pooling,
        cache directory — follows from this dict rather than from a constant
        edited in three files.
        """
        enc = dict(self.manifest.get("encoder", {}))
        if not enc:
            raise ValueError(f"{self.node_id}: manifest declares no encoder")
        local = enc.get("path")
        return {
            "id": enc["id"],
            # a materialised local copy wins over the hub id, so a node stays
            # reproducible when the hub revision moves or the network is down
            "source": str(self.local_path(local)) if local and
                      (self.root / local).exists() else enc["id"],
            "output_dim": int(enc["output_dim"]),
            "boundary": enc.get("boundary", "stock_whisper_encoder_50hz"),
            "pool_step": int(self.manifest.get("adapter", {}).get("pool_step", 2)),
            "revision": enc.get("revision"),
        }


def load_package(root: str | Path) -> NodePackage:
    root = Path(root).expanduser().resolve()
    manifest_path = root / "node.json"
    if not manifest_path.is_file():
        raise ValueError(f"{root}: missing node.json")
    manifest = json.loads(manifest_path.read_text())
    missing = REQUIRED_KEYS - manifest.keys()
    if missing:
        raise ValueError(f"{manifest_path}: missing keys {sorted(missing)}")
    if manifest["schema_version"] != 1:
        raise ValueError(f"{manifest_path}: unsupported schema_version")
    if manifest["kind"] not in SUPPORTED_KINDS:
        raise ValueError(f"{manifest_path}: unsupported kind {manifest['kind']!r}")

    package = NodePackage(root, manifest)
    runtime_name, sep, symbol = str(manifest["implementation"]).partition(":")
    if not sep or not symbol:
        raise ValueError(f"{manifest_path}: implementation must be 'file.py:symbol'")
    if not package.local_path(runtime_name).is_file():
        raise ValueError(f"{manifest_path}: missing runtime {runtime_name}")

    # Declared weights must exist UNLESS the node is an untrained scaffold —
    # a scaffold's whole purpose is to exist before its weights do.
    scaffold = package.status.startswith(("untrained", "scaffold"))
    if "adapter" in manifest and not scaffold:
        if not package.local_path(str(manifest["adapter"]["path"])).is_file():
            raise ValueError(f"{manifest_path}: missing adapter weights")
    if "encoder" in manifest and "path" in manifest["encoder"]:
        if not package.local_path(str(manifest["encoder"]["path"])).is_dir():
            raise ValueError(f"{manifest_path}: missing encoder weights")
    return package


def discover(root: str | Path) -> dict[str, NodePackage]:
    """Direct children only — the registry stays flat and greppable."""
    root = Path(root).expanduser().resolve()
    packages: dict[str, NodePackage] = {}
    for child in sorted(root.iterdir()):
        if not child.is_dir() or not (child / "node.json").is_file():
            continue
        package = load_package(child)
        if package.node_id in packages:
            raise ValueError(f"duplicate node id: {package.node_id}")
        if package.node_id != child.name:
            raise ValueError(f"{child.name}: id {package.node_id!r} != folder name")
        packages[package.node_id] = package
    return packages


def load_factory(package: NodePackage):
    relative, symbol = str(package.manifest["implementation"]).split(":", 1)
    runtime = package.local_path(relative)
    name = "_jaeger_node_" + package.node_id.replace("-", "_").replace(".", "_")
    spec = importlib.util.spec_from_file_location(name, runtime)
    if spec is None or spec.loader is None:
        raise ValueError(f"{runtime}: cannot load")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    factory = getattr(module, symbol, None)
    if not callable(factory):
        raise ValueError(f"{runtime}: missing callable {symbol}")
    return factory


def verify_weights(package: NodePackage) -> None:
    """Hash the immutable assets. A node that cannot prove what it is, isn't."""
    if package.status.startswith(("untrained", "scaffold")):
        return
    checks: list[tuple[Path, str]] = []
    if "adapter" in package.manifest:
        item = package.manifest["adapter"]
        checks.append((package.local_path(str(item["path"])), str(item["sha256"])))
    enc = package.manifest.get("encoder", {})
    if enc.get("path") and enc.get("weights_sha256"):
        checks.append((package.local_path(str(enc["path"])) / "model.safetensors",
                       str(enc["weights_sha256"])))
    for item in package.manifest.get("assets", []):
        checks.append((package.local_path(str(item["path"])), str(item["sha256"])))
    for path, expected in checks:
        if not path.is_file():
            raise ValueError(f"{package.node_id}: missing {path.name}")
        if len(expected) != 64 or sha256(path) != expected:
            raise ValueError(f"{package.node_id}: weight hash mismatch for {path.name}")


def validate_profiles(root: str | Path,
                      packages: dict[str, NodePackage]) -> dict[str, Any]:
    document = json.loads((Path(root) / "profiles.json").read_text())
    if document.get("schema_version") != 1:
        raise ValueError("profiles.json: unsupported schema_version")
    profiles = document.get("profiles", {})
    if document.get("default") not in profiles:
        raise ValueError("profiles.json: default names no known profile")
    all_ids = set(packages)
    for name, profile in profiles.items():
        enabled = profile.get("enabled", [])
        disabled = profile.get("disabled", [])
        if len(enabled) != len(set(enabled)) or set(enabled) & set(disabled):
            raise ValueError(f"profile {name}: duplicate or conflicting nodes")
        unknown = (set(enabled) | set(disabled)) - all_ids
        if unknown:
            raise ValueError(f"profile {name}: unknown nodes {sorted(unknown)}")
        if set(enabled) | set(disabled) != all_ids:
            missing = sorted(all_ids - (set(enabled) | set(disabled)))
            raise ValueError(f"profile {name}: nodes not listed {missing} — "
                             "every node must be explicitly enabled or disabled")
        slots = [packages[n].slot for n in enabled]
        if len(slots) != len(set(slots)):
            dupe = sorted({s for s in slots if slots.count(s) > 1})
            raise ValueError(f"profile {name}: more than one node fills slot {dupe}")
        if not profile.get("allow_rejected", False):
            guarded = [n for n in enabled
                       if packages[n].status.startswith(GUARDED_STATUS_PREFIXES)]
            if guarded:
                raise ValueError(f"profile {name}: guarded nodes enabled {guarded} "
                                 "(set allow_rejected:true to opt in)")
    return document


def select_profile(root: str | Path, name: str | None = None
                   ) -> dict[str, NodePackage]:
    packages = discover(root)
    document = validate_profiles(root, packages)
    chosen = name or str(document["default"])
    if chosen not in document["profiles"]:
        raise ValueError(f"unknown profile: {chosen}")
    return {n: packages[n] for n in document["profiles"][chosen]["enabled"]}


def _selftest() -> int:
    """Prove each guardrail REJECTS what it claims to. A guard nobody has seen
    fail is indistinguishable from a guard that does nothing."""
    import tempfile

    base = {"schema_version": 1, "kind": "jaeger_audio_node", "id": "x",
            "slot": "audio_perception", "status": "ok",
            "enabled_by_default": True, "implementation": "runtime.py:build",
            "consumes": [], "produces": []}

    def make(root: Path, node_id: str, **over) -> Path:
        d = root / node_id
        d.mkdir(parents=True, exist_ok=True)
        (d / "runtime.py").write_text("def build(**k):\n    return None\n")
        (d / "node.json").write_text(json.dumps({**base, "id": node_id, **over}))
        return d

    def must_raise(what: str, fn):
        try:
            fn()
        except (ValueError, KeyError) as exc:
            print(f"  rejected {what}: {str(exc)[:78]}")
            return
        raise AssertionError(f"GUARD DID NOT FIRE: {what}")

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make(root, "node-a")
        make(root, "node-b")
        make(root, "node-scaffold", status="untrained_scaffold")

        # two nodes filling the same slot
        (root / "profiles.json").write_text(json.dumps({
            "schema_version": 1, "default": "d", "profiles": {"d": {
                "enabled": ["node-a", "node-b"], "disabled": ["node-scaffold"]}}}))
        must_raise("two nodes in one slot", lambda: select_profile(root))

        # a node left unlisted
        (root / "profiles.json").write_text(json.dumps({
            "schema_version": 1, "default": "d", "profiles": {"d": {
                "enabled": ["node-a"], "disabled": []}}}))
        must_raise("node not listed in profile", lambda: select_profile(root))

        # an untrained scaffold enabled without opting in
        (root / "profiles.json").write_text(json.dumps({
            "schema_version": 1, "default": "d", "profiles": {"d": {
                "enabled": ["node-scaffold"], "disabled": ["node-a", "node-b"]}}}))
        must_raise("guarded status enabled", lambda: select_profile(root))

        # ... and that the same profile PASSES once it opts in
        (root / "profiles.json").write_text(json.dumps({
            "schema_version": 1, "default": "d", "profiles": {"d": {
                "allow_rejected": True,
                "enabled": ["node-scaffold"], "disabled": ["node-a", "node-b"]}}}))
        assert set(select_profile(root)) == {"node-scaffold"}
        print("  allowed guarded status WITH allow_rejected (control)")

        # a manifest path that escapes its own folder
        pkg = load_package(make(root, "node-a"))
        must_raise("path escaping node folder",
                   lambda: pkg.local_path("../../etc/passwd"))

        # folder name and id disagreeing
        make(root, "node-c", id="something-else")
        must_raise("folder name != node id", lambda: discover(root))

    print("\nSELFTEST PASS — every guardrail rejects what it claims to")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path,
                    default=Path(__file__).resolve().parent.parent / "nodes")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--all", action="store_true",
                    help="inspect every node, not only one profile")
    ap.add_argument("--verify", action="store_true", help="hash the weights")
    ap.add_argument("--selftest", action="store_true",
                    help="prove the guardrails reject bad configs")
    ap.add_argument("--encoder-spec", default=None,
                    help="print the encoder spec for one node id and exit")
    args = ap.parse_args()

    if args.selftest:
        return _selftest()

    if args.encoder_spec:
        pkg = discover(args.root)[args.encoder_spec]
        print(json.dumps(pkg.encoder_spec(), indent=2))
        return 0

    if args.all:
        selected = discover(args.root)
        validate_profiles(args.root, selected)
    else:
        selected = select_profile(args.root, args.profile)

    for package in selected.values():
        if args.verify:
            verify_weights(package)
        enc = package.manifest.get("encoder", {})
        tag = f"{enc.get('id','-')} {enc.get('output_dim','')}d" if enc else "-"
        print(f"{package.slot:18s} {package.node_id:44s} "
              f"{package.status:34s} {tag}")
    if args.verify:
        print("\nall declared weight hashes verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
