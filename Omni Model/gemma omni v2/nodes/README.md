# Nodes

A node is one immutable, self-contained capability: a manifest (`node.json`),
a local entry point (`runtime.py`), its dependencies, and its own weights.
The registry is flat and capability is typed in each manifest, so `ls` is an
accurate inventory and nothing is hidden behind a directory hierarchy.

Manifests use the same schema as the `jaeger_agent_omni` repo, so a node
folder moves between the two without edits. The two repos share the CONTRACT
and each own their IMPLEMENTATION; neither imports the other.

## Why the encoder and adapter are ONE node

This is the question the structure exists to answer, and the intuitive layout
is the wrong one. It is tempting to make `whisper-medium` and `whisper-large`
separate encoder nodes and plug either into a shared adapter. That cannot
work: the adapter is *trained* against one encoder's exact output
distribution and width. A whisper-medium adapter fed large-v3 states is not
degraded, it is meaningless — 1024-d weights projecting 1280-d inputs.

So swapping encoders means swapping the whole perception node. Each
encoder/adapter pairing is separately trained, separately evaluated, and
separately promoted. `StockWhisperFrontEnd` asserts the declared width against
the loaded encoder and raises on mismatch, because that failure would
otherwise surface only as unexplained WER weeks later.

## Current nodes

| node | encoder | status |
|---|---|---|
| `stock-whisper-medium-stream-bargein-93h` | whisper-medium, 1024-d | live default — 3.136% WER, streaming, barge-in |
| `stock-whisper-large-v3-stream-untrained` | large-v3-turbo, 1280-d | scaffold, no adapter trained yet |

## Guardrails the registry enforces

* **One node per slot.** Two `audio_perception` nodes cannot be enabled at
  once, and every node must be explicitly enabled or disabled in every
  profile — so adding a node forces a decision everywhere rather than
  defaulting in silently.
* **Guarded statuses stay dead.** Anything `untrained`/`scaffold`/`rejected`
  can only be enabled by a profile carrying `allow_rejected: true`.
* **Weights are hashed.** A node that cannot prove which weights it carries
  fails to load, so a benchmark can always name what produced it.
* **Declared paths cannot escape the node folder.** A manifest is data, and
  data that can name `../../` is an attack surface.

## Usage

    python ../node_registry.py --all --verify        # validate + hash
    python ../node_registry.py --profile stream-bargein
    python ../node_registry.py --encoder-spec stock-whisper-large-v3-stream-untrained

## Weights

Weights are hard-linked from the machine's model cache, so a node is
self-contained on disk without duplicating gigabytes. `weights/` is ignored
by git; the manifest's hashes are what make a node reproducible, not the
bytes being in version control.
