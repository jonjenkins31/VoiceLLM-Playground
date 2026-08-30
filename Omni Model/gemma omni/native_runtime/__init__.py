"""Vendored native Gemma runtime — GemmaOmni owns this outright.

These five modules came from the `jaeger_agent_omni` reference package. They
are vendored rather than imported because GemmaOmni must not depend on a
sibling repo it does not control: a model that cannot be trained or evaluated
without another project checked out beside it is not self-contained.

Only the transitive closure that GemmaOmni actually uses was taken —
config, performance_spec, gemma_audio, session, native. The reference
package's `runtime/__init__` additionally pulls in duplex/live/input_pipeline,
which nothing here needs, so importing modules directly keeps the surface
honest rather than dragging the whole runtime along.

Divergence from upstream is expected and fine: this copy serves GemmaOmni.
"""
from .config import GemmaOmniConfig            # noqa: F401
from .native import NativeGemmaEngine          # noqa: F401
from .outputs import CognitiveOutput           # noqa: F401
