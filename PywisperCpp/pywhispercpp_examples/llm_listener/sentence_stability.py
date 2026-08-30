"""Compatibility re-export from the self-contained always-listening reference.

The old shim targeted a removed `production/core` directory after the apps
became standalone files. Keep sibling experiments working without restoring a
shared runtime dependency.
"""
from always_listening_sentence_pipeline import (          # noqa: F401
    MIN_COMMIT_CHARS, STABLE_PASSES, SentenceCommitter, split_sentences,
)

if __name__ == "__main__":
    from always_listening_sentence_pipeline import _demo
    _demo()
