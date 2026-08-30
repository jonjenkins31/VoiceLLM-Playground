#!/usr/bin/env python3
"""Word-error scoring with an explicit, conventional tokenizer.

`mlx_audio_streaming._words` uses `[a-z0-9]+`, which discards apostrophes and
therefore splits every contraction: "quilter's" becomes two tokens, "doesn't"
becomes two. That inflates the reference-word denominator — 969 words where
the standard count is 955 on the same 64 clips — and an inflated denominator
makes WER look BETTER than it is.

It is self-consistent, so every internal A/B done with it (bridge vs ours,
checkpoint vs checkpoint) remains valid: both sides were counted the same way.
It is NOT comparable across projects, which is exactly what the shared gates
are for.

So this module keeps apostrophes inside words, matching NIST/sclite practice
and the parallel effort's counts. Historical numbers are deliberately left
alone rather than silently restated under a new rule.

    python core/wer.py --selftest
"""
from __future__ import annotations

import re

_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)*")


def words(text: str) -> list[str]:
    """Lowercase tokens, contractions kept whole."""
    return _TOKEN.findall((text or "").lower().replace("’", "'"))


def distance(reference: list[str], hypothesis: list[str]) -> int:
    """Levenshtein edit distance over word tokens."""
    if not reference:
        return len(hypothesis)
    row = list(range(len(hypothesis) + 1))
    for i, src in enumerate(reference, 1):
        nxt = [i]
        for j, tgt in enumerate(hypothesis, 1):
            nxt.append(min(row[j] + 1, nxt[j - 1] + 1,
                           row[j - 1] + (src != tgt)))
        row = nxt
    return row[-1]


def _selftest() -> int:
    assert words("Mister Quilter's manner") == ["mister", "quilter's", "manner"]
    assert words("I HOPE HE DOESN'T WORK") == ["i", "hope", "he", "doesn't", "work"]
    assert words("it’s fine") == ["it's", "fine"]      # curly apostrophe
    assert words("t. f. i. d. f.") == ["t", "f", "i", "d", "f"]
    assert distance(words("the cat sat"), words("the cat sat")) == 0
    assert distance(words("the cat sat"), words("the dog sat")) == 1
    assert distance(words("a b c"), words("a c")) == 1
    # the whole point: contractions count as ONE word
    assert len(words("doesn't isn't won't")) == 3
    import re as _re
    old = _re.findall(r"[a-z0-9]+", "doesn't isn't won't")
    assert len(old) == 6, old
    print("SELFTEST PASS — contractions counted as one word (old rule gave 6, not 3)")
    return 0


if __name__ == "__main__":
    raise SystemExit(_selftest())
