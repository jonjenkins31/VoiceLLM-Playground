# JFK simulated-live STT regression — 2026-08-20

Input: `PywisperCpp/samples/jfk_moon_full.wav` (1,068 seconds, 16 kHz).
The harness feeds 100 ms blocks and performs a rolling decode every two
simulated seconds through the same incremental commit/trim engine used by the
always-listening and production pipelines.

## Results

| Run | Speed | Commit lag (median / p90) | Streaming coverage | Excess words |
| --- | ---: | ---: | ---: | ---: |
| 150 s, `medium.en`, same-model oracle | 2.8x realtime | 8.5 s / 20.9 s | 99.3% | 0.7% |
| 150 s, `large-v3-turbo`, same-model oracle | 2.9x realtime | 12.0 s / 22.0 s | 99.7% | 0.3% |
| Full 1,068 s, `large-v3-turbo`, human reference | 2.7x realtime | 10.2 s / 20.4 s | 95.4% | 1.7% unmatched candidate words |

The full streaming transcript contains 2,179 normalized words versus 2,244 in
the shipped reference. It has 96.8% ordered similarity. There is one genuine
duplicate boundary: roughly 13 words beginning with “be done during the terms
of office…”, about 0.6% of the committed transcript. No cumulative repetition,
runaway buffer, crash, or delivery loop occurred across 534 rolling decodes.

The full-file harness prints `FAIL` against its same-model offline oracle. That
specific verdict is invalid for this run: `large-v3-turbo`'s single offline pass
hallucinated/repeated heavily, producing 3,166 normalized words and only 81.6%
coverage of the human reference. The streaming transcript produced 2,179 words
and covered 95.4% of the reference. The raw oracle-relative 55.1% coverage and
19.9% “duplication” therefore measure the broken oracle, not streaming loss.

## Quality notes

- The 150-second production-model transcript was coherent and complete. Its
  clear lexical miss was the proper name “Pitzer” rendered as “Pitsa”.
- Punctuation and capitalization differ from the reference but meaning is
  preserved.
- Stable sentence commits are accurate but conservative. Long JFK sentences
  can remain provisional for 20–25 seconds, which is the main remaining latency
  issue.

## Artifacts

- `150s_medium_en.log`
- `150s_large_v3_turbo.log`
- `full_large_v3_turbo.log`
- `full_streaming_committed.txt`
- `full_offline_oracle.txt`

## Post-LibriSpeech endpoint/ledger fix rerun

The complete 1,068-second `large-v3-turbo` replay was rerun after fixing
zero-timestamp-cut sentence indexing and punctuationless final-tail recovery:

- 126 committed spans across 534 rolling decodes; 364 seconds wall time
  (**2.9x realtime**).
- Same-model oracle: **97.4% coverage**, **2.3% excess words**, 97.5% ordered
  similarity. The oracle covered 97.9% of the human reference on this run.
- Human reference: **98.0% coverage**, 97.8% ordered similarity.
- Commit lag: 9.4 seconds median / 18.8 seconds p90.
- The old “terms of office” duplicated boundary is gone.

Two exact sentence repeats remain in this uninterrupted-monologue stress case:

1. “Whether it will become a force for good or ill depends on man.”
2. “This country was conquered by those who move forward, and so will space.”

This passes the harness's coverage >=96% / excess <=4% regression threshold,
but it is not classified as perfectly repeat-clean. The held-out conversational
LibriSpeech suite has zero excess repeated four-word phrases. A future fix for
these long-run soft-cap overlaps must use audio-boundary evidence; global text
deduplication would incorrectly delete speech a user intentionally repeats.

Post-fix artifacts:

- `150s_large_v3_turbo_post_endpoint_fix.log`
- `full_large_v3_turbo_post_fix.log`
- `full_streaming_committed_post_fix.txt`
- `full_offline_oracle_post_fix.txt`
