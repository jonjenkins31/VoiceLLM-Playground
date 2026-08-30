# LibriSpeech simulated-live production STT benchmark

- Model: `large-v3-turbo`
- Samples: 12 clips / 4 speakers / 64.0 seconds
- Word error rate: **0.49%** (S=1, D=0, I=0, N=205)
- Inference throughput: **2.63x realtime** (model load excluded)
- Final tail decode: 558 ms median / 695 ms p90
- First terminal LIVE preview: 2.0 seconds of received audio (median)
- Excess repeated phrases (4+ words): **0 clips**
- Verdict: **PASS**

The scored candidate is the indexed COMMITTED transcript—the same text
delivered to the production terminal/session log. Provisional LIVE text
may change and is deliberately excluded from the LLM context and WER.

Source: OpenSLR SLR12 / `openslr/librispeech_asr`, clean development
split. LibriSpeech is CC BY 4.0. Audio IDs and original FLAC clips are
preserved beside this report for exact offline replay.

## Per clip

| ID | Speaker | Seconds | WER | Speed | Finalize | Repeat |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 7976-110124-0002 | 7976 | 7.84 | 0.0% | 2.35x | 695 ms | none |
| 2277-149874-0012 | 2277 | 5.08 | 6.7% | 2.90x | 551 ms | none |
| 2277-149896-0008 | 2277 | 6.94 | 0.0% | 1.83x | 1525 ms | none |
| 2277-149896-0024 | 2277 | 4.50 | 0.0% | 1.65x | 584 ms | none |
| 2035-147960-0004 | 2035 | 4.17 | 0.0% | 2.51x | 550 ms | none |
| 2086-149220-0007 | 2086 | 5.24 | 0.0% | 3.13x | 555 ms | none |
| 2086-149220-0028 | 2086 | 2.85 | 0.0% | 2.65x | 542 ms | none |
| 7976-105575-0006 | 7976 | 9.40 | 0.0% | 3.33x | 599 ms | none |
| 2035-147960-0001 | 2035 | 3.92 | 0.0% | 3.69x | 540 ms | none |
| 7976-105575-0005 | 7976 | 5.56 | 0.0% | 3.41x | 561 ms | none |
| 2035-147961-0010 | 2035 | 2.91 | 0.0% | 2.62x | 556 ms | none |
| 2086-149220-0029 | 2086 | 5.58 | 0.0% | 3.38x | 560 ms | none |
