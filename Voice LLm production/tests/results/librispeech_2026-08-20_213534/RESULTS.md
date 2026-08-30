# LibriSpeech simulated-live production STT benchmark

- Model: `large-v3-turbo`
- Samples: 12 clips / 4 speakers / 64.0 seconds
- Word error rate: **3.41%** (S=2, D=5, I=0, N=205)
- Inference throughput: **2.27x realtime** (model load excluded)
- Final tail decode: 654 ms median / 982 ms p90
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
| 7976-110124-0002 | 7976 | 7.84 | 21.4% | 2.25x | 721 ms | none |
| 2277-149874-0012 | 2277 | 5.08 | 6.7% | 2.12x | 982 ms | none |
| 2277-149896-0008 | 2277 | 6.94 | 0.0% | 1.58x | 809 ms | none |
| 2277-149896-0024 | 2277 | 4.50 | 0.0% | 2.53x | 607 ms | none |
| 2035-147960-0004 | 2035 | 4.17 | 0.0% | 2.36x | 648 ms | none |
| 2086-149220-0007 | 2086 | 5.24 | 0.0% | 3.04x | 549 ms | none |
| 2086-149220-0028 | 2086 | 2.85 | 0.0% | 2.56x | 582 ms | none |
| 7976-105575-0006 | 7976 | 9.40 | 0.0% | 2.56x | 974 ms | none |
| 2035-147960-0001 | 2035 | 3.92 | 0.0% | 1.66x | 1175 ms | none |
| 7976-105575-0005 | 7976 | 5.56 | 0.0% | 2.18x | 579 ms | none |
| 2035-147961-0010 | 2035 | 2.91 | 0.0% | 2.58x | 580 ms | none |
| 2086-149220-0029 | 2086 | 5.58 | 0.0% | 3.10x | 661 ms | none |
