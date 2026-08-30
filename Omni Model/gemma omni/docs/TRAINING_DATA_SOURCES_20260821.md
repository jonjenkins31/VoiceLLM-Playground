# Audio-adapter training-data ledger — 2026-08-21

## Admission rule

Every example must have a human-provided transcript, an explicit reusable
license, source/config/split provenance, a stable ID, and a train/validation
assignment with no overlap. JFK and all other acceptance recordings are
evaluation-only. Generated transcripts are never used as ground truth.

The model path remains:

`PCM -> MiniCPM-tuned Whisper encoder -> one adapter -> Gemma 4 E4B`

Cached arrays are the frozen front-end output before the trained adapter. No
text transcript is handed to Gemma at runtime.

## Cached and admitted

| Dataset | Role | Examples | Hours | License | Main coverage |
|---|---|---:|---:|---|---|
| LibriSpeech train-clean-100 sample | train | 7,450 | 17.374 | CC BY 4.0 | clean read speech and long utterances |
| LibriSpeech train-other-500 sample | train | 3,601 | 12.095 | CC BY 4.0 | harder read speech, shuffled speakers/chapters |
| MINDS-14 en-US/en-GB/en-AU | train | 1,602 | 3.620 | CC BY 4.0 | short, spontaneous requests and 8 kHz audio |
| FLEURS en-US train | train | 2,511 | 7.193 | CC BY 4.0 | many speakers and short clean speech |
| VoxPopuli English | train | 3,602 | 6.034 | CC0 | parliamentary, accented, less scripted speech |
| LibriSpeech validation | validation | 136 | — | CC BY 4.0 | matched-domain gate |
| LibriSpeech Other held-out | validation | 399 | 1.317 | CC BY 4.0 | harder-read transfer gate |
| MINDS-14 held-out | validation | 193 | 0.442 | CC BY 4.0 | spontaneous/domain-transfer gate |
| FLEURS en-US dev | validation | 392 | 1.029 | CC BY 4.0 | multi-speaker transfer gate |
| VoxPopuli held-out | validation | 398 | 0.670 | CC0 | accented/parliamentary transfer gate |

Current admitted training total: **18,766 examples / 46.317 hours**. The
validation pool contains 1,518 examples / 3.644 hours. Train/validation ID and
feature overlap is zero and all referenced feature arrays exist.

Dataset cards: [LibriSpeech](https://huggingface.co/datasets/openslr/librispeech_asr),
[MINDS-14](https://huggingface.co/datasets/PolyAI/minds14), and
[FLEURS](https://huggingface.co/datasets/google/fleurs).

## Candidate expansion order

1. **VoxPopuli English — admitted:** a bounded 4,000-clip pool was partitioned
   deterministically. The full English transcribed subset reports about 543
   hours and 1,313 speakers under CC0.
2. **LibriSpeech train-other-500 — admitted:** a shuffled 4,000-clip sample was
   partitioned deterministically. It adds harder audiobook acoustics but is
   still read speech, so it must not dominate conversational sources.
3. **AMI Meeting Corpus:** sample the official speaker-independent train split,
   first using individual headset audio, then a separate far-field microphone
   condition. AMI has about 100 hours of meetings with manual transcripts and
   CC BY 4.0 signals/transcriptions. It is the strongest next source for
   interruptions, fillers, short acknowledgements, and room acoustics.
4. **Common Voice English:** useful for broad speaker/accent/device diversity
   under CC0, but current distribution requires Mozilla Data Collective access
   and its terms must be accepted before automated download.
5. **People's Speech:** keep quarantined. Its scale and commercial licenses are
   attractive, but its own card warns that some clips are poorly aligned. Only
   a bounded clean subset that passes duration/text/signal checks and a manual
   spot audit may enter training.

Sources: [VoxPopuli dataset card](https://huggingface.co/datasets/facebook/voxpopuli),
[AMI official corpus page](https://groups.inf.ed.ac.uk/ami/corpus/),
[Common Voice terms](https://commonvoice.mozilla.org/terms), and
[People's Speech dataset card](https://huggingface.co/datasets/MLCommons/peoples_speech).

## Acoustic augmentation resources

More transcripts alone will not cover microphones, rooms, gain, music, or
background noise. Add deterministic augmentations only to training rows and
retain every clean original:

- **MUSAN (OpenSLR 17):** an 11 GB music/speech/noise corpus published as CC BY
  4.0. Use the noise and music partitions for controlled SNR mixing; use its
  speech partition only for overlapping-speaker augmentation, never as the
  target transcript.
- **OpenSLR 26/28 RIRs:** room impulse responses released under Apache 2.0 can
  simulate reverberation without changing the transcript.
- Apply bandwidth limiting (8/12/16 kHz), gain, clipping-safe level variation,
  packet loss, and bounded speed perturbation locally; record the transform
  seed and parameters with each cached row.

The first augmentation grid should be modest: clean, 20 dB SNR, 10 dB SNR,
one room response, and one 8 kHz condition. Validation audio stays untouched;
separate adverse-condition validation views are generated from held-out clips.

Sources: [MUSAN official OpenSLR page](https://www.openslr.org/17/) and
[DNS Challenge augmentation design](https://github.com/microsoft/DNS-Challenge).

## Excluded from the production curriculum

- GigaSpeech: its underlying access terms are not a clean commercial-training
  fit for this owned pipeline.
- TED-LIUM and SPGISpeech: research/noncommercial restrictions conflict with a
  general production foundation.
- Any pseudo-label generated by Whisper, MiniCPM, Gemma, or another ASR model:
  it may be used for shadow disagreement analysis, never as trusted truth.
- JFK or a repeated benchmark sample: evaluation only, preventing benchmark
  contamination.

## Fixed checkpoint gates

A candidate is selected by free-running generation, not teacher forcing or
training loss. It must be evaluated on the same ordered subsets and report WER,
exact utterances, repeated four-grams, EOS failures, TTFT, and total time.

| Adapter | Live clean 128 | MINDS first 64 | FLEURS first 64 | VoxPopuli first 64 | Other first 64 | Paced JFK | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| robust 1k + promoted decoder | **7.94%** | **37.95%** | **26.01%** | **21.30%** | **21.45%** | **10.14%** | promoted; all EOS, targeted loop blocking |
| robust 1k, corrected decoder before loop block | 8.13% | 38.56% | — | — | — | **10.14%** | prior default |
| robust/mixed 12.5% affine blend | **7.84%** | 46.36% | — | — | — | **10.14%** | rejected by MINDS stability gate |
| residual-256 + teacher KL, step 1025 | — | 48.53% | — | — | — | — | rejected; 203 repeated 4-grams |
| residual-256 + teacher KL, step 1100 | — | 58.06% | — | — | — | — | rejected; worsened with training |
| mixed step 1125 | 10.63% | 58.75% | 39.65% | — | — | — | rejected by live gate |
| mixed step 1250, constrained decode | **7.01%** | 44.71% | 30.88%* | 21.49%* | **17.87%** | 14.49% | research candidate; JFK failed |
| mixed step 1375 | — | 61.53% | — | — | — | — | rejected; over-specialization/repetition |
| step 1250 + Vox continuation | 15.53% | — | — | — | — | — | rejected by live gate |
| robust + 70% replay continuation | 12.44% | — | — | — | — | — | rejected by live gate |

`*` FLEURS and VoxPopuli were measured before the decoder constraint, so their
WER is comparable but their stability counters will be rerun for any future
promotion candidate.

The selected mixed-domain adapter must subsequently preserve the promoted live
LibriSpeech result (8.13% WER, no loops/EOS failures) and paced JFK result
(10.14% WER, zero duplicate commits and dropped samples) before deployment.
The step-1250 gates were repeated under the one-Metal-job rule. A Gemma-specific
decoder bug was then isolated: reasoning begins with
`<|channel>thought\n`, not `<|think|>`. Transcription mode now blocks both
control tokens, and a 1.05 repetition penalty removed the matched-clean loop.
That produced 143/2,041 edits (7.01% WER), zero repeated four-grams, and zero EOS
failures on live clean audio. Paced JFK still regressed to 10/69 edits (14.49%),
so the robust adapter remains the production default.

On 2026-08-22 the robust adapter was re-run under the final transcript decoder:
reasoning-token suppression, repetition penalty 1.05, and a no-repeat 4-token
n-gram rule. This preserved paced JFK exactly, improved native live clean to
7.94%, and established the corrected multi-domain row above. All 384 fixed-set
generations (128 clean plus four groups of 64) reached EOS. The adapter weights
were not changed.

## Cache tooling

- `precompute_external_audio.py`: generic append-safe Hub importer with native
  labels and per-row provenance.
- `precompute_fleurs_audio.py`: FLEURS archive importer with native split
  separation.
- `partition_audio_cache.py`: deterministic, leak-free train/validation views
  over an existing feature pool without copying feature tensors.
- `train_audio_adapter.py --sampling balanced-dataset`: stops a large read-
  speech corpus from drowning out smaller conversational sources.
- `blend_audio_adapters.py`: atomically produces reproducible affine
  interpolation checkpoints; it rejects nonlinear residual checkpoints.
- `mlx_transcript_decoding.py`: standalone targeted token-loop blocker shared
  by the benchmark and real-time runtime.
