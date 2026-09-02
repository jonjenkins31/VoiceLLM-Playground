# Training data — what is on this machine, and what may train what

Companion to the wider open-corpus archive. This file tracks **local reality**:
what is downloaded, what is cached as features, and the licence that decides
whether it may train a shipped adapter.

## The licence rule (non-negotiable)

Only **CC0 / CC BY / Apache** material may train an adapter we ship. NC and
research-only corpora may inform evaluation and comparison **only**. Every
cached row carries a `licence` field (`precompute --licence`), so a mix can be
audited after the fact rather than trusted from memory.

Consequences already applied:

* **TED-LIUM 3** (CC BY-**NC**-ND) — spontaneous talk speech, tempting for our
  conversational gap, but NC. Eval/reference only. Not downloaded.
* **No pseudo-labelling our room audio for training.** A wrong pseudo-label is
  reproduced faithfully by the projector. Our own sessions are valuable for
  *turn boundaries* (real labels from `capture.py`), not for ASR targets.

## On this machine now

| Corpus | Licence | State | Use |
|---|---|---|---|
| LibriSpeech train-clean-100 | CC BY 4.0 | **28,539 clips (100 h) extracted** | main training pool |
| LibriSpeech dev-clean | CC BY 4.0 | **2,688 clips cached (50 Hz)** | held-out eval + probe |
| LibriSpeech dev-other | CC BY 4.0 | **2,864 clips extracted** | harder eval (accents/noise) |
| LibriSpeech train-other-500 | CC BY 4.0 | download paused at 1 GB/30 GB (resumable) | acoustic diversity, later |
| OpenSLR-28 RIRs | Apache 2.0 | downloading | reverb augmentation |
| MUSAN | CC BY 4.0 | queued | noise/music/babble augmentation |
| AMI meetings | CC BY 4.0 | reachable, not fetched | real meeting rooms — the target domain |

Everything came from `www.openslr.org` (~1.5 MB/s). `us.openslr.org` is dead;
`openslr.elda.org` is ~5x slower. HuggingFace streaming rate-limited us
mid-campaign and cached nothing, which is why local copies exist at all.

## Why augmentation ranked above another read-speech corpus

The measured gap is **acoustic, not linguistic**: the same adapter scores
7.94% on clean LibriSpeech and 16.67% on a real room capture. More audiobooks
do not close that. Convolving what we already hold with room impulse responses
and mixing MUSAN noise reproduces the failing condition directly, so the 100 h
already on disk becomes room-realistic training data.

    python augment.py --report                  # what material is present
    python augment.py --selftest                # SNR maths, no corpus needed
    python gemmaomni_train.py precompute --local <dir> --split train100aug \
        --augment --augment-snr 5,20 --device cpu

`Augmenter` deliberately does reverb + additive noise only. Speed perturbation
and spec-augment are omitted: they alter speaker identity or label alignment,
and a speaker head is planned at this seam.

## Tiering plan (in priority order)

1. **Warm-up** — read speech, short clips first (`--max-seconds 7`). Short
   utterances deny Gemma's language prior the chance to guess, which is the
   gradient pressure v1 never had.
2. **Room realism** — the same corpus augmented with RIRs + MUSAN.
3. **Acoustic diversity** — LibriSpeech `other` splits (resume the paused
   download).
4. **Target domain** — AMI meetings (CC BY 4.0). Needs an NXT-XML annotation
   parser; audio and annotations are both reachable.
5. **Turn-taking** — our own captured sessions, real labels only.

## Adding a corpus

`_local_librispeech()` in `gemmaomni_train.py` is the pattern: yield
`(id, audio_path, text, speaker)` and the rest of the pipeline is unchanged.
A new corpus needs its own walker (AMI's NXT XML is the next one) plus the
right `--licence` value. Audio is normalised to 16 kHz mono float32 at read
time; text is kept verbatim from the corpus.
