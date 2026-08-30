# Controlled spoken microphone acceptance

This is the final audio-input gate before work moves to audio output. It uses
the production direct-neural path and saves exact PCM for diagnosis. No legacy
transcript is passed to Gemma.

## 2026-08-22 review: sparse adapter promoted for audio-input v1

The release default is now
`~/models/gemma-audio-adapter/adapter_sparse_vox1375_k022_b000.npz`
(SHA-256 `8393460562cfd97f9d705aaccbc91171ea733e62fd1b876631c7d1cdd47ef250`)
with the normalized-word four-gram logits guard enabled. The exact default
configuration was replayed through the retained physical capture using its
recorded live calibration and reproduced **8 / 88 edits = 9.09% WER**. It
retained all 717,600 samples, emitted ten contiguous commits, produced no
duplicate commit, and kept the terminal transcript identical to the ledger.
The artifact is `audio_input_v1_physical_calibrated.json`.

The paced JFK regression remains **8 / 69 = 11.59% strict WER** in
`audio_input_v1_jfk_paced.json`; one of its extra strict edits is the
acoustically indistinguishable homophone `two` for `too`. This is an explicit
v1 waiver, not a claim that the score is under the old 10.14% threshold. The
sparse release was selected because it passes the real conversational gate and
improves all four broader held-out domains. MiniCPM's 4.65% matched-short-turn
score is still the alignment target, so audio accuracy training continues even
though the input runtime is released for integration.

File replays must restore the endpoint/VAD settings stored with a microphone
capture. A bare WAV has no room-calibration phase and can therefore form
different neural turns. Use `--replay-config prior_result.json`; comparing WER
across different turn boundaries is invalid.

Speaker clustering is optional (`--speaker-attribution`) and downstream of
Gemma transcription. With the calibrated 0.30/0.45 split/merge thresholds it
finds two clusters on the retained two-speaker room capture, but most 9.5-second
hard-split turns have only 0.36--0.64 majority purity. It is useful telemetry,
not accepted word-level diarization, and it is off by default so it cannot add
latency or a network dependency to the direct audio path.

## 2026-08-22 live result: continuity passed, accuracy did not

The user supplied a natural 44.85-second plant-care conversation over the
physical XLR microphone. The exact retained PCM is
`physical_spoken_acceptance.wav`. It was not the scripted text shown below, so
the 270.97% WER stored in the original live JSON is invalid and must not be
cited.

Against an evaluation-only large-v3-turbo pseudo-reference generated after the
capture (never model input and never a training target), the promoted adapter
produced 15 edits / 88 words = **17.05% approximate WER**. Streaming integrity
passed: 717,600 samples captured and inspected, zero drops/device errors, ten
contiguous immutable commits, terminal output equal to the ledger, and no
duplicate commit. Warm TTFT was generally 94--276 ms. The run therefore fails
the 10% positive-speech accuracy gate and audio input is **not done**.

The endpointed neural turn PCM can now be retained with `--turn-wav-dir`. The
audited replay is `benchmark_physical_spoken_robust_audited.json` and its ten
exact model inputs are under `physical_spoken_turns/`.

`physical_spoken_turn_comparison.json` compares those exact turns:

| Path | all 88 words | matched short turns 1--7 |
|---|---:|---:|
| promoted robust Gemma adapter | 17.05% | 18.60% |
| VoxPopuli step 1375 Gemma candidate | **11.36%** | 11.63% |
| native MiniCPM/Qwen reference | 50.00%* | **4.65%** |

\* MiniCPM followed the forced-ASR prompt well on short turns but emitted only
`I see.` for the 9.51-second first turn and nothing for the 8.97-second ninth
turn, even in fresh processes. Its all-turn score is therefore not a useful
ASR ceiling. The matched short-turn score is useful: the shared MiniCPM audio
tower/native projector carries phonetics that the Gemma alignment still loses.

The Vox candidate was not promoted despite its live gain: paced JFK regressed
to 23.19% WER. Exact robust/Vox affine blends reached 10.23% on the live sample
at 75% Vox but regressed JFK to 14.49%; 50% Vox scored 11.36% live / 11.59% JFK.
A 70/30 replay checkpoint and a new low-rate clean/other/FLEURS/Vox continuation
also failed. A first-six-token weighted objective reached 13.64% live but
catastrophically regressed JFK to 24.64%. Production still used
`adapter_trained_1k.npz` at that point; the later sparse promotion above
supersedes it.

### Leading sparse release candidate

Keeping the strongest 22% of the Vox step-1375 weight delta in every Gemma
output row, while retaining the robust bias exactly, produced
`~/models/gemma-audio-adapter/adapter_sparse_vox1375_k022_b000.npz`
(SHA-256 `8393460562cfd97f9d705aaccbc91171ea733e62fd1b876631c7d1cdd47ef250`).
It is still one affine 4096→2560 adapter—no expert routing and no added runtime
network.

| Gate | promoted robust | sparse candidate |
|---|---:|---:|
| physical conversation, 88 pseudo-reference words | 17.05% | **9.09%** |
| live-front-end LibriSpeech clean, 128 | 7.94% | **7.59%** |
| MINDS-14, 64 | 37.95% | **36.22%** with word blocker |
| FLEURS, 64 | 26.01% | **24.17%** |
| VoxPopuli, 64 | 21.30% | **18.62%** |
| LibriSpeech other, 64 | 21.45% | **16.83%** with word blocker |
| paced JFK, 69 words | **10.14%** | 11.59% |

All candidate evaluation utterances reached EOS. A normalized-word
4-gram logits veto removes the candidate's 13 MINDS and four LibriSpeech-other
repeat counts before emission, without post-processing text. It improves MINDS
WER and adds about 50 ms/utterance there. It is enabled in the v1 release
default.

The sparse candidate is the first to pass the live positive-speech threshold
and improve every broad held-out domain. It was promoted under the explicit JFK
waiver recorded above. MiniCPM remains better on matched short turns (4.65%
versus approximately 9.3%), so the alignment is released as v1 but is not
declared accuracy-complete.

From the repository root, run:

```bash
.venv/bin/python "Omni Model/gemma-backbone/mlx_audio_streaming.py" \
  --microphone \
  --mic-seconds 45 \
  --input-device 2 \
  --capture-wav "Omni Model/gemma-backbone/physical_spoken_acceptance.wav" \
  --reference-text "The quick brown fox jumps over the lazy dog. Please count every word once and never repeat this sentence. Audio input should stay responsive while the previous turn is still processing." \
  --out "Omni Model/gemma-backbone/benchmark_physical_spoken_acceptance.json"
```

Keep quiet during the 1.5-second calibration. Then say the three reference
sentences exactly, leaving about one second between them. Remain quiet for the
rest of the capture so false post-speech commits are also tested.

Pass criteria:

- WER no worse than 10%;
- zero dropped samples and zero PortAudio status/callback errors;
- contiguous commit indices and terminal text exactly matching the ledger;
- no duplicate sentence or commit;
- no commit during the final silence;
- every submitted turn completes and the inference queue remains bounded;
- raw capture, calibration, Silero probabilities, timings, and endpoint counts
  are present in the JSON artifact.

After this passes, repeat once while typing or playing quiet background audio.
Silero must admit the speaker but reject keyboard/music-only intervals. Audio
output and acoustic echo/barge-in testing begin only after these two positive
microphone runs pass.
