# VoiceLLM Playground

Local experiments in conversational speech, modular multimodal assistants, and
neural omni models. The repository is organized by **architecture**, not merely
by whether an application has a microphone.

## Architecture map

| Folder | Architectural question | Typical seam |
| --- | --- | --- |
| [`Voice LLm production/`](<Voice LLm production/>) | How should a voice assistant listen, schedule work, speak, and support interruption? | Whisper → **text** → LLM → **text** → Kokoro, plus comparison with native speech |
| [`Multimodal LLM/`](<Multimodal LLM/>) | How do speech, text, and images share one application and reasoning surface? | mixed: text seams for speech, neural projector for vision |
| [`Omni Model/`](<Omni Model/>) | How deeply can audio/vision be integrated into the neural model stack? | embeddings, hidden states, audio tokens, native decoders |
| [`00_REFERENCES/PywisperCpp/`](00_REFERENCES/PywisperCpp/) | Archived speech-to-text component experiments | audio → text |
| [`00_REFERENCES/kokoro_tts/`](00_REFERENCES/kokoro_tts/) | Archived text-to-speech component and reusable-node experiments | text → audio |
| [`00_REFERENCES/`](00_REFERENCES/) | Historical, imported, and component-level examples | varies; not production ownership |

## Terms used here

- **Cascaded voice assistant:** several models connected through text, such as
  Whisper → Gemma → Kokoro.
- **Multi-model system:** an implementation composed from multiple separately
  loaded models.
- **Multimodal system:** accepts or produces more than one modality. It may be
  modular, integrated, or a mixture of both.
- **Omni model:** a broadly multimodal neural stack with deeper modality seams;
  audio or vision participates through learned representations rather than
  being translated entirely through external text interfaces.

Even an omni model can contain specialized encoders and decoders. The important
distinction is where the seams are, what representation crosses them, and
whether the components are trained as one model stack.

## Start here

- For the production voice loops and A/B architecture benchmark, read
  [`Voice LLm production/README.md`](<Voice LLm production/README.md>).
- For the Gemma speech/text/vision GUI, read
  [`Multimodal LLM/README.md`](<Multimodal LLM/README.md>).
- For MiniCPM-o and the native full-duplex application, read
  [`Omni Model/Minicpm 4.5o /README.md`](<Omni Model/Minicpm 4.5o /README.md>)
  and [`Omni Model/Full Duplex APP/README.md`](<Omni Model/Full Duplex APP/README.md>).
- For the owned Gemma audio-adapter research stack, read
  [`Omni Model/gemma omni/README.md`](<Omni Model/gemma omni/README.md>).
