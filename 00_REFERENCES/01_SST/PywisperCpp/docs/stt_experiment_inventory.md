# STT Experiment Inventory

This project keeps each unique STT experiment, even when the approaches overlap. Exact line-for-line duplicates and empty placeholders are archived instead of deleted.

All active examples are intended to run from the IDE play button. Configuration should live in variables near the top of each file, not in command-line arguments.

## Clean Core Examples

| File | Category | Description |
| --- | --- | --- |
| `pywhispercpp_examples/cli.py` | File transcription | Transcribes one or more files and optionally writes TXT/SRT/VTT/CSV outputs. |
| `pywhispercpp_examples/benchmark.py` | File benchmark | Times transcription, optionally computes WER, and writes a transcript. |
| `pywhispercpp_examples/stream.py` | Live continuous transcription | Microphone + WebRTC VAD, printing each completed phrase. |
| `pywhispercpp_examples/command.py` | Wake-word command STT | Wake phrase, short command capture, and simple command routing. |
| `pywhispercpp_examples/devices.py` | Utility | Lists sounddevice/PortAudio devices. |

## File Transcription Experiments

| File | Description |
| --- | --- |
| `pywhispercpp_examples/file_transcription/simple_file_transcription_demo.py` | Smallest sample-file transcription demo. |
| `pywhispercpp_examples/file_transcription/jfk_sample_file_transcriber.py` | JFK sample transcription with elapsed-time output. |

## Live Transcription Experiments

| File | Description |
| --- | --- |
| `pywhispercpp_examples/live_transcription/gui_live_vad_transcription.py` | PySide6 GUI for live microphone transcription with VAD and transcript log. |
| `pywhispercpp_examples/live_transcription/live_vad_segmented_microphone.py` | Recommended LLM-listener baseline: VAD-based microphone segmentation with queue thresholds and max-buffer cutoff. |
| `pywhispercpp_examples/live_transcription/live_pywhispercpp_vad_microphone.py` | Older pywhispercpp + WebRTC VAD microphone experiment kept for comparison. |
| `pywhispercpp_examples/live_transcription/live_realtimestt_print_loop.py` | Minimal RealtimeSTT live print loop. |
| `pywhispercpp_examples/live_transcription/live_speechrecognition_pywhispercpp.py` | SpeechRecognition phrase capture transcribed directly from NumPy audio. |
| `pywhispercpp_examples/live_transcription/live_speechrecognition_pywhispercpp_tempwav.py` | SpeechRecognition phrase capture saved to temp WAV before pywhispercpp transcription. |
| `pywhispercpp_examples/live_transcription/live_sounddevice_windowed_tempwav.py` | Recommended high-catch comparison: sounddevice capture with RMS energy detection, live rolling transcription, and temp-WAV transcription. |

## Command STT Experiments

| File | Description |
| --- | --- |
| `pywhispercpp_examples/command_stt/command_vad_assistant_callback.py` | VAD assistant experiment that sends recognized command text to a callback. |

## LLM Listener Experiments

| File | Description |
| --- | --- |
| `pywhispercpp_examples/llm_listener/always_listening_phrase_buffer_pipeline.py` | Windowed temp-WAV inspired phrase-buffer pipeline: continuously updates the live phrase and commits the completed phrase when the buffer rolls over. |
| `pywhispercpp_examples/llm_listener/always_listening_word_cursor_pipeline.py` | Karaoke-style rolling-window pipeline: continuously transcribes the latest window and commits only words beyond the already-committed word cursor. |
| `pywhispercpp_examples/llm_listener/always_listening_hybrid_phrase_word_pipeline.py` | Recommended next test: phrase-buffer capture with word-cursor commits, keeping the proven live-buffer behavior while reducing repeated committed words. |
| `pywhispercpp_examples/llm_listener/human_style_overlapping_memory_pipeline.py` | Clean-sheet always-listening candidate: overlapping short-term audio memory, committed word timeline, and command candidate detection without requiring an LLM. |
| `pywhispercpp_examples/llm_listener/continuous_lmstudio_command_listener.py` | Continuous microphone listener that transcribes speech, detects commands directed at the assistant, then prints/logs the command package without calling LM Studio. |

## GUI Experiments

| File | Description |
| --- | --- |
| `pywhispercpp_examples/gui/gui_file_transcriber.py` | PySide6 GUI for file selection, model selection, segment inspection, and transcript export. |

## Benchmarks

| File | Description |
| --- | --- |
| `pywhispercpp_examples/benchmarks/benchmark_jfk_pywhispercpp.py` | JFK sample WER and timing benchmark using pywhispercpp. |
| `pywhispercpp_examples/benchmarks/benchmark_jfk_realtimestt.py` | JFK sample WER and timing benchmark using RealtimeSTT. |
| `pywhispercpp_examples/benchmarks/benchmark_existing_realtime_transcript.py` | WER comparison for a saved realtime transcript. |

## Local Assistant Experiments

| File | Description |
| --- | --- |
| `pywhispercpp_examples/local_assistant/assistant_lmstudio_kokoro_tts.py` | PySide6 chat UI for LM Studio with Kokoro TTS output. |
| `pywhispercpp_examples/local_assistant/assistant_ollama_kokoro_tts.py` | PySide6 chat UI for Ollama with Kokoro TTS output. |

## Archived Exact Duplicates And Placeholders

| File | Reason archived |
| --- | --- |
| `pywhispercpp_examples/archived_duplicates/live_pywhispercpp_vad_microphone_exact_copy.py` | Exact duplicate of the active live pywhispercpp VAD microphone experiment. |
| `pywhispercpp_examples/archived_duplicates/live_sounddevice_windowed_tempwav_exact_copy.py` | Exact duplicate of the active sounddevice windowed temp-WAV experiment. |
| `pywhispercpp_examples/archived_duplicates/empty_test_recording_placeholder.py` | Empty placeholder file. |
| `pywhispercpp_examples/archived_duplicates/empty_transcribedemo_placeholder.py` | Empty placeholder file. |
| `pywhispercpp_examples/archived_duplicates/legacy_realtime_stt_samples/` | Leftover sample folder from the old `realtime_stt` layout. Audio/reference files duplicate root `samples/`; preserved for history. |
