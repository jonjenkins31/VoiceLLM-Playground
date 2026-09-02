"""Torch/Whisper projector research — moved out of jaeger_agent_omni.

This is the LEGACY path (Whisper encoder -> trained projector -> HF backbone)
plus the untrained turn-end head, audio gate, and delta-adapter experiments.
The shipping runtime (jaeger_agent_omni) uses Gemma-4 E4B's own native audio
tower via MLX and never imports any of this. Training logs, adapters, and the
production-shaped adapter runner live one level up in gemmaomni/.

Run the legacy CLI: python -m projector_research.projector_cli  (with
PYTHONPATH="Omni Model/gemma omni")
"""
