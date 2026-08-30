"""YOLO probe: Gemma backbone through MiniCPM-o's SIMPLEX path, watchdogged."""
import os, sys
sys.path.insert(0, "/Users/jonathanjenkins/GITHUB/VoiceLLM-Playground/Omni Model/Full Duplex")
os.environ["OMNI_LLM_GGUF"] = os.path.expanduser("~/models/gemma-omni-yolo/gemma-4-E4B-it-Q4_K_M.gguf")
import omni_duplex_gui as g
from pathlib import Path

out = Path(g.WORK_DIR) / "yolo_simplex_out"
console = os.fdopen(os.dup(1), "w", buffering=1)
saved = (os.dup(1), os.dup(2))
log = os.open(g.WORK_DIR / "yolo_simplex.log", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
os.dup2(log, 1); os.dup2(log, 2); os.close(log)

def say(m): print(m, file=console, flush=True)

import ctypes
lib = g._load_shim()
# Full simplex bindings — calling through ctypes WITHOUT argtypes truncates
# the 64-bit ctx pointer to int (both earlier "engine segfaults" were this).
for fn, res, args in [
    ("omni_c_stream_prefill", ctypes.c_int, [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]),
    ("omni_c_stream_decode", ctypes.c_int, [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]),
    ("omni_c_pop_text", ctypes.c_int, [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]),
    ("omni_c_set_system_prompt", None, [ctypes.c_void_p, ctypes.c_char_p]),
]:
    f = getattr(lib, fn); f.restype = res; f.argtypes = args
say("loading engine with GEMMA backbone (simplex)…")
eng = g.OmniNative(g.LLM_GGUF, out, media_type=g.MEDIA_AUDIO, language="en", duplex=False)
# Gemma-native template instead of the engine's Qwen-format default — run B
lib.omni_c_set_system_prompt(eng.ctx, (
    "You are a helpful English voice assistant. The audio is the user "
    "speaking to you. Answer their question briefly in English."
    "<end_of_turn>\n<start_of_turn>user\n").encode())
say("loaded (gemma-native prompt). prefill(ref, cnt=0)…")
ok = lib.omni_c_stream_prefill(eng.ctx, str(g.REF_AUDIO).encode(), 0)
say(f"prefill0 -> {ok}")
q = g._find_sibling("*/assets/question.wav")
ok = lib.omni_c_stream_prefill(eng.ctx, str(q).encode(), 1)
say(f"prefill1(question) -> {ok}")
say("decode… (watchdog is the shell timeout)")
ok = lib.omni_c_stream_decode(eng.ctx, str(out).encode(), 0)
say(f"decode -> {ok}")
buf = ctypes.create_string_buffer(4096)
texts = []
while lib.omni_c_pop_text(eng.ctx, buf, len(buf)):
    texts.append(buf.value.decode(errors="replace"))
say(f"TEXT OUT ({len(texts)} chunks): {' '.join(texts)[:400]!r}")
wavs = sorted(out.rglob("wav_*.wav"))
say(f"AUDIO OUT: {len(wavs)} wav chunks")
