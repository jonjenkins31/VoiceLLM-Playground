#!/usr/bin/env bash
# Builds libomni_shim.dylib — the C ABI that lets Python drive llama.cpp-omni
# in-process, with no HTTP server and no subprocess.
#
# Prereq: llama.cpp-omni already built. Note -DLLAMA_OPENSSL=OFF: with OpenSSL
# present the omni *server* exits 0 at startup, and while we don't use the
# server here, the flag keeps one build tree usable for both.
#
#   git clone https://github.com/tc-mb/llama.cpp-omni.git ~/GITHUB/llama.cpp-omni
#   cd ~/GITHUB/llama.cpp-omni
#   cmake -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_OPENSSL=OFF
#   cmake --build build --target llama-omni-server --target llama-omni-cli -j
set -euo pipefail

OMNI="${OMNI_REPO:-$HOME/GITHUB/llama.cpp-omni}"
HERE="$(cd "$(dirname "$0")" && pwd)"

[ -f "$OMNI/build/bin/libomni.dylib" ] || {
    echo "libomni.dylib not found under $OMNI/build/bin — build llama.cpp-omni first" >&2
    exit 1
}

clang++ -std=c++17 -O2 -shared -fPIC \
    -I"$OMNI/tools/omni" -I"$OMNI/common" -I"$OMNI/include" \
    -I"$OMNI/ggml/include" -I"$OMNI/vendor" -I"$OMNI/src" \
    "$HERE/omni_shim.cpp" -o "$HERE/libomni_shim.dylib" \
    -L"$OMNI/build/bin" -lomni -lllama -lllama-common -lggml -lggml-base \
    -Wl,-rpath,"$OMNI/build/bin"

echo "built $HERE/libomni_shim.dylib"
