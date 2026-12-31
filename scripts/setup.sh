#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OS="$(uname -s)"
ARCH="$(uname -m)"

echo "[setup] Building host Engram/Embedding C++ library ($OS/$ARCH)..."
if [[ "$OS" == "Darwin" ]]; then
  CXX="${CXX:-/usr/bin/clang++}"
  [[ ! -x "$CXX" ]] && CXX="$(command -v clang++)"
  EXTRA_FLAGS=()
  [[ "$ARCH" == "arm64" ]] && EXTRA_FLAGS+=(-mcpu=apple-m4)
  if [[ -d "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk" ]]; then
    EXTRA_FLAGS+=(-isysroot "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk")
  fi
  "$CXX" -O3 "${EXTRA_FLAGS[@]}" -std=c++17 -shared -fPIC \
    -o "$ROOT/host/libagent_venus_host.dylib" \
    "$ROOT/host/agent_venus_host.cpp"
  echo "[setup] Built $ROOT/host/libagent_venus_host.dylib"
else
  CXX="${CXX:-$(command -v g++ || command -v clang++)}"
  "$CXX" -O3 -std=c++17 -pthread -shared -fPIC \
    -o "$ROOT/host/libagent_venus_host.so" \
    "$ROOT/host/agent_venus_host.cpp"
  echo "[setup] Built $ROOT/host/libagent_venus_host.so"
fi
