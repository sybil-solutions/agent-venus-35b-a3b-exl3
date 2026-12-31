#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ARCH="${1:-sm_120}"
OUT="$ROOT/cubins"
if [[ "$ARCH" != "sm_120" ]]; then
  OUT="$ROOT/cubins/$ARCH"
fi
mkdir -p "$OUT"
NVCC="${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}"
for base in agent_venus_ops agent_venus_moe_grouped exl3_splitk exl3_gemv_fp32; do
  echo "Building ${base}_sm120.cu -> $OUT/${base}_sm120.cubin ($ARCH)..."
  "$NVCC" -arch="$ARCH" -cubin -O3 --use_fast_math --ptxas-options=-v \
    -I"$ROOT/kernels/include" -I"$ROOT/kernels" \
    "$ROOT/kernels/${base}_sm120.cu" -o "$OUT/${base}_sm120.cubin"
done
echo "Done: $(ls -lh "$OUT"/*.cubin)"
