# Agent-Venus-35BA3B EXL3 — Standalone Dual-Backend Blackwell Engine

100%-resident **zero-PyTorch** inference engine and OpenAI-compatible server for **[inclusionAI/Agent-Venus-35BA3B](https://huggingface.co/inclusionAI/Agent-Venus-35BA3B)** (`Xylolabs/Agent-Venus-35BA3B-EXL3-3.0bpw`) on a single **16 GB NVIDIA Blackwell GPU (RTX 5060 Ti 16GB)** — with **262,144-token (256K) Q4 Sparse QSA KV**, **Host RAM/NVMe Engram (PLE)**, **confidence-adaptive zero-shot DFlash-2**, and **built-in fine-tuned `mtp.layers.0`**.

Runs out of the box on **both**:
- **Native Linux / Windows-WSL2 PCIe NVIDIA GPUs** via direct `libcuda.so.1` Driver API (`--backend cuda`, zero PyTorch, zero tinygrad)
- **Apple Silicon macOS + RTX 5060 Ti 16GB over Chestnut ASM2464 USB4** (`--backend usb`, zero macOS NVIDIA drivers)

---

## Verified Benchmarks (Single RTX 5060 Ti 16GB, `432.7 GB/s` GDDR7, Mac mini M4 USB4)

All numbers below are live end-to-end hardware measurements on `Xylolabs/Agent-Venus-35BA3B-EXL3-3.0bpw@a3501e6211a7` (`5b` dense, `6b` `lm_head`, `3b` 256-expert MoE, `mul1`) with **262,144-token (256K) Q4 Sparse QSA KV** and **2,048 MiB Host Engram RAM cache**:

### Speed-Climb Progression

| Wave / Configuration | Math (Think) | Code | Mixed | Prose | 4-Domain Avg | Fib-Code | Cold Prefill (4K / 16K / 32K) | VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Base `M=1` (All-MMA)** | — | — | — | — | **`85.2 tok/s`** | `85.2 tok/s` | `1,528 / 1,640 / 1,648` (`M=128`) | `14.81 GiB` |
| **Wave 0:** DFlash-2 (`BLK=8`, fixed `M=8`, `M=128` PF) | `154.1–227.9` | `113.9` | `107.8` | `98.6` | `118.6 tok/s` | `164.4 tok/s` | `1,528 / 1,640 / 1,648` | `15.00 GiB` |
| **Wave 1:** Built-in `mtp.layers.0` (`k=3`, 1-repo) + `M=256` PF | `87.9` | `80.3` | `85.5` | `74.0` | `81.9 tok/s` | `99.4 tok/s` | `1,723 / 1,903 / 1,903` | `15.38 GiB` |
| **Wave 2 (Production):** DFlash-2 (`tau=0.50`, dynamic `verify_M in 2..8`) + `M=256` PF | **`161.3–227.9`** | **`127.6`** | **`115.0`** | **`110.6`** | **`128.6 tok/s`** | **`166.5 tok/s`** | **`1,795 / 1,949 / 1,954`** | **`15.08 GiB`** (`15.22 GiB` w/ 2× prefix cache) |

### Parity, Long-Context Retrieval & Native CUDA Verification

- **Strict All-MMA Greedy Parity (`256/256`):** `EXACT=True` (`256/256` bit-identical token IDs) verified for **both** `--spec dflash2` (`tau=0.00` and `tau=0.35`) and `--spec mtp` (`k=3`) against Base `M=1`.
- **208,000-Token Unique-Filler `Q4` NIAH:** `208,000` unique numbered-sentence tokens (needle at `~104K`) -> **`EMERALD-FALCON-9472` verbatim (`PASS`)**, **`1,799.2 tok/s` cold prefill (`115.6 s`)**, **`90.7 tok/s` decode at 208K depth** (`AL=2.40`).
- **In-Graph Hardware Clock Scaling:** `M=8` verify takes `15.25 ms` GPU at `pos=2K` and only `15.95 ms` GPU at `pos=200K` (`+0.70 ms` across 100× context growth via top-512 Sparse QSA indexing; 3-bit grouped MoE hits `406 GB/s` = 94% of GDDR7 peak).
- **Zero-Stack / Zero-Spill `sm_120` Cubins:** Every kernel in `agent_venus_ops_sm120.cubin` and `agent_venus_moe_grouped_sm120.cubin` compiles with `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`.
- **Native Linux `libcuda.so.1` Suite:** `7/7` tests pass in `tests/smoke_cuda.py --backend cuda` (zero PyTorch, zero tinygrad).

---

## Architecture & Memory Budget (`15.22 GiB / 15.55 GiB`)

- **GPU VRAM (`15.22 GiB`):**
  - `11.396 GiB`: 40 layers × 256 routed 3-bit EXL3 MoE experts (`10,240` experts, `mul1`)
  - `1.575 GiB`: 5-bit dense GDN/QSA/shared projections + 6-bit `lm_head` + W8A8 Hyper-Connections (`hc_count=4`) + PLE projections
  - `0.260 GiB`: Zero-shot `RadixArk/Qwen4-35B-A3B-Dflash2` (W8A8 + 5× SWA-2048 FP16 rings)
  - `1.632 GiB`: Full **262,144-token Q4 Sparse QSA KV** (10 QSA layers + 4-tok block indexer pools + 4 sinks + 128-tok FP16 recent ring) + 30× FP32 GDN states + PLE dilated conv state
  - `0.148 GiB`: 2-slot GPU-to-GPU D2D prefix cache (`snap_last` + `snap_sys`, 4-token aligned)
  - `0.213 GiB`: Scratch & Split-K buffers (`M=256` chunked prefill)
- **Host RAM + NVMe (`~3.2 GiB` RAM + `19.37 GiB` NVMe):**
  - `970 MiB` mmap'd BF16 `embed_tokens` (`model-00001-of-00002.safetensors`, zero quantization loss)
  - `2,048 MiB` 4-way set-associative RAM LRU cache fronting `19.37 GiB` `ngram_embedding.safetensors` (`F_NOCACHE=1` direct NVMe `pread`, ARM64 NEON / pthread K=8 decode)
  - `242.5 MiB` mmap'd DFlash-2 bilinear candidate-selector codebooks

---

## Quick Start

### 1. Build Host Library & Download Weights

```bash
pip install -r requirements.txt
bash scripts/setup.sh
bash scripts/download.sh
```

> Non-`sm_120` NVIDIA GPUs (e.g. `sm_86`, `sm_89`, `sm_90`, `sm_100`, `sm_121`) automatically compile arch-specific cubins via `nvcc` on first launch, or run `bash scripts/build_kernels.sh sm_89`.

### 2. Run OpenAI-Compatible Server

```bash
# Linux / WSL2 native CUDA (auto-detected):
python3 serve.py --host 0.0.0.0 --port 8080 \
  --model-dir ~/models/agent-venus-35b-a3b-exl3-3.0bpw \
  --draft-dir ~/models/qwen4-35b-a3b-dflash2 \
  --spec dflash2 --tau 0.50 --kv q4 --max-ctx 262144 --prefill-chunk 256

# 1-Repo Standalone Built-in MTP (no extra draft download):
python3 serve.py --host 0.0.0.0 --port 8080 --spec mtp --mtp-k 3 --kv q4 --max-ctx 262144
```

### 3. Run Benchmarks & Native CUDA Verification

```bash
# Native Linux CUDA Driver API smoke suite (no model weights needed):
python3 tests/smoke_cuda.py --backend cuda --device 0

# Full parity + 4-domain decode + M=256 prefill + 208K unique-filler NIAH:
python3 run_agent_venus.py --spec dflash2 --tau 0.50 --kv-mode q4 --max-ctx 262144 \
  --prefill-chunk 256 --test-lossless --bench --niah-200k
```

## License

MIT License (see `LICENSE` and `THIRD_PARTY_LICENSES.md`). Model weights are governed by [inclusionAI/Agent-Venus-35BA3B](https://huggingface.co/inclusionAI/Agent-Venus-35BA3B) (Apache 2.0).
