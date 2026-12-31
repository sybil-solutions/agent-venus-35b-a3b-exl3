#!/usr/bin/env bash
set -euo pipefail
MODEL_DIR="${1:-$HOME/models/agent-venus-35b-a3b-exl3-3.0bpw}"
DRAFT_DIR="${2:-$HOME/models/qwen4-35b-a3b-dflash2}"

python3 - "$MODEL_DIR" "$DRAFT_DIR" <<'PY'
import sys
from huggingface_hub import snapshot_download

model_dir, draft_dir = sys.argv[1], sys.argv[2]
print(f"[download] Agent-Venus-35BA3B EXL3 3.0bpw -> {model_dir}")
snapshot_download(
  repo_id="Xylolabs/Agent-Venus-35BA3B-EXL3-3.0bpw",
  revision="a3501e6211a72d7c583abc7217cf38a8578c227e",
  local_dir=model_dir,
)
print(f"[download] Zero-shot Qwen4-35B-A3B DFlash-2 -> {draft_dir}")
snapshot_download(
  repo_id="RadixArk/Qwen4-35B-A3B-Dflash2",
  local_dir=draft_dir,
)
print("[download] Complete!")
PY
