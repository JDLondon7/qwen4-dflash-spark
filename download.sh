#!/usr/bin/env bash
# Fetch the target checkpoint (~47 GB) and the DFlash2 drafter (~0.8 GB), pinned to the
# revisions measured in results/. Resumable: re-run it after an interruption.
set -euo pipefail
MODEL_DIR=${MODEL_DIR:-$HOME/models/Qwen4-35B-A3B-NVFP4}
DRAFT_DIR=${DRAFT_DIR:-$HOME/models/Qwen4-35B-A3B-Dflash2}
MODEL_REV=${MODEL_REV:-7d83fac3c8f038eebf69d6373e332853fb5001a7}
DRAFT_REV=${DRAFT_REV:-cb9d9b218715}
mkdir -p "$MODEL_DIR" "$DRAFT_DIR"
free_gib=$(df -BG --output=avail "$MODEL_DIR" | tail -1 | tr -dc 0-9)
[ "$free_gib" -ge 55 ] || echo "warning: ${free_gib} GiB free at $MODEL_DIR; the checkpoint and drafter need about 48 GiB" >&2
if command -v hf >/dev/null; then dl=(hf download)
elif command -v huggingface-cli >/dev/null; then dl=(huggingface-cli download)
else echo "install the Hugging Face CLI first: pip install -U huggingface_hub" >&2; exit 1; fi
"${dl[@]}" RadixArk/Qwen4-35B-A3B-NVFP4 --revision "$MODEL_REV" --local-dir "$MODEL_DIR"
"${dl[@]}" RadixArk/Qwen4-35B-A3B-Dflash2 --revision "$DRAFT_REV" --local-dir "$DRAFT_DIR"
echo "checkpoint ready at $MODEL_DIR, drafter at $DRAFT_DIR"
