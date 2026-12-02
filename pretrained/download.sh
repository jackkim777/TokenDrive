#!/usr/bin/env bash
set -euo pipefail

pretrained_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_id=Yunseong6/TokenDrive
revision=a82d6c2b82a185ddc70a53b2f729b519203e2158

if ! command -v hf >/dev/null 2>&1; then
  printf '%s\n' 'Install the Hugging Face CLI (huggingface_hub) and make hf available on PATH.' >&2
  exit 127
fi

HF_HUB_DISABLE_IMPLICIT_TOKEN=1 hf download "$repo_id" \
  .hydra/config.yaml SHA256SUMS checkpoints/best.ckpt/latest \
  checkpoints/best.ckpt/checkpoint/mp_rank_00_model_states.pt \
  --revision "$revision" --local-dir "$pretrained_dir"

cd -- "$pretrained_dir"
sha256sum -c SHA256SUMS
