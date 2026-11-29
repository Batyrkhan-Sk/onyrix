#!/usr/bin/env bash
# Train a LoRA with kohya sd-scripts in the separate training venv (.venv-train).
# Usage: scripts/train_lora.sh <training.toml> <dataset.toml>
# Log: logs/train_<name>.log ; checkpoints: models/loras/<name>/
set -euo pipefail
cd "$(dirname "$0")/.."
cfg="$1"; ds="$2"
name="$(basename "$cfg" .toml)"
mkdir -p logs
# kohya embeds the training settings in each .safetensors' metadata; keep the source configs too
out="models/loras/${name}"; mkdir -p "$out"; cp "$cfg" "$ds" "$out/"
cd sd-scripts
PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 ../.venv-train/Scripts/python.exe train_network.py \
  --config_file "../$cfg" --dataset_config "../$ds" 2>&1 | tee "../logs/train_${name}.log"
