#!/usr/bin/env bash
set -e


OUT_DIR="/Users/honghaokai/Desktop/data_gen/experiments/exp4_difficulty"

mkdir -p "$OUT_DIR/outputs" "$OUT_DIR/figures" "$OUT_DIR/tables"

python -m scripts.exp4_generate_hard \
  --config "/home/honghk/honghk_nfs_data/Risk_Finance/data_generation/configs/exp4.yaml"

python -m scripts.exp4_judge_difficulty \
  --config "/home/honghk/honghk_nfs_data/Risk_Finance/data_generation/configs/exp4.yaml"

python -m data_generation.scripts.exp4_weak_baseline \
  --config "$ROOT_DIR/configs/exp4.yaml"

python -m data_generation.scripts.exp4_features \
  --config "$ROOT_DIR/configs/exp4.yaml"

python -m data_generation.scripts.exp4_report \
  --config "$ROOT_DIR/configs/exp4.yaml"

echo "✅ Exp4 done. Outputs in: $OUT_DIR"
