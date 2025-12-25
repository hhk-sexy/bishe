#!/usr/bin/env bash
set -e

# ===== 你本机路径（按你给的）=====
REAL_JSONL="/home/honghk/honghk_nfs_data/Risk_Finance/data_generation/data/real_data.jsonl"
SYN_JSONL="/home/honghk/honghk_nfs_data/Risk_Finance/data_generation/data/synthetic_data_D0.jsonl"
LABEL_SCHEMA="/home/honghk/honghk_nfs_data/Risk_Finance/data_generation/data/label_schema.csv"

# ===== 输出目录（论文里引用用这个相对路径更方便）=====
OUT_DIR="experiments/exp34_3_quality/outputs"

python3 /home/honghk/honghk_nfs_data/Risk_Finance/data_generation/experiments/exp34_3_quality/exp34_3_quality.py \
  --real_jsonl "${REAL_JSONL}" \
  --syn_jsonl "${SYN_JSONL}" \
  --label_schema_csv "${LABEL_SCHEMA}" \
  --out_dir "${OUT_DIR}" \
  --topk 25 \
  --self_consistency_k 3
