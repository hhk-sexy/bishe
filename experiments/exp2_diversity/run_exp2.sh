#!/usr/bin/env bash
set -e

# =========================
# Paths (根据你提供的真实路径)
# =========================
REAL_DATA="/home/honghk/honghk_nfs_data/Risk_Finance/data_generation/data/real_data.jsonl"
SYN_DATA="/home/honghk/honghk_nfs_data/Risk_Finance/data_generation/data/synthetic_data_D0.jsonl"
EXP1_STATS="/Users/honghaokai/Desktop/data_gen/experiments/exp1_coverage/outputs/stats.json"

EXP2_ROOT="/home/honghk/honghk_nfs_data/Risk_Finance/data_generation/experiments/exp2_diversity"

DEDUP_SCRIPT="/home/honghk/honghk_nfs_data/Risk_Finance/data_generation/experiments/exp2_diversity/exp2_diversity_dedup.py"
COVERAGE_SCRIPT="/home/honghk/honghk_nfs_data/Risk_Finance/data_generation/experiments/exp1_coverage/exp1_coverage_stats.py"   # 你实验一用的统计脚本

EMB_MODEL="BAAI/bge-large-zh-v1.5"
BATCH=256

mkdir -p "$EXP2_ROOT"

echo "==============================="
echo " Experiment 2: Diversity & Dedup"
echo "==============================="

# =========================
# 1. 阈值敏感性分析
# =========================
echo "[Step 1] Threshold sensitivity analysis"

for THR in 0.88 0.90 0.92
do
  OUT_DIR="$EXP2_ROOT/thr_${THR}"
  mkdir -p "$OUT_DIR"

  echo ">> Running dedup with threshold=${THR}"
  python "$DEDUP_SCRIPT" \
    --syn "$SYN_DATA" \
    --out "$OUT_DIR" \
    --emb_model "$EMB_MODEL" \
    --thr "$THR" \
    --batch "$BATCH"
done

# =========================
# 2. 去重后覆盖是否下降
#    使用 τ=0.90 作为主实验
# =========================
echo "[Step 2] Coverage after deduplication"

DEDUP_MAIN="$EXP2_ROOT/thr_0.90/synthetic_d0_dedup.jsonl"
COV_OUT="$EXP2_ROOT/coverage_after_dedup"
mkdir -p "$COV_OUT"

python "$COVERAGE_SCRIPT" \
  --real "$REAL_DATA" \
  --gen "$DEDUP_MAIN" \
  --out "$COV_OUT"

# =========================
# 3. 汇总对比（原始 vs 去重后）
# =========================
echo "[Step 3] Collecting comparison stats"

python - <<EOF
import json
from pathlib import Path

exp2 = Path("$EXP2_ROOT")
out = exp2 / "summary"
out.mkdir(exist_ok=True)

# 读取 exp1 stats
with open("$EXP1_STATS", "r") as f:
    exp1 = json.load(f)

# 读取去重后 coverage
with open("$COV_OUT/stats.json", "r") as f:
    dedup_cov = json.load(f)

summary = {
    "before_dedup": exp1["gen_coverage"],
    "after_dedup": dedup_cov["gen_coverage"],
    "tail_before_dedup": exp1["tail_coverage"],
    "tail_after_dedup": dedup_cov["tail_coverage"]
}

with open(out / "coverage_compare.json", "w") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

print("[OK] coverage comparison saved:", out / "coverage_compare.json")
EOF

echo "==============================="
echo " Experiment 2 DONE"
echo " Results under: $EXP2_ROOT"
echo "==============================="


