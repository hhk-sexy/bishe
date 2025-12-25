# experiments/exp1_coverage/run_exp1.py
import json
import pandas as pd
from compute_stats import (
    load_jsonl, compute_label_stats,
    compute_coverage, tail_coverage, export_freq_csv
)
from plot_distribution import plot_freq_curve
from export_latex import export_coverage_table


REAL_PATH = "/home/honghk/honghk_nfs_data/Risk_Finance/data_generation/data/real_data.jsonl"
GEN_PATH = "/home/honghk/honghk_nfs_data/Risk_Finance/data_generation/data/synthetic_data_D0.jsonl"
LABEL_SCHEMA = "/home/honghk/honghk_nfs_data/Risk_Finance/data_generation/data/label_schema.csv"

OUT_DIR = "/home/honghk/honghk_nfs_data/Risk_Finance/data_generation/experiments/exp1_coverage/outputs"


def main():
    # 1. load data
    real_data = list(load_jsonl(REAL_PATH))
    gen_data = list(load_jsonl(GEN_PATH))

    schema = pd.read_csv(LABEL_SCHEMA)
    all_labels = set(schema["l3_id"].tolist())

    # 2. stats
    real_freq, real_combo = compute_label_stats(real_data)
    gen_freq, gen_combo = compute_label_stats(gen_data)

    # 3. coverage
    real_cov = compute_coverage(real_freq, all_labels)
    gen_cov = compute_coverage(gen_freq, all_labels)
    tail_cov = tail_coverage(real_freq, gen_freq)

    stats = {
        "real_coverage": real_cov,
        "gen_coverage": gen_cov,
        "tail_coverage": tail_cov
    }

    with open(f"{OUT_DIR}/stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    # 4. export freq
    export_freq_csv(real_freq, f"{OUT_DIR}/label_freq_real.csv")
    export_freq_csv(gen_freq, f"{OUT_DIR}/label_freq_gen.csv")

    # 5. plot
    plot_freq_curve(
        f"{OUT_DIR}/label_freq_real.csv",
        f"{OUT_DIR}/label_freq_gen.csv",
        f"{OUT_DIR}/fig_label_dist.png"
    )

    # 6. latex
    export_coverage_table(
        real_cov, gen_cov,
        f"{OUT_DIR}/table_coverage.tex"
    )

    print("Experiment 1 finished.")


if __name__ == "__main__":
    main()
