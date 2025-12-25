# scripts/exp1_coverage_stats.py
import argparse
import json
from collections import Counter
from pathlib import Path

def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", required=True, help="real_data.jsonl")
    parser.add_argument("--gen", required=True, help="generated jsonl (or deduped)")
    parser.add_argument("--out", required=True, help="output dir")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    real_data = list(load_jsonl(args.real))
    gen_data = list(load_jsonl(args.gen))

    # ========= 统计 real =========
    real_l3 = Counter()
    for x in real_data:
        for l in x.get("l3_ids", []):
            real_l3[l] += 1

    # ========= 统计 gen =========
    gen_l3 = Counter()
    for x in gen_data:
        for l in x.get("l3_ids", []):
            gen_l3[l] += 1

    # ========= 所有出现过的标签全集 =========
    all_labels = sorted(set(real_l3.keys()) | set(gen_l3.keys()))
    total_labels = len(all_labels)

    real_covered = len([k for k, v in real_l3.items() if v > 0])
    gen_covered = len([k for k, v in gen_l3.items() if v > 0])

    # ========= tail 定义（基于 real 的低频标签）=========
    # 你之前的逻辑：real 中出现 <=2 次的
    tail_labels = [k for k, v in real_l3.items() if v <= 2]

    tail_total = len(tail_labels)
    tail_covered = len([k for k in tail_labels if gen_l3.get(k, 0) > 0])

    stats = {
        "real_coverage": {
            "total_labels": total_labels,
            "covered_labels": real_covered,
            "coverage": real_covered / total_labels if total_labels else 0.0
        },
        "gen_coverage": {
            "total_labels": total_labels,
            "covered_labels": gen_covered,
            "coverage": gen_covered / total_labels if total_labels else 0.0
        },
        "tail_coverage": {
            "tail_total": tail_total,
            "tail_covered": tail_covered,
            "tail_coverage": tail_covered / tail_total if tail_total else 0.0
        }
    }

    # ========= 保存 =========
    with open(out_dir / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print("==== Coverage Stats ====")
    print(json.dumps(stats, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
