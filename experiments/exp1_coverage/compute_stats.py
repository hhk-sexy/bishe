# experiments/exp1_coverage/compute_stats.py
import json
from collections import Counter, defaultdict
import pandas as pd


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def compute_label_stats(data):
    label_freq = Counter()
    label_combo = Counter()

    for item in data:
        l3s = sorted(item.get("l3_ids", []))
        for l in l3s:
            label_freq[l] += 1
        if l3s:
            label_combo[tuple(l3s)] += 1

    return label_freq, label_combo


def compute_coverage(label_freq, all_labels):
    covered = {l for l, c in label_freq.items() if c > 0}
    return {
        "total_labels": len(all_labels),
        "covered_labels": len(covered),
        "coverage": len(covered) / len(all_labels)
    }


def tail_coverage(real_freq, gen_freq, tail_threshold=5):
    tail_labels = {l for l, c in real_freq.items() if c <= tail_threshold}
    covered_tail = {l for l in tail_labels if gen_freq.get(l, 0) > 0}
    return {
        "tail_total": len(tail_labels),
        "tail_covered": len(covered_tail),
        "tail_coverage": len(covered_tail) / max(len(tail_labels), 1)
    }


def export_freq_csv(freq, path):
    df = pd.DataFrame(
        [{"l3_id": k, "freq": v} for k, v in freq.items()]
    ).sort_values("freq", ascending=False)
    df.to_csv(path, index=False)
