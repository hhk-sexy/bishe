# scripts/analyze_real_data.py
from collections import Counter
from itertools import combinations

def analyze(real_data):
    l3_freq = Counter()
    label_count_dist = Counter()
    cooccur = Counter()

    for item in real_data:
        labels = item.get("l3_ids", [])
        if not labels:
            continue
        label_count_dist[len(labels)] += 1
        for l in labels:
            l3_freq[l] += 1
        for a, b in combinations(sorted(set(labels)), 2):
            cooccur[(a, b)] += 1

    return l3_freq, label_count_dist, cooccur
