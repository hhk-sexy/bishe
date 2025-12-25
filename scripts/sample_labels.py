# scripts/sample_labels.py
import random
from typing import Dict, List, Tuple
from collections import Counter

def _sample_k(label_count_prob: Dict[int, float], max_k: int) -> int:
    ks = list(range(1, max_k + 1))
    ws = [label_count_prob.get(k, 0.0) for k in ks]
    s = sum(ws)
    if s <= 1e-9:
        return 1
    ws = [w / s for w in ws]
    return random.choices(ks, weights=ws, k=1)[0]

def sample_label_set(core_l3: str, label_count_prob: Dict[int, float], cooccur: Counter,
                     schema: Dict[str, Dict[str, str]], max_k: int) -> List[str]:
    k = _sample_k(label_count_prob, max_k)
    labels = {core_l3}

    # 共现候选
    candidates = []
    for (a, b), w in cooccur.items():
        if a == core_l3:
            candidates.append((b, w))
        elif b == core_l3:
            candidates.append((a, w))

    # 按权重抽
    if candidates:
        cand_labels, cand_w = zip(*candidates)
        for _ in range(10):  # 尝试若干次
            if len(labels) >= k:
                break
            picked = random.choices(cand_labels, weights=cand_w, k=1)[0]
            labels.add(picked)

    # 同L2回退
    if len(labels) < k and core_l3 in schema:
        core_l2 = schema[core_l3]["l2"]
        same_l2 = [l for l in schema.keys() if schema[l]["l2"] == core_l2]
        random.shuffle(same_l2)
        for l in same_l2:
            if len(labels) >= k:
                break
            labels.add(l)

    # 最后随机补齐
    if len(labels) < k:
        all_l3 = list(schema.keys())
        random.shuffle(all_l3)
        for l in all_l3:
            if len(labels) >= k:
                break
            labels.add(l)

    return sorted(labels)
