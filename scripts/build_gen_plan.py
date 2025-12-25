# scripts/build_gen_plan.py
import math
from collections import Counter
from typing import Dict, List

def build_gen_plan_scaled(l3_freq: Counter, schema_keys: List[str], target_total: int, mode: str) -> Dict[str, int]:
    """
    mode=tail: 频次越低权重越大（补长尾）
    mode=head: 频次越高权重越大（复刻分布）
    """
    weights = {}
    for l3 in schema_keys:
        c = l3_freq.get(l3, 0)
        if mode == "tail":
            # 低频更大权重；未覆盖最大
            w = 1.0 / (c + 1.0)
        else:
            # 高频更大权重；未覆盖仍给极小权重
            w = float(c + 1.0)
        weights[l3] = w

    total_w = sum(weights.values())
    plan = {}
    # 初分配
    for l3, w in weights.items():
        plan[l3] = int(math.floor(target_total * (w / total_w)))

    # 修正到精确总量（补齐差额）
    cur = sum(plan.values())
    diff = target_total - cur
    if diff > 0:
        # 按权重排序补齐
        for l3, _ in sorted(weights.items(), key=lambda x: x[1], reverse=True):
            if diff <= 0:
                break
            plan[l3] += 1
            diff -= 1
    elif diff < 0:
        diff = -diff
        # 从最小的开始扣
        for l3, _ in sorted(weights.items(), key=lambda x: x[1]):
            if diff <= 0:
                break
            if plan[l3] > 0:
                plan[l3] -= 1
                diff -= 1

    return plan
