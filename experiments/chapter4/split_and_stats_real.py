import os
import json
import argparse
import random
from collections import defaultdict
from typing import List, Dict, Any, Tuple

import pandas as pd

TOTAL_L3 = 145  # L3_001 ~ L3_145


# -------------------------
# IO
# -------------------------
def read_jsonl(path: str) -> List[Dict[str, Any]]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))
    return data


def write_jsonl(path: str, items: List[Dict[str, Any]]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")


# -------------------------
# Utils
# -------------------------
def safe_list(x) -> List[Any]:
    if x is None:
        return []
    if isinstance(x, list):
        return x
    return [x]


def clean_l3_ids(item: Dict[str, Any], label_key: str = "l3_ids") -> List[str]:
    labels = safe_list(item.get(label_key, []))
    out = []
    for lb in labels:
        if lb is None:
            continue
        s = str(lb).strip()
        if s.startswith("L3_"):
            out.append(s)
    return out


# -------------------------
# Split (random / stratify by |Y|)
# -------------------------
def split_random(items: List[Dict[str, Any]], n_train: int, n_val: int, n_test: int, seed: int):
    rng = random.Random(seed)
    idxs = list(range(len(items)))
    rng.shuffle(idxs)
    items_shuf = [items[i] for i in idxs]

    train = items_shuf[:n_train]
    val = items_shuf[n_train:n_train + n_val]
    test = items_shuf[n_train + n_val:n_train + n_val + n_test]
    return train, val, test


def split_by_labelcount(items: List[Dict[str, Any]], n_train: int, n_val: int, n_test: int,
                        seed: int, label_key: str = "l3_ids"):
    """
    层次抽样：按每条样本的标签数 k=|Y| 分桶，在每个桶内打乱，再按全局比例分配到 train/val/test，
    最终严格满足 n_train/n_val/n_test。
    """
    total = len(items)
    assert n_train + n_val + n_test == total, "split sizes must sum to total"

    # 1) buckets by k=|Y|
    buckets = defaultdict(list)
    for it in items:
        k = len(clean_l3_ids(it, label_key=label_key))
        buckets[k].append(it)

    # 2) shuffle inside each bucket (deterministic)
    rng = random.Random(seed)
    for k in buckets:
        rng.shuffle(buckets[k])

    # 3) allocate bucket-wise with global remaining counters
    remain = {"train": n_train, "val": n_val, "test": n_test}
    train, val, test = [], [], []

    # process buckets from large to small helps stability
    for k in sorted(buckets.keys(), reverse=True):
        bucket = buckets[k]
        m = len(bucket)
        if m == 0:
            continue

        # ideal allocation by proportion
        p_train = n_train / total
        p_val = n_val / total
        p_test = n_test / total

        ideal_train = int(round(m * p_train))
        ideal_val = int(round(m * p_val))
        ideal_test = m - ideal_train - ideal_val  # fill the rest

        # clip by remaining
        alloc = {"train": min(ideal_train, remain["train"]),
                 "val": min(ideal_val, remain["val"]),
                 "test": min(ideal_test, remain["test"])}

        used = alloc["train"] + alloc["val"] + alloc["test"]

        # if we didn't allocate all due to remaining limits, distribute leftovers
        leftovers = m - used
        if leftovers > 0:
            # give leftovers to splits that still need most
            order = sorted(["train", "val", "test"], key=lambda s: remain[s], reverse=True)
            for _ in range(leftovers):
                for s in order:
                    if remain[s] - alloc[s] > 0:
                        alloc[s] += 1
                        break

        # now take from bucket
        offset = 0
        if alloc["train"] > 0:
            train.extend(bucket[offset: offset + alloc["train"]])
            offset += alloc["train"]
            remain["train"] -= alloc["train"]
        if alloc["val"] > 0:
            val.extend(bucket[offset: offset + alloc["val"]])
            offset += alloc["val"]
            remain["val"] -= alloc["val"]
        if alloc["test"] > 0:
            test.extend(bucket[offset: offset + alloc["test"]])
            offset += alloc["test"]
            remain["test"] -= alloc["test"]

    # 4) safety: if rounding caused any mismatch, fix by moving samples
    def fix_sizes():
        nonlocal train, val, test
        # move from oversize to undersize
        splits = {"train": train, "val": val, "test": test}
        target = {"train": n_train, "val": n_val, "test": n_test}

        def overs_unders():
            over = []
            under = []
            for s in ["train", "val", "test"]:
                diff = len(splits[s]) - target[s]
                if diff > 0:
                    over.append((s, diff))
                elif diff < 0:
                    under.append((s, -diff))
            return over, under

        over, under = overs_unders()
        rng2 = random.Random(seed + 999)
        while over and under:
            s_over, d_over = over[0]
            s_under, d_under = under[0]
            move_cnt = min(d_over, d_under)

            # move move_cnt samples (randomly pick from the end for determinism-ish)
            # optionally shuffle the donor list a bit
            donor = splits[s_over]
            # deterministic pick: pop from end
            moved = [donor.pop() for _ in range(move_cnt)]
            splits[s_under].extend(moved)

            over, under = overs_unders()

        train, val, test = splits["train"], splits["val"], splits["test"]

    fix_sizes()

    assert len(train) == n_train and len(val) == n_val and len(test) == n_test, \
        f"final sizes mismatch: {len(train)}, {len(val)}, {len(test)}"

    return train, val, test


# -------------------------
# Stats
# -------------------------
def compute_stats(items: List[Dict[str, Any]], label_key: str = "l3_ids") -> Dict[str, Any]:
    n = len(items)
    if n == 0:
        return dict(n=0, avg_labels=0.0, coverage=0.0, avg_len=0.0, uniq_labels=0)

    label_counts = []
    text_lens = []
    uniq = set()

    for it in items:
        labels = clean_l3_ids(it, label_key=label_key)
        label_counts.append(len(labels))
        uniq.update(labels)

        text = str(it.get("text", ""))
        # 平均文本长度：默认按字符数（中文友好）
        text_lens.append(len(text))

    avg_labels = sum(label_counts) / n
    avg_len = sum(text_lens) / n
    uniq_cnt = len(uniq)
    coverage = uniq_cnt / float(TOTAL_L3)

    return dict(
        n=n,
        avg_labels=avg_labels,
        coverage=coverage,
        avg_len=avg_len,
        uniq_labels=uniq_cnt
    )


def latex_rows(df: pd.DataFrame) -> str:
    lines = []
    for _, r in df.iterrows():
        lines.append(
            f"{r['数据集划分']} & {r['样本数量']} & {r['平均标签数']} & {r['标签覆盖率']} & {r['平均文本长度']} \\\\"
        )
    return "\n".join(lines)


# -------------------------
# Main
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="未划分的真实数据 jsonl")
    ap.add_argument("--out_dir", default="data/splits", help="输出目录")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_train", type=int, default=468)
    ap.add_argument("--n_val", type=int, default=155)
    ap.add_argument("--n_test", type=int, default=155)
    ap.add_argument("--label_key", default="l3_ids", choices=["l3_ids", "raw_labels"])
    ap.add_argument("--method", default="labelcount", choices=["labelcount", "random"],
                    help="labelcount=按|Y|分桶层次抽样；random=纯随机")
    args = ap.parse_args()

    items = read_jsonl(args.input)
    total = len(items)
    expect = args.n_train + args.n_val + args.n_test
    if total != expect:
        raise ValueError(f"输入数据条数={total}，但 split 目标={expect}（n_train+n_val+n_test）不一致")

    if args.method == "random":
        train, val, test = split_random(items, args.n_train, args.n_val, args.n_test, args.seed)
    else:
        train, val, test = split_by_labelcount(items, args.n_train, args.n_val, args.n_test,
                                               seed=args.seed, label_key=args.label_key)

    # save
    out_dir = args.out_dir
    train_path = os.path.join(out_dir, "real_train.jsonl")
    val_path = os.path.join(out_dir, "real_val.jsonl")
    test_path = os.path.join(out_dir, "real_test.jsonl")

    write_jsonl(train_path, train)
    write_jsonl(val_path, val)
    write_jsonl(test_path, test)

    # stats for table
    rows = []
    for name, split_items in [
        ("训练集（Real-Train）", train),
        ("验证集（Real-Val）", val),
        ("测试集（Real-Test）", test),
    ]:
        st = compute_stats(split_items, label_key=args.label_key)
        rows.append({
            "数据集划分": name,
            "样本数量": st["n"],
            "平均标签数": round(st["avg_labels"], 3),
            "标签覆盖率": f"{st['coverage'] * 100:.2f}%",
            "平均文本长度": round(st["avg_len"], 1),
            "_unique_labels_cnt": st["uniq_labels"]
        })

    # overall
    st_all = compute_stats(items, label_key=args.label_key)
    rows.append({
        "数据集划分": "合计",
        "样本数量": st_all["n"],
        "平均标签数": round(st_all["avg_labels"], 3),
        "标签覆盖率": f"{st_all['coverage'] * 100:.2f}%",
        "平均文本长度": round(st_all["avg_len"], 1),
        "_unique_labels_cnt": st_all["uniq_labels"]
    })

    df = pd.DataFrame(rows)

    print("\n=== 已输出 split 文件 ===")
    print("train:", train_path)
    print("val  :", val_path)
    print("test :", test_path)

    print("\n=== 表格统计（可直接填表） ===")
    print(df.drop(columns=["_unique_labels_cnt"]).to_string(index=False))

    print("\n=== 自查：每个 split 覆盖到的 unique L3 数（/145） ===")
    for _, r in df.iterrows():
        print(f"{r['数据集划分']}: {int(r['_unique_labels_cnt'])} / {TOTAL_L3}")

    print("\n=== LaTeX 行（复制到 tabular） ===")
    print(latex_rows(df.drop(columns=["_unique_labels_cnt"])))


if __name__ == "__main__":
    main()



'''
/home/honghk/honghk_nfs_data/Risk_Finance/data_generation/data/real_data.jsonl
'''

