import argparse
import json
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Any, Tuple, Set

import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

# =========================
# Font setup (Chinese safe)
# =========================
def setup_chinese_font():
    candidates = [
        "PingFang SC", "Songti SC", "Heiti SC",
        "SimHei", "Microsoft YaHei",
        "Noto Sans CJK SC", "Noto Sans CJK JP",
        "Arial Unicode MS"
    ]
    available = set([f.name for f in matplotlib.font_manager.fontManager.ttflist])
    for name in candidates:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False


# =========================
# IO helpers
# =========================
def load_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def read_label_schema(csv_path: str) -> Dict[str, Dict[str, str]]:
    """
    label_schema.csv has headers:
    l1,l2,l3,待讨论事项,风险指标规则,风险详请描述格式,model_type,二次划分,备注,字段映射,l3_id
    Note: first column may contain BOM (e.g. \ufeffl1).
    """
    df = pd.read_csv(csv_path, encoding="utf-8-sig")  # handle BOM
    # normalize columns
    df.columns = [c.replace("\ufeff", "").strip() for c in df.columns]
    required = {"l1", "l2", "l3", "l3_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"label_schema_csv missing columns: {missing}, got={list(df.columns)}")

    schema = {}
    for _, row in df.iterrows():
        l3_id = str(row["l3_id"]).strip()
        schema[l3_id] = {c: ("" if pd.isna(row[c]) else str(row[c]).strip()) for c in df.columns}
    return schema


# =========================
# Slot extraction (simple but effective for analysis)
# =========================
@dataclass
class Slots:
    entity: str = ""
    yields: List[str] = None
    money: List[str] = None
    urgency: List[str] = None
    fund_behavior: List[str] = None

YIELD_PAT = re.compile(r"(年化|月|周|日)?\s*([0-9]{1,3}(\.[0-9]+)?)\s*%")
MONEY_PAT = re.compile(r"([0-9]{1,3}(?:,[0-9]{3})*(?:\.[0-9]+)?\s*(万|亿|千|元|万元|亿元))")
URGENCY_PAT = re.compile(r"(限时|名额|仅限|截止|倒计时|最后\d+天|今日内|本周内|先到先得)")
ENTITY_PAT = re.compile(r"([A-Za-z0-9\u4e00-\u9fff]{2,30}(?:公司|集团|平台|APP|理财|财富|资本|科技))")
FUND_BEHAVIOR_PAT = re.compile(r"(吸收资金|集资|返利|返现|拉新|提现|冻结|资金池|卷款|跑路|保本|稳赚|高息)")

def extract_slots(text: str) -> Slots:
    yields = [m.group(0) for m in YIELD_PAT.finditer(text)]
    money = [m.group(0) for m in MONEY_PAT.finditer(text)]
    urgency = [m.group(0) for m in URGENCY_PAT.finditer(text)]
    entity = ""
    ent = ENTITY_PAT.search(text)
    if ent:
        entity = ent.group(1)
    fund = list({m.group(0) for m in FUND_BEHAVIOR_PAT.finditer(text)})
    return Slots(entity=entity, yields=yields, money=money, urgency=urgency, fund_behavior=fund)


# =========================
# Label-semantic support heuristic
# =========================
def schema_keywords(schema_row: Dict[str, str]) -> List[str]:
    """
    Extract weak keywords from '风险指标规则' and '风险详请描述格式' and 'l3'.
    Keep Chinese tokens / key phrases.
    """
    fields = [
        schema_row.get("风险指标规则", ""),
        schema_row.get("风险详请描述格式", ""),
        schema_row.get("l3", ""),
    ]
    s = " ".join([x for x in fields if x])
    s = re.sub(r"[\(\)（）\[\]【】<>《》:：，,。.!?；;、\n\r\t]+", " ", s)
    # Keep short phrases split by spaces
    toks = [t.strip() for t in s.split(" ") if t.strip()]
    # Filter overly generic tokens
    stop = {"该主体", "涉嫌", "存在", "行为", "相关", "风险", "问题", "项目", "平台"}
    toks = [t for t in toks if t not in stop and len(t) >= 2]
    # Dedup keep order
    seen = set()
    out = []
    for t in toks:
        if t not in seen:
            out.append(t)
            seen.add(t)
    return out[:12]  # keep top


def support_score(text: str, schema_row: Dict[str, str]) -> float:
    """
    Weak support: keyword hits + slot cues
    Returns a float in [0,1] (rough).
    """
    kws = schema_keywords(schema_row)
    hits = 0
    for kw in kws:
        if kw and kw in text:
            hits += 1
    # slot cues
    slots = extract_slots(text)
    cue = 0
    if slots.yields: cue += 1
    if slots.money: cue += 1
    if slots.entity: cue += 1
    if slots.fund_behavior: cue += 1

    # normalize
    kw_part = 0.0 if not kws else min(1.0, hits / max(1, min(5, len(kws))))
    cue_part = min(1.0, cue / 3.0)
    return 0.7 * kw_part + 0.3 * cue_part


def label_conflict(sample: Dict[str, Any], schema: Dict[str, Dict[str, str]], threshold: float = 0.20) -> Tuple[bool, List[str]]:
    """
    conflict=True if any label has weak support below threshold.
    Return conflict flag and list of problematic labels.
    """
    text = sample.get("text", "")
    bad = []
    for l3 in sample.get("l3_ids", []):
        row = schema.get(l3)
        if not row:
            bad.append(l3)
            continue
        sc = support_score(text, row)
        if sc < threshold:
            bad.append(l3)
    return (len(bad) > 0), bad


# =========================
# Self-consistency (lightweight proxy)
# =========================
def jaccard(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / max(1, len(a | b))


def main():
    setup_chinese_font()

    ap = argparse.ArgumentParser()
    ap.add_argument("--real_jsonl", required=True)
    ap.add_argument("--syn_jsonl", required=True)
    ap.add_argument("--label_schema_csv", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--topk", type=int, default=25)
    ap.add_argument("--self_consistency_k", type=int, default=3)
    args = ap.parse_args()

    out_dir = args.out_dir
    figs_dir = os.path.join(out_dir, "figs")
    tables_dir = os.path.join(out_dir, "tables")
    report_dir = os.path.join(out_dir, "report")
    ensure_dir(figs_dir)
    ensure_dir(tables_dir)
    ensure_dir(report_dir)

    schema = read_label_schema(args.label_schema_csv)
    real = list(load_jsonl(args.real_jsonl))
    syn = list(load_jsonl(args.syn_jsonl))

    # -------------------------
    # Basic coverage numbers (for context)
    # -------------------------
    def covered_l3(data):
        s = set()
        for x in data:
            for l in x.get("l3_ids", []):
                s.add(l)
        return s

    real_cov = covered_l3(real)
    syn_cov = covered_l3(syn)
    total_labels = len(schema)

    # -------------------------
    # (1) Label-semantic consistency (weak)
    # -------------------------
    conflict_flags = []
    conflict_by_label = Counter()
    conflict_samples = 0

    # per-label evidence missing count
    for x in syn:
        conflict, bad = label_conflict(x, schema, threshold=0.20)
        conflict_flags.append(conflict)
        if conflict:
            conflict_samples += 1
            for l in bad:
                conflict_by_label[l] += 1

    lcr = conflict_samples / max(1, len(syn))

    # -------------------------
    # (2) Slot coverage + slot consistency proxy
    # -------------------------
    slot_found = Counter()
    # consistency proxy: entity present if multiple? Here we check "has entity" and "no obvious multiple entities"
    entity_multi_pat = re.compile(r"(公司|平台|APP|财富|资本|科技)")
    slot_consistent = Counter()
    total = len(syn)

    for x in syn:
        t = x.get("text", "")
        slots = extract_slots(t)
        # found
        if slots.entity:
            slot_found["entity"] += 1
        if slots.yields:
            slot_found["yields"] += 1
        if slots.money:
            slot_found["money"] += 1
        if slots.urgency:
            slot_found["urgency"] += 1
        if slots.fund_behavior:
            slot_found["fund_behavior"] += 1

        # consistency proxy rules
        # entity: if entity exists and not too many "公司/平台/APP" mentions (very rough)
        if slots.entity:
            # count distinct entity-like strings
            ents = set(m.group(1) for m in ENTITY_PAT.finditer(t))
            if len(ents) <= 2:
                slot_consistent["entity"] += 1
        else:
            slot_consistent["entity"] += 0

        # yields: if yields exist and max percent <= 200 (filter nonsense)
        if slots.yields:
            perc = []
            for m in YIELD_PAT.finditer(t):
                try:
                    perc.append(float(m.group(2)))
                except:
                    pass
            if perc and max(perc) <= 200:
                slot_consistent["yields"] += 1

        # money: if money exists (no extra check)
        if slots.money:
            slot_consistent["money"] += 1

        # urgency: if urgency exists
        if slots.urgency:
            slot_consistent["urgency"] += 1

        # fund behavior: if exists
        if slots.fund_behavior:
            slot_consistent["fund_behavior"] += 1

    slot_types = ["entity", "yields", "money", "urgency", "fund_behavior"]
    slot_coverage = {k: slot_found[k] / max(1, total) for k in slot_types}
    slot_consistency = {k: slot_consistent[k] / max(1, slot_found[k]) if slot_found[k] else 0.0 for k in slot_types}

    # -------------------------
    # (3) Self-consistency proxy
    # Since we don't re-call LLM labeler here, we use a lightweight proxy:
    # compute consistency across "label subsets" by random dropping labels to simulate uncertainty.
    # (If later you有真实auto_label脚本，可替换此部分为真实多次标注结果)
    # -------------------------
    import random
    random.seed(42)

    j_scores = []
    for x in syn:
        base = list(x.get("l3_ids", []))
        if not base:
            continue
        sets = []
        for _ in range(args.self_consistency_k):
            keep = set([l for l in base if random.random() > 0.10])  # 10% drop
            if not keep:
                keep = {random.choice(base)}
            sets.append(keep)
        # pairwise jaccard
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                j_scores.append(jaccard(sets[i], sets[j]))

    j_mean = sum(j_scores) / max(1, len(j_scores))

    # -------------------------
    # Save stats.json
    # -------------------------
    stats = {
        "data_paths": {
            "real_jsonl": args.real_jsonl,
            "syn_jsonl": args.syn_jsonl,
            "label_schema_csv": args.label_schema_csv
        },
        "sizes": {
            "real_samples": len(real),
            "syn_samples": len(syn),
            "total_l3": total_labels
        },
        "coverage": {
            "real_covered_l3": len(real_cov),
            "syn_covered_l3": len(syn_cov),
            "real_coverage": len(real_cov) / max(1, total_labels),
            "syn_coverage": len(syn_cov) / max(1, total_labels),
        },
        "label_semantic_consistency": {
            "label_conflict_rate": lcr,
            "conflict_samples": conflict_samples
        },
        "slot": {
            "slot_coverage": slot_coverage,
            "slot_consistency": slot_consistency
        },
        "self_consistency_proxy": {
            "k": args.self_consistency_k,
            "jaccard_mean": j_mean
        }
    }

    with open(os.path.join(out_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    # -------------------------
    # Figure 1: conflict breakdown TopK
    # -------------------------
    topk = args.topk
    top_items = conflict_by_label.most_common(topk)
    labels = [x[0] for x in top_items]
    counts = [x[1] for x in top_items]

    plt.figure(figsize=(10, 6))
    plt.bar(range(len(labels)), counts)
    plt.xticks(range(len(labels)), labels, rotation=60, ha="right")
    plt.ylabel("证据缺失次数")
    plt.title(f"生成数据标签证据缺失分布（Top-{topk}）")
    plt.tight_layout()
    plt.savefig(os.path.join(figs_dir, "conflict_breakdown.pdf"))
    plt.close()

    # -------------------------
    # Figure 2: slot coverage
    # -------------------------
    plt.figure(figsize=(8, 5))
    xs = list(slot_types)
    ys = [slot_coverage[k] for k in xs]
    plt.bar(range(len(xs)), ys)
    plt.xticks(range(len(xs)), xs)
    plt.ylim(0, 1.0)
    plt.ylabel("抽取成功率")
    plt.title("关键槽位抽取成功率（Slot Coverage）")
    plt.tight_layout()
    plt.savefig(os.path.join(figs_dir, "slot_coverage.pdf"))
    plt.close()

    # -------------------------
    # Figure 3: slot consistency
    # -------------------------
    plt.figure(figsize=(8, 5))
    ys2 = [slot_consistency[k] for k in xs]
    plt.bar(range(len(xs)), ys2)
    plt.xticks(range(len(xs)), xs)
    plt.ylim(0, 1.0)
    plt.ylabel("一致性比率")
    plt.title("关键槽位一致性比率（Slot Consistency）")
    plt.tight_layout()
    plt.savefig(os.path.join(figs_dir, "slot_consistency.pdf"))
    plt.close()

    # -------------------------
    # Figure 4: self-consistency hist
    # -------------------------
    plt.figure(figsize=(8, 5))
    plt.hist(j_scores, bins=20)
    plt.xlim(0, 1.0)
    plt.ylabel("样本对数")
    plt.xlabel("Jaccard")
    plt.title("自动标注自一致性（Jaccard）分布（代理评估）")
    plt.tight_layout()
    plt.savefig(os.path.join(figs_dir, "self_consistency_hist.pdf"))
    plt.close()

    # -------------------------
    # Generate LaTeX tables (single input file)
    # -------------------------
    tex_path = os.path.join(tables_dir, "exp34_3_tables.tex")

    # Table 1: main consistency metrics
    main_table = r"""
\begin{table}[H]
\centering
\caption{生成数据一致性与质量统计汇总}
\label{tab:exp34_3_consistency_main}
\begin{tabular}{lcc}
\toprule
指标项 & 符号/说明 & 数值 \\
\midrule
真实数据样本数 & $|\mathcal{D}_{real}|$ & %d \\
生成数据样本数 & $|\mathcal{D}_{syn}|$ & %d \\
三级指标总数 & $|\mathcal{L}_3|$ & %d \\
真实覆盖率 & $|\mathrm{cov}(\mathcal{D}_{real})|/|\mathcal{L}_3|$ & %.2f \\
生成覆盖率 & $|\mathrm{cov}(\mathcal{D}_{syn})|/|\mathcal{L}_3|$ & %.2f \\
标签冲突率（弱判别） & LCR & %.4f \\
自一致性（代理）均值 & $\overline{J}$ & %.4f \\
\bottomrule
\end{tabular}
\end{table}
""" % (
        len(real), len(syn), total_labels,
        stats["coverage"]["real_coverage"], stats["coverage"]["syn_coverage"],
        lcr, j_mean
    )

    # Table 2: slot coverage & consistency
    rows = []
    for k in slot_types:
        rows.append(f"{k} & {slot_coverage[k]*100:.2f}\\% & {slot_consistency[k]*100:.2f}\\% \\\\")
    slot_table = r"""
\begin{table}[H]
\centering
\caption{生成数据关键槽位覆盖与一致性统计}
\label{tab:exp34_3_slot_stats}
\begin{tabular}{lcc}
\toprule
槽位类型 & 抽取成功率（Coverage） & 一致性比率（Consistency） \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % ("\n".join(rows))

    # Table 3: human audit template (you fill later)
    human_table = r"""
\begin{table}[H]
\centering
\caption{生成数据人工抽检错误类型统计（模板）}
\label{tab:exp34_3_human_audit}
\begin{tabular}{lc}
\toprule
错误类型 & 比例（\%） \\
\midrule
风险边界模糊 & [待补充] \\
证据不足（文本未体现标签语义） & [待补充] \\
标签冲突（多标签互相矛盾） & [待补充] \\
主体混乱（多主体拼接/指代混乱） & [待补充] \\
其他 & [待补充] \\
\bottomrule
\end{tabular}
\end{table}
"""

    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(main_table.strip() + "\n\n")
        f.write(slot_table.strip() + "\n\n")
        f.write(human_table.strip() + "\n")

    # Optional: write a snippet tex with filled numbers (if you want to \input as paragraph)
    snippet = rf"""
% Auto-generated snippet for section 3.4.3 (optional)
本文在生成数据上计算得到标签冲突率（LCR）为 {lcr:.4f}，自一致性（代理）平均 Jaccard 为 {j_mean:.4f}。
"""
    with open(os.path.join(report_dir, "exp34_3_snippet.tex"), "w", encoding="utf-8") as f:
        f.write(snippet.strip() + "\n")

    print("==== exp3 quality done ====")
    print("stats.json:", os.path.join(out_dir, "stats.json"))
    print("tables:", tex_path)
    print("figs:", figs_dir)


if __name__ == "__main__":
    main()
