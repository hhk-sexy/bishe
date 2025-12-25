import os, re, yaml, json, argparse
import pandas as pd
from collections import defaultdict
from .utils import load_jsonl, logger
from .load_data import load_label_schema

def extract_keywords(rule: str):
    # 很粗糙但好用：把“|、/、，、；、空格”当分隔符；去掉太短词
    if not rule:
        return []
    rule = rule.replace("（", "(").replace("）", ")")
    parts = re.split(r"[|/，,；;。\s]+", rule.strip())
    ks = []
    for p in parts:
        p = p.strip()
        if len(p) >= 2 and len(p) <= 8:
            ks.append(p)
    return list(dict.fromkeys(ks))[:15]  # 每个标签最多 15 个

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, "r", encoding="utf-8"))

    out_dir = cfg["paths"]["out_dir"]
    pairs_path = os.path.join(out_dir, "outputs", "difficulty_pairs.jsonl")
    schema = load_label_schema(cfg["paths"]["label_schema_csv"])

    # 预编译每个 l3 的关键词
    l3_kw = {}
    for l3_id, row in schema.items():
        rule = row.get("风险指标规则", "") or row.get("风险详请描述格式", "") or row.get("l3", "")
        l3_kw[l3_id] = extract_keywords(rule)

    rows = list(load_jsonl(pairs_path))
    def predict(text: str):
        pred = set()
        for l3_id, kws in l3_kw.items():
            for k in kws:
                if k and k in text:
                    pred.add(l3_id); break
        return pred

    recs = []
    for r in rows:
        gold = set(r.get("l3_ids", []))
        for lvl in ["D0","D1","D2","D3"]:
            pred = predict(r[lvl])
            recall = (len(gold & pred) / len(gold)) if gold else 0.0
            hit_rate = (len(pred) / max(1, len(gold)))  # 预测数量相对 gold
            recs.append({"id": r["id"], "level": lvl, "recall": recall, "hit_rate": hit_rate})

    df = pd.DataFrame(recs)
    out_csv = os.path.join(out_dir, "outputs", "weak_baseline_eval.csv")
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    logger.info(f"Saved: {out_csv}")

if __name__ == "__main__":
    main()
