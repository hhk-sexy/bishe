import os, re, yaml, argparse
import pandas as pd
from .utils import load_jsonl, logger

LEGAL_WORDS = ["备案","托管","风控","合规","资管","合作机构","监管","存管","审计","协议","合同"]
URGENT_WORDS = ["名额","限额","最后","倒计时","截止","窗口期","抓紧","错过","今晚","今天"]
EMO_WORDS = ["崩溃","气死","血汗钱","求助","维权","曝光","别再","救救","大家小心","太坑"]

def count_hits(text: str, lex):
    return sum(text.count(w) for w in lex)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, "r", encoding="utf-8"))
    out_dir = cfg["paths"]["out_dir"]

    pairs_path = os.path.join(out_dir, "outputs", "difficulty_pairs.jsonl")
    rows = list(load_jsonl(pairs_path))

    recs = []
    for r in rows:
        for lvl in ["D0","D1","D2","D3"]:
            t = r[lvl]
            recs.append({
                "id": r["id"],
                "level": lvl,
                "len": len(t),
                "legal_hits": count_hits(t, LEGAL_WORDS),
                "urgent_hits": count_hits(t, URGENT_WORDS),
                "emo_hits": count_hits(t, EMO_WORDS),
            })

    df = pd.DataFrame(recs)
    out_csv = os.path.join(out_dir, "outputs", "linguistic_features.csv")
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    logger.info(f"Saved: {out_csv}")

if __name__ == "__main__":
    main()
