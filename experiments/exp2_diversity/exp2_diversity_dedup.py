import argparse
import json
import os
import re
from typing import List, Dict, Any

import numpy as np
import faiss
from tqdm import tqdm
import matplotlib.pyplot as plt

from sentence_transformers import SentenceTransformer
from modelscope import snapshot_download


# =========================
# Utils
# =========================

def read_jsonl(path: str) -> List[Dict[str, Any]]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def write_json(path: str, obj: Any):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def safe_text(x) -> str:
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    try:
        return json.dumps(x, ensure_ascii=False)
    except Exception:
        return str(x)


def normalize_text(s: str) -> str:
    s = safe_text(s).strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def char_ngrams(text: str, n: int):
    t = normalize_text(text).replace(" ", "")
    return [t[i:i+n] for i in range(len(t)-n+1)] if len(t) >= n else []


def distinct_n(texts: List[str], n: int) -> float:
    total, uniq = 0, set()
    for t in texts:
        ng = char_ngrams(t, n)
        total += len(ng)
        uniq.update(ng)
    return len(uniq) / total if total > 0 else 0.0


# =========================
# Dedup
# =========================

def exact_dedup(records: List[Dict[str, Any]]):
    seen, kept, dup = set(), [], 0
    for r in records:
        k = normalize_text(r.get("text", ""))
        if k in seen:
            dup += 1
            continue
        seen.add(k)
        kept.append(r)
    return kept, {
        "exact_dup_cnt": dup,
        "exact_dup_rate": dup / max(1, len(records)),
        "n_after_exact": len(kept),
    }


# =========================
# Embedding (stable)
# =========================

def load_embedding_model(model_id: str, cache_dir: str):
    model_dir = snapshot_download(model_id, cache_dir=cache_dir, revision="master")
    print("[INFO] Loading embedding model on CPU")
    model = SentenceTransformer(model_dir, device="cpu")
    model.eval()
    return model


def compute_embeddings(
    model: SentenceTransformer,
    texts: List[str],
    batch_size: int,
) -> np.ndarray:
    texts = [safe_text(t) for t in texts]
    print(f"[INFO] Encoding embeddings | batch={batch_size}")
    emb = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    return emb.astype(np.float32)


# =========================
# FAISS Near-Dedup
# =========================

def faiss_near_dedup(
    records: List[Dict[str, Any]],
    embeddings: np.ndarray,
    threshold: float,
):
    """
    使用 FAISS IndexFlatIP（cosine similarity）
    """
    dim = embeddings.shape[1]

    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    kept = []
    removed = set()

    for i in tqdm(range(len(records)), desc=f"FAISS-NearDedup(thr={threshold})"):
        if i in removed:
            continue

        sims, idxs = index.search(embeddings[i:i+1], k=10)
        for sim, j in zip(sims[0], idxs[0]):
            if j <= i:
                continue
            if sim >= threshold:
                removed.add(j)

        kept.append(records[i])

    return kept, {
        "near_dup_cnt": len(removed),
        "near_dup_rate": len(removed) / max(1, len(records)),
        "n_after_near": len(kept),
    }


# =========================
# Experiment 2
# =========================

def run_exp2(
    syn_path: str,
    out_dir: str,
    emb_model: str,
    model_cache_dir: str,
    threshold: float,
    batch_size: int,
    max_near_dedup: int,
):
    os.makedirs(out_dir, exist_ok=True)

    syn = read_jsonl(syn_path)
    texts_before = [safe_text(x.get("text", "")) for x in syn]

    d1_before = distinct_n(texts_before, 1)
    d2_before = distinct_n(texts_before, 2)

    syn_exact, exact_info = exact_dedup(syn)

    if len(syn_exact) > max_near_dedup:
        syn_near_input = syn_exact[:max_near_dedup]
        syn_rest = syn_exact[max_near_dedup:]
    else:
        syn_near_input = syn_exact
        syn_rest = []

    model = load_embedding_model(emb_model, model_cache_dir)

    embeddings = compute_embeddings(
        model,
        [x.get("text", "") for x in syn_near_input],
        batch_size=batch_size,
    )

    syn_near_core, near_info = faiss_near_dedup(
        syn_near_input,
        embeddings,
        threshold=threshold,
    )

    syn_near = syn_near_core + syn_rest

    texts_after = [safe_text(x.get("text", "")) for x in syn_near]
    d1_after = distinct_n(texts_after, 1)
    d2_after = distinct_n(texts_after, 2)

    n0, n1, n2 = len(syn), len(syn_exact), len(syn_near)

    dedup_path = os.path.join(out_dir, "synthetic_d0_dedup.jsonl")
    with open(dedup_path, "w", encoding="utf-8") as f:
        for r in syn_near:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {
        "dedup": {
            **exact_info,
            **near_info,
            "n_before_total": n0,
            "n_after_total": n2,
            "unique_ratio": n2 / max(1, n0),
            "max_near_dedup": max_near_dedup,
        },
        "diversity": {
            "distinct1_before": d1_before,
            "distinct2_before": d2_before,
            "distinct1_after": d1_after,
            "distinct2_after": d2_after,
        },
    }

    write_json(os.path.join(out_dir, "exp2_stats.json"), stats)

    plt.figure()
    plt.bar(["Before", "After-Exact", "After-Near"], [n0, n1, n2])
    plt.ylabel("Number of samples")
    plt.title("Dedup size change (FAISS CPU)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "exp2_size_change.png"), dpi=200)
    plt.close()

    print("[OK] Experiment 2 finished (FAISS CPU)")
    print(" - After Near-Dedup:", n2)


# =========================
# Main
# =========================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--syn", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--emb_model",
        default="damo/nlp_corom_sentence-embedding_chinese-base",
    )
    parser.add_argument(
        "--model_cache_dir",
        default="/home/honghk/honghk_nfs_data/Risk_Finance/model",
    )
    parser.add_argument("--thr", type=float, default=0.90)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--max_near_dedup", type=int, default=20000)
    args = parser.parse_args()

    run_exp2(
        syn_path=args.syn,
        out_dir=args.out,
        emb_model=args.emb_model,
        model_cache_dir=args.model_cache_dir,
        threshold=args.thr,
        batch_size=args.batch,
        max_near_dedup=args.max_near_dedup,
    )


if __name__ == "__main__":
    main()
