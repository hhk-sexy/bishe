# scripts/generate_synthetic.py
import argparse
import time
import random
from collections import Counter
from typing import Dict, Any, List, Tuple
import json
import yaml
from concurrent.futures import ThreadPoolExecutor, as_completed
from scripts.concurrency import RateLimiter
from .utils import load_jsonl, append_jsonl, read_text, set_seed, logger
from .load_data import load_label_schema
from .analyze_real_data import analyze
from .build_gen_plan import build_gen_plan_scaled
from .sample_labels import sample_label_set
from .sample_style import sample_style
from .call_deepseek import DeepSeekClient
from .sample_style_from_pool import sample_style_from_pool


rate_limiter = RateLimiter(
    max_concurrent=9,     # 推荐 3–5
    min_interval_sec=0.1  # 推荐 0.2–0.4
)
def call_gpt(prompt: str) -> str:
    from openai import OpenAI



    API_SECRET_KEY = "sk-zk24d1da9383a47d3350bb954dfc7318316693ff8dddf4bb";
    BASE_URL = "https://api.zhizengzeng.com/v1/"
    client = OpenAI(api_key=API_SECRET_KEY, base_url=BASE_URL)
    resp = client.chat.completions.create(
        model="gpt-5.2",
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=1.5,
    )
    return resp.choices[0].message.content



def _normalize_label_count_dist(label_count_dist: Counter, fallback: Dict[int, float], max_k: int) -> Dict[int, float]:
    # 从真实数据估计 |Y| 分布；不足则fallback
    if not label_count_dist:
        return {k: fallback.get(k, 0.0) for k in range(1, max_k + 1)}

    total = sum(label_count_dist.values())
    dist = {}
    for k in range(1, max_k + 1):
        dist[k] = label_count_dist.get(k, 0) / total

    # 若全为0则fallback
    if sum(dist.values()) <= 1e-9:
        return {k: fallback.get(k, 0.0) for k in range(1, max_k + 1)}
    return dist


def _risk_desc_from_schema(l3_ids: List[str], schema: Dict[str, Dict[str, str]]) -> str:
    # 用 schema 中“风险详请描述格式”优先；没有就用 l3 名称兜底
    lines = []
    for l3 in l3_ids:
        row = schema.get(l3, {})
        desc = row.get("风险详请描述格式") or row.get("l3") or l3
        lines.append(f"- {desc}")
    return "\n".join(lines)

def build_coverage_plan(all_l3_ids: List[str], min_per_label: int = 1) -> Dict[str, int]:
    """
    每个 l3 至少生成 min_per_label 条
    """
    return {l3: min_per_label for l3 in all_l3_ids}

def build_uniform_plan(
    all_l3_ids: List[str],
    total_target: int,
    already_generated: Dict[str, int],
) -> Dict[str, int]:
    """把每个 l3 拉到接近均匀"""
    num_labels = len(all_l3_ids)
    avg_target = total_target // num_labels

    plan = {}
    for l3 in all_l3_ids:
        current = already_generated.get(l3, 0)
        need = max(avg_target - current, 0)
        if need > 0:
            plan[l3] = need
    return plan

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config, "r", encoding="utf-8"))
    set_seed(42)

    paths = cfg["paths"]
    gen_cfg = cfg["generation"]
    ds_cfg = cfg["deepseek"]

    # ===== 1. 读数据 =====
    real_data = list(load_jsonl(paths["real_jsonl"]))
    schema = load_label_schema(paths["label_schema_csv"])
    style_pool = json.load(open(paths["style_pool_json"], "r", encoding="utf-8"))

    all_l3_ids = list(schema.keys())

    logger.info(f"Loaded real_data={len(real_data)}")
    logger.info(f"Loaded schema l3={len(all_l3_ids)}")

    # ===== 2. 真实数据统计（用于共现）=====
    l3_freq, label_count_dist, cooccur = analyze(real_data)
    logger.info(f"Real covered_l3={len([k for k,v in l3_freq.items() if v>0])}")

    # 3) 生成 |Y| 分布（标签数）
    fallback = {int(k): float(v) for k, v in gen_cfg["default_label_count_dist"].items()}
    max_k = int(gen_cfg["max_labels_per_sample"])
    label_count_prob = _normalize_label_count_dist(label_count_dist, fallback, max_k)
    # ===== 3. 准备 prompt + client =====
    prompt_tpl = read_text(paths["prompt_generate"])

    client = DeepSeekClient(
        api_key_env="DEEPSEEK_API_KEY",
        base_url=ds_cfg["base_url"],
        model=ds_cfg["model"],
        temperature=float(ds_cfg["temperature"]),
        timeout_sec=int(ds_cfg["timeout_sec"]),
        max_retries=int(ds_cfg["max_retries"]),
        min_interval_sec=float(ds_cfg["min_interval_sec"]),
        rate_limiter=rate_limiter,
    )

    # ===== 4. 构建 Stage 1：覆盖 =====
    total_target = int(gen_cfg["total_target"])
    coverage_min = int(gen_cfg.get("coverage_min_per_label", 1))

    plan_coverage = build_coverage_plan(all_l3_ids, coverage_min)
    generated_count = {l3: coverage_min for l3 in all_l3_ids}

    logger.info(
        f"[Stage-coverage] labels={len(plan_coverage)}, "
        f"samples={sum(plan_coverage.values())}"
    )

    # ===== 5. 构建 Stage 2：均衡 =====
    plan_uniform = build_uniform_plan(
        all_l3_ids,
        total_target=total_target,
        already_generated=generated_count,
    )

    logger.info(
        f"[Stage-uniform] samples={sum(plan_uniform.values())}, "
        f"avg≈{total_target // len(all_l3_ids)}"
    )

    # ===== 6. 生成函数 =====
    def run_plan(plan: Dict[str, int], gen_mode: str):
        produced = 0
        for core_l3, n in plan.items():
            for _ in range(n):
                # 多标签采样
                l3_ids = sample_label_set(
                    core_l3=core_l3,
                    label_count_prob=label_count_prob,  # 允许 sample_label_set 内部默认
                    cooccur=cooccur,
                    schema=schema,
                    max_k=int(gen_cfg["max_labels_per_sample"]),
                )

                style = sample_style_from_pool(style_pool)
                risk_desc = _risk_desc_from_schema(l3_ids, schema)

                prompt = prompt_tpl.format(
                    narrative_perspective=style["narrative_perspective"]["description"],
                    expression_form=style["expression_form"]["description"],
                    emotion_intensity=style["emotion_intensity"]["description"],
                    information_density=style["information_density"]["description"],
                    structure=style["structure"]["description"],
                    lexical_style=style["lexical_style"]["description"],
                    risk_descriptions=risk_desc,
                )

                text = client.generate(prompt)
                # text = call_gpt(prompt)

                out = {
                    "text": text.strip(),
                    "l3_ids": l3_ids,
                    "l2_labels": sorted({schema[x]["l2"] for x in l3_ids}),
                    "l1_labels": sorted({schema[x]["l1"] for x in l3_ids}),
                    "style_profile": style,
                    "gen_mode": gen_mode,
                    "difficulty": "D0",
                }

                append_jsonl(paths["output_jsonl"], out)
                produced += 1

                if produced % 100 == 0:
                    logger.info(f"[{gen_mode}] produced={produced}")

    # ===== 7. 执行 =====
    open(paths["output_jsonl"], "w", encoding="utf-8").close()

    run_plan(plan_coverage, "coverage")
    run_plan(plan_uniform, "uniform")

    logger.info(f"Done. total_target={total_target}")


if __name__ == "__main__":
    main()
