# scripts/induce_style_pool.py
import argparse
import json
import os
import time
from typing import Dict, List

from scripts.utils import load_jsonl, logger, set_seed, extract_json_from_text
from .call_deepseek import DeepSeekClient

STYLE_KEYS = [
    "narrative_perspective",
    "expression_form",
    "emotion_intensity",
    "information_density",
    "structure",
    "lexical_style"
]

PROMPT_TEMPLATE = """
你是一名文本风格分析专家。

当前在风格维度【{dimension}】下，已归纳出如下风格类型：
{existing_types}

请分析下述舆情文本在该维度上的表现方式，判断：
1. 是否可以归入已有类型；
2. 如果不能，请总结一个新的风格类型。

【要求】
- 不复述原文内容
- 不引入具体事实或主体
- 新类型应具有一定概括性，避免只适用于单一样本

【舆情文本】
{text}

请严格以 JSON 格式输出：
{{
  "match_existing": true/false,
  "matched_name": "...（若 match_existing 为 true）",
  "new_type": {{
    "name": "...",
    "description": "..."
  }}
}}
"""


def judge_and_induce(
    client: DeepSeekClient,
    dimension: str,
    text: str,
    existing_pool: List[Dict],
) -> Dict:
    if existing_pool:
        existing_desc = "\n".join(
            [f"- {x['name']}: {x['description']}" for x in existing_pool]
        )
    else:
        existing_desc = "（当前暂无已归纳类型）"

    prompt = PROMPT_TEMPLATE.format(
        dimension=dimension,
        existing_types=existing_desc,
        text=text[:2000],
    )

    resp = client.generate(prompt)

    try:
        return extract_json_from_text(resp)
    except Exception:
        logger.warning(f"Failed to parse JSON for dimension={dimension}: {resp}")
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="真实舆情 jsonl")
    parser.add_argument("--output", required=True, help="风格池输出 json")
    parser.add_argument("--max_samples", type=int, default=500)
    parser.add_argument("--max_types_per_dim", type=int, default=10)
    args = parser.parse_args()

    set_seed(42)

    client = DeepSeekClient(
        api_key_env="sk-943965b4f3af45e7bef222a00d0380a1",
        base_url="https://api.deepseek.com/chat/completions",
        model="deepseek-chat",
        temperature=1.5,
        timeout_sec=60,
        max_retries=3,
        min_interval_sec=1.0,
    )

    data = list(load_jsonl(args.input))
    logger.info(f"Loaded {len(data)} real samples")

    # 初始化风格池
    style_pool: Dict[str, List[Dict]] = {k: [] for k in STYLE_KEYS}

    count = 0
    for item in data:
        if count >= args.max_samples:
            break

        text = item.get("text", "").strip()
        if len(text) < 50:
            continue

        for dim in STYLE_KEYS:
            if len(style_pool[dim]) >= args.max_types_per_dim:
                continue

            result = judge_and_induce(
                client,
                dimension=dim,
                text=text,
                existing_pool=style_pool[dim],
            )

            if result is None:
                continue

            if not result.get("match_existing", True):
                new_type = result.get("new_type")
                if new_type and "name" in new_type:
                    style_pool[dim].append(new_type)
                    logger.info(
                        f"[{dim}] New type induced: {new_type['name']}"
                    )

            time.sleep(0.5)

        count += 1
        if count % 20 == 0:
            logger.info(f"Processed {count} samples")

    # 保存结果
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(style_pool, f, ensure_ascii=False, indent=2)

    logger.info(f"Style pool saved to {args.output}")


if __name__ == "__main__":
    main()
