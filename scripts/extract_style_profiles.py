# scripts/extract_style_profiles.py
import argparse
import json
import time
from typing import Dict, Any

from .utils import load_jsonl, append_jsonl, logger, set_seed
from .call_deepseek import DeepSeekClient


STYLE_EXTRACTION_PROMPT = """
你是一名文本风格分析专家。请从下述舆情文本中，抽取其“表达风格画像”。

【要求】
- 不复述原文内容
- 不输出任何具体事实、公司名或事件细节
- 仅输出风格特征

【需要抽取的风格维度】
1. narrative_perspective：第一人称 / 第三人称
2. expression_form：个人经历叙述 / 信息转述 / 评论分析 / 混合
3. emotion_intensity：低 / 中 / 中高 / 高
4. information_density：稀疏 / 中等 / 密集
5. structure：单段直叙 / 时间线展开 / 多段并列
6. lexical_style：口语 / 半口语 / 正式

【舆情文本】
{text}

请严格以 JSON 格式输出，例如：
{{
  "narrative_perspective": "...",
  "expression_form": "...",
  "emotion_intensity": "...",
  "information_density": "...",
  "structure": "...",
  "lexical_style": "..."
}}
"""


def extract_style(client: DeepSeekClient, text: str) -> Dict[str, Any]:
    prompt = STYLE_EXTRACTION_PROMPT.format(text=text[:2000])
    resp = client.generate(prompt)

    try:
        style = json.loads(resp)
        return style
    except Exception as e:
        logger.warning(f"Failed to parse style JSON: {resp}")
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="真实舆情数据 jsonl")
    parser.add_argument("--output", required=True, help="风格画像输出 jsonl")
    parser.add_argument("--max_samples", type=int, default=1000)
    args = parser.parse_args()

    set_seed(42)

    client = DeepSeekClient(
        api_key_env="DEEPSEEK_API_KEY",
        base_url="https://api.deepseek.com",
        model="deepseek-chat",
        temperature=0.0,
        timeout_sec=60,
        max_retries=3,
        min_interval_sec=1.0,
    )

    data = load_jsonl(args.input)

    logger.info(f"Loaded {len(data)} samples, extracting styles...")
    count = 0

    open(args.output, "w", encoding="utf-8").close()

    for item in data:
        if count >= args.max_samples:
            break

        text = item.get("text", "").strip()
        if len(text) < 50:
            continue

        style = extract_style(client, text)
        if style is None:
            continue

        out = {
            "style_profile": style,
            "source": "real_data",
        }

        append_jsonl(args.output, out)
        count += 1

        if count % 20 == 0:
            logger.info(f"Extracted {count} style profiles")

        time.sleep(0.5)

    logger.info(f"Done. Total extracted style profiles: {count}")


if __name__ == "__main__":
    main()
