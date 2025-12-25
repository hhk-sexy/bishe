# scripts/utils.py
import json
import re
import os
import time
import random
import logging
from typing import Dict, Any, Iterable

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)
logger = logging.getLogger("data_generation")


def set_seed(seed: int):
    random.seed(seed)


def load_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def append_jsonl(path: str, obj: Dict[str, Any]):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def extract_json_from_text(text: str):
    """
    从 LLM 返回文本中鲁棒提取 JSON 对象
    """
    if not text:
        return None

    # 去掉 ```json ``` 包裹
    cleaned = re.sub(r"```json|```", "", text, flags=re.IGNORECASE).strip()

    # 提取第一个 {...}
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        return None

    json_str = match.group(0)

    try:
        return json.loads(json_str)
    except Exception:
        return None