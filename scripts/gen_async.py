# scripts/generate_synthetic.py
import argparse
import time
import random
from collections import Counter
from typing import Dict, Any, List
import json
import yaml
import asyncio
import aiohttp

from .utils import load_jsonl, append_jsonl, read_text, set_seed, logger
from .load_data import load_label_schema
from .analyze_real_data import analyze
from .sample_labels import sample_label_set
from .sample_style_from_pool import sample_style_from_pool


def _normalize_label_count_dist(label_count_dist: Counter, fallback: Dict[int, float], max_k: int) -> Dict[int, float]:
    if not label_count_dist:
        return {k: fallback.get(k, 0.0) for k in range(1, max_k + 1)}

    total = sum(label_count_dist.values())
    dist = {k: label_count_dist.get(k, 0) / total for k in range(1, max_k + 1)}

    if sum(dist.values()) <= 1e-9:
        return {k: fallback.get(k, 0.0) for k in range(1, max_k + 1)}
    return dist


def _risk_desc_from_schema(l3_ids: List[str], schema: Dict[str, Dict[str, str]]) -> str:
    lines = []
    for l3 in l3_ids:
        row = schema.get(l3, {})
        desc = row.get("风险详请描述格式") or row.get("l3") or l3
        lines.append(f"- {desc}")
    return "\n".join(lines)


def build_coverage_plan(all_l3_ids: List[str], min_per_label: int = 1) -> Dict[str, int]:
    return {l3: min_per_label for l3 in all_l3_ids}


def build_uniform_plan(all_l3_ids: List[str], total_target: int, already_generated: Dict[str, int]) -> Dict[str, int]:
    num_labels = len(all_l3_ids)
    avg_target = total_target // num_labels
    plan = {}
    for l3 in all_l3_ids:
        current = already_generated.get(l3, 0)
        need = max(avg_target - current, 0)
        if need > 0:
            plan[l3] = need
    return plan


# -------------------------
# Async Rate Limiter
# -------------------------
class AsyncRateLimiter:
    """
    控制：
    1) 同时在飞的请求数（max_concurrent）
    2) 全局最小间隔（min_interval_sec）≈ 控制 QPS
    """
    def __init__(self, max_concurrent: int, min_interval_sec: float):
        self.sem = asyncio.Semaphore(max_concurrent)
        self.min_interval_sec = float(min_interval_sec)
        self._lock = asyncio.Lock()
        self._last_call = 0.0

    async def acquire(self):
        await self.sem.acquire()
        if self.min_interval_sec <= 0:
            return
        async with self._lock:
            now = time.time()
            gap = now - self._last_call
            if gap < self.min_interval_sec:
                await asyncio.sleep(self.min_interval_sec - gap)
            self._last_call = time.time()

    def release(self):
        self.sem.release()


# -------------------------
# Async DeepSeek Client
# -------------------------
class AsyncChatClient:
    """
    通用 OpenAI-ChatCompletions 风格（DeepSeek/GPT 代理站都能用）
    你 cfg 里 ds_cfg["base_url"] 要指向 /chat/completions 的完整地址
    """
    def __init__(
        self,
        session: aiohttp.ClientSession,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float,
        timeout_sec: int,
        max_retries: int,
        rate_limiter: AsyncRateLimiter,
    ):
        self.session = session
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.temperature = float(temperature)
        self.timeout = aiohttp.ClientTimeout(total=int(timeout_sec))
        self.max_retries = int(max_retries)
        self.rate_limiter = rate_limiter

    async def generate(self, prompt: str) -> str:
        await self.rate_limiter.acquire()
        try:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }
            payload = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": self.temperature,
            }

            for attempt in range(1, self.max_retries + 1):
                try:
                    async with self.session.post(
                        self.base_url, headers=headers, json=payload, timeout=self.timeout
                    ) as resp:
                        if resp.status != 200:
                            text = await resp.text()
                            raise RuntimeError(f"HTTP {resp.status}: {text[:200]}")
                        data = await resp.json()
                        return data["choices"][0]["message"]["content"]

                except Exception as e:
                    # 指数退避，最多 20s
                    wait = min(2 ** attempt, 20)
                    logger.warning(f"LLM call failed attempt={attempt}/{self.max_retries}, wait={wait}s, err={e}")
                    await asyncio.sleep(wait)

            raise RuntimeError("LLM call failed after retries")

        finally:
            self.rate_limiter.release()


# -------------------------
# Safe writer (single consumer)
# -------------------------
async def writer_loop(save_q: asyncio.Queue, out_path: str):
    """
    单 writer 协程：保证 JSONL 写入永远不会被并发打乱。
    append_jsonl 是同步函数 -> 放到线程池执行，避免阻塞 event loop。
    """
    loop = asyncio.get_running_loop()
    while True:
        item = await save_q.get()
        if item is None:
            save_q.task_done()
            break
        await loop.run_in_executor(None, append_jsonl, out_path, item)
        save_q.task_done()


# -------------------------
# Worker: take job -> call model -> enqueue for writing
# -------------------------
async def worker_loop(
    name: str,
    job_q: asyncio.Queue,
    save_q: asyncio.Queue,
    client: AsyncChatClient,
    schema: Dict[str, Dict[str, str]],
    gen_mode: str,
):
    produced = 0
    while True:
        job = await job_q.get()
        if job is None:
            job_q.task_done()
            break

        try:
            prompt = job["prompt"]
            l3_ids = job["l3_ids"]
            style = job["style_profile"]

            text = await client.generate(prompt)

            out = {
                "text": text.strip(),
                "l3_ids": l3_ids,
                "l2_labels": sorted({schema[x]["l2"] for x in l3_ids}),
                "l1_labels": sorted({schema[x]["l1"] for x in l3_ids}),
                "style_profile": style,
                "gen_mode": gen_mode,
                "difficulty": "D0",
            }
            logger.info(out)
            await save_q.put(out)

            produced += 1
            if produced % 100 == 0:
                logger.info(f"[{gen_mode}][{name}] produced={produced}")

        except Exception as e:
            logger.error(f"[{gen_mode}][{name}] failed: {e}")

        finally:
            job_q.task_done()


async def run_plan_async(
    plan: Dict[str, int],
    gen_mode: str,
    prompt_tpl: str,
    style_pool: Any,
    schema: Dict[str, Dict[str, str]],
    label_count_prob: Dict[int, float],
    cooccur: Dict[str, Any],
    gen_cfg: Dict[str, Any],
    client: AsyncChatClient,
    out_path: str,
    max_workers: int,
    writer_queue_size: int = 2000,
    job_queue_size: int = 2000,
):
    save_q: asyncio.Queue = asyncio.Queue(maxsize=writer_queue_size)
    job_q: asyncio.Queue = asyncio.Queue(maxsize=job_queue_size)

    writer_task = asyncio.create_task(writer_loop(save_q, out_path))
    worker_tasks = [
        asyncio.create_task(worker_loop(f"w{i}", job_q, save_q, client, schema, gen_mode))
        for i in range(max_workers)
    ]

    # Producer：单协程生成 job（采样 random 都在这里做，保证不会并发打乱你的分布逻辑）
    produced_jobs = 0
    for core_l3, n in plan.items():
        for _ in range(n):
            l3_ids = sample_label_set(
                core_l3=core_l3,
                label_count_prob=label_count_prob,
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

            await job_q.put({
                "prompt": prompt,
                "l3_ids": l3_ids,
                "style_profile": style,
            })
            produced_jobs += 1

            if produced_jobs % 500 == 0:
                logger.info(f"[{gen_mode}] enqueued_jobs={produced_jobs}")

    # 停止 workers
    for _ in worker_tasks:
        await job_q.put(None)

    await job_q.join()

    # 等写完
    await save_q.put(None)
    await save_q.join()
    await writer_task

    # 等 worker 结束
    await asyncio.gather(*worker_tasks)

    logger.info(f"[{gen_mode}] done. total_jobs={produced_jobs}")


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

    # ===== 2. 统计 =====
    l3_freq, label_count_dist, cooccur = analyze(real_data)
    logger.info(f"Real covered_l3={len([k for k, v in l3_freq.items() if v > 0])}")

    # ===== 3. |Y| 分布 =====
    fallback = {int(k): float(v) for k, v in gen_cfg["default_label_count_dist"].items()}
    max_k = int(gen_cfg["max_labels_per_sample"])
    label_count_prob = _normalize_label_count_dist(label_count_dist, fallback, max_k)

    # ===== 4. prompt =====
    prompt_tpl = read_text(paths["prompt_generate"])

    # ===== 5. 计划 =====
    total_target = int(gen_cfg["total_target"])
    coverage_min = int(gen_cfg.get("coverage_min_per_label", 1))

    plan_coverage = build_coverage_plan(all_l3_ids, coverage_min)
    generated_count = {l3: coverage_min for l3 in all_l3_ids}

    plan_uniform = build_uniform_plan(
        all_l3_ids,
        total_target=total_target,
        already_generated=generated_count,
    )

    logger.info(f"[Stage-coverage] labels={len(plan_coverage)}, samples={sum(plan_coverage.values())}")
    logger.info(f"[Stage-uniform] samples={sum(plan_uniform.values())}, avg≈{total_target // len(all_l3_ids)}")

    # 清空输出
    open(paths["output_jsonl"], "w", encoding="utf-8").close()

    # ===== 6. asyncio 跑 =====
    # 建议你把 key 放到配置或环境变量，不要硬编码
    api_key = ds_cfg.get("api_key") or ""


    # 并发控制：优先从 config 读，没有就给默认
    max_workers = int(ds_cfg.get("async_workers", 8))               # worker 数（纯并发度）
    max_concurrent = int(ds_cfg.get("max_concurrent", 6))           # 同时在飞请求（核心）
    min_interval_sec = float(ds_cfg.get("min_interval_sec", 0.25))  # 全局最小间隔（核心）

    async def _async_entry():
        rate_limiter = AsyncRateLimiter(max_concurrent=max_concurrent, min_interval_sec=min_interval_sec)

        # 连接池建议：limit 设高一点，但真正并发由 rate_limiter 控制
        connector = aiohttp.TCPConnector(limit=max_workers * 4)

        async with aiohttp.ClientSession(connector=connector) as session:
            client = AsyncChatClient(
                session=session,
                base_url=ds_cfg["base_url"],
                api_key=api_key,
                model=ds_cfg["model"],
                temperature=float(ds_cfg["temperature"]),
                timeout_sec=int(ds_cfg["timeout_sec"]),
                max_retries=int(ds_cfg["max_retries"]),
                rate_limiter=rate_limiter,
            )

            await run_plan_async(
                plan=plan_coverage,
                gen_mode="coverage",
                prompt_tpl=prompt_tpl,
                style_pool=style_pool,
                schema=schema,
                label_count_prob=label_count_prob,
                cooccur=cooccur,
                gen_cfg=gen_cfg,
                client=client,
                out_path=paths["output_jsonl"],
                max_workers=max_workers,
            )

            await run_plan_async(
                plan=plan_uniform,
                gen_mode="uniform",
                prompt_tpl=prompt_tpl,
                style_pool=style_pool,
                schema=schema,
                label_count_prob=label_count_prob,
                cooccur=cooccur,
                gen_cfg=gen_cfg,
                client=client,
                out_path=paths["output_jsonl"],
                max_workers=max_workers,
            )

    asyncio.run(_async_entry())
    logger.info(f"Done. total_target={total_target}")


if __name__ == "__main__":
    main()
