import os
import time
import json
import yaml
import random
import argparse
import asyncio
import aiohttp
from typing import Dict, Any, List

import pandas as pd
from tqdm import tqdm

from .utils import load_jsonl, read_text, set_seed, logger


# =========================
# Async Rate Limiter
# =========================
class AsyncRateLimiter:
    """
    控制：
    1) 同时在飞的请求数（max_concurrent）
    2) 全局最小间隔（min_interval_sec）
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


# =========================
# Async LLM Client
# =========================
class AsyncChatClient:
    """
    通用 OpenAI ChatCompletions 风格
    （DeepSeek / OpenAI 代理都可）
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
                        self.base_url,
                        headers=headers,
                        json=payload,
                        timeout=self.timeout,
                    ) as resp:
                        if resp.status != 200:
                            text = await resp.text()
                            raise RuntimeError(f"HTTP {resp.status}: {text[:200]}")
                        data = await resp.json()
                        return data["choices"][0]["message"]["content"]

                except Exception as e:
                    wait = min(2 ** attempt, 20)
                    logger.warning(
                        f"LLM call failed attempt={attempt}/{self.max_retries}, "
                        f"wait={wait}s, err={e}"
                    )
                    await asyncio.sleep(wait)

            raise RuntimeError("LLM call failed after retries")

        finally:
            self.rate_limiter.release()


# =========================
# JSON Parser
# =========================
def safe_json(s: str):
    s = s.strip()
    if s.startswith("```"):
        lines = s.split("\n", 1)
        if len(lines) > 1:
            s = lines[1]
        s = s.rsplit("```", 1)[0]
    return json.loads(s)


# =========================
# Writer (single consumer, collect results)
# =========================
async def writer_loop(
    save_q: asyncio.Queue,
    results: List[Dict[str, Any]],
    pbar: tqdm,
):
    """
    单 writer：收集结果到 results 列表
    """
    while True:
        item = await save_q.get()
        if item is None:
            save_q.task_done()
            break

        results.append(item)
        pbar.update(1)
        save_q.task_done()


# =========================
# Worker
# =========================
async def judge_worker_loop(
    name: str,
    job_q: asyncio.Queue,
    save_q: asyncio.Queue,
    client: AsyncChatClient,
    judge_tpl: str,
):
    """
    一个 job = 一个样本
    调用 LLM 进行 judge 打分
    """
    while True:
        job = await job_q.get()
        if job is None:
            job_q.task_done()
            break

        try:
            prompt = judge_tpl.format(
                D0_TEXT=job["D0"],
                D1_TEXT=job["D1"],
                D2_TEXT=job["D2"],
                D3_TEXT=job["D3"],
            )
            raw = await client.generate(prompt)
            js = safe_json(raw)
            scores = js["scores"]

            out = {
                "id": job["id"],
                "monotonic_ok": js.get("monotonic_ok", None),
                "D0": scores["D0"],
                "D1": scores["D1"],
                "D2": scores["D2"],
                "D3": scores["D3"],
            }
            await save_q.put(out)

        except Exception as e:
            logger.error(f"[{name}] failed id={job.get('id')}: {e}")

        finally:
            job_q.task_done()


# =========================
# Async Orchestrator
# =========================
async def run_async(
    data: List[Dict[str, Any]],
    judge_tpl: str,
    client: AsyncChatClient,
    max_workers: int,
) -> List[Dict[str, Any]]:
    job_q: asyncio.Queue = asyncio.Queue(maxsize=2000)
    save_q: asyncio.Queue = asyncio.Queue(maxsize=2000)
    results: List[Dict[str, Any]] = []

    pbar = tqdm(total=len(data), desc="Judging difficulty", dynamic_ncols=True)

    writer_task = asyncio.create_task(writer_loop(save_q, results, pbar))

    worker_tasks = [
        asyncio.create_task(
            judge_worker_loop(
                f"w{i}",
                job_q,
                save_q,
                client,
                judge_tpl,
            )
        )
        for i in range(max_workers)
    ]

    # Producer
    for r in data:
        await job_q.put({
            "id": r["id"],
            "D0": r["D0"],
            "D1": r["D1"],
            "D2": r["D2"],
            "D3": r["D3"],
        })

    # Stop workers
    for _ in worker_tasks:
        await job_q.put(None)

    await job_q.join()

    # Stop writer
    await save_q.put(None)
    await save_q.join()
    await writer_task

    await asyncio.gather(*worker_tasks)
    pbar.close()

    return results


# =========================
# Main
# =========================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, "r", encoding="utf-8"))
    set_seed(cfg["generation"]["seed"])

    # ---------- paths ----------
    out_dir = cfg["paths"]["out_dir"]
    pairs_path = os.path.join(out_dir, "outputs", "difficulty_pairs.jsonl")
    judge_tpl = read_text(cfg["paths"]["prompt_judge"])

    # ---------- data ----------
    rows = list(load_jsonl(pairs_path))
    n = min(int(cfg["judge"]["sample_size"]), len(rows))
    sample = random.sample(rows, n)

    # ---------- llm config ----------
    llm_cfg = cfg["llm"]
    provider = llm_cfg["provider"]
    model = llm_cfg["model"]
    temperature = float(cfg["judge"]["temperature"])

    # 根据 provider 选择 base_url 和 api_key
    if provider == "deepseek":
        base_url = llm_cfg.get("base_url", "https://api.deepseek.com") + "/chat/completions"
        api_key = os.environ.get("DEEPSEEK_API_KEY", "")
    else:  # openai
        base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1") + "/chat/completions"
        api_key = os.environ.get("OPENAI_API_KEY", "")

    async_workers = int(llm_cfg.get("async_workers", 100))
    max_concurrent = int(llm_cfg.get("max_concurrent", 100))
    min_interval_sec = float(llm_cfg.get("min_interval_sec", 0.01))
    timeout_sec = int(llm_cfg.get("timeout_sec", 120))
    max_retries = int(llm_cfg.get("max_retries", 3))

    # ---------- run async ----------
    async def _entry():
        rate_limiter = AsyncRateLimiter(
            max_concurrent=max_concurrent,
            min_interval_sec=min_interval_sec,
        )

        connector = aiohttp.TCPConnector(limit=async_workers * 4)

        async with aiohttp.ClientSession(connector=connector) as session:
            client = AsyncChatClient(
                session=session,
                base_url=base_url,
                api_key=api_key,
                model=model,
                temperature=temperature,
                timeout_sec=timeout_sec,
                max_retries=max_retries,
                rate_limiter=rate_limiter,
            )

            results = await run_async(
                data=sample,
                judge_tpl=judge_tpl,
                client=client,
                max_workers=async_workers,
            )

        return results

    results = asyncio.run(_entry())

    # ---------- save csv ----------
    out_csv = os.path.join(out_dir, "outputs", "difficulty_judge_scores.csv")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    pd.DataFrame(results).to_csv(out_csv, index=False, encoding="utf-8-sig")
    logger.info(f"Saved: {out_csv} ({len(results)} records)")


if __name__ == "__main__":
    main()