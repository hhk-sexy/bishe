# scripts/generate_difficulty_async.py
import os
import time
import json
import yaml
import random
import argparse
import asyncio
import aiohttp
from typing import Dict, Any, List

from tqdm import tqdm

from .utils import load_jsonl, append_jsonl, read_text, set_seed, logger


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
# Writer (single consumer, real-time flush)
# =========================
async def writer_loop(
    save_q: asyncio.Queue,
    out_path: str,
    pbar: tqdm,
):
    """
    单 writer：
    - append_jsonl 同步写文件
    - 放到 executor，避免阻塞 event loop
    - 写成功才更新 tqdm（真实完成进度）
    """
    loop = asyncio.get_running_loop()
    while True:
        item = await save_q.get()
        if item is None:
            save_q.task_done()
            break

        await loop.run_in_executor(None, append_jsonl, out_path, item)
        pbar.update(1)
        save_q.task_done()


# =========================
# Worker
# =========================
async def difficulty_worker_loop(
    name: str,
    job_q: asyncio.Queue,
    save_q: asyncio.Queue,
    client: AsyncChatClient,
    rewrite_tpl: str,
    levels: List[str],
):
    """
    一个 job = 一个样本
    内部顺序生成 D1/D2/D3
    """
    while True:
        job = await job_q.get()
        if job is None:
            job_q.task_done()
            break

        try:
            d0 = job["text"]
            out = {
                "id": job["id"],
                "l3_ids": job.get("l3_ids", []),
                "D0": d0,
            }

            for lvl in levels:
                prompt = rewrite_tpl.format(
                    LEVEL=lvl,
                    ORIGINAL_TEXT=d0,
                )
                txt = await client.generate(prompt)
                out[lvl] = txt.strip()

            await save_q.put(out)

        except Exception as e:
            logger.error(f"[{name}] failed: {e}")

        finally:
            job_q.task_done()


# =========================
# Async Orchestrator
# =========================
async def run_async(
    data: List[Dict[str, Any]],
    rewrite_tpl: str,
    levels: List[str],
    client: AsyncChatClient,
    out_path: str,
    max_workers: int,
):
    job_q: asyncio.Queue = asyncio.Queue(maxsize=2000)
    save_q: asyncio.Queue = asyncio.Queue(maxsize=2000)

    pbar = tqdm(total=len(data), desc="Generating difficulty", dynamic_ncols=True)

    writer_task = asyncio.create_task(writer_loop(save_q, out_path, pbar))

    worker_tasks = [
        asyncio.create_task(
            difficulty_worker_loop(
                f"w{i}",
                job_q,
                save_q,
                client,
                rewrite_tpl,
                levels,
            )
        )
        for i in range(max_workers)
    ]

    # Producer（单协程，保证顺序 & 可控）
    for i, item in enumerate(data, 1):
        await job_q.put({
            "id": item.get("id", f"sample_{i}"),
            "text": item["text"],
            "l3_ids": item.get("l3_ids", []),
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
    d0_path = cfg["paths"]["d0_jsonl"]
    rewrite_tpl = read_text(cfg["paths"]["prompt_rewrite"])
    out_path = cfg["paths"]["out_jsonl"]

    # ---------- data ----------
    data = list(load_jsonl(d0_path))
    n = min(int(cfg["generation"]["sample_size"]), len(data))
    data = random.sample(data, n)

    levels = cfg["generation"]["levels"]

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    open(out_path, "w", encoding="utf-8").close()

    # ---------- llm ----------
    llm_cfg = cfg["llm"]
    api_key = os.environ.get("DEEPSEEK_API_KEY", "")

    async_workers = int(llm_cfg.get("async_workers", 400))
    max_concurrent = int(llm_cfg.get("max_concurrent", 400))
    min_interval_sec = float(llm_cfg.get("min_interval_sec", 0.01))

    async def _entry():
        rate_limiter = AsyncRateLimiter(
            max_concurrent=max_concurrent,
            min_interval_sec=min_interval_sec,
        )

        connector = aiohttp.TCPConnector(limit=async_workers * 4)

        async with aiohttp.ClientSession(connector=connector) as session:
            client = AsyncChatClient(
                session=session,
                base_url="https://api.deepseek.com/chat/completions",
                api_key="sk-943965b4f3af45e7bef222a00d0380a1",
                model="deepseek-chat",
                temperature=llm_cfg["temperature"],
                timeout_sec=60,
                max_retries=llm_cfg["max_retries"],
                rate_limiter=rate_limiter,
            )

            await run_async(
                data=data,
                rewrite_tpl=rewrite_tpl,
                levels=levels,
                client=client,
                out_path=out_path,
                max_workers=async_workers,
            )

    asyncio.run(_entry())
    logger.info(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
