import os
import time
import json
import yaml
import random
import argparse
import asyncio
import aiohttp
import re
from typing import Dict, Any, List, Optional

import pandas as pd
from tqdm import tqdm

from .utils import load_jsonl, read_text, set_seed, logger


# =========================
# Async Rate Limiter
# =========================
class AsyncRateLimiter:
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
# Async DeepSeek Client (aiohttp)
# =========================
class AsyncDeepSeekClient:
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
        verbose: bool = False,
    ):
        self.session = session
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.temperature = float(temperature)
        self.timeout = aiohttp.ClientTimeout(total=int(timeout_sec))
        self.max_retries = int(max_retries)
        self.rate_limiter = rate_limiter
        self.verbose = verbose
        self._call_count = 0

    async def generate(self, prompt: str) -> str:
        await self.rate_limiter.acquire()
        self._call_count += 1
        call_id = self._call_count
        logger.info("intods")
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
                    if self.verbose:
                        logger.info(f"[DeepSeek call#{call_id}] attempt={attempt}, prompt_len={len(prompt)}")

                    async with self.session.post(
                        self.base_url,
                        headers=headers,
                        json=payload,
                        timeout=self.timeout,
                    ) as resp:
                        resp_text = await resp.text()
                        logger.info(resp_text)
                        if self.verbose:
                            logger.info(f"[DeepSeek call#{call_id}] HTTP {resp.status}, response_len={len(resp_text)}")
                            logger.info(f"[DeepSeek call#{call_id}] raw response:\n{resp_text[:1000]}")

                        if resp.status != 200:
                            raise RuntimeError(f"HTTP {resp.status}: {resp_text[:300]}")

                        data = json.loads(resp_text)
                        content = data["choices"][0]["message"]["content"]

                        if self.verbose:
                            logger.info(f"[DeepSeek call#{call_id}] content:\n{content[:500]}")

                        if not content:
                            raise RuntimeError("Empty content")

                        return content

                except Exception as e:
                    wait = min(2 ** attempt, 20)
                    logger.warning(
                        f"[DeepSeek call#{call_id}] failed attempt={attempt}/{self.max_retries}, "
                        f"wait={wait}s, err={e}"
                    )
                    await asyncio.sleep(wait)

            raise RuntimeError("DeepSeek call failed after retries")

        finally:
            self.rate_limiter.release()


# =========================
# Async GPT Client (aiohttp)
# =========================
class AsyncGPTClient:
    def __init__(
        self,
        session: aiohttp.ClientSession,
        api_key: str,
        base_url: str,
        model: str,
        temperature: float,
        timeout_sec: int,
        max_retries: int,
        rate_limiter: AsyncRateLimiter,
        verbose: bool = False,
    ):
        self.session = session
        if not base_url.endswith("/chat/completions"):
            base_url = base_url.rstrip("/") + "/chat/completions"
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.temperature = float(temperature)
        self.timeout = aiohttp.ClientTimeout(total=int(timeout_sec))
        self.max_retries = int(max_retries)
        self.rate_limiter = rate_limiter
        self.verbose = verbose
        self._call_count = 0

    async def generate(self, prompt: str) -> str:
        await self.rate_limiter.acquire()
        self._call_count += 1
        call_id = self._call_count
        logger.info("into ds")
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
                    if self.verbose:
                        logger.info(f"[GPT call#{call_id}] attempt={attempt}, url={self.base_url}")
                        logger.info(f"[GPT call#{call_id}] model={self.model}, prompt_len={len(prompt)}")
                        logger.info(f"[GPT call#{call_id}] prompt preview: {prompt[:200]}...")

                    async with self.session.post(
                        self.base_url,
                        headers=headers,
                        json=payload,
                        timeout=self.timeout,
                    ) as resp:
                        resp_text = await resp.text()

                        # 始终打印响应
                        logger.info(f"[GPT call#{call_id}] HTTP {resp.status}, response_len={len(resp_text)}")
                        logger.info(f"[GPT call#{call_id}] raw response:\n{resp_text[:2000]}")

                        if resp.status != 200:
                            raise RuntimeError(f"HTTP {resp.status}: {resp_text[:300]}")

                        try:
                            data = json.loads(resp_text)
                        except json.JSONDecodeError as e:
                            raise RuntimeError(f"Invalid JSON: {resp_text[:300]}, err={e}")

                        if "choices" not in data:
                            raise RuntimeError(f"No 'choices': {resp_text[:300]}")

                        if len(data["choices"]) == 0:
                            raise RuntimeError(f"Empty 'choices': {resp_text[:300]}")

                        content = data["choices"][0].get("message", {}).get("content", "")

                        logger.info(f"[GPT call#{call_id}] extracted content ({len(content)} chars):\n{content[:1000]}")

                        if not content:
                            raise RuntimeError(f"Empty content: {resp_text[:300]}")

                        return content

                except Exception as e:
                    wait = min(2 ** attempt, 20)
                    logger.warning(
                        f"[GPT call#{call_id}] failed attempt={attempt}/{self.max_retries}, "
                        f"wait={wait}s, err={type(e).__name__}: {e}"
                    )
                    if attempt < self.max_retries:
                        await asyncio.sleep(wait)

            raise RuntimeError(f"GPT call#{call_id} failed after {self.max_retries} retries")

        finally:
            self.rate_limiter.release()


# =========================
# JSON Parser
# =========================
def safe_json(s: str) -> Optional[Dict]:
    if not s:
        return None

    s = s.strip()

    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass

    pattern = r'```(?:json)?\s*([\s\S]*?)\s*```'
    match = re.search(pattern, s)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    first_brace = s.find('{')
    last_brace = s.rfind('}')
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        try:
            return json.loads(s[first_brace:last_brace + 1])
        except json.JSONDecodeError:
            pass

    return None


def extract_scores(raw: str) -> Optional[Dict[str, Any]]:
    js = safe_json(raw)

    if js is None:
        return None

    if "scores" not in js:
        return None

    scores = js["scores"]
    required = ["D0", "D1", "D2", "D3"]
    for key in required:
        if key not in scores:
            return None

    # ✅ 新增 why_harder 的透传
    return {
        "monotonic_ok": js.get("monotonic_ok", None),
        "scores": scores,
        "why_harder": js.get("why_harder", None),
    }


# =========================
# Writer
# =========================
async def writer_loop(
    save_q: asyncio.Queue,
    results: List[Dict[str, Any]],
    pbar: tqdm,
):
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
    client,
    judge_tpl: str,
    max_parse_retries: int = 2,
):
    while True:
        job = await job_q.get()
        if job is None:
            job_q.task_done()
            break

        job_id = job.get("id", "unknown")

        try:
            prompt = judge_tpl.format(
                D0_TEXT=job["D0"],
                D1_TEXT=job["D1"],
                D2_TEXT=job["D2"],
                D3_TEXT=job["D3"],
            )

            logger.info(f"[{name}] processing job_id={job_id}")

            parsed = None
            raw = None
            for attempt in range(1, max_parse_retries + 1):
                raw = await client.generate(prompt)

                logger.info(f"[{name}] job_id={job_id}, got response len={len(raw) if raw else 0}")

                parsed = extract_scores(raw)

                if parsed is not None:
                    logger.info(f"[{name}] job_id={job_id}, parse success: {parsed}")
                    break

                logger.warning(
                    f"[{name}] JSON parse failed id={job_id}, attempt={attempt}/{max_parse_retries}"
                )

            if parsed is None:
                logger.error(
                    f"[{name}] JSON parse failed after {max_parse_retries} attempts, "
                    f"id={job_id}, raw={raw}"
                )
                out = {
                    "id": job_id,
                    "monotonic_ok": None,
                    "D0": None,
                    "D1": None,
                    "D2": None,
                    "D3": None,
                    "why_harder": None,  # ✅ 新增
                    "error": f"JSON parse failed",
                }
            else:
                scores = parsed["scores"]
                out = {
                    "id": job_id,
                    "monotonic_ok": parsed["monotonic_ok"],
                    "D0": scores["D0"],
                    "D1": scores["D1"],
                    "D2": scores["D2"],
                    "D3": scores["D3"],
                    "why_harder": parsed.get("why_harder", None),  # ✅ 新增
                }

            await save_q.put(out)

        except Exception as e:
            logger.error(f"[{name}] failed id={job_id}: {type(e).__name__}: {e}")
            out = {
                "id": job_id,
                "monotonic_ok": None,
                "D0": None,
                "D1": None,
                "D2": None,
                "D3": None,
                "why_harder": None,  # ✅ 新增
                "error": str(e),
            }
            await save_q.put(out)

        finally:
            job_q.task_done()


# =========================
# Async Orchestrator
# =========================
async def run_async(
    data: List[Dict[str, Any]],
    judge_tpl: str,
    client,
    max_workers: int,
    max_parse_retries: int = 2,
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
                max_parse_retries,
            )
        )
        for i in range(max_workers)
    ]

    for r in data:
        await job_q.put({
            "id": r["id"],
            "D0": r["D0"],
            "D1": r["D1"],
            "D2": r["D2"],
            "D3": r["D3"],
        })

    for _ in worker_tasks:
        await job_q.put(None)

    await job_q.join()

    await save_q.put(None)
    await save_q.join()
    await writer_task

    await asyncio.gather(*worker_tasks)
    pbar.close()

    return results


# =========================
# 测试 API 连接
# =========================
async def test_api_connection(client, provider: str) -> bool:
    test_prompt = "Say 'hello' in JSON format: {\"message\": \"hello\"}"
    try:
        logger.info(f"Testing {provider} API connection...")
        response = await client.generate(test_prompt)
        logger.info(f"API test success!")
        return True
    except Exception as e:
        logger.error(f"API test failed: {type(e).__name__}: {e}")
        return False


# =========================
# Main
# =========================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, "r", encoding="utf-8"))
    set_seed(cfg["generation"]["seed"])

    # ---------- paths ----------
    out_dir = cfg["paths"]["out_dir"]
    pairs_path = "/home/honghk/honghk_nfs_data/Risk_Finance/data_generation/experiments/exp4_difficulty/difficulty.jsonl"
    judge_tpl = read_text(cfg["paths"]["prompt_judge"])

    # ---------- data ----------
    rows = list(load_jsonl(pairs_path))
    n = min(int(cfg["judge"]["sample_size"]), len(rows))
    sample = random.sample(rows, n)
    logger.info(f"Loaded {len(rows)} rows, sampled {n}")

    # ---------- llm config ----------
    llm_cfg = cfg["llm"]
    provider = llm_cfg["provider"]
    model = llm_cfg["model"]
    temperature = float(cfg["judge"]["temperature"])

    async_workers = int(llm_cfg.get("async_workers", 100))
    max_concurrent = int(llm_cfg.get("max_concurrent", 100))
    min_interval_sec = float(llm_cfg.get("min_interval_sec", 0.01))
    timeout_sec = int(llm_cfg.get("timeout_sec", 120))
    max_retries = int(llm_cfg.get("max_retries", 3))
    max_parse_retries = int(cfg["judge"].get("max_parse_retries", 2))

    logger.info(f"Provider: {provider}, Model: {model}")
    logger.info(f"Workers: {async_workers}, Concurrent: {max_concurrent}, Timeout: {timeout_sec}s")

    # ---------- run async ----------
    async def _entry():
        rate_limiter = AsyncRateLimiter(
            max_concurrent=max_concurrent,
            min_interval_sec=min_interval_sec,
        )

        connector = aiohttp.TCPConnector(limit=async_workers * 4)

        async with aiohttp.ClientSession(connector=connector) as session:
            if provider == "deepseek":
                base_url = llm_cfg.get("base_url", "https://api.deepseek.com") + "/chat/completions"
                api_key = "sk-943965b4f3af45e7bef222a00d0380a1"

                client = AsyncDeepSeekClient(
                    session=session,
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    temperature=temperature,
                    timeout_sec=timeout_sec,
                    max_retries=max_retries,
                    rate_limiter=rate_limiter,
                    verbose=args.verbose,
                )

            else:  # gpt
                api_key = llm_cfg.get("api_key", "")
                base_url = llm_cfg.get("base_url", "https://api.zhizengzeng.com/v1/")

                logger.info(f"GPT base_url: {base_url}")
                logger.info(f"GPT api_key: {api_key[:10]}..." if api_key else "GPT api_key: EMPTY!")
                logger.info(f"GPT model: {model}")

                client = AsyncGPTClient(
                    session=session,
                    api_key=api_key,
                    base_url=base_url,
                    model=model,
                    temperature=temperature,
                    timeout_sec=timeout_sec,
                    max_retries=max_retries,
                    rate_limiter=rate_limiter,
                    verbose=args.verbose,
                )

            # 先测试 API 连接
            if not await test_api_connection(client, provider):
                logger.error("API connection test failed, aborting")
                return []

            results = await run_async(
                data=sample,
                judge_tpl=judge_tpl,
                client=client,
                max_workers=async_workers,
                max_parse_retries=max_parse_retries,
            )

        return results

    results = asyncio.run(_entry())

    if not results:
        logger.error("No results, check API connection")
        return

    # ---------- save csv ----------
    out_csv = os.path.join(out_dir, "outputs", "difficulty_judge_scores_why.csv")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)

    df = pd.DataFrame(results)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    total = len(df)
    failed = df["D0"].isna().sum() if "D0" in df.columns else 0
    logger.info(f"Saved: {out_csv} ({total} records, {failed} failed)")


if __name__ == "__main__":
    main()
