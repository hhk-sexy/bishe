# scripts/call_deepseek.py
import os
import time
import requests
from .utils import logger

class DeepSeekClient:
    def __init__(self, api_key_env, base_url, model, temperature, timeout_sec, max_retries, min_interval_sec, rate_limiter=None):
        self.api_key = "sk-943965b4f3af45e7bef222a00d0380a1"
        if not self.api_key:
            raise RuntimeError(f"Missing {api_key_env}")
        self.base_url = base_url
        self.model = model
        self.temperature = temperature
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.min_interval_sec = min_interval_sec
        self._last_call = 0.0
        self.rate_limiter = rate_limiter

    def _rate_limit(self):
        now = time.time()
        gap = now - self._last_call
        if gap < self.min_interval_sec:
            time.sleep(self.min_interval_sec - gap)
        self._last_call = time.time()

    def generate(self, prompt: str) -> str:
        if self.rate_limiter:
            self.rate_limiter.acquire()

        try:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            payload = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": self.temperature
            }

            for attempt in range(1, self.max_retries + 1):
                try:
                    r = requests.post(
                        self.base_url,
                        headers=headers,
                        json=payload,
                        timeout=self.timeout_sec
                    )
                    if r.status_code != 200:
                        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
                    j = r.json()
                    return j["choices"][0]["message"]["content"]

                except Exception as e:
                    wait = min(2 ** attempt, 20)
                    logger.warning(
                        f"DeepSeek failed attempt={attempt}, wait={wait}s, err={e}"
                    )
                    time.sleep(wait)

            raise RuntimeError("DeepSeek call failed after retries")

        finally:
            if self.rate_limiter:
                self.rate_limiter.release()
