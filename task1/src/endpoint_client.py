import hashlib
import json
import time
from pathlib import Path

import httpx


class EndpointClient:
    def __init__(self, base_url: str, api_key: str, cache_dir: Path = Path("data/raw_responses/cache")):
        self.base_url = base_url
        self.api_key = api_key
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _post(self, route: str, payload: dict) -> tuple[dict, int, float]:
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        key = hashlib.sha256(route.encode("utf-8") + b":" + encoded).hexdigest()
        cache_path = self.cache_dir / f"{key}.json"
        if cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            return cached["body"], cached["status"], cached["latency_seconds"]

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        for attempt in range(4):
            started = time.perf_counter()
            with httpx.Client(timeout=90) as client:
                response = client.post(
                    f"{self.base_url}{route}",
                    headers=headers,
                    json=payload,
                )
            latency = time.perf_counter() - started
            if response.status_code not in (429, 502) or attempt == 3:
                break
            time.sleep(5 * (attempt + 1))

        try:
            body = response.json()
        except json.JSONDecodeError:
            body = {"raw": response.text}

        cache_path.write_text(
            json.dumps(
                {"body": body, "status": response.status_code, "latency_seconds": latency},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return body, response.status_code, latency

    def context(self, query: str) -> dict:
        body, status, latency = self._post("/v1/context", {"query": query})
        return {
            **body,
            "_http_status": status,
            "_latency_seconds": latency,
        }
