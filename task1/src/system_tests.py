import csv
import json
import statistics
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv
import os


def status(result: dict) -> str:
    return "PASS" if result["passed"] else "FAIL"


def main() -> None:
    load_dotenv()
    base_url = os.environ["ENDPOINT_API_BASE_URL"].rstrip("/")
    api_key = os.environ["ENDPOINT_API_KEY"]
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    context_latencies = []
    chat_latencies = []
    context_statuses = []
    chat_statuses = []

    raw_path = Path("data/raw_responses/responses.jsonl")
    rows = [
        json.loads(line)
        for line in raw_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    context_latencies = [float(row["context_latency_seconds"]) for row in rows]
    chat_latencies = [float(row["chat_latency_seconds"]) for row in rows]
    context_statuses = [int(row["context_status"]) for row in rows]
    chat_statuses = [int(row["chat_status"]) for row in rows if row["chat_status"] is not None]

    with httpx.Client(timeout=90) as client:
        started = time.perf_counter()
        malformed = client.post(
            f"{base_url}/v1/context",
            headers=headers,
            json={},
        )
        malformed_latency = time.perf_counter() - started

    checks = [
        {
            "check": "context HTTP success",
            "passed": bool(context_statuses) and all(code == 200 for code in context_statuses),
            "details": f"{sum(code == 200 for code in context_statuses)} of {len(context_statuses)} returned 200",
        },
        {
            "check": "chat HTTP success",
            "passed": bool(chat_statuses) and all(code == 200 for code in chat_statuses),
            "details": f"{sum(code == 200 for code in chat_statuses)} of {len(chat_statuses)} returned 200",
        },
        {
            "check": "malformed context request is handled",
            "passed": malformed.status_code in (400, 422),
            "details": f"HTTP {malformed.status_code} in {malformed_latency:.2f}s",
        },
        {
            "check": "context response coverage",
            "passed": all(row["contexts"] for row in rows),
            "details": f"{sum(bool(row['contexts']) for row in rows)} of {len(rows)} questions returned contexts",
        },
    ]

    def percentile(values: list[float], fraction: float) -> float:
        values = sorted(values)
        if not values:
            return 0.0
        index = max(0, min(len(values) - 1, round((len(values) - 1) * fraction)))
        return values[index]

    print("Black-box system checks:")
    for check in checks:
        print(f"{status(check)} {check['check']}: {check['details']}")

    for name, values in (("context", context_latencies), ("chat", chat_latencies)):
        if values:
            print(
                f"{name} latency seconds: "
                f"mean={statistics.mean(values):.3f}, "
                f"median={statistics.median(values):.3f}, "
                f"p95={percentile(values, 0.95):.3f}, "
                f"max={max(values):.3f}"
            )

    output = {
        "checks": checks,
        "context_latency_seconds": {
            "mean": statistics.mean(context_latencies) if context_latencies else None,
            "median": statistics.median(context_latencies) if context_latencies else None,
            "p95": percentile(context_latencies, 0.95),
            "max": max(context_latencies) if context_latencies else None,
        },
        "chat_latency_seconds": {
            "mean": statistics.mean(chat_latencies) if chat_latencies else None,
            "median": statistics.median(chat_latencies) if chat_latencies else None,
            "p95": percentile(chat_latencies, 0.95),
            "max": max(chat_latencies) if chat_latencies else None,
        },
    }
    result_path = Path("data/results/system_test_results.json")
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"System test results written to {result_path}")


if __name__ == "__main__":
    main()
