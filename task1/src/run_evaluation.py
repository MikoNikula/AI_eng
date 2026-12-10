import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import httpx
from dotenv import load_dotenv
from openai import OpenAI

from endpoint_client import EndpointClient


def load_test_set(path: Path) -> list[dict]:
    import csv

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def response_text(response) -> str:
    return response.choices[0].message.content or ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-set", type=Path, default=Path("data/test_set/test_set.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw_responses"))
    parser.add_argument("--max-workers", type=int, default=2)
    args = parser.parse_args()

    load_dotenv()
    import os

    base_url = os.environ["ENDPOINT_API_BASE_URL"].rstrip("/")
    api_key = os.environ["ENDPOINT_API_KEY"]
    tests = load_test_set(args.test_set)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "responses.jsonl"

    endpoint = EndpointClient(base_url, api_key)
    openai_client = OpenAI(api_key=api_key, base_url=f"{base_url}/v1", timeout=90, max_retries=0)

    def process(row: dict) -> dict:
        question = row["question"]
        context = endpoint.context(question)
        contexts = [item.get("text", "") for item in context.get("contexts", [])]

        started = time.perf_counter()
        try:
            completion = openai_client.chat.completions.create(
                model="literatureexplorer",
                messages=[{"role": "user", "content": question}],
                temperature=0,
            )
            answer = response_text(completion)
            chat_status = 200
            chat_error = None
        except Exception as exc:
            answer = ""
            chat_status = getattr(getattr(exc, "response", None), "status_code", None)
            chat_error = str(exc)
        latency = time.perf_counter() - started

        return {
            **row,
            "contexts": contexts,
            "context_status": context["_http_status"],
            "context_latency_seconds": context["_latency_seconds"],
            "answer": answer,
            "chat_status": chat_status,
            "chat_latency_seconds": latency,
            "chat_error": chat_error,
            "collected_at": datetime.now(timezone.utc).isoformat(),
        }

    with output_path.open("w", encoding="utf-8") as handle:
        with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            futures = {executor.submit(process, row): row["id"] for row in tests}
            for future in as_completed(futures):
                row = future.result()
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
                print(f"completed {row['id']}/{len(tests)}")

    print(f"Raw responses written to {output_path}")


if __name__ == "__main__":
    main()
