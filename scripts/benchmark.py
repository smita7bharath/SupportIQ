import argparse
import asyncio
import random
import statistics
import time

import httpx

SAMPLE_QUERIES = [
    "How do I reset MFA for an employee?",
    "What are the default SSO session timeouts?",
    "How can I request a data export?",
    "What should I do if API rate limit errors happen?",
    "How long are support logs retained?",
]


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    idx = int(round((p / 100) * (len(values) - 1)))
    return sorted(values)[idx]


async def run_async_benchmark(url: str, n: int, concurrency: int) -> list[float]:
    semaphore = asyncio.Semaphore(concurrency)
    latencies_ms: list[float] = []

    async def one_request(client: httpx.AsyncClient) -> None:
        async with semaphore:
            query = random.choice(SAMPLE_QUERIES)
            start = time.perf_counter()
            resp = await client.post(url, json={"query": query, "top_k": 5, "use_reranker": False})
            elapsed = (time.perf_counter() - start) * 1000
            resp.raise_for_status()
            latencies_ms.append(elapsed)

    async with httpx.AsyncClient(timeout=30.0) as client:
        await asyncio.gather(*[one_request(client) for _ in range(n)])
    return latencies_ms


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark /answer endpoint")
    parser.add_argument("--url", default="http://127.0.0.1:8000/answer")
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--skip-if-unavailable", action="store_true")
    args = parser.parse_args()

    try:
        latencies_ms = asyncio.run(run_async_benchmark(args.url, args.n, args.concurrency))
    except Exception as exc:
        if args.skip_if_unavailable:
            print(f"Benchmark skipped: server unavailable ({exc})")
            return
        raise

    print(f"Requests: {len(latencies_ms)}")
    print(f"Mean latency: {statistics.mean(latencies_ms):.2f} ms")
    print(f"p50 latency : {percentile(latencies_ms, 50):.2f} ms")
    print(f"p95 latency : {percentile(latencies_ms, 95):.2f} ms")


if __name__ == "__main__":
    main()
