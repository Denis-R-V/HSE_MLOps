"""Ten requests at each concurrency after warming up the real Agent API."""

import argparse
import asyncio
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter
from uuid import uuid4

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


async def request(client, case, concurrency):
    cid = "load-" + uuid4().hex
    row = {
        "case_id": case["case_id"],
        "concurrency": concurrency,
        "ttft_ms": None,
        "status": "failed",
        "tokens": 0,
        "version": None,
        "request_id": None,
    }
    start = perf_counter()
    payload = {"conversation_id": cid, "question": case["steps"][0]["text"]}
    try:
        async with client.stream("POST", "/chat", json=payload) as r:
            r.raise_for_status()
            kind = None
            async for line in r.aiter_lines():
                if line.startswith("event:"):
                    kind = line[6:].strip()
                if not line.startswith("data:"):
                    continue
                data = json.loads(line[5:])
                row["request_id"] = data["request_id"]
                if kind == "usage":
                    row["version"] = data.get("version")
                    row["tokens"] += data["tokens"]
                if kind == "delta" and data["text"].strip() and row["ttft_ms"] is None:
                    row["ttft_ms"] = round(1000 * (perf_counter() - start), 1)
                if kind == "error":
                    row["error"] = data["detail"]
                if kind == "done" and row["ttft_ms"] is not None:
                    row["status"] = "completed"
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        row["error"] = type(exc).__name__
    row["total_ms"] = round(1000 * (perf_counter() - start), 1)
    return row


async def measure_batch(client, cases, concurrency):
    slots = asyncio.Semaphore(concurrency)

    async def measured(case):
        async with slots:
            return await request(client, case, concurrency)

    return await asyncio.gather(*(measured(case) for case in cases))


async def run(version):
    lines = (ROOT / "data/cases_dev.jsonl").read_text(encoding="utf-8-sig").splitlines()
    cases = {c["case_id"]: c for c in map(json.loads, filter(str.strip, lines))}
    mix = [cases[f"dev-{i:02}"] for i in [1, 2, 7, 8, 10]] * 2
    headers = {"Authorization": "Bearer " + os.environ["TOKEN_ALICE"]}
    folder = ROOT / "reports" / ("load_" + version + "_" + uuid4().hex[:8])
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:8000", headers=headers, trust_env=False, timeout=120
    ) as client:
        warm = await request(client, mix[0], 1)
        if warm["status"] != "completed" or warm["version"] != version:
            raise SystemExit(f"Check AGENT_VERSION and restart port 8000. Warmup: {warm}")
        folder.mkdir(parents=True)
        print("Output:", folder)
        stats = {}
        for n in (1, 4):
            await asyncio.gather(*(request(client, mix[2], n) for _ in range(n)))
            rows = await measure_batch(client, mix, n)
            if any(r["version"] not in (version, None) for r in rows):
                raise RuntimeError("Server version changed")
            with (folder / f"requests_{n}.jsonl").open("x", encoding="utf-8") as file:
                for r in rows:
                    file.write(json.dumps(r, ensure_ascii=False) + "\n")
            ttft = [r["ttft_ms"] for r in rows if r["ttft_ms"] is not None]
            stats[n] = {
                "version": version,
                "n": len(rows),
                "ttft_count": len(ttft),
                "median_ttft_ms": median(ttft) if ttft else None,
                "median_total_ms": median(r["total_ms"] for r in rows),
                "error_rate": sum(r["status"] != "completed" for r in rows) / len(rows),
            }
            print(n, stats[n])
        (folder / "summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("version", choices=["baseline", "candidate"])
    asyncio.run(run(parser.parse_args().version))
