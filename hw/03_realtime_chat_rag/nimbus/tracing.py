import json
import re
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from uuid import UUID


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "traces"


def config_id():
    h = sha256()

    files = [
        *sorted((ROOT / "nimbus").rglob("*.py")),
        ROOT / "prompts/candidate.txt",
        ROOT / "data/knowledge.jsonl",
        ROOT / "pyproject.toml",
    ]

    for path in files:
        h.update(sha256(path.read_bytes()).digest())

    return h.hexdigest()[:16]


CONFIG = config_id()


def tool_summary(result):
    fields = (
        "plan",
        "region",
        "service_id",
        "incident_id",
        "status",
        "ticket_id",
        "priority",
    )

    out = {
        k: result[k]
        for k in fields
        if k in result
    }

    if "facts" in result:
        out["fact_count"] = len(result["facts"])

    if "chunks" in result:
        out["sources"] = [
            {
                "id": c["document_id"],
                "version": c["version"],
                "chunk": c["chunk_id"],
                "score": round(c["score"], 4),
                "decision": (
                    "included"
                    if c["source_kind"] == "manual"
                    else "filtered"
                ),
            }
            for c in result["chunks"]
        ]

    return out


class Trace:
    def __init__(self, operation):
        self.started = perf_counter()
        self.operation = operation
        self.events = []
        self.status = "cancelled"
        self.total = None

    def ms(self):
        return round(
            (perf_counter() - self.started) * 1000,
            1,
        )

    def add(self, kind, **data):
        self.events.append({
            "ms": self.ms(),
            "event": kind,
            **data,
        })

    def observe(self, kind, data):
        if kind == "tool":
            audit = data.pop("audit", {})

            self.add(
                kind,
                result=data["status"],
                name=data["name"],
                **audit,
            )

        elif kind in ("start", "usage", "tool_start"):
            self.add(kind, **data)

        elif kind == "error":
            self.add(
                kind,
                code=data["code"],
                reason=(
                    data["detail"]
                    if data["code"] >= 500
                    else "rejected"
                ),
            )

        if kind in ("done", "error"):
            self.total = data["total_ms"]

            self.status = (
                "completed"
                if kind == "done"
                else "failed"
            )

            if data.get("code") == 504:
                self.status = "timeout"

    def save(self, rid, status, ttft_ms=None, answer=""):
        refs = set(
            re.findall(
                r"\[([\w-]+) v(\d+)\]",
                answer,
            )
        )

        for event in self.events:
            for src in event.get("sources", []):
                src["cited"] = (
                    src["id"],
                    str(src["version"]),
                ) in refs

        row = {
            "request_id": str(rid),
            "operation": self.operation,
            "config_id": CONFIG,
            "status": status,
            "ttft_ms": ttft_ms,
            "total_ms": (
                self.total
                if self.total is not None
                else self.ms()
            ),
            "tokens": sum(
                e.get("tokens", 0)
                for e in self.events
            ),
            "events": self.events,
        }

        OUT.mkdir(parents=True, exist_ok=True)

        path = OUT / f"{UUID(str(rid))}.json"

        path.write_text(
            json.dumps(
                row,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        return path