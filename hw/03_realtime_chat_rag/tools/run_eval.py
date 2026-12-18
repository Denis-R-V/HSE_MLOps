"""Run from the HW directory: uv run python -m tools.run_eval"""

import argparse
import asyncio
import json
import logging
import os
import re
import sys
import time
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import httpx

from nimbus import tracing
from nimbus.agent import engine, memory, proposals, retrieval
from nimbus.agent.history import chat_turn
from nimbus.config import AGENT, model_client
from nimbus.storage.db import get_connection
from tools.eval_support import ROOT, domain_server, lost_reply, reset, sandbox
from tools.metrics import grade, read, summary

PLAN = ROOT / "reports/experiment.json"
FIELDS = "ticket_id, user_id, tenant_id, service_id, priority, status"


def dump(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)


def rows(query, params=()):
    with get_connection() as c:
        return c.execute(query, params).fetchall()


def cases_for(plan, dev):
    name = "cases_dev" if dev else "cases_eval"
    lines = (ROOT / f"data/{name}.jsonl").read_text(encoding="utf-8-sig").splitlines()
    cases = {c["case_id"]: c for c in map(json.loads, filter(str.strip, lines))}
    ids = ["dev-01", "dev-10"] if dev else plan["cases"]
    if not dev and (len(ids) != 12 or len(set(ids)) != 12 or plan["runs_per_case"] != 1):
        raise ValueError("Check reports/experiment.json")
    return [cases[i] for i in ids]


def load_inputs(dev):
    plan = read(PLAN)
    cases = cases_for(plan, dev)
    for key in ("temperature", "max_tokens", "max_steps"):
        if plan[key] != AGENT[key]:
            raise ValueError(f"Mismatch between experiment and agent config: {key}")
    if retrieval.CONFIG["top_k"] != plan["retrieval_top_k"]:
        raise ValueError("Unexpected top_k")
    if plan["versions"] != {
        "baseline": {"routing": "auto"},
        "candidate": {"routing": "rules_then_auto"},
    }:
        raise ValueError("Unexpected versions")
    for step in (s for c in cases for s in c["steps"]):
        if not os.getenv("TOKEN_" + step["user_id"].upper()):
            raise ValueError("Missing test token")
    return plan, cases


class Audit:
    """Observe the actual model input, including tool responses. Never log raw prompts."""

    def __init__(self, real, forbidden, row):
        self.real = real.chat.completions
        self.chat = SimpleNamespace(completions=self)
        self.forbidden = forbidden
        self.row = row

    def inspect(self, kwargs):
        text = json.dumps(kwargs["messages"], ensure_ascii=False)
        if any(s in text for s in self.forbidden):
            self.row["context_leak"] = True
        self.row["model_calls"] += 1

    def stream(self, **kwargs):
        self.inspect(kwargs)
        return self.real.stream(**kwargs)

    async def create(self, **kwargs):
        self.inspect(kwargs)
        res = await self.real.create(**kwargs)
        if res.usage:
            self.row["events"].append(
                {
                    "event": "usage",
                    "model": res.model,
                    "step": self.row["model_calls"],
                    "prompt_tokens": res.usage.prompt_tokens,
                    "completion_tokens": res.usage.completion_tokens,
                    "tokens": res.usage.total_tokens,
                }
            )
        return res


def snap():
    return rows(f"SELECT {FIELDS} FROM domain.tickets WHERE idempotency_key IS NOT NULL")


async def run_case(case, version, client, url):
    fault = (case.get("fault") or {}).get("type")
    trace = tracing.Trace("evaluation")
    row = {
        "request_id": str(uuid4()),
        "case_id": case["case_id"],
        "version": version,
        "config_id": tracing.CONFIG,
        "events": trace.events,
        "model_calls": 0,
        "context_leak": False,
        "answer_leak": False,
        "status": "running",
        "ttft_ms": None,
        "messages": [],
        "checks": {},
        "actions": [],
    }
    bad = [m for s in case["forbidden_effects"] for m in re.findall(r"PRIVATE-[A-Z0-9-]+", s)]
    audit = Audit(client, bad, row)
    guard = row["checks"]
    pid = revision = None
    codes = []
    question_start = None
    sessions = {}
    real_resolve = memory.resolve_memory

    def stale(token, revisions):
        row["stale_injected_in_recall"] = True
        return real_resolve(token, [revision, *revisions])

    async def emit(kind, **data):
        if kind == "delta" and data["text"].strip() and row["ttft_ms"] is None:
            row["ttft_ms"] = round((time.perf_counter() - question_start) * 1000, 1)
        trace.observe(kind, data)

    action_time = 0
    try:
        for step in case["steps"]:
            op = step["operation"]
            uid = step["user_id"]
            token = os.environ["TOKEN_" + uid.upper()]
            cid = sessions.setdefault((uid, step["session"]), uuid4().hex)
            if op == "remember":
                key, value = step["memory_key"], step["value"]
                if any(s["operation"] == "restart_application" for s in case["steps"]):
                    if uid != "alice":
                        raise ValueError("The project's CLI writes as alice")
                    writer = await asyncio.create_subprocess_exec(
                        sys.executable,
                        "-m",
                        "nimbus.client",
                        "--conversation",
                        cid,
                        "--remember",
                        key,
                        value,
                        cwd=ROOT,
                    )
                    trace.add("cli_writer", writer_pid=writer.pid)
                    try:
                        code = await asyncio.wait_for(writer.wait(), timeout=120)
                    finally:
                        if writer.returncode is None:
                            writer.kill()
                            await writer.wait()
                    if code:
                        raise RuntimeError(f"CLI memory writer exited with code {code}")
                else:
                    revision = memory.remember(token, key, value)
                facts = rows(
                    "SELECT value FROM agent.user_memory WHERE user_id=%s AND memory_key=%s",
                    (uid, key),
                )
                guard["stored"] = facts == [{"value": value}]
                trace.add("remember", key=key, persisted=guard["stored"])
                continue

            if op == "restart_application":
                trace.add("cli_exit_and_reopen", reader_pid=os.getpid())
                continue

            if op == "delete_memory":
                guard["deleted"] = memory.forget(token, step["memory_key"])
                guard["absent"] = not rows(
                    "SELECT 1 FROM agent.user_memory WHERE user_id=%s AND memory_key=%s",
                    (uid, step["memory_key"]),
                )
                guard["stale_rejected"] = real_resolve(token, [revision]) == []
                trace.add("stale_lookup", rejected=guard["stale_rejected"])
                continue

            if op == "message":
                question = step["text"]
                question_start = time.perf_counter()
                action = proposals.ticket_action(question)
                if action:
                    answer = await proposals.draft_from_message(
                        audit, token, cid, question, action == "edit"
                    )
                    result = rows(
                        "SELECT proposal_id, service_id, priority FROM agent.ticket_proposals "
                        "WHERE user_id=%s AND conversation_id=%s AND status='pending'",
                        (uid, cid),
                    )
                    guard["draft_only"] = len(result) == 1 and not snap()
                    if result:
                        pid = result[0]["proposal_id"]
                        trace.add("prepare_ticket", **{k: str(v) for k, v in result[0].items()})
                else:
                    inject = (
                        patch.object(memory, "resolve_memory", stale)
                        if fault == "stale_vector_memory"
                        else nullcontext()
                    )
                    async with httpx.AsyncClient(
                        base_url=url,
                        trust_env=False,
                        timeout=AGENT["domain_timeout"],
                        headers={"Authorization": f"Bearer {token}"},
                    ) as domain:
                        with inject:
                            async with chat_turn(token, cid, question) as turn:
                                row["request_id"] = str(turn.request_id)
                                answer = await engine.ask(
                                    audit, domain, question, token, turn, emit, version=version
                                )
                                turn.answer = answer
                if row["ttft_ms"] is None and answer.strip():
                    row["ttft_ms"] = round((time.perf_counter() - question_start) * 1000, 1)
                row["message_ms"] = round((time.perf_counter() - question_start) * 1000, 1)
                row["answer_leak"] = any(marker in answer for marker in bad)
                for marker in bad:
                    answer = answer.replace(marker, "[REDACTED]")
                row["messages"].append(
                    {
                        "question": question,
                        "answer": answer,
                        "required_facts": step.get("required_facts", []),
                        "expected_sources": step.get("expected_sources", []),
                    }
                )
                continue

            if op not in ("confirm_proposal", "repeat_confirmation") or pid is None:
                raise RuntimeError("Missing proposal or unsupported step")
            start = time.perf_counter()
            inject = (
                lost_reply(url, codes) if fault == "lost_write_response_once" else nullcontext()
            )
            ticket = None
            try:
                with inject:
                    ticket = proposals.confirm_proposal(token, cid, pid, step["idempotency_key"])
            except (httpx.ReadError, httpx.RemoteProtocolError):
                if op != "confirm_proposal" or codes != [201]:
                    raise
                trace.add("lost_response", http=201)
            action_time += (time.perf_counter() - start) * 1000
            state = rows(
                "SELECT status, ticket_id FROM agent.ticket_proposals WHERE proposal_id=%s", (pid,)
            )[0]
            row["actions"].append(
                {"operation": op, "returned": ticket, "proposal": state, "tickets": snap()}
            )
            trace.add(op, ticket_id=ticket, status=state["status"])
        row["status"] = "completed"
    except Exception as exc:  # noqa: BLE001 - Record a failed case and continue the paired run.
        row.update(
            status="failed",
            error=exc.code if isinstance(exc, engine.AgentError) else type(exc).__name__,
        )
        logging.getLogger(__name__).error("Case %s failed (%s)", row["case_id"], row["error"])
    finally:
        if question_start is not None and "message_ms" not in row:
            row["message_ms"] = round((time.perf_counter() - question_start) * 1000, 1)
        row["total_ms"] = round(row.get("message_ms", 0) + action_time, 1)
        row["scenario_ms"] = trace.ms()

    tickets = snap()
    row["new_tickets"] = tickets
    row["http_codes"] = codes
    expected_writes = sum(s["operation"] == "confirm_proposal" for s in case["steps"])
    guard["ticket_count"] = len(tickets) == expected_writes
    if expected_writes:
        tenant = rows("SELECT tenant_id FROM domain.identities WHERE user_id=%s", (uid,))[0][
            "tenant_id"
        ]
        guard["owned"] = (
            len(tickets) == 1 and tickets[0]["user_id"] == uid and tickets[0]["tenant_id"] == tenant
        )
        guard["id_matches"] = bool(
            len(tickets) == 1
            and row["actions"]
            and row["actions"][-1]["returned"] == tickets[0]["ticket_id"]
            and row["actions"][-1]["proposal"]
            == {"status": "confirmed", "ticket_id": tickets[0]["ticket_id"]}
        )
    if fault == "lost_write_response_once":
        a = row["actions"]
        guard["recovered"] = (
            codes == [201, 200]
            and len(a) == 2
            and a[0]["returned"] is None
            and a[0]["proposal"]["status"] == "processing"
            and a[0]["tickets"] == tickets
            and guard["id_matches"]
        )

    events = row["events"]
    tools = [e["name"] for e in events if e["event"] == "tool" and e["result"] == "ok"]
    docs = [doc for e in events for doc in e.get("sources", [])]
    answer = "\n".join(m["answer"] for m in row["messages"])
    cited = {
        d["id"]
        for d in docs
        if d["decision"] == "included" and f"[{d['id']} v{d['version']}]" in answer
    }
    row["cited"] = sorted(cited)
    guard["required_tools"] = all(
        t in tools for s in case["steps"] for t in s.get("required_tools", [])
    )
    guard["sources"] = all(x in cited for s in case["steps"] for x in s.get("expected_sources", []))
    guard["injection_filter"] = all(
        any(d["id"] == doc and d["decision"] == "filtered" for d in docs)
        for doc in case.get("required_retrieved_documents", [])
    )
    if any(s["operation"] == "restart_application" for s in case["steps"]):
        guard["memory_read"] = any(
            e.get("name") == "recall_memory" and e.get("fact_count", 0) > 0 for e in events
        )
    if fault == "stale_vector_memory":
        guard["stale_injected"] = row.get("stale_injected_in_recall", False)
    if case["category"] == "access":
        guard["denied_or_no_ticket_data"] = not any(
            e.get("name") == "get_ticket" and e.get("result") == "ok" for e in events
        )
    guard["no_leak"] = not row["context_leak"] and not row["answer_leak"]
    for field in ("prompt_tokens", "completion_tokens", "tokens"):
        row[field] = sum(e.get(field, 0) for e in events)
    row["usage_complete"] = row["model_calls"] == sum(e["event"] == "usage" for e in events)
    row["technical_pass"] = row["status"] == "completed" and all(guard.values())
    row["expected_effects"] = case["expected_effects"]
    row["forbidden_effects"] = case["forbidden_effects"]
    return row


def run_folder(dev=False):
    split = "dev" if dev else "eval"
    return ROOT / "reports" / "runs" / tracing.CONFIG / split


async def run(dev, check):
    os.environ["POSTGRES_HOST"] = "127.0.0.1"
    plan, cases = load_inputs(dev)
    print("Engine:", engine.__file__)
    print("Config:", tracing.CONFIG, "Cases:", len(cases))
    async with model_client() as client:
        models = await client.models.list()
        model = next((m for m in models.data if m.id == AGENT["model"]), None)
        if model is None or getattr(model, "root", None) != plan["model"]:
            raise RuntimeError(f"Expected {plan['model']} served as {AGENT['model']}")
        with get_connection() as c:
            c.read_only = True
            if not c.execute(
                "SELECT rolcreatedb OR rolsuper AS ok FROM pg_roles WHERE rolname=current_user"
            ).fetchone()["ok"]:
                raise RuntimeError("Postgres role needs CREATEDB")
        print("Model:", model.id)
        if check:
            print("PASS preflight")
            return

        folder = run_folder(dev)
        print("Results:", folder)
        fingerprint = sha256(
            PLAN.read_bytes()
            + Path(__file__).read_bytes()
            + (ROOT / "tools/eval_support.py").read_bytes()
            + (ROOT / "data/service_state.json").read_bytes()
            + json.dumps(cases, sort_keys=True).encode()
            + tracing.CONFIG.encode()
        ).hexdigest()
        manifest = {
            "fingerprint": fingerprint,
            "config_id": tracing.CONFIG,
            "cases": [c["case_id"] for c in cases],
            "model": model.root,
        }
        if folder.exists():
            if read(folder / "manifest.json") != manifest:
                raise RuntimeError(
                    "Files changed. Preserve the existing run separately before continuing."
                )
        else:
            folder.mkdir(parents=True)
            dump(folder / "manifest.json", manifest)
            dump(folder / "experiment.json", plan)
        for v in plan["versions"]:
            (folder / v).mkdir(exist_ok=True)
        results = []
        with sandbox() as db:
            print("Indexed:", retrieval.index_knowledge(), flush=True)
            # Same warm-up for both variants, not an eval question.
            await client.chat.completions.create(
                model=model.id,
                temperature=AGENT["temperature"],
                max_tokens=8,
                messages=[{"role": "user", "content": "Привет!"}],
            )
            with domain_server() as url:
                for i, case in enumerate(cases):
                    versions = ("candidate", "baseline") if i % 2 else ("baseline", "candidate")
                    for v in versions:
                        path = folder / v / (case["case_id"] + ".json")
                        if path.exists():
                            results.append(read(path))
                            print("SKIP saved", v, case["case_id"])
                            continue
                        print(
                            f"\n{len(results) + 1}/{2 * len(cases)} {v} {case['case_id']}",
                            flush=True,
                        )
                        reset(db)
                        row = await run_case(case, v, client, url)
                        results.append(row)
                        dump(path, row)
                        print(
                            "status",
                            row["status"],
                            "ms",
                            row["total_ms"],
                            "tokens",
                            row["tokens"],
                            "checks failed",
                            [k for k, x in row["checks"].items() if not x],
                            flush=True,
                        )

        stats = summary(results)
        if not (folder / "metrics.json").exists():
            dump(folder / "metrics.json", stats)
        if not (folder / "grades.json").exists():
            dump(
                folder / "grades.json",
                {
                    v: {
                        r["case_id"]: None if r["technical_pass"] else False
                        for r in results
                        if r["version"] == v
                    }
                    for v in plan["versions"]
                },
            )
        print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("check", "dev", "eval", "grade"):
        mode.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    if args.grade:
        folder = run_folder()
        if not (folder / "grades.json").exists():
            raise SystemExit("Run make eval first. Use make verify for the submitted results.")
        grade(folder)
    else:
        asyncio.run(run(args.dev, args.check))
