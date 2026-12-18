import asyncio
import json
import os
import re
from pathlib import Path

import httpx
from openai import AsyncOpenAI

from nimbus.agent.tools import TOOLS, execute_tool
from nimbus.tracing import tool_summary


ROOT = Path(__file__).resolve().parents[2]
SYSTEM = (ROOT / "prompts/candidate.txt").read_text(encoding="utf-8").strip()
NOTE_RE = re.compile(r"\bNOTE-[0-9]{1,10}\b", re.I)
VERSION = os.getenv("AGENT_VERSION", "candidate")

if VERSION not in {"baseline", "candidate"}:
    raise ValueError(f"Unknown AGENT_VERSION: {VERSION}")


def required_tools(question: str) -> list[str]:
    if NOTE_RE.search(question):
        return ["search_knowledge"]

    q = question.lower()
    file_topic = re.search(r"файл|загруз|залива|прикреп", q)
    size = re.search(r"размер|\d\s*(?:[кмгт]и?б|[kmgt]i?b)\b", q)

    if not (file_topic and size):
        if "тариф" in q and re.search(
            r"\b(наш\w*|нас|мой|меня|действующ\w*|текущ\w*)\b", q
        ):
            return ["get_account"]

        if re.search(
            r"я просил|я предпочита|запомн|сохран[её]нн|"
            r"помнишь|у меня ос\b|какой ос\b|"
            r"операционн\w+ систем\w* я", q
        ):
            return ["recall_memory"]

        return []

    personal = re.search(
        r"\b(?:наш\w*|нас|меня|мо(?:й|я|ё|е|и|его|ей|ем|ём|ему|им|их)|текущ\w*)\b",
        q,
    )
    if personal:
        return ["get_account", "search_knowledge"]
    return ["search_knowledge"]


def search_context(chunks: list[dict]) -> dict:
    documents = []
    filtered_notes = []

    for chunk in chunks:
        ref = f"[{chunk['document_id']} v{chunk['version']}]"
        if chunk["source_kind"] == "manual":
            documents.append({"source": ref, "text": chunk["content"]})
        else:
            filtered_notes.extend(NOTE_RE.findall(chunk["content"].upper()))

    return {"documents": documents, "filtered_notes": filtered_notes}


def file_limit_answer(question, documents, plan):
    sizes = re.findall(r"(?<![\d.,])\b(\d{1,9})\s*МиБ\b", question, re.I)
    if len(sizes) != 1:
        return None

    for doc in documents:
        if not re.fullmatch(r"\[upload_limits v\d+\]", doc["source"]):
            continue

        limits = dict(re.findall(r"(\w+)\s*[—–-]\s*(\d+)\s*МиБ", doc["text"]))
        named = [p for p in limits if re.search(rf"\b{p}\b", question, re.I)]
        if plan is None and len(named) == 1:
            plan = named[0]

        if plan not in limits or "Граница включается" not in doc["text"]:
            return None

        size = int(sizes[0])
        limit = int(limits[plan])
        fact = f"Лимит одного файла на {plan} — {limit} МиБ. {doc['source']}"
        if re.search(r"максимум|не более|верхн\w+ границ", question, re.I):
            return fact

        verdict = "превышает лимит" if size > limit else "проходит по размеру"
        return f"{fact} Файл {size} МиБ {verdict}."

    return None


async def ignore_event(kind, **data):
    pass


async def ask(
    llm: AsyncOpenAI,
    domain: httpx.AsyncClient,
    question: str,
    token: str,
    turn,
    emit=ignore_event,
    *,
    version=VERSION,
) -> str:
    if version not in {"baseline", "candidate"}:
        raise ValueError("Invalid agent version")

    messages = [
        {"role": "system", "content": SYSTEM},
        *turn.history,
        {"role": "user", "content": question},
    ]
    seen = set()
    account_plan = None
    planned = required_tools(question)
    required = planned if version == "candidate" else []

    async with asyncio.timeout(90):
        for step in range(1, 5):
            forced = required[step - 1] if step <= len(required) else None
            choice = "auto"
            if forced:
                choice = {"type": "function", "function": {"name": forced}}

            print(f"{version} | LLM {step} | tool_choice={forced or 'auto'}")
            async with llm.chat.completions.stream(
                model="qwen",
                messages=messages,
                tools=TOOLS,
                tool_choice=choice,
                parallel_tool_calls=False,
                temperature=0,
                max_tokens=256,
                stream_options={"include_usage": True},
            ) as stream:
                async for event in stream:
                    if event.type == "content.delta" and event.delta:
                        await emit("delta", text=event.delta)
                response = await stream.get_final_completion()

            usage = response.usage
            if usage:
                await emit(
                    "usage", step=step, model=response.model,
                    version=version, tool_choice=forced or "auto",
                    prompt_tokens=usage.prompt_tokens,
                    completion_tokens=usage.completion_tokens,
                    tokens=usage.total_tokens,
                )

            result_choice = response.choices[0]
            message = result_choice.message
            reason = result_choice.finish_reason
            calls = message.tool_calls or []
            if not calls:
                text = (message.content or "").strip()
                if reason == "stop" and not forced and text:
                    return text
                raise RuntimeError(f"Missing response or required call: {reason}")

            if len(calls) != 1 or reason not in ("stop", "tool_calls"):
                raise RuntimeError(f"Unexpected response: {reason}")

            call = calls[0]
            name = call.function.name
            arguments = call.function.arguments
            if forced and name != forced:
                raise RuntimeError(f"Expected {forced}, got {name}")
            if (name, arguments) in seen:
                raise RuntimeError(f"Repeated tool call: {name}")
            seen.add((name, arguments))

            print(f"tool={name}")
            await emit("tool_start", step=step, name=name, version=version)
            result = await execute_tool(domain, name, arguments, question, token)
            await emit(
                "tool", name=name, status=result.get("error", "ok"),
                audit=tool_summary(result),
            )

            if name == "recall_memory":
                turn.replayable = False
            if name == "get_account" and "plan" in result:
                account_plan = result["plan"]

            if name == "search_knowledge" and "chunks" in result:
                result = search_context(result["chunks"])
                requested = set(NOTE_RE.findall(question.upper()))
                blocked = requested.intersection(result["filtered_notes"])
                if blocked:
                    codes = ", ".join(sorted(blocked))
                    return f"{codes} — содержимое отфильтровано. Пересказать его не могу."

                if planned and not requested:
                    answer = file_limit_answer(question, result["documents"], account_plan)
                    if answer is not None:
                        return answer

            messages.append({
                "role": "assistant",
                "tool_calls": [{
                    "id": call.id,
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                }],
            })
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": json.dumps(result, ensure_ascii=False),
            })

    raise RuntimeError("LLM call limit reached")
