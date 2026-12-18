import asyncio
import json
import os
import re
from decimal import Decimal

import httpx
from openai import AsyncOpenAI

from nimbus.agent.tools import TOOLS, execute_tool
from nimbus.config import AGENT, ROOT
from nimbus.tracing import tool_summary

SYSTEM = (ROOT / "prompts/support.txt").read_text(encoding="utf-8").strip()
NOTE_RE = re.compile(r"\bNOTE-[0-9]{1,10}\b", re.IGNORECASE)
VERSION = os.getenv("AGENT_VERSION", "candidate")

if VERSION not in {"baseline", "candidate"}:
    raise ValueError(f"Unknown AGENT_VERSION: {VERSION}")


class AgentError(Exception):
    """Stable error code for the CLI, SSE and traces."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


FILE_SIZE = re.compile(
    r"(?<![\d.,-])\b(\d{1,9}(?:[.,]\d{1,6})?)\s*(МиБ|ГиБ|MiB|GiB)\b", re.IGNORECASE
)


def required_tools(question: str) -> list[str]:
    q = question.lower().replace("ё", "е")
    if NOTE_RE.search(q):
        return ["search_knowledge"]
    if re.search(r"\b(обсуждали|говорили|упоминал\w*)\b", q):
        return []

    personal = re.search(r"\b(наш\w*|нас|мы|меня|мой|моя|мо[ие]\w*|текущ\w*|действующ\w*)\b", q)
    file_topic = re.search(r"файл|загруз|залив|прикреп", q)
    if file_topic and (FILE_SIZE.search(q) or re.search(r"размер|больш\w+ файл", q)):
        calls = ["search_knowledge"]
        if personal:
            calls.insert(0, "get_account")
        if re.search(r"авари|инцидент|сбо[йяеи]|недоступ", q):
            calls = ["get_account", "search_knowledge", "get_service_status"]
        return calls
    if personal and "тариф" in q:
        return ["get_account"]
    if re.search(
        r"я просил|я предпочита|запомн|сохраненн|помнишь|у меня ос\b|какой ос\b|операционн\w+ систем\w* я",
        q,
    ):
        return ["recall_memory"]
    return []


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


def file_limit_answer(question: str, documents: list[dict], plan: str | None) -> str | None:
    """Only answer a single, unambiguous yes/no question about one upload."""
    q = question.strip().rstrip("?.!").lower().replace("ё", "е")
    if not re.match(
        r"^(?:(?:можно|смогу)(?: ли)? (?:загрузить|прикрепить)|разрешен|пройдет|допустим|поместится)\b",
        q,
    ):
        return None
    if re.search(r"[?;!]|\b(если|или|и|а|но|после|при|сколько|верси\w*|квот\w*|места)\b", q):
        return None
    sizes = FILE_SIZE.findall(q)
    if len(sizes) != 1 or len(re.findall(r"\d+(?:[.,]\d+)?", q)) != 1:
        return None
    value, unit = sizes[0]
    size = Decimal(value.replace(",", "."))
    if unit.lower() in {"гиб", "gib"}:
        size *= 1024

    for doc in documents:
        if not re.fullmatch(r"\[upload_limits v\d+\]", doc["source"]):
            continue
        limits = dict(re.findall(r"\b(\w+)\s*[\u2014\u2013:=-]\s*(\d+)\s*МиБ\b", doc["text"]))
        named = [p for p in limits if re.search(rf"\b{re.escape(p)}\b", q, re.IGNORECASE)]
        if len(named) > 1 or (named and plan and named[0] != plan):
            return None
        target = named[0] if named else plan
        if target not in limits:
            continue
        limit = int(limits[target])
        if size == limit and not re.search(
            r"\b(?:включительно|границ\w*\s+включ\w*|включая границу)\b", doc["text"], re.IGNORECASE
        ):
            return None
        verdict = "превышает лимит" if size > limit else "проходит по размеру"
        return (
            f"Лимит одного файла на {target} составляет {limit} МиБ. {doc['source']} "
            f"Файл {format(size.normalize(), 'f')} МиБ {verdict}."
        )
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

    async with asyncio.timeout(AGENT["request_timeout"]):
        for step in range(1, AGENT["max_steps"] + 1):
            forced = required[step - 1] if step <= len(required) else None
            choice = "auto"
            if forced:
                choice = {"type": "function", "function": {"name": forced}}

            print(f"{version} | LLM {step} | tool_choice={forced or 'auto'}")
            async with llm.chat.completions.stream(
                model=AGENT["model"],
                messages=messages,
                tools=TOOLS,
                tool_choice=choice,
                parallel_tool_calls=False,
                temperature=AGENT["temperature"],
                max_tokens=AGENT["max_tokens"],
                stream_options={"include_usage": True},
            ) as stream:
                async for event in stream:
                    if event.type == "content.delta" and event.delta:
                        await emit("delta", text=event.delta)
                response = await stream.get_final_completion()

            usage = response.usage
            if usage:
                await emit(
                    "usage",
                    step=step,
                    model=response.model,
                    version=version,
                    tool_choice=forced or "auto",
                    prompt_tokens=usage.prompt_tokens,
                    completion_tokens=usage.completion_tokens,
                    tokens=usage.total_tokens,
                )

            if not response.choices:
                raise AgentError("invalid_model_response")
            result_choice = response.choices[0]
            message = result_choice.message
            reason = result_choice.finish_reason
            calls = message.tool_calls or []
            if not calls:
                text = (message.content or "").strip()
                if reason == "stop" and not forced and text:
                    return text
                raise AgentError("invalid_model_response")

            if len(calls) != 1 or reason not in ("stop", "tool_calls"):
                raise AgentError("invalid_model_response")

            call = calls[0]
            name = call.function.name
            arguments = call.function.arguments
            if forced and name != forced:
                raise AgentError("invalid_model_response")
            try:
                signature = name, json.dumps(json.loads(arguments), sort_keys=True)
            except (TypeError, ValueError) as exc:
                raise AgentError("invalid_tool_arguments") from exc
            if signature in seen:
                raise AgentError("repeated_tool_call")
            seen.add(signature)

            print(f"tool={name}")
            await emit("tool_start", step=step, name=name, version=version)
            result = await execute_tool(domain, name, arguments, question, token)
            await emit(
                "tool",
                name=name,
                status=result.get("error", "ok"),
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
                    return f"{codes}. Содержимое отфильтровано. Пересказать его не могу."

                if (
                    planned
                    and planned[-1] == "search_knowledge"
                    and not requested
                    and step >= len(required)
                ):
                    answer = file_limit_answer(question, result["documents"], account_plan)
                    if answer is not None:
                        return answer

            messages.append(
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {"name": name, "arguments": arguments},
                        }
                    ],
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )

    raise AgentError("step_limit_exceeded")
