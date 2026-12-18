from typing import Literal

import asyncio
import httpx
from openai import pydantic_function_tool
from pydantic import BaseModel, Field, ValidationError

from nimbus.api.schemas import Account, ServiceStatus, Ticket
from nimbus.agent.memory import recall
from nimbus.agent.retrieval import search_knowledge


class AccountArgs(BaseModel, extra="forbid"):
    """Получить актуальный тариф и регион организации пользователя"""


class StatusArgs(BaseModel, extra="forbid"):
    """Получить состояние сервиса в регионе организации пользователя"""

    service_id: Literal["upload", "auth", "search"]


class TicketArgs(BaseModel, extra="forbid"):
    """Получить обращение пользователя по номеру"""

    ticket_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")


class SearchArgs(BaseModel, extra="forbid"):
    """Найти ответ на текущий вопрос пользователя в документации NimbusDesk.
    Используй для поиска лимитов, правил, сроков, инструкций и заметок.
    """


class KnowledgeChunk(BaseModel, extra="forbid"):
    document_id: str
    version: int
    chunk_id: int
    title: str
    content: str
    source_kind: Literal["manual", "imported_note"]
    score: float


class SearchResult(BaseModel, extra="forbid"):
    chunks: list[KnowledgeChunk]


class RecallArgs(BaseModel, extra="forbid"):
    """Поиск личных предпочтений и фактов текущего пользователя."""


class MemoryFact(BaseModel, extra="forbid"):
    memory_key: str
    value: str


class RecallResult(BaseModel, extra="forbid"):
    facts: list[MemoryFact]


TOOL_ARGS = {
    "get_account": AccountArgs,
    "get_service_status": StatusArgs,
    "get_ticket": TicketArgs,
    "search_knowledge": SearchArgs,
    "recall_memory": RecallArgs,
}

TOOLS = [
    pydantic_function_tool(schema, name=name)
    for name, schema in TOOL_ARGS.items()
]


async def execute_tool(
    client: httpx.AsyncClient,
    name: str,
    arguments: str,
    question: str,
    token: str,
) -> dict:
    schema = TOOL_ARGS.get(name)

    if schema is None:
        return {"error": "unknown_tool"}

    try:
        args = schema.model_validate_json(arguments)
    except ValidationError:
        return {"error": "invalid_arguments"}

    if isinstance(args, RecallArgs):
        rows = await asyncio.to_thread(
            recall,
            token,
            question,
        )

        return RecallResult(facts=rows).model_dump()
    
    if isinstance(args, SearchArgs):
        rows = await asyncio.to_thread(
            search_knowledge,
            question,
        )

        result = SearchResult(chunks=rows)

        return result.model_dump()
    
    if isinstance(args, AccountArgs):
        path, result_type = "/account", Account
    elif isinstance(args, StatusArgs):
        path, result_type = f"/status/{args.service_id}", ServiceStatus
    elif isinstance(args, TicketArgs):
        path, result_type = f"/tickets/{args.ticket_id}", Ticket
    else:
        return {"error": "unknown_tool"}

    response = await client.get(path)

    if response.status_code == 404:
        return {"error": "not_found_or_unavailable"}

    response.raise_for_status()

    return result_type.model_validate_json(response.content).model_dump()