import asyncio
import re
from typing import Annotated
from uuid import UUID, uuid4

import httpx
from fastapi import HTTPException
from openai import pydantic_function_tool
from psycopg.errors import UniqueViolation
from pydantic import Field, ValidationError, validate_call

from nimbus.api.auth import TOKENS
from nimbus.api.schemas import Ticket, TicketCreate
from nimbus.config import AGENT, ROOT, domain_url
from nimbus.storage.db import get_connection

Key = Annotated[
    str,
    Field(pattern=r"^[A-Za-z0-9_-]{1,128}$"),
]


class Proposal(TicketCreate):
    proposal_id: UUID


def owner(token: str) -> str:
    if token not in TOKENS:
        raise HTTPException(401, "Invalid token")

    return TOKENS[token]


def prepare_ticket(
    token: str,
    conversation_id: str,
    body: TicketCreate,
) -> Proposal:
    proposal = Proposal(
        proposal_id=uuid4(),
        **body.model_dump(),
    )

    params = {
        **proposal.model_dump(),
        "user_id": owner(token),
        "conversation_id": conversation_id,
    }

    with get_connection() as conn:
        conn.execute(
            """
            UPDATE agent.ticket_proposals
            SET status = 'superseded'
            WHERE user_id = %(user_id)s
              AND conversation_id = %(conversation_id)s
              AND status = 'pending'
            """,
            params,
        )

        conn.execute(
            """
            INSERT INTO agent.ticket_proposals (
                proposal_id, user_id, conversation_id,
                service_id, subject, description, priority
            ) VALUES (
                %(proposal_id)s, %(user_id)s, %(conversation_id)s,
                %(service_id)s, %(subject)s, %(description)s, %(priority)s
            )
            """,
            params,
        )

    return proposal


@validate_call
def confirm_proposal(
    token: str,
    conversation_id: str,
    proposal_id: UUID,
    key: Key,
) -> str:
    user_id = owner(token)

    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT *
            FROM agent.ticket_proposals
            WHERE proposal_id = %s
              AND user_id = %s
              AND conversation_id = %s
            FOR UPDATE
            """,
            (proposal_id, user_id, conversation_id),
        ).fetchone()

        if row is None:
            raise HTTPException(404, "Proposal not found")

        if row["status"] == "superseded":
            raise HTTPException(409, "Proposal superseded")

        if row["idempotency_key"] not in (None, key):
            raise HTTPException(409, "Different confirmation key")

        if row["status"] == "confirmed":
            return row["ticket_id"]

        if row["status"] == "pending":
            try:
                conn.execute(
                    """
                    UPDATE agent.ticket_proposals
                    SET status = 'processing',
                        idempotency_key = %s
                    WHERE proposal_id = %s
                    """,
                    (key, proposal_id),
                )
            except UniqueViolation as exc:
                raise HTTPException(
                    409,
                    "Key already used",
                ) from exc

    payload = {field: row[field] for field in TicketCreate.model_fields}

    url = domain_url()

    response = httpx.post(
        f"{url}/tickets",
        headers={
            "Authorization": f"Bearer {token}",
            "Idempotency-Key": f"proposal-{proposal_id.hex}",
        },
        json=payload,
        timeout=AGENT["domain_timeout"],
        trust_env=False,
    )

    response.raise_for_status()

    ticket = Ticket.model_validate_json(response.content)

    if ticket.user_id != user_id or any(getattr(ticket, k) != v for k, v in payload.items()):
        raise HTTPException(502, "Inconsistent ticket response")

    with get_connection() as conn:
        conn.execute(
            """
            UPDATE agent.ticket_proposals
            SET status = 'confirmed',
                ticket_id = %s,
                confirmed_at = NOW()
            WHERE proposal_id = %s
              AND status = 'processing'
            """,
            (ticket.ticket_id, proposal_id),
        )

    return ticket.ticket_id


def pending_ticket(
    token: str,
    conversation_id: str,
) -> TicketCreate | None:
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT service_id, subject, description, priority
            FROM agent.ticket_proposals
            WHERE user_id = %s
              AND conversation_id = %s
              AND status = 'pending'
            """,
            (owner(token), conversation_id),
        ).fetchone()

    return TicketCreate.model_validate(row) if row else None


DRAFT_TOOL = pydantic_function_tool(
    TicketCreate,
    name="prepare_ticket",
    description="Составить черновик обращения в поддержку NimbusDesk.",
)


DRAFT_PROMPT = (ROOT / "prompts/draft.txt").read_text(encoding="utf-8").strip()


def ticket_action(question: str) -> str | None:
    text = question.strip().lower()
    if re.match(r"^(измени|исправь|обнови)\s+(текст|черновик|обращение)\b", text):
        return "edit"
    if re.match(r"^(подготовь|создай|составь)\s+(обращение|заявку|тикет)\b", text):
        return "draft"
    return None


async def draft_from_message(
    llm,
    token: str,
    conversation_id: str,
    question: str,
    edit: bool,
) -> str:
    messages = [{"role": "system", "content": DRAFT_PROMPT}]

    if edit:
        previous = await asyncio.to_thread(
            pending_ticket,
            token,
            conversation_id,
        )

        if previous is None:
            return "В этом диалоге нет черновика для изменения."

        messages.append(
            {
                "role": "assistant",
                "content": previous.model_dump_json(),
            }
        )

    messages.append(
        {
            "role": "user",
            "content": question,
        }
    )

    response = await llm.chat.completions.create(
        model=AGENT["model"],
        messages=messages,
        tools=[DRAFT_TOOL],
        tool_choice={
            "type": "function",
            "function": {"name": "prepare_ticket"},
        },
        parallel_tool_calls=False,
        temperature=AGENT["temperature"],
        max_tokens=AGENT["draft_max_tokens"],
    )

    choice = response.choices[0]
    calls = choice.message.tool_calls or []

    if (
        choice.finish_reason not in ("stop", "tool_calls")
        or len(calls) != 1
        or calls[0].function.name != "prepare_ticket"
    ):
        return "Не удалось сформировать черновик."

    try:
        body = TicketCreate.model_validate_json(calls[0].function.arguments)
    except ValidationError:
        return "Модель вернула некорректный черновик."

    if body.priority == "P1":
        return "Для P1 нужно подтвердить полную недоступность сервиса."

    proposal = await asyncio.to_thread(
        prepare_ticket,
        token,
        conversation_id,
        body,
    )

    return "Черновик сохранён. Обращение ещё не отправлено.\n" + proposal.model_dump_json(indent=2)
