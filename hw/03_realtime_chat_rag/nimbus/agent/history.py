import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from uuid import UUID, uuid4

from fastapi import HTTPException
from httpx import TimeoutException
from openai import APITimeoutError

from nimbus.agent.proposals import owner
from nimbus.storage.db import get_connection


@dataclass
class Turn:
    request_id: UUID
    history: list[dict]
    answer: str | None = None
    replayable: bool = True


def begin(conn, uid, cid, question):
    locked = conn.execute(
        """
        SELECT pg_try_advisory_lock(
            hashtext(%s),
            hashtext(%s)
        ) AS ok
        """,
        (uid, cid),
    ).fetchone()["ok"]

    if not locked:
        raise HTTPException(409, "Conversation is busy")

    conn.execute(
        """
        UPDATE agent.chat_requests
        SET status = 'failed',
            finished_at = NOW()
        WHERE user_id = %s
          AND conversation_id = %s
          AND status = 'running'
        """,
        (uid, cid),
    )

    rows = conn.execute(
        """
        SELECT question, answer
        FROM agent.chat_requests
        WHERE user_id = %s
          AND conversation_id = %s
          AND status = 'completed'
          AND replayable
        ORDER BY started_at DESC
        LIMIT 4
        """,
        (uid, cid),
    ).fetchall()

    turn = Turn(uuid4(), [])

    for row in reversed(rows):
        turn.history.append({
            "role": "user",
            "content": row["question"],
        })

        turn.history.append({
            "role": "assistant",
            "content": row["answer"],
        })

    conn.execute(
        """
        INSERT INTO agent.chat_requests (
            request_id,
            user_id,
            conversation_id,
            question,
            status
        )
        VALUES (%s, %s, %s, %s, 'running')
        """,
        (turn.request_id, uid, cid, question),
    )

    return turn


@asynccontextmanager
async def chat_turn(token, cid, question):
    uid = owner(token)

    conn = await asyncio.to_thread(get_connection)

    try:
        conn.autocommit = True

        turn = await asyncio.to_thread(
            begin,
            conn,
            uid,
            cid,
            question,
        )

        status = "failed"

        try:
            yield turn

            if not turn.answer or not turn.answer.strip():
                raise RuntimeError("Empty answer")

            status = "completed"

        except asyncio.CancelledError:
            status = "cancelled"
            raise

        except (TimeoutError, TimeoutException, APITimeoutError):
            status = "timeout"
            raise

        finally:
            await asyncio.to_thread(
                conn.execute,
                """
                UPDATE agent.chat_requests
                SET status = %s,
                    answer = %s,
                    replayable = %s,
                    finished_at = NOW()
                WHERE request_id = %s
                  AND status = 'running'
                """,
                (
                    status,
                    turn.answer if status == "completed" else None,
                    turn.replayable,
                    turn.request_id,
                ),
            )

    finally:
        conn.close()