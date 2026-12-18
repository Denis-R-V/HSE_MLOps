from uuid import UUID

from pgvector.psycopg import register_vector

from nimbus.agent.proposals import owner
from nimbus.agent.retrieval import CONFIG, get_model
from nimbus.storage.db import get_connection


def remember(token: str, key: str, value: str) -> UUID:
    user_id = owner(token)

    key, value = key.strip(), value.strip()

    if not key or not value:
        raise ValueError("Empty memory key or value")

    vector = get_model().encode(
        f"passage: {key} {value}",
        normalize_embeddings=True,
    )

    with get_connection() as conn:
        register_vector(conn)

        row = conn.execute(
            """
            INSERT INTO agent.user_memory (
                user_id,
                memory_key,
                value,
                embedding
            )
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (user_id, memory_key)
            DO UPDATE SET
                value = EXCLUDED.value,
                embedding = EXCLUDED.embedding,
                revision = EXCLUDED.revision,
                updated_at = NOW()
            RETURNING revision
            """,
            (user_id, key, value, vector),
        ).fetchone()

    return row["revision"]


def forget(token: str, key: str) -> bool:
    user_id = owner(token)

    with get_connection() as conn:
        cur = conn.execute(
            """
            DELETE FROM agent.user_memory
            WHERE user_id = %s
              AND memory_key = %s
            """,
            (user_id, key.strip()),
        )

        return cur.rowcount == 1


def resolve_memory(
    token: str,
    revisions: list[UUID],
) -> list[dict]:
    user_id = owner(token)

    if not revisions:
        return []

    with get_connection() as conn:
        return conn.execute(
            """
            SELECT memory_key, value
            FROM agent.user_memory
            WHERE user_id = %s
              AND revision = ANY(%s::uuid[])
            ORDER BY array_position(%s::uuid[], revision)
            """,
            (user_id, revisions, revisions),
        ).fetchall()


def recall(token: str, query: str) -> list[dict]:
    user_id = owner(token)

    vector = get_model().encode(
        f"query: {query}",
        normalize_embeddings=True,
    )

    with get_connection() as conn:
        register_vector(conn)

        rows = conn.execute(
            """
            SELECT revision
            FROM agent.user_memory
            WHERE user_id = %s
            ORDER BY embedding <=> %s, memory_key
            LIMIT %s
            """,
            (user_id, vector, CONFIG["top_k"]),
        ).fetchall()

    return resolve_memory(
        token,
        [row["revision"] for row in rows],
    )