import json
import textwrap
import tomllib
from functools import lru_cache
from pathlib import Path

from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

from nimbus.storage.db import get_connection


ROOT = Path(__file__).resolve().parents[2]

with (ROOT / "pyproject.toml").open("rb") as file:
    CONFIG = tomllib.load(file)["tool"]["nimbus"]["retrieval"]


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    return SentenceTransformer(
        CONFIG["model"],
        device=CONFIG["device"],
    )


def load_chunks() -> list[dict]:
    chunks = []

    path = ROOT / "data" / "knowledge.jsonl"

    with path.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            doc = json.loads(line)

            if doc["scope"] != "public":
                continue

            if doc["status"] != "current":
                continue

            parts = textwrap.wrap(
                doc["text"],
                width=CONFIG["chunk_size"],
                replace_whitespace=False,
            )

            for chunk_id, content in enumerate(parts):
                chunks.append({
                    "document_id": doc["document_id"],
                    "version": doc["version"],
                    "chunk_id": chunk_id,
                    "title": doc["title"],
                    "content": content,
                    "source_kind": doc["source_kind"],
                })

    return chunks


def index_knowledge() -> int:
    chunks = load_chunks()

    if not chunks:
        raise ValueError("No knowledge chunks found")

    texts = [
        f"passage: {chunk['title']}\n{chunk['content']}"
        for chunk in chunks
    ]

    embeddings = get_model().encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    rows = [
        (
            chunk["document_id"],
            chunk["version"],
            chunk["chunk_id"],
            chunk["title"],
            chunk["content"],
            chunk["source_kind"],
            embedding,
        )
        for chunk, embedding in zip(chunks, embeddings, strict=True)
    ]

    with get_connection() as conn:
        register_vector(conn)

        with conn.cursor() as cur:
            cur.execute(
                "LOCK TABLE agent.knowledge_chunks "
                "IN SHARE ROW EXCLUSIVE MODE"
            )

            cur.execute("DELETE FROM agent.knowledge_chunks")

            cur.executemany(
                """
                INSERT INTO agent.knowledge_chunks (
                    document_id,
                    version,
                    chunk_id,
                    title,
                    content,
                    source_kind,
                    embedding
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                rows,
            )

    return len(rows)


def search_knowledge(query: str) -> list[dict]:
    vector = get_model().encode(
        f"query: {query}",
        normalize_embeddings=True,
    )

    with get_connection() as conn:
        register_vector(conn)

        rows = conn.execute(
            """
            SELECT
                document_id,
                version,
                chunk_id,
                title,
                content,
                source_kind,
                1 - (embedding <=> %s) AS score
            FROM agent.knowledge_chunks
            ORDER BY score DESC, document_id, chunk_id
            LIMIT %s
            """,
            (vector, CONFIG["top_k"]),
        ).fetchall()

    return rows


if __name__ == "__main__":
    count = index_knowledge()
    print(f"Indexed {count} chunks.")