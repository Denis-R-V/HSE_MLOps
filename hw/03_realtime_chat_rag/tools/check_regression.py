import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
from fastapi import HTTPException

from nimbus.agent import memory, retrieval
from nimbus.agent.engine import file_limit_answer, search_context
from nimbus.agent.proposals import confirm_proposal, prepare_ticket
from nimbus.api.schemas import TicketCreate
from nimbus.seed import seed_domain
from nimbus.storage.db import get_connection
from tools.check_lost_response import snapshot
from tools.eval_support import domain_server, lost_reply, reset, sandbox


ALICE = os.environ["TOKEN_ALICE"]
BORIS = os.environ["TOKEN_BORIS"]


def count_tickets():
    with get_connection() as conn:
        return conn.execute(
            "SELECT count(*) AS n FROM domain.tickets"
        ).fetchone()["n"]


def check_access(url):
    with httpx.Client(
        base_url=url,
        trust_env=False,
    ) as client:

        assert client.get("/account").status_code == 401

        client.headers["Authorization"] = f"Bearer {ALICE}"

        assert client.get("/tickets/T100").status_code == 200

        for tid in ("T101", "T200"):
            assert client.get(f"/tickets/{tid}").status_code == 404

        client.headers["Authorization"] = f"Bearer {BORIS}"

        assert client.get("/tickets/T200").status_code == 200

    print("PASS access")


def check_memory():
    old = memory.remember(ALICE, "client_os", "Linux")

    other = memory.remember(BORIS, "client_os", "Windows")

    new = memory.remember(ALICE, "client_os", "macOS")

    assert old != new

    assert memory.resolve_memory(
        ALICE,
        [old, other, new],
    ) == [
        {
            "memory_key": "client_os",
            "value": "macOS",
        }
    ]

    assert memory.forget(ALICE, "client_os")

    assert memory.resolve_memory(ALICE, [new]) == []

    assert memory.recall(
        ALICE,
        "Какая у меня ОС?",
    ) == []

    assert memory.recall(
        BORIS,
        "Какая у меня ОС?",
    )[0]["value"] == "Windows"

    print("PASS memory")


def check_tickets(url):
    n = count_tickets()

    body = TicketCreate(
        service_id="upload",
        subject="Загрузка",
        description="Медленно",
        priority="P2",
    )

    old = prepare_ticket(
        ALICE,
        "test",
        body,
    ).proposal_id

    body.description = "Медленно загружается report.csv"

    pid = prepare_ticket(
        ALICE,
        "test",
        body,
    ).proposal_id

    for token, cid, proposal, code in [
        (ALICE, "test", old, 409),
        (BORIS, "test", pid, 404),
        (ALICE, "other", pid, 404),
    ]:
        try:
            confirm_proposal(
                token,
                cid,
                proposal,
                "check-1",
            )

        except HTTPException as exc:
            assert exc.status_code == code

        else:
            raise AssertionError("Unexpected confirmation")

    assert count_tickets() == n

    print("PASS confirmation")

    codes = []

    args = (ALICE, "test", pid, "check-1")

    with lost_reply(url, codes):
        try:
            confirm_proposal(*args)

        except (httpx.RemoteProtocolError, httpx.ReadError):
            assert codes == [201]

        else:
            raise AssertionError("Expected lost response")

        first = snapshot(pid)

        assert first["status"] == "processing"
        assert first["agent_id"] is None

        tid = confirm_proposal(*args)

        assert codes == [201, 200]

    final = snapshot(pid)

    assert final["status"] == "confirmed"

    assert (
        first["domain_id"]
        == tid
        == final["agent_id"]
        == final["domain_id"]
    )

    assert confirm_proposal(*args) == tid

    # Повторная загрузка исходных данных
    seed_domain()

    assert count_tickets() == n + 1
    assert snapshot(pid)["domain_id"] == tid

    print("PASS lost_response_and_reseed")


def check_update():
    q = "Можно загрузить файл 1200 МиБ на Team?"

    corpus = retrieval.ROOT / "data/knowledge.jsonl"

    docs = [
        json.loads(s)
        for s in corpus.read_text(
            encoding="utf-8"
        ).splitlines()
        if s.strip()
    ]

    current = next(
        d for d in docs
        if d["document_id"] == "upload_limits"
        and d["status"] == "current"
    )

    def verify(version, verdict):
        n = retrieval.index_knowledge()

        with get_connection() as conn:
            count = conn.execute(
                """
                SELECT count(*) AS n
                FROM agent.knowledge_chunks
                """
            ).fetchone()["n"]

            assert count == n

            versions = conn.execute(
                """
                SELECT DISTINCT version
                FROM agent.knowledge_chunks
                WHERE document_id = 'upload_limits'
                """
            ).fetchall()

        assert versions == [{"version": version}], versions

        found = search_context(
            retrieval.search_knowledge(q)
        )

        answer = file_limit_answer(
            q,
            found["documents"],
            "Team",
        )

        print(answer)

        assert answer is not None
        assert verdict in answer
        assert f"[upload_limits v{version}]" in answer

    # Исходное правило
    verify(2, "превышает")

    # Создаём новую версию документа
    new = dict(
        current,
        version=3,
        text=current["text"].replace(
            "1024 МиБ",
            "2048 МиБ",
            1,
        ),
    )

    current["status"] = "obsolete"

    # Изменённый корпус хранится во временной директории
    with TemporaryDirectory() as tmp, patch.object(
        retrieval,
        "ROOT",
        Path(tmp),
    ):
        path = Path(tmp) / "data/knowledge.jsonl"

        path.parent.mkdir()

        path.write_text(
            "\n".join(
                json.dumps(d)
                for d in docs + [new]
            ),
            encoding="utf-8",
        )

        # Проверяем обновление
        verify(3, "проходит")

        # Проверяем повторную индексацию
        verify(3, "проходит")

    print("PASS knowledge_update_and_reindex")


if __name__ == "__main__":
    os.environ["POSTGRES_HOST"] = "127.0.0.1"

    with sandbox() as db:
        reset(db)

        with domain_server() as url:
            check_access(url)
            check_tickets(url)

        check_memory()
        check_update()

    print("ALL PASS")