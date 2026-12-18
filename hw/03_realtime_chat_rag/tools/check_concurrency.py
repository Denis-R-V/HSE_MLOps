import json
import time
from uuid import uuid4

import httpx
from dotenv import dotenv_values

from nimbus.storage.db import get_connection


def events(response):
    kind = None

    for line in response.iter_lines():
        if line.startswith("event:"):
            kind = line[6:].strip()

        elif line.startswith("data:"):
            yield kind, json.loads(line[5:])


def get_state(request_id):
    with get_connection() as conn:
        return conn.execute(
            """
            SELECT status, answer, started_at, finished_at
            FROM agent.chat_requests
            WHERE request_id = %s
            """,
            (request_id,),
        ).fetchone()


def main():
    token = dotenv_values(".env")["TOKEN_ALICE"]

    cid = f"concurrency-{uuid4().hex}"

    first = {
        "conversation_id": cid,
        "question": "Проверка отмены",
    }

    second = {
        "conversation_id": cid,
        "question": "Привет!",
    }

    other = {
        "conversation_id": cid + "-other",
        "question": "Привет!",
    }

    with httpx.Client(
        base_url="http://127.0.0.1:8003",
        headers={"Authorization": f"Bearer {token}"},
        timeout=120,
        trust_env=False,
    ) as client:

        with client.stream("POST", "/chat", json=first) as r1:
            r1.raise_for_status()

            stream1 = events(r1)
            kind, data = next(stream1)

            assert kind == "start"

            rid1 = data["request_id"]
            print("First request:", rid1)

            # Второй запрос в тот же диалог
            r2 = client.post("/chat", json=second)

            print("Same conversation:", r2.status_code)

            assert r2.status_code == 409
            print("PASS same_conversation_conflict")

            # Запрос в другой диалог
            with client.stream("POST", "/chat", json=other) as r3:
                r3.raise_for_status()

                stream3 = events(r3)
                kind, data = next(stream3)

                assert kind == "start"

                rid3 = data["request_id"]

                print("Other conversation:", rid3)

                assert get_state(rid1)["status"] == "running"

                print("PASS parallel_conversations")

                # Дожидаемся начала генерации
                for kind, data in stream1:
                    if kind == "error":
                        raise RuntimeError(data)

                    if kind == "delta" and data["text"].strip():
                        print("First delta:", data["text"])
                        break
                else:
                    raise RuntimeError("No text received")

                # Имитируем отключение пользователя
                r1.close()

                print("First connection closed")

                # Другой диалог должен завершиться успешно
                for kind, data in stream3:
                    if kind == "error":
                        raise RuntimeError(data)

                    if kind == "done":
                        print("Other conversation completed")
                        break
                else:
                    raise RuntimeError("Missing done event")

        # Даем серверу время обработать отключение
        for _ in range(50):
            state = get_state(rid1)

            if state["status"] != "running":
                break

            time.sleep(0.1)

        print("Cancelled request:", state)

        assert state["status"] == "cancelled"
        assert state["answer"] is None

        print("PASS cancellation")

        assert get_state(rid3)["status"] == "completed"

        # Проверяем освобождение блокировки
        response = client.post("/chat", json=second)

        assert response.status_code == 200
        assert "event: done" in response.text

        print("PASS lock_released")


def make_test_app():
    import asyncio

    from nimbus.api import chat

    async def controlled_ask(
        llm,
        domain,
        question,
        token,
        turn,
        emit,
    ):
        if question == "Проверка отмены":
            await emit("delta", text="Начало ответа")

            await asyncio.sleep(30)

            raise TimeoutError(
                "Клиент не закрыл поток за 30 секунд"
            )

        return "Готово"

    chat.ask = controlled_ask

    return chat.app


if __name__ == "__main__":
    main()
