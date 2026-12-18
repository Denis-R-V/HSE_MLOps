import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from unittest.mock import patch
from uuid import uuid4

import httpx
from dotenv import dotenv_values

from nimbus.agent.proposals import confirm_proposal, prepare_ticket
from nimbus.api.schemas import TicketCreate
from nimbus.storage.db import get_connection
from nimbus.tracing import Trace


class DropFirstResponse(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/tickets":
            self.send_error(404)
            return

        response = httpx.post(
            "http://127.0.0.1:8002/tickets",
            headers={
                "Authorization": self.headers["Authorization"],
                "Idempotency-Key": self.headers["Idempotency-Key"],
                "Content-Type": "application/json",
            },
            content=self.rfile.read(
                int(self.headers["Content-Length"])
            ),
            trust_env=False,
            timeout=8,
        )

        code = response.status_code
        self.server.codes.append(code)

        print(f"Domain API: {code}")

        # Первый ответ теряется после успешного создания тикета
        if self.server.codes == [201]:
            self.close_connection = True
            return

        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header(
            "Content-Length",
            str(len(response.content)),
        )
        self.end_headers()
        self.wfile.write(response.content)


def snapshot(pid):
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT
                p.status,
                p.ticket_id AS agent_id,
                t.ticket_id AS domain_id
            FROM agent.ticket_proposals p
            JOIN domain.tickets t
                ON t.user_id = p.user_id
               AND t.idempotency_key = %s
            WHERE p.proposal_id = %s
            """,
            (f"proposal-{pid.hex}", pid),
        ).fetchall()

    assert len(rows) == 1, rows

    print(rows[0])

    return rows[0]


def main():
    token = dotenv_values(".env")["TOKEN_ALICE"]
    cid = f"lost-{uuid4().hex}"

    body = TicketCreate(
        service_id="upload",
        subject="Проверка потери ответа",
        description="Медленно загружаются файлы.",
        priority="P2",
    )

    trace = Trace("lost_write_response_once")

    pid = prepare_ticket(token, cid, body).proposal_id

    trace.add(
        "prepared",
        proposal_id=str(pid),
    )

    print(f"proposal_id={pid}")

    args = (token, cid, pid, cid)

    with HTTPServer(
        ("127.0.0.1", 0),
        DropFirstResponse,
    ) as server:

        server.codes = []

        url = f"http://127.0.0.1:{server.server_port}"

        thread = Thread(
            target=server.serve_forever,
            daemon=True,
        )
        thread.start()

        try:
            with patch.dict(os.environ, DOMAIN_URL=url):

                # Первая попытка
                try:
                    confirm_proposal(*args)

                except (
                    httpx.RemoteProtocolError,
                    httpx.ReadError,
                ) as exc:

                    trace.add(
                        "lost_response",
                        error=type(exc).__name__,
                    )

                    print(type(exc).__name__)

                else:
                    raise AssertionError(
                        "Expected a lost response"
                    )

                assert server.codes == [201]

                before = snapshot(pid)

                trace.add(
                    "attempt",
                    number=1,
                    http=server.codes[0],
                    **before,
                )

                assert before["status"] == "processing"
                assert before["agent_id"] is None

                # Повтор с сохранением ключа идемпотентности
                ticket_id = confirm_proposal(*args)

                after = snapshot(pid)

                assert server.codes == [201, 200]
                assert after["status"] == "confirmed"

                assert (
                    after["agent_id"]
                    == after["domain_id"]
                    == ticket_id
                )

                assert ticket_id == before["domain_id"]

                trace.add(
                    "attempt",
                    number=2,
                    http=server.codes[1],
                    **after,
                )

                path = trace.save(pid, "confirmed")

                print(f"Trace: {path}")
                print("PASS lost_write_response_once")

        finally:
            server.shutdown()
            thread.join()


if __name__ == "__main__":
    main()