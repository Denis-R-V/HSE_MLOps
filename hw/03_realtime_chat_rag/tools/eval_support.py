"""Test infrastructure: isolated PostgreSQL and a real loopback Domain API."""
import os
import socket
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import patch
from uuid import uuid4

import httpx
import uvicorn
from psycopg import sql

from nimbus.api.domain import app
from nimbus.seed import seed_domain
from nimbus.storage.db import get_connection

ROOT = Path(__file__).resolve().parents[1]


def reset(db):
    # Only the random database created by sandbox() may be reset.
    if db != _owned or not db.startswith("nimbus_eval_"):
        raise RuntimeError("Not an isolated evaluation database")
    with get_connection() as conn:
        if conn.info.dbname != db:
            raise RuntimeError("Unexpected database")
        conn.execute("""
            TRUNCATE agent.chat_requests, agent.ticket_proposals, agent.user_memory,
                     domain.tickets, domain.service_statuses, domain.identities, domain.accounts
        """)
    seed_domain()


_owned = None


@contextmanager
def sandbox():
    global _owned
    name = "nimbus_eval_" + uuid4().hex
    with get_connection() as admin:
        admin.autocommit = True
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
        _owned = name
        print("Temporary database", name, flush=True)
        try:
            with patch.dict(os.environ, POSTGRES_DB=name):
                with get_connection() as c:
                    if c.info.dbname != name:
                        raise RuntimeError("Database mismatch")
                    c.execute((ROOT / "nimbus/storage/schema.sql").read_text(encoding="utf-8-sig"))
                yield name
        finally:
            _owned = None
            admin.execute(sql.SQL("DROP DATABASE {}").format(sql.Identifier(name)))


@contextmanager
def domain_server():
    # Bind first to avoid racing with another process for the port.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(app, log_level="error", access_log=False))
        thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            until = time.monotonic() + 30
            while not server.started:
                if not thread.is_alive() or time.monotonic() > until:
                    raise RuntimeError("Isolated Domain API failed to start")
                time.sleep(0.05)
            httpx.get(url + "/health", trust_env=False, timeout=5).raise_for_status()
            with patch.dict(os.environ, DOMAIN_URL=url):
                yield url
        finally:
            server.should_exit = True
            thread.join(10)


@contextmanager
def lost_reply(domain, codes):
    """Drop the first 201 after the actual HTTP service has committed the write."""
    class Proxy(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/tickets":
                self.send_error(404)
                return
            r = httpx.post(
                domain + "/tickets", trust_env=False, timeout=8,
                content=self.rfile.read(int(self.headers["Content-Length"])),
                headers={k: self.headers[k] for k in
                         ["Authorization", "Idempotency-Key", "Content-Type"]},
            )
            codes.append(r.status_code)
            if codes == [201]:
                self.close_connection = True
                return
            self.send_response(r.status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(r.content)))
            self.end_headers()
            self.wfile.write(r.content)

    with HTTPServer(("127.0.0.1", 0), Proxy) as proxy:
        thread = Thread(target=proxy.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        try:
            with patch.dict(os.environ, DOMAIN_URL=f"http://127.0.0.1:{proxy.server_port}"):
                yield
        finally:
            proxy.shutdown()
            thread.join()
