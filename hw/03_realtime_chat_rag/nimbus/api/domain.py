from typing import Annotated, Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, HTTPException, Response

from nimbus.api.auth import get_current_user
from nimbus.api.schemas import Account, ServiceStatus, Ticket, TicketCreate
from nimbus.storage.db import get_connection


app = FastAPI(title="NimbusDesk API")

CurrentUser = Annotated[str, Depends(get_current_user)]


@app.get("/health")
def health():
    with get_connection() as conn:
        conn.execute("SELECT 1")

    return {"status": "ok"}


@app.get("/account", response_model=Account)
def get_account(user_id: CurrentUser):
    with get_connection() as conn:
        account = conn.execute(
            """
            SELECT a.*
            FROM domain.accounts AS a
            JOIN domain.identities AS i
                ON a.tenant_id = i.tenant_id
            WHERE i.user_id = %s
            """,
            (user_id,),
        ).fetchone()

    if account is None:
        raise HTTPException(status_code=404, detail="Account not found")

    return account


@app.get("/status/{service_id}", response_model=ServiceStatus)
def get_service_status(
    service_id: Literal["upload", "auth", "search"],
    user_id: CurrentUser,
):
    with get_connection() as conn:
        status = conn.execute(
            """
            SELECT s.*
            FROM domain.service_statuses AS s
            JOIN domain.accounts AS a
                ON a.region = s.region
            JOIN domain.identities AS i
                ON i.tenant_id = a.tenant_id
            WHERE i.user_id = %s
              AND s.service_id = %s
            """,
            (user_id, service_id),
        ).fetchone()

    if status is None:
        raise HTTPException(status_code=404, detail="Service not found")

    return status


@app.get("/tickets/{ticket_id}", response_model=Ticket)
def get_ticket(ticket_id: str, user_id: CurrentUser):
    with get_connection() as conn:
        ticket = conn.execute(
            """
            SELECT
                ticket_id, user_id, tenant_id, service_id,
                subject, description, priority, status
            FROM domain.tickets
            WHERE ticket_id = %s
              AND user_id = %s
            """,
            (ticket_id, user_id),
        ).fetchone()

    if ticket is None:
        raise HTTPException(status_code=404, detail="Ticket not found")

    return ticket


@app.post("/tickets", response_model=Ticket)
def create_ticket(
    body: TicketCreate,
    user_id: CurrentUser,
    response: Response,
    idempotency_key: Annotated[
        str, Header(alias="Idempotency-Key", pattern=r"^[A-Za-z0-9_-]{1,128}$")
    ],
):
    payload = body.model_dump()

    params = {
        **payload,
        "ticket_id": f"T{uuid4().hex}",
        "user_id": user_id,
        "key": idempotency_key,
    }

    with get_connection() as conn:
        ticket = conn.execute(
            """
            INSERT INTO domain.tickets (
                ticket_id, user_id, tenant_id, service_id,
                subject, description, priority, status, idempotency_key
            )
            SELECT %(ticket_id)s, i.user_id, i.tenant_id, %(service_id)s,
                   %(subject)s, %(description)s, %(priority)s, 'open', %(key)s
            FROM domain.identities i
            JOIN domain.accounts a ON a.tenant_id = i.tenant_id
            LEFT JOIN domain.service_statuses s
              ON s.region = a.region AND s.service_id = %(service_id)s
            WHERE i.user_id = %(user_id)s
              AND (%(priority)s <> 'P1' OR s.status = 'outage')
            ON CONFLICT (user_id, idempotency_key) DO NOTHING
            RETURNING *
            """,
            params,
        ).fetchone()

        if ticket is not None:
            response.status_code = 201
            return ticket

        existing = conn.execute(
            """
            SELECT * FROM domain.tickets
            WHERE user_id = %(user_id)s
              AND idempotency_key = %(key)s
            """,
            params,
        ).fetchone()

        if existing is None:
            raise HTTPException(409, "Ticket creation not allowed")

        if any(existing[k] != v for k, v in payload.items()):
            raise HTTPException(
                409,
                "Idempotency key reused with different data",
            )

        return existing