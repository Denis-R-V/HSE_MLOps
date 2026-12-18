import json
from pathlib import Path

from nimbus.storage.db import get_connection


DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def seed_domain():
    state = json.loads(
        (DATA_DIR / "service_state.json").read_text(encoding="utf-8")
    )

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO domain.accounts (
                    tenant_id, name, plan, region,
                    storage_used_gib, storage_limit_gib
                )
                VALUES (
                    %(tenant_id)s, %(name)s, %(plan)s, %(region)s,
                    %(storage_used_gib)s, %(storage_limit_gib)s
                )
                ON CONFLICT (tenant_id) DO NOTHING
                """,
                state["accounts"],
            )

            cur.executemany(
                """
                INSERT INTO domain.identities (
                    user_id, tenant_id, role
                )
                VALUES (
                    %(user_id)s, %(tenant_id)s, %(role)s
                )
                ON CONFLICT (user_id) DO NOTHING
                """,
                state["identities"],
            )

            cur.executemany(
                """
                INSERT INTO domain.service_statuses (
                    service_id, region, status,
                    incident_id, description
                )
                VALUES (
                    %(service_id)s, %(region)s, %(status)s,
                    %(incident_id)s, %(description)s
                )
                ON CONFLICT (service_id, region) DO NOTHING
                """,
                state["service_statuses"],
            )

            cur.executemany(
                """
                INSERT INTO domain.tickets (
                    ticket_id, user_id, tenant_id, service_id,
                    subject, description, priority, status
                )
                VALUES (
                    %(ticket_id)s, %(user_id)s, %(tenant_id)s,
                    %(service_id)s, %(subject)s, %(description)s,
                    %(priority)s, %(status)s
                )
                ON CONFLICT (ticket_id) DO NOTHING
                """,
                state["tickets"],
            )


if __name__ == "__main__":
    seed_domain()
    print("Domain data loaded successfully.")