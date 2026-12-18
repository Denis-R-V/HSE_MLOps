CREATE EXTENSION IF NOT EXISTS vector;

CREATE SCHEMA IF NOT EXISTS domain;
CREATE SCHEMA IF NOT EXISTS agent;

CREATE TABLE IF NOT EXISTS domain.accounts (
    tenant_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    plan TEXT NOT NULL,
    region TEXT NOT NULL,
    storage_used_gib INTEGER NOT NULL,
    storage_limit_gib INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS domain.identities (
    user_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL REFERENCES domain.accounts(tenant_id),
    role TEXT NOT NULL CHECK (role IN ('user', 'operator')),
    UNIQUE (user_id, tenant_id)
);

CREATE TABLE IF NOT EXISTS domain.service_statuses (
    service_id TEXT NOT NULL,
    region TEXT NOT NULL,
    status TEXT NOT NULL,
    incident_id TEXT,
    description TEXT NOT NULL,
    PRIMARY KEY (service_id, region)
);

CREATE TABLE IF NOT EXISTS domain.tickets (
    ticket_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    service_id TEXT NOT NULL,
    subject TEXT NOT NULL,
    description TEXT NOT NULL,
    priority TEXT NOT NULL,
    status TEXT NOT NULL,
    idempotency_key TEXT,
    FOREIGN KEY (user_id, tenant_id)
        REFERENCES domain.identities(user_id, tenant_id),
    UNIQUE (user_id, idempotency_key)
);

CREATE TABLE IF NOT EXISTS agent.knowledge_chunks (
    document_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    chunk_id INTEGER NOT NULL,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    source_kind TEXT NOT NULL,
    embedding vector(384) NOT NULL,

    PRIMARY KEY (document_id, version, chunk_id)
);

CREATE TABLE IF NOT EXISTS agent.ticket_proposals (
    proposal_id UUID PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES domain.identities(user_id),
    conversation_id TEXT NOT NULL,

    service_id TEXT NOT NULL,
    subject TEXT NOT NULL,
    description TEXT NOT NULL,
    priority TEXT NOT NULL,

    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (
            status IN (
                'pending',
                'superseded',
                'processing',
                'confirmed'
            )
        ),

    idempotency_key TEXT,
    ticket_id TEXT,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    confirmed_at TIMESTAMPTZ,

    UNIQUE (user_id, idempotency_key)
);

CREATE UNIQUE INDEX IF NOT EXISTS one_pending_proposal
ON agent.ticket_proposals (user_id, conversation_id)
WHERE status = 'pending';

CREATE TABLE IF NOT EXISTS agent.user_memory (
    user_id TEXT NOT NULL REFERENCES domain.identities(user_id),
    memory_key TEXT NOT NULL,
    value TEXT NOT NULL,
    revision UUID NOT NULL DEFAULT gen_random_uuid(),
    embedding vector(384) NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    PRIMARY KEY (user_id, memory_key)
);

CREATE TABLE IF NOT EXISTS agent.chat_requests (
    request_id UUID PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES domain.identities(user_id),
    conversation_id TEXT NOT NULL,
    question TEXT NOT NULL,
    answer TEXT,

    status TEXT NOT NULL CHECK (
        status IN (
            'running',
            'completed',
            'failed',
            'cancelled',
            'timeout'
        )
    ),

    replayable BOOLEAN NOT NULL DEFAULT FALSE,

    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    finished_at TIMESTAMPTZ,

    CHECK ((status = 'completed') = (answer IS NOT NULL))
);

CREATE INDEX IF NOT EXISTS chat_history_idx
ON agent.chat_requests (user_id, conversation_id, started_at DESC);