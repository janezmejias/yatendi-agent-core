-- Conversations live in the database, not in a process: any instance can serve
-- any turn, and a restart loses nothing.

CREATE TABLE conversations (
    id               uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id        uuid NOT NULL REFERENCES tenants (id),
    agent_id         uuid NOT NULL REFERENCES agents (id),
    account_id       uuid NOT NULL REFERENCES accounts (id),
    created_at       timestamptz NOT NULL DEFAULT now(),
    -- One turn at a time per conversation. A turn takes this lease and gives it
    -- back when it ends. If the process dies the lease expires on its own, and
    -- the holder column lets a turn that came back late find out it lost it.
    lease_holder     text,
    lease_expires_at timestamptz
);

-- A turn is identified by the caller's idempotency key. A retry of a turn that
-- finished gets the stored result back instead of running the tools again.
-- The hash of the message is kept so that the same key with a different
-- message is refused instead of answered with the wrong reply.
CREATE TABLE turns (
    conversation_id uuid NOT NULL REFERENCES conversations (id) ON DELETE CASCADE,
    idempotency_key text NOT NULL,
    tenant_id       uuid NOT NULL REFERENCES tenants (id),
    account_id      uuid NOT NULL REFERENCES accounts (id),
    seq             bigint GENERATED ALWAYS AS IDENTITY,
    request_hash    text NOT NULL,
    status          text NOT NULL DEFAULT 'running' CHECK (status IN ('running', 'completed')),
    result          jsonb,
    started_at      timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (conversation_id, idempotency_key)
);

CREATE TABLE messages (
    id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    conversation_id uuid NOT NULL REFERENCES conversations (id) ON DELETE CASCADE,
    tenant_id       uuid NOT NULL REFERENCES tenants (id),
    account_id      uuid NOT NULL REFERENCES accounts (id),
    turn_seq        bigint NOT NULL,
    role            text NOT NULL CHECK (role IN ('user', 'assistant')),
    content         jsonb NOT NULL,
    created_at      timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX messages_conversation ON messages (conversation_id, id);

GRANT SELECT, INSERT, UPDATE ON conversations TO yatendi_app;
GRANT SELECT, INSERT, UPDATE, DELETE ON turns TO yatendi_app;
GRANT SELECT, INSERT ON messages TO yatendi_app;

-- A conversation belongs to one customer account, like an order does.
ALTER TABLE conversations ENABLE ROW LEVEL SECURITY;
CREATE POLICY account_rows ON conversations
    USING (tenant_id = (SELECT app.tenant_id()) AND account_id = (SELECT app.account_id()));

ALTER TABLE turns ENABLE ROW LEVEL SECURITY;
CREATE POLICY account_rows ON turns
    USING (tenant_id = (SELECT app.tenant_id()) AND account_id = (SELECT app.account_id()));

ALTER TABLE messages ENABLE ROW LEVEL SECURITY;
CREATE POLICY account_rows ON messages
    USING (tenant_id = (SELECT app.tenant_id()) AND account_id = (SELECT app.account_id()));
