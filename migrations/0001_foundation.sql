-- Extensions and the two functions every row-level security policy relies on.

CREATE EXTENSION IF NOT EXISTS vector;         -- pgvector: embeddings and HNSW
CREATE EXTENSION IF NOT EXISTS fuzzystrmatch;  -- levenshtein(): mistyped item numbers

CREATE SCHEMA app;

-- Who is asking.
--
-- The application sets both values once per transaction with
-- set_config(name, value, true). The `true` makes them transaction-local, so a
-- pooled connection can never carry one caller's identity into the next
-- caller's transaction.
--
-- NULLIF matters: after a transaction-local value expires, Postgres leaves the
-- setting as an empty string, not NULL. Without NULLIF the cast would raise
-- instead of returning NULL. With it, an unset identity compares as NULL in
-- every policy and the query returns zero rows: the policies fail closed.
CREATE FUNCTION app.tenant_id() RETURNS uuid
    LANGUAGE sql STABLE PARALLEL SAFE
    RETURN NULLIF(current_setting('app.tenant_id', true), '')::uuid;

CREATE FUNCTION app.account_id() RETURNS uuid
    LANGUAGE sql STABLE PARALLEL SAFE
    RETURN NULLIF(current_setting('app.account_id', true), '')::uuid;

GRANT USAGE ON SCHEMA app TO yatendi_app;
GRANT EXECUTE ON FUNCTION app.tenant_id(), app.account_id() TO yatendi_app;
