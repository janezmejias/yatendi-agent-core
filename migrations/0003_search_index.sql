-- The search index, and the queue that fills it.
--
-- `chunks` is derived data: it can be emptied and rebuilt from `products` and
-- `sources` at any time. That is why prices and stock are not in it. A chunk is
-- what a product *is*; what it costs and how many are left is read from the
-- transactional tables when the answer is built.

CREATE TABLE sources (
    id           uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id    uuid NOT NULL REFERENCES tenants (id),
    agent_id     uuid NOT NULL REFERENCES agents (id),
    kind         text NOT NULL CHECK (kind IN ('file', 'website', 'text')),
    slug         text NOT NULL,
    title        text NOT NULL,
    uri          text,   -- the URL of a website, the name of an uploaded file
    media_type   text,
    raw          bytea,  -- what was submitted, kept until it is processed
    content      text,   -- the extracted text, once processed
    status       text NOT NULL DEFAULT 'processing'
                 CHECK (status IN ('processing', 'active', 'error')),
    error        text,
    created_at   timestamptz NOT NULL DEFAULT now(),
    UNIQUE (agent_id, slug)
);

CREATE TABLE chunks (
    id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    tenant_id       uuid NOT NULL REFERENCES tenants (id),
    agent_id        uuid NOT NULL REFERENCES agents (id),
    -- A chunk describes a product or is a piece of a knowledge source. Never both.
    product_id      uuid REFERENCES products (id) ON DELETE CASCADE,
    source_id       uuid REFERENCES sources (id) ON DELETE CASCADE,
    ordinal         int NOT NULL DEFAULT 0,
    title           text NOT NULL,
    content         text NOT NULL,
    -- Reindexing skips a chunk whose hash has not changed: no embedding call.
    content_hash    text NOT NULL,
    embedding       vector(384) NOT NULL,
    -- Which model produced the vector. A new model is indexed next to the old
    -- one and queries switch over when it is complete: no downtime, no mixing.
    embedding_model text NOT NULL,
    fts             tsvector GENERATED ALWAYS AS (
                        setweight(to_tsvector('english', title), 'A')
                        || setweight(to_tsvector('english', content), 'B')
                    ) STORED,
    CHECK (num_nonnulls(product_id, source_id) = 1)
);

-- One document per product, not per variant: two hundred near-identical
-- variants would fill the first page of results with duplicates.
CREATE UNIQUE INDEX chunks_one_per_product ON chunks (product_id, embedding_model)
    WHERE product_id IS NOT NULL;
CREATE UNIQUE INDEX chunks_per_source ON chunks (source_id, ordinal, embedding_model)
    WHERE source_id IS NOT NULL;
CREATE INDEX chunks_fts ON chunks USING gin (fts);
CREATE INDEX chunks_embedding ON chunks USING hnsw (embedding vector_cosine_ops);

-- The queue is a table. Workers claim rows with FOR UPDATE SKIP LOCKED, so
-- several can run without stepping on each other, and enqueueing a job commits
-- or rolls back together with the row it is about.
--
-- A job holds ids, never content, and the worker needs to see jobs of every
-- tenant before it knows whose they are: this table has no row-level security.
CREATE TABLE jobs (
    id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    tenant_id  uuid NOT NULL REFERENCES tenants (id),
    agent_id   uuid NOT NULL REFERENCES agents (id),
    kind       text NOT NULL CHECK (kind IN ('ingest_source', 'index_catalog')),
    source_id  uuid REFERENCES sources (id) ON DELETE CASCADE,
    status     text NOT NULL DEFAULT 'queued'
               CHECK (status IN ('queued', 'running', 'done', 'failed')),
    attempts   int NOT NULL DEFAULT 0,
    run_after  timestamptz NOT NULL DEFAULT now(),
    locked_at  timestamptz,
    last_error text
);
CREATE INDEX jobs_claimable ON jobs (id) WHERE status IN ('queued', 'running');

GRANT SELECT, INSERT, UPDATE ON sources TO yatendi_app;
GRANT SELECT, INSERT, UPDATE, DELETE ON chunks TO yatendi_app;
GRANT SELECT, INSERT, UPDATE ON jobs TO yatendi_app;

ALTER TABLE sources ENABLE ROW LEVEL SECURITY;
CREATE POLICY tenant_rows ON sources
    USING (tenant_id = (SELECT app.tenant_id()));

-- The guarantee behind "an agent never retrieves another business's text":
-- whatever the search query looks like, these are the only chunks it can see.
ALTER TABLE chunks ENABLE ROW LEVEL SECURITY;
CREATE POLICY tenant_rows ON chunks
    USING (tenant_id = (SELECT app.tenant_id()));
