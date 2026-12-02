-- The truth: what the business sells, who buys it, and what they bought.
--
-- Transactional tables. Nothing here is derived and nothing here is searched by
-- similarity. The search index (0003) is built from these rows and can be
-- dropped and rebuilt; these cannot.
--
-- Every table carries tenant_id, even where a join could reach it, so that each
-- row-level security policy is a comparison on the row itself and never a join.

CREATE TABLE tenants (
    id   uuid PRIMARY KEY,
    slug text NOT NULL UNIQUE,
    name text NOT NULL
);

CREATE TABLE agents (
    id           uuid PRIMARY KEY,
    tenant_id    uuid NOT NULL REFERENCES tenants (id),
    name         text NOT NULL,
    instructions text NOT NULL
);

CREATE TABLE accounts (
    id             uuid PRIMARY KEY,
    tenant_id      uuid NOT NULL REFERENCES tenants (id),
    account_number text NOT NULL,
    name           text NOT NULL,
    city           text NOT NULL,
    state          text NOT NULL,
    postal_code    text NOT NULL,
    payment_terms  text NOT NULL,
    UNIQUE (tenant_id, account_number)
);

-- catalog ---------------------------------------------------------------------

CREATE TABLE products (
    id                   uuid PRIMARY KEY,
    tenant_id            uuid NOT NULL REFERENCES tenants (id),
    item_number          text NOT NULL,
    name                 text NOT NULL,
    category             text NOT NULL,
    description          text NOT NULL,
    attributes           jsonb NOT NULL DEFAULT '{}',
    ordering_rules       text NOT NULL DEFAULT '',
    min_order_cases      int NOT NULL CHECK (min_order_cases > 0),
    order_multiple_cases int NOT NULL DEFAULT 1 CHECK (order_multiple_cases > 0),
    lead_time_days       int NOT NULL CHECK (lead_time_days >= 0),
    units_per_case       int NOT NULL CHECK (units_per_case > 0),
    case_weight_lb       numeric(8, 2) NOT NULL,
    case_length_in       numeric(6, 2) NOT NULL,
    case_width_in        numeric(6, 2) NOT NULL,
    case_height_in       numeric(6, 2) NOT NULL,
    active               boolean NOT NULL DEFAULT true,
    UNIQUE (tenant_id, item_number)
);
CREATE INDEX products_category ON products (tenant_id, category);

CREATE TABLE variants (
    id          uuid PRIMARY KEY,
    tenant_id   uuid NOT NULL REFERENCES tenants (id),
    product_id  uuid NOT NULL REFERENCES products (id) ON DELETE CASCADE,
    sku         text NOT NULL,
    color       text,
    size        text,
    stock_cases int NOT NULL CHECK (stock_cases >= 0),
    restock_on  date,
    UNIQUE (tenant_id, sku)
);
CREATE INDEX variants_product ON variants (product_id);

CREATE TABLE price_breaks (
    tenant_id  uuid NOT NULL REFERENCES tenants (id),
    product_id uuid NOT NULL REFERENCES products (id) ON DELETE CASCADE,
    min_cases  int NOT NULL CHECK (min_cases > 0),
    case_price numeric(10, 2) NOT NULL CHECK (case_price > 0),
    PRIMARY KEY (product_id, min_cases)
);

-- The rate card: destination ZIP prefix -> zone and what that zone costs.
CREATE TABLE shipping_rates (
    tenant_id         uuid NOT NULL REFERENCES tenants (id),
    postal_prefix     text NOT NULL,
    zone              int NOT NULL,
    rate_per_lb       numeric(8, 4) NOT NULL,
    minimum_charge    numeric(8, 2) NOT NULL,
    handling_per_case numeric(8, 2) NOT NULL,
    transit_days      int NOT NULL,
    PRIMARY KEY (tenant_id, postal_prefix)
);

-- accounts' orders and invoices -------------------------------------------------

CREATE SEQUENCE order_numbers START 200000;

CREATE TABLE orders (
    id               uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id        uuid NOT NULL REFERENCES tenants (id),
    account_id       uuid NOT NULL REFERENCES accounts (id),
    order_number     text NOT NULL DEFAULT 'SO-' || nextval('order_numbers'),
    status           text NOT NULL
                     CHECK (status IN ('draft', 'confirmed', 'shipped', 'delivered', 'cancelled')),
    placed_at        timestamptz NOT NULL DEFAULT now(),
    promised_ship_on date,
    shipped_on       date,
    delivered_on     date,
    carrier          text,
    tracking_number  text,
    subtotal         numeric(12, 2) NOT NULL,
    shipping_cost    numeric(12, 2) NOT NULL DEFAULT 0,
    total            numeric(12, 2) NOT NULL,
    -- Set on orders created through a tool. A retry with the same key finds the
    -- order it already created; request_hash tells a retry from a key reused
    -- for a different order.
    idempotency_key  text,
    request_hash     text,
    UNIQUE (tenant_id, order_number),
    UNIQUE (account_id, idempotency_key)
);
CREATE INDEX orders_account ON orders (account_id, placed_at DESC);

CREATE TABLE order_lines (
    order_id     uuid NOT NULL REFERENCES orders (id) ON DELETE CASCADE,
    tenant_id    uuid NOT NULL REFERENCES tenants (id),
    account_id   uuid NOT NULL REFERENCES accounts (id),
    line_no      int NOT NULL,
    sku          text NOT NULL,
    item_number  text NOT NULL,
    product_name text NOT NULL,
    cases        int NOT NULL CHECK (cases > 0),
    case_price   numeric(10, 2) NOT NULL,
    line_total   numeric(12, 2) NOT NULL,
    PRIMARY KEY (order_id, line_no)
);

CREATE TABLE invoices (
    id             uuid PRIMARY KEY,
    tenant_id      uuid NOT NULL REFERENCES tenants (id),
    account_id     uuid NOT NULL REFERENCES accounts (id),
    order_id       uuid NOT NULL REFERENCES orders (id),
    invoice_number text NOT NULL,
    issued_on      date NOT NULL,
    due_on         date NOT NULL,
    amount         numeric(12, 2) NOT NULL,
    amount_paid    numeric(12, 2) NOT NULL DEFAULT 0,
    UNIQUE (tenant_id, invoice_number)
);
CREATE INDEX invoices_account ON invoices (account_id, due_on);

-- credentials -------------------------------------------------------------------

-- A key is issued for one agent of one tenant, optionally bound to one account.
-- Only the SHA-256 of the secret is stored.
CREATE TABLE api_keys (
    key_id      text PRIMARY KEY,
    tenant_id   uuid NOT NULL REFERENCES tenants (id),
    agent_id    uuid NOT NULL REFERENCES agents (id),
    account_id  uuid REFERENCES accounts (id),
    kind        text NOT NULL CHECK (kind IN ('api_key', 'agent')),
    label       text NOT NULL,
    secret_hash bytea NOT NULL,
    scopes      text[] NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now(),
    revoked_at  timestamptz
);

-- The application role has no privilege on api_keys at all. It can look up one
-- key by its id through this function and nothing else: it cannot list keys,
-- and it cannot read a revoked one.
CREATE FUNCTION app.resolve_api_key(p_key_id text)
    RETURNS TABLE (tenant_id uuid, agent_id uuid, account_id uuid, kind text,
                   secret_hash bytea, scopes text[])
    LANGUAGE sql STABLE SECURITY DEFINER
    SET search_path = pg_catalog
    AS $$
        SELECT k.tenant_id, k.agent_id, k.account_id, k.kind, k.secret_hash, k.scopes
        FROM public.api_keys k
        WHERE k.key_id = p_key_id AND k.revoked_at IS NULL
    $$;
REVOKE ALL ON FUNCTION app.resolve_api_key(text) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION app.resolve_api_key(text) TO yatendi_app;

-- audit -------------------------------------------------------------------------

CREATE TABLE audit_log (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    at          timestamptz NOT NULL DEFAULT now(),
    tenant_id   uuid NOT NULL REFERENCES tenants (id),
    account_id  uuid,
    actor_kind  text NOT NULL,
    subject     text NOT NULL,
    tool        text NOT NULL,
    arguments   jsonb NOT NULL,
    outcome     text NOT NULL CHECK (outcome IN ('ok', 'denied', 'invalid', 'failed', 'error')),
    detail      text,
    duration_ms int NOT NULL
);
CREATE INDEX audit_log_tenant_at ON audit_log (tenant_id, at DESC);

-- privileges --------------------------------------------------------------------
--
-- The application reads the catalog and cannot change it. It creates orders and
-- cannot edit or delete them. It appends to the audit log and can neither read
-- it back nor rewrite it: "append-only" is a missing GRANT, not a convention.

GRANT SELECT ON tenants, agents, accounts, products, variants, price_breaks,
                shipping_rates, invoices TO yatendi_app;
GRANT SELECT, INSERT ON orders, order_lines TO yatendi_app;
GRANT USAGE ON SEQUENCE order_numbers TO yatendi_app;
GRANT INSERT ON audit_log TO yatendi_app;

-- row-level security ------------------------------------------------------------
--
-- The application's own queries filter by tenant and account. These policies
-- are what makes a query that forgets to filter return nothing instead of
-- another customer's rows.
--
-- `(SELECT app.tenant_id())` is written as a subquery so the planner evaluates
-- it once per statement, not once per row.
--
-- A policy with only USING also applies to INSERT: a row the caller could not
-- see is a row the caller cannot write.

ALTER TABLE tenants ENABLE ROW LEVEL SECURITY;
CREATE POLICY own_tenant ON tenants
    USING (id = (SELECT app.tenant_id()));

ALTER TABLE agents ENABLE ROW LEVEL SECURITY;
CREATE POLICY tenant_rows ON agents
    USING (tenant_id = (SELECT app.tenant_id()));

ALTER TABLE products ENABLE ROW LEVEL SECURITY;
CREATE POLICY tenant_rows ON products
    USING (tenant_id = (SELECT app.tenant_id()));

ALTER TABLE variants ENABLE ROW LEVEL SECURITY;
CREATE POLICY tenant_rows ON variants
    USING (tenant_id = (SELECT app.tenant_id()));

ALTER TABLE price_breaks ENABLE ROW LEVEL SECURITY;
CREATE POLICY tenant_rows ON price_breaks
    USING (tenant_id = (SELECT app.tenant_id()));

ALTER TABLE shipping_rates ENABLE ROW LEVEL SECURITY;
CREATE POLICY tenant_rows ON shipping_rates
    USING (tenant_id = (SELECT app.tenant_id()));

ALTER TABLE audit_log ENABLE ROW LEVEL SECURITY;
CREATE POLICY tenant_rows ON audit_log
    USING (tenant_id = (SELECT app.tenant_id()));

-- Account data needs both: the right business and the right customer. A caller
-- with no account (app.account_id() is NULL) matches no row.

ALTER TABLE accounts ENABLE ROW LEVEL SECURITY;
CREATE POLICY own_account ON accounts
    USING (tenant_id = (SELECT app.tenant_id()) AND id = (SELECT app.account_id()));

ALTER TABLE orders ENABLE ROW LEVEL SECURITY;
CREATE POLICY account_rows ON orders
    USING (tenant_id = (SELECT app.tenant_id()) AND account_id = (SELECT app.account_id()));

ALTER TABLE order_lines ENABLE ROW LEVEL SECURITY;
CREATE POLICY account_rows ON order_lines
    USING (tenant_id = (SELECT app.tenant_id()) AND account_id = (SELECT app.account_id()));

ALTER TABLE invoices ENABLE ROW LEVEL SECURITY;
CREATE POLICY account_rows ON invoices
    USING (tenant_id = (SELECT app.tenant_id()) AND account_id = (SELECT app.account_id()));

ALTER TABLE api_keys ENABLE ROW LEVEL SECURITY;  -- no policy and no grant: closed twice
