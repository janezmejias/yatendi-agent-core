-- A budget of tool calls per caller.
--
-- One row per caller: the minute being counted and the calls seen in it. The
-- row is rewritten when the minute changes, so the table never grows past one
-- row per caller.
--
-- UNLOGGED: this is written on every tool call and nothing is lost if a crash
-- empties it. The counts start again, which is what a new minute does anyway.

CREATE UNLOGGED TABLE rate_limits (
    tenant_id    uuid NOT NULL REFERENCES tenants (id),
    subject      text NOT NULL,  -- an API key id, or a signed-in account
    window_start timestamptz NOT NULL,
    calls        integer NOT NULL,
    PRIMARY KEY (tenant_id, subject)
);

GRANT SELECT, INSERT, UPDATE ON rate_limits TO yatendi_app;

ALTER TABLE rate_limits ENABLE ROW LEVEL SECURITY;
CREATE POLICY tenant_rows ON rate_limits
    USING (tenant_id = (SELECT app.tenant_id()));
