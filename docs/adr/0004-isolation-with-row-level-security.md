# 4. Isolation by business and by account, enforced twice

Status: accepted

## Context

There are two levels of ownership: the **business** (a tenant) and each of its
customer **accounts**. A customer may see the business's catalog and policies,
and only their own orders, invoices and conversations.

A language model decides which tool to call and with what arguments. Its input
includes text written by customers and documents fetched from the web, so
prompt injection has to be assumed. One barrier is not enough.

## Decision

**1. Identity is created at the edge and never comes from the conversation.**
Each door authenticates in its own way (a signed session token for chat, an
API key for MCP and A2A) and builds a `Principal`: business, agent, account,
scopes, kind of actor. From there inward nobody looks at a credential again.
No tool has an argument that names an account, and tool inputs reject unknown
fields, so "I am account AC-1002" in a message changes nothing.

**2. The registry checks scopes before a tool runs.** A tool the caller may not
use is not offered to the model, is not listed over MCP, and answers like a
tool that does not exist.

**3. The database enforces it again.** The application connects as a role that
owns no table and cannot bypass row-level security. Every transaction sets the
business and the account as transaction-local settings, and every table that
holds a business's or a customer's data has a policy that filters by them:

```sql
CREATE POLICY account_rows ON orders
    USING (tenant_id = (SELECT app.tenant_id()) AND account_id = (SELECT app.account_id()));
```

A query that forgets its `WHERE` returns the caller's rows. A transaction with
no identity returns none: the policies fail closed. Migrations run as a
different role, and the application has no credentials for it.

One table is left out on purpose: the job queue. A worker has to see the jobs
of every business before it knows whose job it is taking. A job row holds ids
and the last error, never content. Once a job is claimed, the worker does the
rest as a `Principal` of that business, under the same policies.

**4. API keys** are stored as a hash next to a visible key id, carry scopes and
can be revoked. The lookup happens before any identity exists, so it goes
through one `SECURITY DEFINER` function that returns a single key by id.

**5. The audit log is append-only by privilege.** The application role has
`INSERT` on it and nothing else.

The filter in the code is the design. The policy in the database is what turns
a forgotten filter into an empty result and not into a leak.

## What proves it

`tests/integration/test_isolation.py` and the end-to-end tests of each door:

- one customer asks for another customer's order, through the tools and through
  chat, MCP and A2A, and does not get it;
- a query with no filter at all returns only the caller's rows;
- with no identity set, every protected table is empty;
- every table has row-level security, read from the catalog, except a short
  list of exceptions with a reason each;
- identity does not outlive its transaction on a pooled connection;
- a row cannot be written into another account;
- the application role cannot switch row security off, alter a policy, or read
  or rewrite the audit log.

## Consequences

- Every transaction pays for two `set_config` calls.
- Every new table needs its policy. The test that reads the catalog fails for
  a table that was added without one.
- The queue is readable across businesses by the application role. Closing it
  would take a `SECURITY DEFINER` claim function, as the API key lookup has.
- Both layers are kept on purpose. The explicit filter keeps queries readable
  and their plans predictable. The policy is the safety net.

## Revisit when

A business needs physical separation (its own schema or database), or a
connection pooler is introduced. Transaction-local settings are compatible
with transaction pooling; session-level ones would not be.
