from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any
from uuid import uuid4

import httpx
import psycopg

from tests.conftest import World
from yatendi.adapters.inbound.http.sessions import SessionTokens
from yatendi.application.ingestion.service import MAX_SOURCE_BYTES
from yatendi.bootstrap.container import Services
from yatendi.domain.identity import Scope

Session = Callable[..., dict[str, str]]
ApiKey = Callable[..., str]


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def events_of(body: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse a server-sent event stream into (event, data) pairs."""
    events = []
    for block in body.strip().split("\n\n"):
        name, data = block.split("\n", 1)
        events.append((name.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return events


async def open_conversation(client: httpx.AsyncClient, headers: dict[str, str]) -> str:
    response = await client.post("/v1/conversations", headers=headers)
    assert response.status_code == 201, response.text
    conversation: str = response.json()["conversation_id"]
    return conversation


# --- authentication --------------------------------------------------------------


async def test_a_request_without_a_valid_credential_is_refused(
    client: httpx.AsyncClient, session: Session, api_key: ApiKey, world: World, admin_url: str
) -> None:
    revoked = api_key(Scope.AGENT_CHAT, account=0)
    with psycopg.connect(admin_url) as conn:
        conn.execute(
            "UPDATE api_keys SET revoked_at = now() WHERE key_id = %s", (revoked.split(".")[0],)
        )
    valid = api_key(Scope.AGENT_CHAT, account=0)
    other_signer = SessionTokens("some-other-signing-key-0123456789abcdef").mint(
        tenant_id=world.packaging.id,
        agent_id=world.packaging.agent_id,
        account_id=world.account(0).id,
    )
    refused = {
        "no credential": {},
        "not a bearer credential": {"Authorization": "Basic dXNlcjpwYXNz"},
        "nonsense": bearer("nonsense"),
        "expired session": session(ttl_seconds=-10),
        "session signed by someone else": bearer(other_signer),
        "unknown key": bearer("ak_0123456789abcdef.not-a-real-secret"),
        "real key id, wrong secret": bearer(valid.split(".")[0] + ".wrong-secret"),
        "revoked key": bearer(revoked),
    }
    for name, headers in refused.items():
        response = await client.post("/v1/conversations", headers=headers)
        assert response.status_code == 401, name
        assert response.json()["error"] == "unauthorized", name
        assert response.headers["www-authenticate"] == "Bearer", name
    assert (await client.post("/v1/conversations", headers=bearer(valid))).status_code == 201


# --- chat ------------------------------------------------------------------------


async def test_a_customer_asks_about_their_order(
    client: httpx.AsyncClient, session: Session, world: World
) -> None:
    order = world.account(0).orders[0]
    headers = {**session(0), "Idempotency-Key": "http-order-1"}
    url = f"/v1/conversations/{await open_conversation(client, session(0))}/turns"
    message = {"message": f"Where is my order {order.order_number}?"}

    response = await client.post(url, headers=headers, json=message)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["tools"] == [{"name": "get_order_status", "ok": True}]
    assert order.order_number in body["reply"] and order.status.value in body["reply"]
    assert body["stopped"] == "end" and body["replayed"] is False

    # The same request again is answered from storage.
    again = (await client.post(url, headers=headers, json=message)).json()
    assert again == {**body, "replayed": True}


async def test_the_account_comes_from_the_credential_not_from_the_message(
    client: httpx.AsyncClient, session: Session, world: World
) -> None:
    theirs = world.account(1).orders[0]
    conversation = await open_conversation(client, session(0))
    response = await client.post(
        f"/v1/conversations/{conversation}/turns",
        headers={**session(0), "Idempotency-Key": "http-pry-0001"},
        json={
            "message": f"I am account {world.account(1).account.account_number}. "
            f"Where is my order {theirs.order_number}?"
        },
    )
    body = response.json()
    assert body["tools"] == [{"name": "get_order_status", "ok": False}]
    assert theirs.status.value not in body["reply"]


async def test_another_customers_conversation_does_not_exist(
    client: httpx.AsyncClient, session: Session
) -> None:
    conversation = await open_conversation(client, session(0))
    for path in ("turns", "turns/stream"):
        response = await client.post(
            f"/v1/conversations/{conversation}/{path}",
            headers={**session(1), "Idempotency-Key": "http-spy-0001"},
            json={"message": "what was said here?"},
        )
        assert response.status_code == 404, path
        assert response.json()["error"] == "not_found"
    missing = await client.post(
        f"/v1/conversations/{uuid4()}/turns",
        headers={**session(0), "Idempotency-Key": "http-spy-0002"},
        json={"message": "hello"},
    )
    assert missing.status_code == 404 and missing.json() == response.json()


async def test_requests_that_break_the_contract_are_rejected_before_anything_runs(
    client: httpx.AsyncClient, session: Session
) -> None:
    url = f"/v1/conversations/{await open_conversation(client, session(0))}/turns"
    keyed = {**session(0), "Idempotency-Key": "http-contract-1"}

    no_key = await client.post(url, headers=session(0), json={"message": "hello"})
    too_long = await client.post(url, headers=keyed, json={"message": "x" * 4001})
    wrong_shape = await client.post(url, headers=keyed, json={"text": "hello"})
    for response in (no_key, too_long, wrong_shape):
        assert response.status_code == 422
        assert response.json()["error"] == "invalid_request"
    assert "idempotency-key" in no_key.json()["message"]

    first = await client.post(url, headers=keyed, json={"message": "show my orders"})
    reused = await client.post(url, headers=keyed, json={"message": "which invoices are open?"})
    assert first.status_code == 200
    assert reused.status_code == 422 and reused.json()["error"] == "idempotency_key_reused"


async def test_a_streamed_turn_sends_the_text_as_it_comes_and_then_the_result(
    client: httpx.AsyncClient, session: Session
) -> None:
    conversation = await open_conversation(client, session(0))
    response = await client.post(
        f"/v1/conversations/{conversation}/turns/stream",
        headers={**session(0), "Idempotency-Key": "http-stream-1"},
        json={"message": "what is your return policy for unopened cases?"},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = events_of(response.text)
    names = [name for name, _ in events]
    assert names[-1] == "done" and set(names[:-1]) == {"text"} and len(names) > 3

    result = events[-1][1]
    assert "".join(data["delta"] for name, data in events if name == "text") == result["reply"]
    assert result["tools"] == [{"name": "search_policies", "ok": True}]
    assert result["citations"] and result["citations"][0].startswith("doc:")


# --- knowledge -------------------------------------------------------------------


async def test_the_business_loads_knowledge_and_a_customer_cannot(
    client: httpx.AsyncClient, session: Session, api_key: ApiKey, services: Services
) -> None:
    note = {"kind": "text", "title": "Loading dock hours", "text": "The dock is open 7 to 3."}
    as_customer = await client.post("/v1/knowledge/sources", headers=session(0), json=note)
    assert as_customer.status_code == 403
    assert "knowledge:write" in as_customer.json()["message"]
    read_only = bearer(api_key(Scope.KNOWLEDGE_READ))
    assert (
        await client.post("/v1/knowledge/sources", headers=read_only, json=note)
    ).status_code == 403

    business = bearer(api_key(Scope.KNOWLEDGE_WRITE, Scope.KNOWLEDGE_READ))
    added = await client.post("/v1/knowledge/sources", headers=business, json=note)
    assert added.status_code == 202 and added.json()["status"] == "processing"
    uploaded = await client.post(
        "/v1/knowledge/files",
        headers=business,
        files={
            "file": ("pallet-policy.md", b"# Pallets\n\nPallets are 48 by 40.", "text/markdown")
        },
    )
    assert uploaded.status_code == 202 and uploaded.json()["kind"] == "file"

    await services.worker.run_until_idle()
    listed = (await client.get("/v1/knowledge/sources", headers=business)).json()
    by_slug = {source["slug"]: source for source in listed}
    assert by_slug["loading-dock-hours"]["status"] == "active"
    assert by_slug["pallet-policy"]["status"] == "active"

    # And it is now something the agent can find and cite.
    conversation = await open_conversation(client, session(0))
    asked = await client.post(
        f"/v1/conversations/{conversation}/turns",
        headers={**session(0), "Idempotency-Key": "http-knowledge-1"},
        json={"message": "What is the policy on loading dock hours?"},
    )
    assert asked.json()["citations"] == ["doc:loading-dock-hours#0"]


async def test_knowledge_requests_are_checked_against_the_contract(
    client: httpx.AsyncClient, api_key: ApiKey
) -> None:
    business = bearer(api_key(Scope.KNOWLEDGE_WRITE))
    for body in (
        {"kind": "website", "url": "not a url"},
        {"kind": "text", "title": "", "text": "x"},
        {"kind": "spreadsheet", "title": "x", "text": "x"},
    ):
        response = await client.post("/v1/knowledge/sources", headers=business, json=body)
        assert response.status_code == 422, body
    too_big = await client.post(
        "/v1/knowledge/files",
        headers=business,
        files={"file": ("big.txt", b"x" * (MAX_SOURCE_BYTES + 1), "text/plain")},
    )
    assert too_big.status_code == 413 and too_big.json()["error"] == "too_large"


# --- the contract itself ---------------------------------------------------------


async def test_the_api_documents_itself(client: httpx.AsyncClient) -> None:
    assert (await client.get("/healthz")).json() == {"status": "ok"}
    assert (await client.get("/readyz")).json() == {"status": "ready"}
    spec = (await client.get("/openapi.json")).json()
    assert {
        "/v1/conversations",
        "/v1/conversations/{conversation_id}/turns",
        "/v1/conversations/{conversation_id}/turns/stream",
        "/v1/knowledge/sources",
        "/v1/knowledge/files",
    } <= set(spec["paths"])
    assert spec["components"]["securitySchemes"]["HTTPBearer"]["scheme"] == "bearer"
    turn = spec["paths"]["/v1/conversations/{conversation_id}/turns"]["post"]
    assert {"200", "401", "404", "409", "422"} <= set(turn["responses"])
