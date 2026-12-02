"""A customer's purchasing agent talks to the business's agent over A2A.

It is the official A2A client and nothing else. It finds the agent by its
public card, authenticates with an API key issued for one customer account,
asks which skills that key allows, and holds one short conversation.

With the stack running (`make up`):

    make a2a-demo

or with a key of your own (`python -m yatendi keys create --kind agent ...`):

    AGENT_API_KEY=ak_... python examples/purchasing_agent.py
"""

from __future__ import annotations

import asyncio
import os
import sys
from uuid import uuid4

import httpx
from a2a.client import ClientConfig, create_client
from a2a.types import GetExtendedAgentCardRequest, Message, Part, Role, SendMessageRequest

QUESTIONS = (
    "Is item #1106 in stock?",
    "What does it cost to ship 2,000 units of #1106?",
    "Show my order history.",
)


async def main() -> int:
    url = os.environ.get("AGENT_URL", "http://localhost:8080")
    key = os.environ.get("AGENT_API_KEY", "")
    if not key:
        print("Set AGENT_API_KEY to an API key issued for a customer account.", file=sys.stderr)
        return 2

    async with httpx.AsyncClient(headers={"Authorization": f"Bearer {key}"}, timeout=120) as http:
        client = await create_client(url, ClientConfig(httpx_client=http))  # reads the public card
        card = await client.get_extended_agent_card(GetExtendedAgentCardRequest())
        print(f"{card.name} {card.version}")
        print(f"skills this key allows: {', '.join(skill.id for skill in card.skills)}\n")

        context_id = ""  # the agent names the conversation in its first answer
        for question in QUESTIONS:
            request = SendMessageRequest(
                message=Message(
                    message_id=uuid4().hex,  # sent again, the same id gets the stored answer
                    context_id=context_id,
                    role=Role.ROLE_USER,
                    parts=[Part(text=question)],
                )
            )
            async for event in client.send_message(request):
                context_id = event.message.context_id
                answer = "".join(part.text for part in event.message.parts)
                print(f"> {question}\n{answer}\n")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
