.DEFAULT_GOAL := help
.PHONY: help up down db test test-models test-live lint format typecheck contracts ci eval bench-filter a2a-demo

# Local development talks to the compose database on DB_PORT (default 54329).
DB_PORT ?= 54329
export ADMIN_DATABASE_URL ?= postgresql://postgres:postgres@localhost:$(DB_PORT)/yatendi
export DATABASE_URL ?= postgresql://yatendi_app:app-local-only@localhost:$(DB_PORT)/yatendi
export APP_DB_PASSWORD ?= app-local-only
export SESSION_SIGNING_KEY ?= local-demo-only-change-me-0123456789abcdef

help:  ## list the targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  %-14s %s\n", $$1, $$2}'

up:  ## build and start the whole stack (db, migrations + seed, api, worker)
	docker compose up --build

down:  ## stop the stack and delete its data
	docker compose down --volumes

db:  ## start only the database
	docker compose up -d --wait db

test:  ## unit, contract, integration and end-to-end tests (no network, no keys)
	uv run pytest

lint:  ## ruff: lint and formatting
	uv run ruff check .
	uv run ruff format --check .

format:  ## apply ruff's formatting and safe fixes
	uv run ruff check --fix .
	uv run ruff format .

typecheck:  ## mypy --strict
	uv run mypy

contracts:  ## import-linter: dependencies point inward
	uv run lint-imports

ci: lint typecheck contracts test  ## everything CI runs, except the retrieval eval

eval: db  ## retrieval ablation with the real local models; prints the README table
	uv run python -m yatendi migrate
	uv run python -m seed
	uv run python -m evals.retrieval --check

test-models:  ## contract tests against the real embedding and reranking models
	uv run pytest -m models

test-live:  ## one tool round trip against the Anthropic API (needs ANTHROPIC_API_KEY)
	uv run pytest -m live

bench-filter: db  ## recall and latency of filtered vector search strategies
	uv run python -m evals.filtered_ann

a2a-demo:  ## a purchasing agent asks the business's agent over A2A (needs the stack up)
	@AGENT_API_KEY=$$(uv run python -m yatendi keys create --tenant example-packaging \
		--account AC-1001 --scopes customer --kind agent --label "a2a demo") \
		uv run python examples/purchasing_agent.py
