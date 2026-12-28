PHONY_EXTRA := serve smoke llm-check
.PHONY: $(PHONY_EXTRA) setup db-up db-down migrate db-roles test test-unit lint format typecheck check crawl-verify crawl-report

# Load .env for docker compose variables if present.
ifneq (,$(wildcard .env))
include .env
export
endif

setup:          ## install the locked environment
	uv sync --frozen

db-up:          ## start PostgreSQL 16 + pgvector and wait until healthy
	docker compose up -d --wait

db-down:        ## stop PostgreSQL (data volume is kept)
	docker compose down

migrate:        ## apply pending migrations to NITT_DB_NAME
	uv run python -m db.migrate

db-roles:       ## create/update the least-privilege runtime logins (passwords from .env)
	uv run python -m db.roles

test:           ## all tests (database tests need `make db-up`)
	uv run pytest

test-unit:      ## tests that need no database
	uv run pytest tests/unit

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
	uv run ruff check --fix .

typecheck:
	uv run mypy

check: lint typecheck test

serve:          ## run the API and chat page on http://127.0.0.1:8000 (loads BGE-M3, ~1 GB)
	uv run uvicorn api.app:app --host 127.0.0.1 --port 8000

smoke:          ## functional smoke tests on the current snapshot (OUT=eval/reports/<name>)
	uv run python -m eval.smoke --out "$(or $(OUT),eval/reports/smoke-latest)"

llm-check:      ## verify the configured Groq models on the account (never prints the key)
	uv run python -m workers.llm --check

# Crawl. RUN_DIR=$NITT_DATA_DIR/manifests/<run-id>. The live `freeze` is run by hand,
# only after approval: uv run python -m ingest.crawl freeze --policy <toml> --run-id <id>
crawl-verify:   ## verify a crawl run's manifest and stored objects (RUN_DIR=...)
	uv run python -m ingest.crawl verify --run-dir "$(RUN_DIR)"

crawl-report:   ## rebuild a crawl run's coverage report (RUN_DIR=...)
	uv run python -m ingest.crawl report --run-dir "$(RUN_DIR)"
