# Development

## Environment

- Python 3.12, managed with [uv](https://docs.astral.sh/uv/). `uv.lock` is included in the repository, and `make setup` runs `uv sync --frozen`.
- PostgreSQL 16 with pgvector runs through Docker Compose, bound to `127.0.0.1:55432`. A separate PostgreSQL installation on the host is not required.
- Settings are loaded from environment variables and `.env`. See `.env.example` for configuration. The `.env` file is excluded from Git.

| Variable | Purpose |
| --- | --- |
| `NITT_DB_*` | Migration owner login, used for migrations only |
| `NITT_APP_DB_USER`, `NITT_APP_DB_PASSWORD` | Read-only serving login |
| `NITT_INGEST_DB_USER`, `NITT_INGEST_DB_PASSWORD` | Append-only ingestion login |
| `NITT_TEST_DB_NAME` | Database that integration tests drop and recreate; its name must end in `_test` |
| `NITT_DATA_DIR` | Raw objects, crawl manifests and frozen corpora; keep outside the repository |
| `NITT_GROQ_API_KEY` | Optional API key for model-assisted planning and answer generation |
| `NITT_ANSWER_PROSE_ENABLED` | Enables generated prose and its NLI verification |
| `NITT_ANSWER_PLANNER_ENABLED` | Enables model-assisted query planning for complex questions |
| `NITT_ANSWER_RERANK__ENABLED`, `NITT_ANSWER_RERANK__DEVICE` | Reranker configuration: `auto`, `cpu` or `mps` |
| `NITT_ANSWER_NLI__DEVICE` | NLI verifier device (default `cpu`) |
| `NITT_ANSWER_QUERY_ENCODER_DEVICE`, `NITT_ANSWER_QUERY_ENCODER_HALF_PRECISION` | BGE-M3 query encoder device and float16 configuration |
| `NITT_ANSWER_REQUEST_DEADLINE_S`, `NITT_ANSWER_RESPONSE_GRACE_S` | Internal request deadline and API response timeout margin |
| `NITT_LLM_BUDGET__*` | LLM call and token limits per request, such as `NITT_LLM_BUDGET__MAX_TOTAL_TOKENS` |

Every field of `AnswerSettings` (`config/answer.py`) can be configured through environment variables. Nested fields use a double underscore, for example `NITT_ANSWER_RERANK__POOL`.

These runtime settings do not modify stored representations. The query encoder must still match the snapshot's embedding configuration.

## Local setup

From the repository root:

```bash
cp .env.example .env
```

Configure the database credentials and data directory in `.env`, then initialise the environment:

```bash
make setup
make db-up
make migrate
make db-roles
```

Download the required model weights as described below.

Run the development checks:

```bash
make check
```

The repository does not include a populated index. Follow [data-pipeline.md](data-pipeline.md) to ingest documents and publish a snapshot.

Start the application:

```bash
make serve
```

The API and chat interface are available at http://127.0.0.1:8000.

### Lightweight, extractive-only configuration

For machines with limited memory, or for operation without external language-model calls, add the following settings to `.env`:

```dotenv
NITT_ANSWER_PROSE_ENABLED=false
NITT_ANSWER_PLANNER_ENABLED=false
NITT_ANSWER_RERANK__ENABLED=false
NITT_ANSWER_QUERY_ENCODER_DEVICE=cpu
NITT_ANSWER_QUERY_ENCODER_HALF_PRECISION=false
```

Only BGE-M3 is loaded for model inference. Query planning uses deterministic rules, and answers consist of cited excerpts rather than generated prose.

The encoder requires approximately 1.1 GB in float16 or 2.3 GB in float32 in the measured development environment. These figures exclude other application and database memory requirements.

Retrieval uses the fused candidate order without reranking. In the retrieval comparison, this configuration corresponds to Hybrid (RRF), with Hit@5 of 0.875 compared with 0.950 for hybrid retrieval with reranking.

See [evaluation.md](evaluation.md) for the complete comparison.

## Commands

| Command | Purpose |
| --- | --- |
| `make setup` | Install the locked environment |
| `make db-up` / `make db-down` | Start or stop PostgreSQL while retaining the data volume |
| `make migrate` | Apply pending migrations |
| `make db-roles` | Create or update least-privilege database logins |
| `make check` | Run linting, type checking and tests |
| `make lint` | Run Ruff |
| `make typecheck` | Run strict mypy checks |
| `make test` | Run the test suite |
| `make test-unit` | Run tests that do not require a database |
| `uv run pytest -m models` | Run tests requiring locally cached Docling weights |
| `make serve` | Start the API and chat interface |
| `make smoke OUT=…` | Run smoke checks without the LLM |
| `make llm-check` | Check configured Groq model availability without printing the API key |
| `make crawl-verify RUN_DIR=…` | Verify a crawl run |
| `make crawl-report RUN_DIR=…` | Rebuild a crawl coverage report |

Document acquisition, processing and snapshot publication are described in [data-pipeline.md](data-pipeline.md).

## Model weights

The serving models are loaded from the local Hugging Face cache at pinned revisions. They are not downloaded when the server starts.

Download the embedding model:

```bash
uv run python -c "
from huggingface_hub import snapshot_download

snapshot_download(
    'BAAI/bge-m3',
    revision='5617a9f61b028005a4858fdac845db406aefb181',
)
"
```

For generated answers with claim verification, download the NLI model:

```bash
uv run python -c "
from huggingface_hub import snapshot_download

snapshot_download(
    'cross-encoder/nli-deberta-v3-base',
    revision='6c749ce3425cd33b46d187e45b92bbf96ee12ec7',
)
"
```

For cross-encoder reranking, download the reranker:

```bash
uv run python -c "
from huggingface_hub import snapshot_download

snapshot_download(
    'cross-encoder/ms-marco-MiniLM-L-6-v2',
    revision='c5ee24cb16019beea0893ab7796b1df96625c6b8',
)
"
```

Docling downloads its layout and table models, approximately 500 MB, during the first parsing run.

For external language-model generation or semantic planning, configure `NITT_GROQ_API_KEY` in `.env` and check model availability:

```bash
make llm-check
```

## Repository layout

| Path | Contents |
| --- | --- |
| `contracts/` | Pydantic types shared across layers: evidence, answers, snapshots, crawl records and benchmark items |
| `config/` | Environment settings, crawl policies and parser, chunker, embedder, LLM and answer configuration |
| `db/` | Database connection helper, migration runner, role setup and SQL migrations |
| `ingest/crawl/` | URL canonicalisation, scope enforcement, network validation, fetching, raw storage, manifests, coverage and finalization |
| `ingest/` | Load, parse, chunk, embed and snapshot stages (`python -m ingest`) |
| `core/` | Online engine: snapshot pinning, operators, planning, evidence packing, extraction, verification, risk detection and redaction |
| `workers/` | Model inference for BGE-M3 and cross-encoders, and the Groq client |
| `api/` | FastAPI application and static chat interface |
| `prompts/` | Versioned application prompts |
| `eval/` | Retrieval experiments, planner comparisons, verifier probes, smoke checks, evaluation datasets and reports |
| `tests/` | Unit, integration, invariant and regression tests |
| `docs/` | Architecture, design decisions, data pipeline, evaluation and development documentation |

## Tests

Database tests create and drop their own test database. The configured database name must end in `_test`.

When PostgreSQL is unavailable, database tests fail with a `BLOCKED:` message rather than silently skipping.

Python-level name resolution is blocked during tests to prevent requests to the live institutional website. Crawler tests use a synthetic local site on `127.0.0.1`.

Test data is synthetic, including identifiers such as the example roll number `999999999`.

The invariant tests in `tests/invariants/` cover evidence immutability, snapshot isolation, schema classification and database permissions. These properties must be preserved when modifying the implementation.

Tests requiring cached model weights are marked `models`. The CI configuration explicitly excludes these tests when the weights are unavailable.

See [evaluation.md](evaluation.md#automated-tests) for the test coverage breakdown.

## Conventions

### Data access and schema

Database access uses plain SQL through psycopg 3 rather than an ORM.

Schema changes are introduced through new migration files in `db/migrations/`. Applied migrations are not edited; the migration runner checks their ordering and checksums.

New tables must be classified in the schema contract tests before the suite passes.

### Snapshots

Every retrieval operator takes `snapshot_id` explicitly. Operators do not independently resolve the current snapshot.

This preserves a consistent evidence view throughout a request, including requests involving multiple evidence groups.

### Language-model output

Language models do not generate executable SQL or select arbitrary operators.

Generated prose uses references to supplied evidence passages. Citation metadata is resolved by the server, and recognised restricted values are rejected by the prose lint.

New answer capabilities are implemented through registered operators. Structured exact-value answers are intended to use server-filled placeholders backed by verified records.

### Prompts

Application prompts are stored in `prompts/`, with their version recorded in the front matter.

Changes to a prompt require rerunning the relevant evaluation to identify regressions in planning or answer generation.

### Values and time

Monetary calculations and exact arithmetic use `decimal.Decimal`. Dates are timezone-aware, using Asia/Kolkata.

### Error handling

Errors are represented explicitly through results or exceptions.

Fallbacks must preserve evidence eligibility and must not bypass the configured verification checks for generated prose.

### Privacy

Recognised personal identifiers, including roll numbers, phone numbers and email addresses, are redacted before external model calls or logging.

Outbound redaction also covers retrieved evidence, retry messages and model-output fragments retained in execution traces.

### Tooling

Changes should pass Ruff, strict mypy checks and the relevant automated tests.

## Open configuration decisions

Some policy choices depend on institutional requirements rather than implementation alone. They remain configurable or will be introduced when the corresponding capabilities are implemented.

Provider quotas for rate limiting are currently marked `TODO` in `config/llm.py`.

The following decisions remain open:

- Academic-year boundaries.
- Authority rules when documents from different offices conflict.
- The final set of high-risk categories; `core/risk.py` currently uses a conservative policy.
- Which external portals may be linked.
- Deployment configuration.