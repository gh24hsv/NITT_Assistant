# NITT Assistant

An institutional question-answering system built around the publicly available documents and web pages of NIT Tiruchirappalli.

Institutional information is scattered across departmental pages, academic regulations, circulars and PDF documents. Beyond retrieving relevant passages, a question-answering system must account for document revisions, preserve source context and distinguish supported information from unsupported claims.

NITT Assistant addresses these problems through versioned document ingestion, layout-aware parsing, hybrid retrieval, structured query planning and claim-level verification.

This is an independent project and is not affiliated with NIT Tiruchirappalli.

## Screenshots

![Procedural answer with cited evidence](docs/images/answer-with-sources.jpg)

![Fee query with relevant source documents](docs/images/high-risk-abstention.jpg)

## Architecture

```mermaid
flowchart TB
  subgraph Offline["Offline pipeline"]
    direction LR
    C["Crawler"] --> R[("Content-addressed storage")]
    R --> P["Document parsing"]
    P --> K["Layout-aware chunking"]
    K --> E["Embedding"]
    E --> S[("Published snapshot")]
  end

  subgraph Online["Question answering"]
    Q["Question"] --> U["Redaction and risk classification"]
    U --> QC["Query contract"]
    QC --> PC["Deterministic planner"]
    PC -->|Navigation| L["Link lookup"]
    PC -->|Evidence groups| T["Hybrid retrieval"]
    T -->|High risk| A["Abstain with document links"]
    T -->|Text| RR["Cross-encoder reranking"]
    RR --> G{"Sufficient evidence?"}
    G -->|No| N["Not found"]
    G -->|Yes| W["Answer generation"]
    W --> V{"Claim verification"}
    V -->|Pass| O["Cited answer"]
    V -->|Fail| EX["Extractive response"]
    EX --> O
    L --> O
    A --> O
    N --> O
  end

  S -. "Pinned snapshot" .-> T
```

## Design decisions

### Versioned evidence

Raw documents are stored using SHA-256 content hashes. Parsed documents, chunks and embeddings are versioned by the configurations that produced them.

Each request operates on a single published snapshot. This allows changes to the parsing and retrieval pipeline to be evaluated independently without modifying previously published evidence.

### Document structure and chunking

PDFs are processed using Docling and PyMuPDF, preserving tables, headings, lists and their surrounding context.

Initial experiments revealed that large tables could exceed the embedding model's input limit, leaving some rows unrepresented in the resulting vectors. Tables are therefore fragmented within token limits, with headers and row context preserved across fragments.

### Retrieval

Retrieval combines three channels:

- PostgreSQL full-text search
- Exact identifier matching for course codes and reference numbers
- Dense retrieval using BGE-M3 embeddings

Results are combined using reciprocal rank fusion and reranked with a cross-encoder. The evaluation compares each retrieval configuration separately to quantify its contribution and latency cost.

### Query planning

A single retrieval query is often insufficient for comparisons or questions involving multiple regulations, programmes or document editions.

Questions are represented as typed query contracts, which are compiled into deterministic execution plans. Comparisons retrieve evidence separately for each item rather than relying on a shared candidate pool.

Simple questions use rule-based planning. More complex questions can invoke a schema-constrained language model, with validation and fallback to the original rule-based plan.

### Answer verification

Generated answers pass through three checks before being returned:

- Detection of unsupported exact values and restricted expressions.
- Validation of references against the retrieved passages.
- Sentence-level entailment verification using a local NLI model.

Citations are constructed by the server. If generation or verification fails, the system returns cited excerpts instead.

Questions involving fees, deadlines, eligibility and other high-risk information currently return relevant official documents rather than unverified exact answers.

Further architectural details and the reasoning behind individual decisions are documented in [Architecture](docs/architecture.md) and [Design decisions](docs/design-decisions.md).

## Data pipeline

The ingestion pipeline supports resumable crawling, content-addressed storage, document parsing, chunking, embedding and snapshot publication.

| Corpus statistics | Count |
| --- | ---: |
| Documents fetched | 4,000 |
| PDF records | 3,217 |
| HTML records | 783 |
| Unique stored objects | 3,524 |
| Documents indexed for development | 93 |
| Indexed chunks | 1,914 |

The indexed subset includes academic regulations, scanned documents, administrative procedures and fee tables. It was selected to cover a range of document structures and parsing challenges.

See [Data pipeline](docs/data-pipeline.md) for ingestion commands, configuration and snapshot construction.

## Evaluation

The following experiments use AI-assisted development datasets that have not been independently human-validated. Results are intended to compare system configurations rather than establish general answer accuracy.

### Retrieval

Evaluated on 40 answerable development queries at the document level.

| Configuration | Hit@5 | MRR | Recall@20 | Median latency |
| --- | ---: | ---: | ---: | ---: |
| Full text + identifiers | 0.675 | 0.502 | 0.850 | 27 ms |
| Dense | 0.950 | 0.890 | 0.950 | 92 ms |
| Hybrid | 0.875 | 0.752 | 0.975 | 86 ms |
| Hybrid + reranking | 0.950 | 0.858 | 0.975 | 575 ms |

Dense retrieval achieves the highest MRR. Hybrid retrieval improves candidate coverage but reduces early ranking quality. Reranking restores Hit@5 while retaining the higher Recall@20, at the cost of additional latency.

### Claim verification

The NLI verifier was compared against a word-overlap baseline using 20 development cases, including unsupported details, contradictions, missing conditions and faithful paraphrases.

| Checker | Correct decisions | Unsupported claims accepted | Faithful claims rejected |
| --- | ---: | ---: | ---: |
| Word overlap | 8/20 | 7 | 3 |
| NLI | 18/20 | 0 | 2 |

### Query planning

A comparison of rule-based and model-assisted planning was conducted on 25 development questions.

The model-assisted planner was invoked for 12 questions, with 11 outputs passing contract validation. It improved the handling of an implicit comparison but also caused one unnecessary high-risk abstention.

Median planner latency was 0.9 seconds.

### System checks

All 11 smoke queries followed their expected routes with valid citations. In live generation tests, three of five text answers passed verification; the remaining two fell back to excerpts.

The automated test suite contains 542 unit, integration, invariant and regression tests. CI excludes three tests that require cached Docling model weights.

Full methodology, per-category results and experimental limitations are available in [Evaluation](docs/evaluation.md).

## Getting started

### Requirements

- Python 3.12, managed through [uv](https://docs.astral.sh/uv/)
- Docker
- PostgreSQL 16 with pgvector, provided through Docker Compose

### Setup

```bash
cp .env.example .env
```

Configure the database credentials and `NITT_DATA_DIR` in `.env`. The data directory should be outside the repository.

```bash
make setup
make db-up
make migrate
make db-roles
make check
```

The repository does not include the document corpus, model weights or a populated database. Follow the [data pipeline documentation](docs/data-pipeline.md) to construct and publish an index.

Once an index is available:

```bash
make serve
```

Open `http://127.0.0.1:8000`.

Generated answers require a Groq API key configured through `NITT_GROQ_API_KEY`. Without it, the system supports extractive responses.

For model configuration, hardware considerations and local-only operation, see [Development](docs/development.md).

## Implementation

| Component | Technology |
| --- | --- |
| Backend | Python, FastAPI |
| Storage and retrieval | PostgreSQL, pgvector |
| Document processing | Docling, PyMuPDF |
| Embeddings | BGE-M3 |
| Reranking | MiniLM cross-encoder |
| Claim verification | DeBERTa NLI |
| Query planning | Rules, GPT-OSS-20B |
| Answer generation | GPT-OSS-120B via Groq |
| Infrastructure | Docker, uv, GitHub Actions |

## Documentation

- [Architecture](docs/architecture.md) — system components, contracts and invariants
- [Design decisions](docs/design-decisions.md) — engineering trade-offs and alternatives
- [Data pipeline](docs/data-pipeline.md) — crawling, parsing and indexing
- [Evaluation](docs/evaluation.md) — experiments and results
- [Development](docs/development.md) — configuration, testing and local setup

## Limitations

- The evaluated index covers 93 of the 4,000 fetched documents. Missing evidence does not imply that the information is absent from the institutional website.
- Exact-value extraction, eligibility reasoning and document applicability verification are not yet implemented.
- Queries are handled independently; conversational follow-ups are not supported.
- Retrieval and verification may reject relevant evidence or faithful answers. OCR errors can also propagate into extracted passages.
- End-to-end answer accuracy has not been evaluated on a human-annotated benchmark. Performance under concurrent workloads has not been established.