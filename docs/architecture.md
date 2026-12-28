# Architecture

NITT Assistant separates document ingestion from question answering. Both components share a PostgreSQL database, while raw documents are kept in content-addressed storage.

- The offline pipeline (`ingest/`) acquires documents, parses their contents, generates embeddings and publishes versioned evidence snapshots.
- The online engine (`core/`, `api/`) handles query planning, retrieval and answer verification against a single published snapshot.

This separation allows the ingestion pipeline to evolve without changing the evidence available to an active request.

```mermaid
flowchart TB
  subgraph Offline["Offline pipeline (ingest/)"]
    direction LR
    C["Crawler"] --> R[("Content-addressed storage")]
    R --> F["Freeze and verify"]
    F --> P["Parse<br/>Docling + PyMuPDF"]
    P --> K["Layout-aware chunking"]
    K --> E["Embed<br/>BGE-M3"]
    E --> S[("Published snapshot")]
  end

  subgraph Online["Online engine (core/, api/)"]
    direction TB
    Q["Question"] --> U["Redaction, risk classification<br/>and intent detection"]
    U --> QC["Typed query contract<br/>Rules + optional semantic planner"]
    QC --> PC["Deterministic compiler"]
    PC -->|Navigation| L["Link lookup"]
    PC -->|Unresolved follow-up| CL["Request clarification"]
    PC -->|Per evidence group| T["Hybrid retrieval<br/>Full text + identifiers + dense"]
    T -->|High risk| A["Abstain with document links"]
    T -->|Text| RR["Cross-encoder reranking"]
    RR --> G{"Evidence sufficient?"}
    G -->|Missing evidence| N["Not found or partial response"]
    G -->|Established| X["Evidence packing"]
    X --> W["LLM generation"]
    W --> V{"Lint and NLI checks"}
    V -->|Pass| O["Answer with server-resolved citations"]
    V -->|Fail| EX["Extractive response"]
    EX --> O
    L & A & N & CL --> O
  end

  S -. "Pinned snapshot" .-> T
```

## Architectural invariants

The following invariants define the system's consistency, evidence handling and execution constraints. The table distinguishes properties enforced by the current implementation from those associated with planned capabilities.

| ID | Invariant | Implementation |
| --- | --- | --- |
| I1 | Raw evidence and document versions are immutable. A correction creates a new version. | Database triggers reject updates to version records and restrict deletion to the maintenance path (`tests/invariants/test_i1_immutability.py`). |
| I2 | A request reads exactly one published snapshot. Ingestion does not modify published snapshots. | `snapshot_id` is an explicit argument to retrieval operators. Membership of non-staging snapshots is frozen by database triggers (`tests/invariants/test_i2_snapshot_isolation.py`). |
| I3 | Raw objects with matching SHA-256 content hashes share storage. | Implemented through content addressing. Near-duplicate detection is not implemented. |
| I4 | Source availability does not determine policy validity. | The crawler records availability failures separately. Policy validity is not yet modelled. |
| I5 | Evidence eligibility is determined before ranking. | `OperatorResult` rejects ineligible items. Reranking operates only on the eligible candidate pool. |
| I6 | Evidence of unknown applicability cannot support definitive high-risk answers. | High-risk questions return relevant document links rather than definitive claims. |
| I7 | Confirmed supersession requires explicit evidence and must be acyclic. | Not yet applicable; document relationships are not implemented. |
| I8 | Citation metadata is constructed by the server. Generated prose is screened for exact values and restricted expressions. | Implemented through server-side citation resolution and the shared value detector. |
| I9 | Verified structured values are intended to reach users through server-filled placeholders. | The placeholder renderer exists, but structured fact extraction is not implemented. |
| I10 | Generated prose is not displayed or streamed until it passes the configured verification checks. | Implemented. The SSE stream carries status events followed by processed answer sections. Extractive responses are subject to value filtering. |
| I11 | Missing evidence must not be presented as proof that information is absent from the institutional website. | Fixed response wording limits absence claims to indexed sources. Generated prose is also checked for unsupported absence claims. |
| I12 | The planner invokes only registered, read-only operators. | Implemented. The planner does not generate executable code, SQL or URLs. |
| I13 | Cache keys include the snapshot and every resolved constraint. | Not yet applicable; answer caching is not implemented. |
| I14 | Detected email addresses, phone numbers and roll numbers are redacted before logging or external model calls. | Implemented through `core/redact.py` and outbound message redaction. |

These invariants constrain the behaviour of the system but do not constitute a guarantee of factual answer correctness. Retrieval, document parsing and model-based verification remain susceptible to errors.

## Data model

PostgreSQL 16 with pgvector stores document metadata, derived representations, embeddings and snapshot membership. Raw files are stored separately under `$NITT_DATA_DIR`.

Database migrations in `db/migrations/` are forward-only SQL, applied through `db/migrate.py`. The migration runner verifies checksums and acquires an advisory lock to prevent concurrent migration execution.

| Layer | Tables | Purpose |
| --- | --- | --- |
| Raw evidence | `raw_object`, `source`, `fetch_log`, `document_version` | Stores source identity, acquisition history and document versions. Identical content fetched from two URLs corresponds to one raw object and two source-specific versions. |
| Derived representation | `parse_revision`, `block`, `block_dependency`, `chunking_config`, `chunk`, `chunk_block`, `embedding_config`, `chunk_embedding` | Stores parsed content, structural relationships, chunks and embeddings. Representations are keyed by the configurations that produced them. |
| Snapshots | `snapshot`, `snapshot_parse_revision`, `snapshot_embedding_config`, `app_state` | Selects the document revisions and processing configurations available to the serving engine. |
| Operations | `ingest_event` | Records the outcome of each ingestion stage: `created`, `reused`, `quarantined`, `failed` or `skipped`. |

A new parsing, chunking or embedding configuration creates additional representation rows rather than overwriting previous ones. This makes it possible to compare pipeline configurations using the same underlying document versions.

A snapshot selects one parse revision per document, one chunking configuration and one embedding configuration. Its membership is frozen once it leaves the `staging` state.

Every table is classified as a version, membership, mutable or internal table. `tests/invariants/test_schema_contract.py` checks that version tables have the required immutability triggers and that database grants match the access policy.

### Database roles

The database separates migration, ingestion, serving and maintenance privileges.

- The migration owner is used only for schema migrations.
- `nitt_app_login` is the read-only serving login.
- `nitt_ingest_login` is the append-only ingestion login.
- Deletion through the maintenance path requires membership in `nitt_maintenance` and the setting `nitt.maintenance_mode = 'gc'`.

Foreign-key constraints from snapshot membership prevent deletion of evidence still referenced by a snapshot.

### Bootstrap

The first migration creates an empty published snapshot and points `app_state` at it.

Before ingestion, the serving engine therefore has a defined snapshot against which requests can be evaluated. Questions return a missing-evidence response rather than requiring special handling for an uninitialised index.

### Future schema extensions

Structured facts, document applicability metadata, supersession relationships, curated links and review workflows are not yet implemented.

These capabilities will require additional versioned tables and snapshot membership relationships. Information that can change an answer must remain versioned, and fact eligibility will be determined through explicit status checks rather than enum ordering.

## Online engine

`core/planner/engine.py` coordinates the execution of a request.

1. **Pin the snapshot.** The API resolves the current published snapshot once and passes its identifier to the engine.

2. **Understand the question.** Deterministic processing in `core/planner/understand.py` extracts identifiers, temporal constraints, navigational intent and risk categories. Personal identifiers recognised by the redaction module are removed.

3. **Construct a query contract.** Rules produce a typed `QueryContract`. Complex questions may receive additional refinement through a schema-constrained model call.

4. **Compile the execution plan.** The deterministic compiler selects an execution template and a bounded sequence of registered operators.

5. **Retrieve evidence.** Navigation uses title and URL-path matching. Text questions retrieve evidence separately for each evidence group. Unresolved follow-ups request clarification, while high-risk questions return relevant document links.

6. **Construct the answer.** Retrieved chunks are packed under a 3,500-token evidence budget, with at most two chunks per document. The generated response is checked against the selected evidence. Failed generation or verification falls back to excerpts.

7. **Resolve citations.** The server constructs citation metadata using the evidence identifiers associated with the answer.

### Risk classification

Risk classification is implemented in `core/risk.py`. It deliberately favours abstention over returning potentially incorrect institutional information.

The detector identifies questions involving:

- Fees and other monetary amounts.
- Dates, deadlines and durations.
- Eligibility requirements.
- Office holders and contact information.
- Institutional portals.
- Specific values recognised by the shared value detector.

Temporal expressions are interpreted according to their role in the question. For example, "2025 batch" and "regulations 2019" identify an admission batch or document edition rather than necessarily requesting a date.

High-risk questions retrieve relevant official documents but do not generate definitive answers from unverified text.

## Query planning

Questions involving comparisons or several independent requirements cannot always be handled by a single retrieval query. A shared candidate pool may contain strong evidence for one part of a question while overlooking another.

The query planner addresses this by separating question interpretation from execution.

### Query contract

Every request is represented by a `QueryContract`, defined in `contracts/query.py`.

| Field | Purpose |
| --- | --- |
| `goal`, `output_type` | Determines the execution template and expected response structure. |
| `required_capabilities` | Identifies capabilities needed to answer the question. Missing capabilities result in abstention or an explicitly qualified substitute. |
| `constraints` | Represents programme, department, academic year, admission batch, publication year, document edition, semester, student category and office. Each constraint records its source phrase and whether it is explicit or inferred. |
| `groups` | Defines evidence groups with separate retrieval queries and scoped constraints. |
| `identifiers` | Holds identifiers extracted deterministically from the question. Retrieved evidence must contain the relevant identifiers. |
| `ambiguities` | Records unresolved references that may require clarification. |
| `requires_complete_results` | Indicates whether missing evidence groups prevent a complete response. |
| `risk`, `risk_categories` | Determines whether definitive answer generation is permitted. |

Inferred constraints do not filter candidates. Explicit constraints are used in candidate selection and evidence sufficiency checks.

### Planner invocation policy

`core/planner/rules.py` constructs a rule-based contract for every question.

An additional semantic planning call is considered for:

- Comparisons, including implicit comparative expressions such as "stricter than".
- Questions containing multiple independent parts.
- Questions containing constraints across two or more dimensions.
- Questions containing twenty or more words.

The semantic planner is not called for navigational questions, questions already classified as high risk or unresolved conversational follow-ups. It is also skipped when fewer than two LLM calls or less than eight seconds remain in the request budget.

The decision to invoke the semantic planner is deterministic.

### Semantic planner

The semantic planner is implemented in `core/planner/semantic.py`, with its prompt in `prompts/query-contract-v1.md`.

It makes one call to `openai/gpt-oss-20b` using Groq's schema-constrained response format, with a three-second timeout and no retry.

The model's output is treated as untrusted and validated before it can influence execution:

- The response must conform to `PlannerOutput`, including its enumerations and field restrictions.
- Each question part, aspect and constraint must be grounded in the redacted input, either through an explicit span or words present in the question. This accommodates abbreviated comparisons such as "regulations 2014 and 2019".
- Constraint values are normalised by application code.
- Constraints extracted by the deterministic planner are retained, with its temporal interpretations taking precedence.
- Risk categories are combined with those produced by the rules. The semantic planner can increase risk but cannot reduce it.
- The semantic planner cannot select the navigation route.

If the request fails because of a missing API key, exhausted budget, timeout, rate limit, malformed response or unsupported constraint, execution continues using the rule-based contract.

The semantic planner has no tools and does not produce SQL, executable code, URLs, institutional facts or answer text.

### Deterministic compiler

`core/planner/compiler.py` translates the validated contract into an execution plan.

The compiler recognises nine templates. Some are implemented directly, while others use a restricted fallback until their required capabilities are available.

| Template | Current execution |
| --- | --- |
| T-LINK | Navigation through `get_link`. |
| T-TEXT | Retrieval per evidence group, followed by extraction or verified prose. |
| T-PROCEDURE | Text retrieval with preservation of procedural step lists. |
| T-COMPARE | Independent retrieval for each compared item. Supports normal-risk, non-numeric comparisons. |
| T-ENUM | Text retrieval, with a qualification that the resulting list may be incomplete. |
| T-FACT | High-risk lookups abstain. Normal-risk lookups use text retrieval. |
| T-TABLE | Abstention with relevant document links. |
| T-ELIG | Abstention with relevant document links. |
| T-HOP | Abstention with relevant document links. |

Execution plans are typed, serialisable and validated. Steps must be in dependency order, refer to known evidence groups and contain no cycles.

Each evidence group permits at most one initial search and one corrective search.

Comparisons involving exact values, such as fees across academic years, return the relevant source documents for each compared item rather than constructing an unverified numerical comparison.

### Grouped retrieval and evidence sufficiency

Evidence sufficiency is evaluated independently for each group in `core/planner/sufficiency.py`.

Every group queries the same pinned snapshot using its own retrieval query and scoped constraints. Group identity is preserved in the execution trace and resulting answer sections.

The evidence budget is divided across groups using an equal-share policy, with a minimum allocation target of 800 tokens per group.

When an explicit year is present, the group's candidate pool is doubled and documents mentioning that year are prioritised. Documents with unknown or different years are not excluded solely on that basis.

Each group receives one of three states:

| State | Meaning |
| --- | --- |
| `missing` | No eligible evidence was found, the best dense cosine score is below 0.6, no extracted sentence covers the group's terms, or a required identifier is absent. |
| `constraints_unconfirmed` | Relevant evidence exists but does not establish one or more explicit constraints. |
| `established` | The group passes the configured evidence and constraint checks. |

Document titles and headings contribute context during group extraction.

A missing group receives one corrective search using its label alone.

Generated prose is attempted only when every evidence group is established. If evidence is missing for one side of a comparison, the response identifies that gap instead of presenting the comparison as complete.

## Request budget

The request budget limits external model usage and provides time bounds for individual execution stages.

`RequestBudget`, defined in `core/budget.py`, allows:

| Resource | Limit |
| --- | --- |
| External LLM calls | 3, including retries |
| Total LLM tokens | 12,000 |
| Estimated input tokens per call | 8,000 |
| Minimum remaining output allowance | 256 tokens |
| Default internal deadline | 12 seconds |

The three-call limit accommodates semantic planning, answer generation and one retry or repair.

Before each call, input usage is estimated conservatively using one token per three bytes. Requests exceeding the input allowance or leaving insufficient output capacity are not sent. The output cap is reduced where necessary to fit the remaining budget.

When the provider does not report token usage, the estimated input and full output allowance are charged.

### Deadline enforcement

The internal request deadline is configured through `NITT_ANSWER_REQUEST_DEADLINE_S` and defaults to twelve seconds.

| Stage | Enforcement |
| --- | --- |
| Shared model access | Lock acquisition is bounded by the remaining request time. |
| SQL execution | `statement_timeout` is set using the time remaining when the request begins. |
| Semantic planning | Requires at least eight seconds remaining. The HTTP timeout is at most three seconds and preserves time for generation. |
| Reranking | Skipped when less than three seconds remain, checked separately for each evidence group. |
| Prose generation | Requires at least four seconds remaining. The HTTP timeout cannot exceed the remaining deadline. |
| Claim verification | The deadline is checked before each claim. |
| HTTP response | The API returns a 504 response or SSE error three seconds after the internal deadline, giving a default response timeout of fifteen seconds. |

The internal deadline is not a hard execution limit. An already-running model forward pass cannot be interrupted. Time spent between database statements is also not covered by the individual statement timeout.

If the HTTP response times out while a worker is executing a model pass, the worker may continue until that operation completes. It retains the corresponding model lock until then and stops at the next deadline check.

Retrieval failures or deadlines reached before an answer is available return an error. Budget exhaustion, rate limits and timeouts during prose generation fall back to excerpts.

Verification is not bypassed to meet the deadline.

## Retrieval

`search_text` combines three retrieval channels. Each is restricted to the parse revisions, chunking configuration and embedding configuration selected by the pinned snapshot.

| Channel | Method |
| --- | --- |
| Full text | PostgreSQL full-text search using an OR query over non-stopword lexemes in `english` and `simple` tsvector columns, ranked with `ts_rank_cd`. |
| Identifier | Exact overlap of normalised identifiers, including course codes, reference numbers and degree abbreviations. |
| Dense | Exact cosine similarity over BGE-M3 vectors using pgvector. No approximate nearest-neighbour index is currently used. |

The representation and configuration checks are implemented in `core/representation.py`.

Candidate rankings are combined through Reciprocal Rank Fusion with `k = 60`.

For a candidate chunk $d$:

$$
\mathrm{RRF}(d)=\sum_{r\in R_d}\frac{1}{k+\mathrm{rank}_r(d)}
$$

where $R_d$ is the set of retrieval channels in which the chunk appears, and $k=60$.

Rank fusion avoids requiring similarity scores from different retrieval channels to share a common numerical scale.

Before dense retrieval, the query encoder's configuration hash is checked against the snapshot's embedding configuration. A mismatch rejects the request rather than comparing vectors produced by incompatible configurations.

### Reranking

The text retrieval path uses `cross-encoder/ms-marco-MiniLM-L-6-v2` to rescore the top 30 fused candidates.

The cross-encoder receives the question together with each candidate's heading and body, clipped to 1,500 characters.

Reranking only changes candidate order. It cannot recover evidence excluded by the preceding retrieval stages.

The reranker score is appended to the candidate's channel scores. If reranking fails or is skipped because of the request budget, the fused ranking is retained.

The trade-off between retrieval coverage, ranking quality and latency is discussed in [evaluation.md](evaluation.md).

### Temporal constraints and applicability

Document publication, retrieval date and policy applicability represent different concepts.

For example, a regulation retrieved recently may apply only to an earlier admission batch. A newer document does not necessarily supersede an older one.

Effective dates and supersession relationships are not currently extracted. Retrieved items therefore carry `answer_state = unknown` with the condition `validity_metadata_not_extracted`.

Answers disclose that document applicability has not been verified.

Explicit years influence candidate selection by increasing the candidate pool and prioritising matching documents. They do not independently establish whether a document applies to the user.

The query contract distinguishes academic year, admission batch, publication year and document edition through `core/temporal.explicit_time`.

Fetch dates are not used as evidence of policy validity.

## Evidence packing

Retrieved chunks are packed within a 3,500-token evidence budget, divided across evidence groups.

Packing operates on complete chunks rather than truncating them arbitrarily. At most two chunks per document are included to reduce the risk of a single source dominating the context.

Structural information, including headings and procedural context, accompanies the extracted passages where available.

The external language model receives numbered passages rather than citation metadata supplied for display. The server maintains the mapping between these evidence markers and their underlying document references.

Evidence packing determines which retrieved information is available to the answer generator. Consequently, successful retrieval alone does not establish that every relevant passage reaches the model.

## Verification

Generated responses are checked before being returned to the user.

The language model produces prose referring to numbered passages such as `[1]` and `[2]`. Citation metadata, including source URLs and page numbers, is resolved separately by the server.

Verification consists of four stages.

### 1. Prose lint

`core/verify.py` applies deterministic checks to the generated response.

The shared detector in `core/values.py` identifies recognised expressions involving:

- Numbers written as digits or words.
- Currency and monetary amounts.
- Dates and relative dates.
- Durations and times.
- Percentages and grades.
- Eligibility thresholds.
- Phone numbers, email addresses and URLs.

The lint also rejects unsupported claims that information is absent from the institutional website, echoed redaction markers and sentences without evidence markers.

These checks restrict generated prose but cannot guarantee detection of every possible value expression.

### 2. Citation marker validation

Every citation marker must correspond to a passage included in the evidence supplied by the server.

The model cannot create new source references by introducing unsupported evidence markers.

### 3. Entailment verification

Claim verification uses `cross-encoder/nli-deberta-v3-base` through `NLIChecker`.

For each generated sentence:

- The hypothesis is the sentence as presented to the user.
- The premise consists of windows of up to 1,200 characters from the cited passages.
- An entailment score of at least 0.8 in a premise window supports the sentence.
- A contradiction score of at least 0.5 in any checked window rejects the generated prose.

If the verifier is unavailable or fails during execution, generated prose is not displayed.

Entailment scores are model predictions rather than guarantees of factual correctness. The thresholds were selected using a small development dataset, and their generalisation to unseen institutional queries has not been established.

### 4. Retry or extractive fallback

If insufficient sentences pass verification, the generator receives one opportunity to revise its response, subject to the remaining request budget.

If the revised response also fails, the system returns cited excerpts.

Entailment does not override the value detector. Generated prose containing recognised restricted values is rejected, and high-risk questions abstain before external language-model generation.

Extractive responses use the same value detector. Sentences or headings containing recognised high-risk values are withheld, and the response indicates how many were omitted.

Bare numbers are permitted in excerpts so that numbered steps and identifiers can still be quoted. Non-numeric conditions may also be quoted when relevant to a normal-risk question.

Extractive fallback reduces dependence on generated claims but does not establish the factual correctness or applicability of the source document itself.

## Outbound privacy

Personal identifier redaction is applied at multiple points in the request lifecycle.

Recognised email addresses, phone numbers and roll numbers are removed from the question before further processing.

The complete message is redacted again before each external model call. This includes retrieved evidence, document titles, headings and retry feedback containing fragments of previous model outputs.

Model-output fragments retained in execution traces are also redacted. Traces record redaction counts to help identify where these safeguards are applied.

The implementation covers the identifier categories recognised by the redaction module. It is not a general-purpose personally identifiable information detection or anonymisation system.

## API and frontend

The HTTP interface is implemented using FastAPI in `api/app.py`.

| Endpoint | Purpose |
| --- | --- |
| `GET /api/health` | Reports the current snapshot and model identity. |
| `POST /api/ask` | Returns a complete structured response. |
| `POST /api/ask/stream` | Streams request status and processed answer sections using Server-Sent Events. |

The streaming endpoint emits `status` events while the request is being processed, followed by `section`, `citations` and `done` events.

Generated answer text is not streamed token by token before verification.

The `done` event includes a compact execution-plan summary containing the selected template, invoked operators, evidence-group coverage and stage timings. It does not contain the original question text.

Models are loaded once at startup and shared through locks. Concurrent requests may therefore wait for shared model access, subject to the configured request deadline.

Request logs include route information, timings, planner status, template selection and redaction counts rather than raw question text.

The frontend is implemented in `api/static/`. Text is rendered using `textContent`, and source links are restricted to HTTP and HTTPS URLs.

Opening the application with `?dev` displays the execution-plan summary beneath each answer. For grouped questions, the corresponding evidence-group labels are retained in the response.

## Module boundaries

The repository maintains a separation between data contracts, configuration, persistence, application logic and execution interfaces.

| Package | Import restrictions |
| --- | --- |
| `contracts/` | Must not import other repository packages, database drivers or web frameworks. |
| `config/` | Must not import database access, core logic, application layers, database drivers or web frameworks. |
| `db/` | Must not import core logic, application layers or web frameworks. |
| `core/` | Must not import application layers (`api`, `ingest`, `workers`, `eval`) or web frameworks. |

Orchestration is implemented directly in Python rather than through frameworks such as LangChain or LlamaIndex. External libraries are used for individual operations, while retrieval, planning and verification remain separate application components.

Package dependencies and the absence of import cycles are checked by `tests/unit/test_import_boundaries.py`.

## Implementation scope

The current architecture supports document-grounded question answering, navigation, procedural explanations and non-numeric comparisons.

Several capabilities remain outside the implemented scope:

| Capability | Current status |
| --- | --- |
| Versioned document ingestion and snapshot isolation | Implemented |
| Layout-aware parsing and chunking | Implemented |
| Hybrid retrieval and reranking | Implemented |
| Typed query planning and evidence decomposition | Implemented |
| Claim-level verification and extractive fallback | Implemented |
| Exact-value extraction from structured facts | Not implemented |
| Eligibility reasoning | Not implemented |
| Document applicability and supersession reasoning | Not implemented |
| Complete enumeration across documents | Not guaranteed |
| Conversational query resolution | Not implemented |
| Answer caching | Not implemented |

The system currently favours restricted, evidence-backed responses over attempting to answer every supported-looking query.

Its evaluation has focused on retrieval behaviour, planner decisions, claim verification and functional correctness on a development corpus. End-to-end answer accuracy, concurrent-user capacity and performance at full-corpus scale have not been established.

## Related documentation

- [Design decisions](design-decisions.md) — alternatives considered, experimental findings and architectural trade-offs.
- [Data pipeline](data-pipeline.md) — document acquisition, parsing, chunking, embedding and snapshot publication.
- [Evaluation](evaluation.md) — experimental methodology, retrieval results, verifier comparisons and limitations.
- [Development](development.md) — local configuration, model setup and testing.