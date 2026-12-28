# Design decisions

This document describes the reasoning behind the architecture of NITT Assistant, including problems identified in the earlier chatbot, alternatives considered during development and findings from the subsequent experiments.

## Background: the earlier chatbot

NITT Assistant replaces an earlier retrieval-augmented chatbot built using LangChain, Chroma and Groq. The earlier implementation is maintained separately as a baseline; its code is not reused in this system.

An audit of its implementation, crawl archives and active index identified several problems.

| Problem | Finding |
| --- | --- |
| Incomplete corpus | There was no crawl budget allocation or priority order. One crawl spent 478 of its 500 pages on department pages. The active index contained 43 HTML pages represented by 604 chunks. |
| Missing PDFs | The active index contained no PDFs. An interrupted PDF ingestion existed but was never used. A run with `skip_pdfs` enabled was the likely cause, inferred rather than confirmed. |
| Context starvation | A 3,600-character prompt limit consistently excluded the sixth retrieved chunk. Prompts contained approximately 1,100 tokens. |
| Citation mismatch | The language model constructed its own source list. In four of six probes, it cited a chunk that had been excluded from the prompt. |
| Lost table structure | Fixed 600-character splits separated batch headers, row labels and their corresponding values. |

The crawling failures are reproduced against a synthetic local website in `tests/regressions/test_legacy_crawl.py`.

These findings motivated a redesign of the ingestion, retrieval and answer-generation pipelines.

## Evidence and storage

### Content-addressed raw documents

An index constructed from a list of URLs is difficult to reproduce once the source website changes. The same URL may serve a revised document without preserving its previous contents.

Every fetched response body is therefore stored using its SHA-256 content hash, and the crawl manifest is checksummed. The `document_version` table represents raw document identity rather than a processed representation.

Database triggers reject updates to version records. Deletion is restricted to the maintenance path.

### Separating document identity from derived representations

Storing parser output directly on an immutable document record would prevent an unchanged file from being processed again using a different parser or configuration.

Parse revisions, chunks and embeddings are stored separately, with each representation identified by the configuration hash of the stage that produced it.

A new parser, chunker or embedding model creates additional representation rows instead of replacing existing ones. This separation allowed the chunking strategy to be revised without repeating document parsing.

### Referential integrity

Arrays of block identifiers, such as `chunk.block_ids` and `depends_on`, cannot directly enforce the foreign-key relationships needed for safe garbage collection.

The implementation instead uses `chunk_block` and `block_dependency` join tables. Composite foreign keys ensure that both ends of a relationship belong to the same parse revision.

Snapshot membership follows the same approach, using typed membership tables with explicit foreign-key constraints.

## Snapshots

### One snapshot per request

When ingestion and retrieval operate on the same database, reading directly from changing tables can expose a request to a mixture of old and new evidence.

A snapshot selects one parse revision per document, one chunking configuration and one embedding configuration.

The serving engine pins the snapshot at the start of a request. Each retrieval operator receives `snapshot_id` explicitly rather than resolving the current snapshot independently. Membership is frozen once the snapshot is published.

Future information that can change an answer, including fact statuses, document relationships, withdrawals and curated links, is intended to follow the same append-only, snapshot-based design.

### Representation consistency

Embeddings produced by different models are not directly comparable. Mixing chunking configurations can also make retrieval behaviour difficult to interpret and reproduce.

Each published snapshot therefore uses exactly one chunking configuration and one embedding configuration.

Retrieval checks the query encoder's configuration hash against the snapshot's embedding configuration. A mismatch causes the request to be rejected.

## Crawling

### Seed coverage and weighted category allocation

The first pilot crawl used strict category priorities. Circulars, fees and admissions consumed the entire 600-document budget, leaving 11 of the 14 seed URLs unfetched.

The crawler now processes seed URLs first. Subsequent requests are allocated to the category furthest below its weighted share of requests made so far.

Department pages and uncategorised pages are also subject to category-specific caps.

This prevents a large collection of high-priority URLs from consuming the entire crawl budget before other important sections of the website have been reached.

### HTTPS upgrades

The pilot crawl fetched 61 documents over plain HTTP. Eleven were byte-identical to their HTTPS counterparts.

HTTP URLs on allowlisted hosts are now upgraded to HTTPS before fetching. The original discovered URL is retained in the crawl record.

### DNS validation

Validating a hostname's resolved address and then performing a separate DNS lookup when establishing the connection introduces a DNS rebinding vulnerability.

The crawler's network backend resolves the hostname, rejects non-public addresses and connects directly to the validated address.

## Parsing and chunking

### Layout-aware parsing and numerical consistency

Institutional documents frequently contain tables in which the meaning of a value depends on its row label, column header, academic year or surrounding conditions.

The pipeline uses Docling with TableFormer in ACCURATE mode to recover document layout and table structure. PyMuPDF independently extracts the PDF text layer.

Where a usable text layer exists, numerical consistency between the extracted table and the text layer is checked. Tables failing this check are quarantined rather than indexed.

This is a consistency check between extractors, not proof that every extracted value is correct. OCR-only documents lack an equivalent independent text-layer check.

The additional processing is expensive: approximately 10 seconds per PDF page on the 8 GB development laptop. This cost is one reason the evaluated index currently covers a 93-document subset rather than the entire crawled corpus.

### Preserving dependent content

Separating a procedural list from its introductory sentence, or an exception from the rule it modifies, can change the meaning of retrieved text.

The chunker treats such structures as dependent units and attempts to keep them together. Where a unit must be divided, the necessary context is repeated across the resulting chunks.

### Token-bounded table fragmentation

The first chunking configuration bounded chunk size by word count. This did not adequately account for the embedding model's 1,024-token input limit.

An analysis found 53 chunks exceeding the limit. As a result, 390 table rows, including fee rows, fell outside the text processed by the embedding model.

The revised chunker (v3) uses token-based limits. Table fragments repeat their headers and captions, preserve row context and split exceptionally wide rows by columns when necessary.

| Effect of v3 on the development set | Before | After |
| --- | ---: | ---: |
| Chunks exceeding the embedding limit | 53 | 0 |
| Dense found@5 on lost-row probes | 0.39 | 0.62 |
| Dense found@5 on fee rows | 0.20 | 0.70 |
| Lexical found@5 on lost-row probes | 0.84 | 0.67 |

The change improved dense retrieval on the affected table rows but reduced lexical retrieval performance.

The current lexical ranking uses `ts_rank_cd` without IDF weighting. A short fragment containing a rare value can therefore rank below a neighbouring fragment with greater term density.

IDF-aware lexical scoring remains a planned improvement.

## Answer generation

### Conservative handling of high-risk questions

A fee or deadline extracted from the wrong academic year's circular may be more harmful than an incomplete answer. The current system does not yet establish document applicability or supersession.

A deterministic risk detector identifies questions involving fees, dates, deadlines, eligibility, office holders, contact information and institutional portals. Ambiguous cases are deliberately classified conservatively.

High-risk questions return relevant official document links and an explanation of why a definitive answer cannot be provided.

The recall of the risk detector has not been measured against a manually annotated benchmark.

### Separating generated prose from citations and exact values

The earlier chatbot allowed its language model to generate both answers and source lists. This made it possible to cite material that had not actually been included in the prompt.

The current system supplies numbered evidence passages to the model. Generated references must point to those passages, and citation metadata is resolved by the server.

A deterministic lint screens generated prose for recognised numerical values, dates, amounts, durations, contact information, URLs and unsupported claims about information being absent from the institutional website.

Verified exact values are intended to be supplied through server-filled placeholders backed by structured facts. The placeholder renderer exists, but structured fact extraction has not yet been implemented.

### Entailment verification rather than word overlap

The initial claim verifier measured lexical overlap between a generated sentence and its cited passage.

On a set of 20 development probes, it accepted seven unsupported claims, including negations, incorrect entities and missing conditions. It also rejected faithful paraphrases.

The replacement uses a local natural language inference model, `cross-encoder/nli-deberta-v3-base` (184M parameters, Apache-2.0, pinned revision).

Each generated sentence is treated as a hypothesis and evaluated against windows of its cited passages.

- An entailment score of at least 0.8 in a premise window supports the sentence.
- A contradiction score of at least 0.5 in any checked window rejects the generated prose.
- If the verifier is unavailable, generated prose is not displayed.

| Checker | Correct decisions | Unsupported claims accepted | Faithful claims rejected |
| --- | ---: | ---: | ---: |
| Word overlap | 8/20 | 7 | 3 |
| NLI | 18/20 | 0 | 2 |

The NLI checker takes approximately 100 ms per claim on CPU and can reject faithful generated statements.

These results come from the same small, AI-assisted development probe set, which has not been independently human-validated. The thresholds were selected using development data, so the results should not be interpreted as a general estimate of answer accuracy.

Further details are available in [evaluation.md](evaluation.md).

### Entailment does not override value restrictions

During the first live run with NLI, the generator produced the expressions "one month" and "month-long" when describing processing durations. Both were judged supported by the entailment model.

This exposed a distinction between textual entailment and the application's policy for high-risk information. A statement may be supported by a passage without the system having established that the source is applicable to the user.

Duration expressions were subsequently added to the prose lint.

A higher rate of prose acceptance is therefore not treated as evidence of higher answer accuracy.

### Shared value detection

The prose lint and extractive response guard originally maintained separate lists of patterns. Their behaviour diverged.

For example:

- "Processing takes 3 weeks" and "The fee is 500" were rejected in prose but could appear in excerpts.
- "Submit the form by tomorrow" passed both checks.
- "How long does it take?" was not classified as high risk.

These inconsistencies motivated a shared typed value detector in `core/values.py`.

Generated prose rejects all recognised value kinds. Excerpts and headings with recognised high-risk values are withheld, while their presence in a question contributes to risk classification. Bare numbers are not classified as high-risk values.

The redaction module also uses the shared phone-number detector.

Duration questions are now classified as high risk. Across the 55 development and smoke queries, the change did not move any query between risk classes.

### Request-level resource limits

Independent retries, model calls and verification stages can accumulate latency and external inference cost.

Each request now receives a shared budget of three LLM calls, including retries, a token allowance checked before each call and a default internal deadline of 12 seconds.

The deadline is enforced at stage boundaries, model lock waits, SQL statements and the HTTP response boundary. Provider errors during answer generation fall back to cited excerpts.

A model forward pass already in progress cannot be interrupted, so the deadline is not a hard execution-time guarantee.

The individual limits and their enforcement are documented in [architecture.md](architecture.md#request-budget).

## Retrieval

### Hybrid retrieval with exact vector search

The retrieval pipeline combines full-text search, exact identifier matching and dense embeddings using Reciprocal Rank Fusion.

These channels offer different retrieval signals. Identifier matching is intended to preserve course codes and reference numbers, while dense retrieval captures semantic similarity.

Dense vector search is exact rather than approximate. At the current index size, exact search is sufficiently fast and avoids introducing approximation error into retrieval experiments.

An approximate nearest-neighbour index, such as HNSW, may become appropriate at a larger scale, but its necessity has not yet been established.

### Reranking the fused candidate pool

Initial experiments showed that hybrid rank fusion improved candidate coverage but reduced Hit@5 and MRR compared with dense retrieval alone.

A cross-encoder, `cross-encoder/ms-marco-MiniLM-L-6-v2`, was introduced to rescore the top 30 fused candidates.

| Configuration | Hit@5 | MRR | Recall@20 | Median latency |
| --- | ---: | ---: | ---: | ---: |
| Dense | 0.950 | 0.890 | 0.950 | 92 ms |
| Hybrid | 0.875 | 0.752 | 0.975 | 86 ms |
| Hybrid + reranking | 0.950 | 0.858 | 0.975 | 575 ms |

Reranking restored the Hit@5 lost during fusion while retaining the higher Recall@20. Dense retrieval alone still achieved the highest MRR.

Reranking also performed worse on the four context-dependent queries. The configuration was evaluated once and has not undergone systematic parameter tuning.

Hybrid retrieval is retained primarily for its higher candidate coverage. Robustness to exact identifiers and rare terms is an additional design motivation, although an advantage over dense retrieval on those query categories has not been conclusively demonstrated.

The serving configuration consequently trades additional retrieval latency for broader candidate coverage and recovered early-ranking performance.

## Models and resource allocation

The system was developed on an Apple laptop with 8 GB of memory. Hardware limitations influenced several implementation decisions.

- Document parsing and embedding run in separate processes to limit their combined memory footprint.
- The serving query encoder runs in float16 on MPS. In the numerical comparison performed, its cosine similarity to float32 was at least 0.999999. Stored embeddings remain unchanged.
- The NLI verifier runs on CPU. Running it on MPS alongside the encoder pushed the machine into swap, increasing query encoding latency to 4–12 seconds.
- The reranker runs on MPS. The measured latency for 30 passages was 135 ms on MPS and 723 ms on CPU, with identical scores in the comparison.

| Role | Model | Execution |
| --- | --- | --- |
| Embeddings | `BAAI/bge-m3` | Local, pinned revision |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Local, pinned revision |
| Claim verification | `cross-encoder/nli-deberta-v3-base` | Local, pinned revision |
| Answer generation | `openai/gpt-oss-120b` | Groq API |
| Query understanding | `openai/gpt-oss-20b` | Groq API, complex questions only |

Provider-side tools, including browsing and code execution, are disabled. Model identifiers, token limits and reasoning effort are configured in `config/llm.py`.

The reported timings are measurements from the development environment, not general hardware-independent performance guarantees.

## Query planning

### Rule-based planning with selective model refinement

A single retrieval query works reasonably well for straightforward questions such as "How do I get a transcript?"

It becomes less suitable when a question contains several independent requirements. For example, a comparison of the 2014 and 2019 attendance regulations may retrieve several passages from one document while overlooking the other.

Every question is now represented by a typed `QueryContract`, initially constructed through deterministic rules.

Comparisons, multi-part questions, questions with constraints across multiple dimensions and sufficiently long questions can receive refinement through one schema-constrained call to `gpt-oss-20b`.

Navigation, simple identifier lookups, straightforward questions and questions already classified as high risk do not require this planner call.

The invocation policy is deterministic. A separate model is not used to decide whether semantic planning is necessary.

The rule-based planner can miss implicit structure, such as comparisons expressed through "stricter than". Semantic refinement improves coverage of such constructions, but introduces approximately 0.7–1.8 seconds of additional latency per invoked call. The median in the final comparison experiment was 0.9 seconds.

### Separating interpretation from execution

Giving a language model unrestricted control over retrieval operations can introduce unsupported constraints, unregistered operations and inconsistent risk decisions.

The semantic planner instead fills a closed schema containing the question's goal, output type, quoted parts, constraints, flags and risk categories.

Application code validates that the proposed parts and constraints are grounded in the redacted question, normalises their values and retains constraints identified by the deterministic rules.

Risk categories are combined rather than replaced. The planner cannot lower an existing risk classification. Invalid model output falls back to the rule-based contract.

The deterministic compiler selects execution templates, operators, dependency order, retrieval bounds and permission to generate prose.

Grounding is not always restricted to contiguous spans of the question. Abbreviated comparisons may require reconstructing a part using words distributed across the input. Word-level grounding accommodates these cases while restricting the introduction of new words.

This is weaker than contiguous-span grounding and does not independently guarantee correct interpretation.

### Independent evidence groups

A shared retrieval pool can favour one side of a comparison or one part of a multi-part question. The resulting answer may appear complete even when evidence for another part is missing.

Each evidence group therefore searches the same pinned snapshot independently, receives an equal share of the evidence budget and undergoes its own sufficiency assessment.

A missing group receives one corrective search. If the evidence remains missing, the response identifies the incomplete comparison and does not generate comparative prose.

The additional retrieval and reranking operations increase latency. Each group is limited to one initial search and one corrective search.

### Capability-aware execution

Some questions resemble ordinary text queries but require operations that the system does not currently support.

Comparing MBA fees across academic years, for example, requires verified values and potentially numerical computation. An eligibility question may require structured conditions and knowledge of the applicable regulation.

The compiler checks the capabilities required by the query contract before selecting an answer path.

When those capabilities are unavailable, execution abstains and returns relevant source documents for each evidence group rather than attempting to simulate the missing functionality through generated prose.

### Temporal constraints influence ranking rather than filtering

A query referring to the 2019 regulations should prioritise documents from that edition. However, many institutional documents lack reliable machine-readable applicability metadata.

Strict year filtering could therefore remove relevant documents simply because their temporal information has not been extracted.

The query contract distinguishes academic year, admission batch, publication year and document edition.

When an explicit year is present, the candidate pool is doubled and documents naming the requested year are prioritised. Evidence that does not establish an explicit constraint is labelled rather than excluded solely on that basis.

The risk detector (`risk-rules-v4`) also distinguishes years identifying a batch or document edition from requests for exact dates.

This approach improves the visibility of documents matching the requested year without treating publication or retrieval dates as proof of applicability.

## Planned work

The following capabilities remain outside the current implementation.

- **Structured fact extraction.** Deterministic table lookup through dimensions, table selection, row and column resolution, header, unit, year and footnote checks, followed by `Decimal` arithmetic where needed. Verified values would be returned through server-filled placeholders with cell-level citations. High-risk records would require manual review before becoming answerable.

- **Document applicability.** Explicit effective dates, supersession relationships and withdrawal evidence, represented through versioned metadata.

- **Conversational queries and structured operators.** Resolve follow-up questions using explicit previous turns. Extend T-FACT, T-TABLE, T-ELIG, T-ENUM and T-HOP to operate on verified records.

- **Retrieval improvements.** Introduce IDF-aware lexical ranking and query-time reconstruction of complete tables from their fragments.

- **Evaluation.** Construct a manually annotated benchmark and conduct a controlled comparison with the earlier chatbot using the same frozen corpus.

- **Corpus expansion.** Incrementally process and index the remaining crawled documents.

## Related documentation

- [Architecture](architecture.md)
- [Data pipeline](data-pipeline.md)
- [Evaluation](evaluation.md)
- [Development](development.md)