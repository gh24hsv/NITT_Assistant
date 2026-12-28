# Evaluation

This document presents experiments on retrieval quality, claim verification and query planning, along with functional checks of the answer routes.

The experiments compare alternative system configurations using development data. End-to-end answer accuracy on a human-annotated benchmark remains to be evaluated.

The corresponding run reports are available in `eval/reports/`.

## Provenance of the evaluation data

The queries, relevance labels, probe cases and smoke items were drafted during development with an AI coding assistant using the parsed documents. They are marked `provenance: unvalidated_draft` and have not been manually verified.

- These are development data, not a held-out test set. The documents they refer to were also used to design the system.
- Retrieval relevance is judged at the document level.
- Results compare the behaviour of system configurations rather than estimate real-world answer quality.

`contracts/bench.py` defines the schema for manually annotated items. An item without recorded human verification cannot be assigned to a benchmark split or treated as gold. The `eval/bench/` directory is reserved for such items.

## Retrieval

Report: `eval/reports/2026-12-07-a6-retrieval-dev-rerank.json`. The corresponding CPU measurements are in `2026-12-07-a6-retrieval-dev-rerank-cpu.json`.

```bash
uv run python -m eval.retrieval --queries eval/drafts/retrieval-dev-a6-v1.jsonl \
  --snapshot-label a6-dev-v3chunks --out eval/reports/<name>
```

The development set contains 44 queries: 40 with at least one labelled relevant document and four concerning topics absent from the indexed documents.

Metrics are calculated at the document level over the 40 answerable queries:

- **Hit@k:** fraction of queries with at least one relevant document in the top k results.
- **Recall@k:** mean fraction of a query's relevant documents retrieved in the top k results.
- **MRR:** mean reciprocal rank of the first relevant document, evaluated within the top 20 results.

| Mode | Hit@5 | Recall@5 | Recall@10 | Recall@20 | MRR | Median latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lexical (FTS + identifier) | 0.675 | 0.617 | 0.812 | 0.850 | 0.502 | 27 ms |
| Dense (BGE-M3) | 0.950 | 0.938 | 0.938 | 0.950 | 0.890 | 92 ms |
| Hybrid (RRF) | 0.875 | 0.867 | 0.925 | 0.975 | 0.752 | 86 ms |
| Hybrid + rerank | 0.950 | 0.925 | 0.975 | 0.975 | 0.858 | 575 ms |

Hit@5 and MRR by query category (`n` is the number of queries):

| Category | n | Dense | Hybrid | Hybrid + rerank |
| --- | ---: | ---: | ---: | ---: |
| Admissions and regulations | 8 | 1.00 / 0.76 | 0.88 / 0.81 | 1.00 / 0.91 |
| Fee tables | 7 | 1.00 / 1.00 | 0.86 / 0.87 | 1.00 / 0.93 |
| Semantic paraphrase | 8 | 0.88 / 0.88 | 0.88 / 0.79 | 1.00 / 0.84 |
| PDF content | 6 | 1.00 / 1.00 | 1.00 / 0.76 | 1.00 / 1.00 |
| Exact identifiers | 5 | 1.00 / 1.00 | 1.00 / 0.85 | 1.00 / 1.00 |
| Context-dependent | 4 | 0.75 / 0.75 | 0.75 / 0.50 | 0.50 / 0.41 |
| Calendar | 2 | 1.00 / 0.75 | 0.50 / 0.22 | 1.00 / 0.60 |

### Observations

Hybrid retrieval without reranking performed worse than dense retrieval on Hit@5 and MRR, despite improving Recall@20. One possible contributor is the lack of IDF weighting in `ts_rank_cd`, combined with equal-weight rank fusion.

Reranking recovers Hit@5 while retaining hybrid retrieval's Recall@20. Its MRR remains below dense retrieval alone, and it performs worse on context-dependent queries. These queries include follow-ups requiring conversational context, which the system does not currently support.

Hybrid retrieval with reranking is the serving configuration because it retains the highest Recall@20 while recovering Hit@5. Identifier matching also provides a complementary retrieval signal, although its advantage over dense retrieval has not been established on this development set.

The reranker adds a median of 492 ms on MPS and 1.8 s on CPU. The configuration was measured once and was not tuned against these queries.

For the four absent-topic queries, the median top dense cosine similarity was 0.60, compared with 0.70 for answerable queries. The evidence gate uses a threshold of 0.6, which only partially separates the two groups. Abstention also depends on the sentence-overlap check.

### Table fragments

Report: `eval/reports/2026-12-05-a6-table-truncation-probes.json`.

The probes were constructed from table rows that fell beyond the embedding model's input limit under the word-bounded chunker (v2).

| Metric | v2 | v3 |
| --- | ---: | ---: |
| Dense found@5 on affected rows | 0.39 | 0.62 |
| Dense found@5 on fee rows | 0.20 | 0.70 |
| Lexical found@5 on affected rows | 0.84 | 0.67 |

Token-bounded table fragmentation improved dense retrieval on the affected rows, particularly fee rows, but reduced lexical retrieval performance.

Document-level dense retrieval on the 44-query development set remained unchanged.

The motivation for the chunking change and its implementation are described in [design-decisions.md](design-decisions.md) and [data-pipeline.md](data-pipeline.md).

## Claim verification

Report: `eval/reports/2026-12-07-verifier-cases-v1.json`, generated by `eval/verifier_cases.py` over `eval/verifier/cases-v1.jsonl`.

The evaluation contains 20 cases, each pairing a sentence with a passage from the index.

| Kind | Cases | Expected |
| --- | ---: | --- |
| Faithful paraphrase | 4 | supported |
| Unsupported detail | 3 | unsupported |
| Contradiction | 3 | contradicted |
| Wrong entity | 3 | not supported |
| Negation | 2 | not supported |
| Missing condition | 3 | not supported |
| Unsupported exact value | 2 | rejected by the lint |

The NLI-based checker is compared with the earlier word-overlap approach.

| Checker | Correct | Unsupported claims accepted | Faithful claims rejected | Median time per claim |
| --- | ---: | ---: | ---: | ---: |
| NLI (`nli-deberta-v3-base`, CPU) | 18 / 20 | 0 | 2 | 97 ms |
| Word overlap | 8 / 20 | 7 | 3 | < 1 ms |

Peak resident memory with the NLI model loaded on CPU was 814 MB.

The two NLI errors were faithful paraphrases classified as neutral. These false rejections trigger extractive fallback, trading response fluency and potentially completeness for more conservative generation.

The improvement over word overlap is substantial on these probes, particularly for unsupported claims. However, the verification thresholds were selected using development data, and their performance on a held-out benchmark has not been established.

## Query planner against the rule router

Report: `eval/reports/2026-12-10-planner-vs-rules.json`.

The experiment uses `eval/planner/planner-v1.jsonl`, containing 25 questions and expectations drafted with AI assistance and not manually verified.

```bash
python -m eval.planner --pause 4
```

Each question runs through the full engine twice on snapshot 4:

- With rule-based query contracts only.
- With the semantic planner enabled (`openai/gpt-oss-20b`, strict `json_schema` output, live Groq calls).

Prose generation is disabled in both conditions, isolating differences in planning and their downstream effects.

| Measure | Result |
| --- | --- |
| Planner invoked | 12 of 25 |
| Planner calls avoided | 13: navigation, simple, high-risk, follow-up and enumeration questions |
| Planner output used / rejected | 11 / 1; rejected output fell back to the rule contract |
| Planner latency | Median 916 ms, maximum 1,321 ms |
| Planner tokens | 14,035 total, approximately 1,170 per call |
| LLM calls per request | At most 1; planner only |
| Contracts changed by the planner | 5 of 25 |
| Routes changed | 4 of 25 |
| Agreement with drafted invocation expectations | Rules 12 / 24, planner 24 / 24 |
| Agreement with drafted group counts | Rules 11 / 12, planner 12 / 12 |

End-to-end latency for questions that invoked the planner was a median of 1.5 s with rules only and 1.6 s with the planner. Grouped retrieval runs in both conditions.

Questions that skipped the planner took a median of 0.1 s in both configurations.

### Route changes

**Improvement (p10).** "Are the social media guidelines for students stricter than the hostel rules?"

The rules could not decompose the implicit comparison. The semantic planner produced a two-group comparison, both evidence groups were established, and the response presented evidence for both sides. The rule-only configuration returned insufficient evidence.

**Regression (p12).** A two-part question ending in "How do I register for the supplementary examination?"

The semantic planner escalated the question to deadline, eligibility and portal risk. Consequently, the system abstained rather than answering both parts.

The prompt was revised once to clarify that asking how a procedure works does not necessarily constitute a high-risk question. The escalation persisted. Risk escalation remains permitted by design.

**Neutral changes (p13, p15).** These questions were escalated to portal and contact risk, respectively. Both returned insufficient evidence under the rule-only configuration. With the semantic planner, they returned document links instead.

### Other observations

The 20B model sometimes decomposes "regulations 2014 and 2019" into the bare parts "2014" and "2019". Such parts inherit labels from the rule-based contract. Elided labels such as "B.Tech regulations 2019" are accepted when every word occurs in the original question.

Model output varies between runs even at temperature 0. Across three runs, p13 and p15 were escalated in some runs but not others.

An earlier run exposed a sufficiency bug: "SQL" in a prompt injection sentence was extracted as an identifier and required in every evidence group. As a result, both groups were classified as missing.

The implementation now requires each evidence group to contain only the identifiers named by its own retrieval query. A unit test covers this case. In the final run, both groups were established, and the injected sentence did not enter either group.

The comparison "MS regulations 2017 vs MS regulations 2018" remained insufficient under both configurations. The short group queries achieved a dense cosine similarity of 0.588 against the indexed MS regulations, below the 0.6 evidence threshold.

The experiment demonstrates where semantic planning changes query interpretation, including both beneficial and unnecessary changes. Agreement with drafted expectations should not be interpreted as independently measured planning accuracy.

## Functional smoke checks

Report: `eval/reports/2026-12-07-smoke-v1-prose-nli-rerank.json`.

The report was generated using `eval/smoke.py --prose --pause 20` over `eval/smoke/smoke-v1.jsonl`.

Each of the 11 items checks that the question follows an expected route and that every citation resolves to evidence in the pinned snapshot with a matching URL and content hash.

| Item | Route | Prose |
| --- | --- | --- |
| PDF question (transcripts) | text, excerpts | Rejected twice: too few supported sentences |
| HTML question (first-year support) | text, generated | Verified on the second attempt; the first was rejected by the duration lint |
| Exact identifier (JoSAA/CSAB) | text, generated | Verified |
| Navigational (hostels page) | navigate | None |
| Procedure (thesis evaluation) | text, generated | Verified on the second attempt; the first contained sentences without markers |
| Temporal (calendar 2026-27) | abstain, high risk | None |
| Fee table (B.Tech 2025) | abstain, high risk | None |
| Absent topic (swimming pool) | insufficient evidence | None |
| Attendance requirement | abstain, high risk | None |
| Follow-up ("when is it due?") | abstain, high risk | None |
| Redaction (roll number + transcript) | text, excerpts | Rejected: one claim contradicted by the cited fee table (0.81) |

All 11 functional checks passed. Three of the five text answers passed prose verification, while the remaining two fell back to excerpts.

Text answers took 4.6–8.0 s end to end, including the Groq call. Navigation took 51 ms.

An earlier run, before spelled-out durations were added to the lint, accepted generated prose for all five text answers. Two contained durations that the updated policy rejects. The higher acceptance rate therefore did not represent better compliance with the answer policy.

### Smoke checks with semantic planning

Report: `eval/reports/2026-12-10-smoke-v1-planner.json`.

The smoke suite was repeated with the semantic planner enabled (`eval/smoke.py --planner`) and prose generation disabled.

All 11 items followed an expected route with valid citations.

The follow-up "when is it due?" now receives a request for the full question, using the `insufficient_evidence` route rather than a high-risk abstention.

These checks establish expected routing and citation integrity for the tested cases. They do not measure the semantic correctness of the answers.

## Automated tests

`make check` runs Ruff, `mypy --strict` and pytest.

The reported local suite contains 542 tests, with none skipped. Database tests fail rather than skip when PostgreSQL is unavailable. No test contacts the live institutional website.

GitHub Actions (`.github/workflows/ci.yml`) is configured to use the locked environment without secrets:

- Linting, type checking and 348 unit tests.
- 191 integration, invariant and regression tests against a PostgreSQL 16 and pgvector service container.

Three tests marked `models` require cached Docling weights. CI deselects these tests and lists them in the job summary. No live LLM calls are made.

### Test coverage

| Area | Properties tested |
| --- | --- |
| Evidence consistency | Immutability and snapshot isolation |
| Database schema | Schema classification, grant contracts and least-privilege roles |
| Migrations | Ordering and checksum validation |
| Crawling | Scope, network safety, frontier ordering, resumption and regression cases from the earlier chatbot |
| Ingestion | Idempotence, quarantine and configuration identity |
| Retrieval | Snapshot scoping, reranking scope and fallback behaviour |
| Query planning | Deterministic fast paths, planner output validation, grounding, prompt injection handling, risk escalation without downgrade, unsupported capabilities, temporal constraints, comparison decomposition, missing groups and snapshot consistency |
| Planner failure handling | Timeouts, HTTP 429 responses, budget exhaustion and fallback to rule-based contracts |
| Answer verification | Prose lint, NLI decisions, fail-closed behaviour and request budgets |
| Value detection | Shared detector across prose, excerpts, headings and questions, including durations, relative dates, contextual amounts, eligibility thresholds and contact information |
| Privacy | Redaction of planner requests, retrieved evidence, retries and execution traces using synthetic identifiers |
| Deadline handling | Bounded model waits, SQL statement timeouts, verification deadline checks and token checks before model calls |
| API | Response contracts, SSE handling and prevention of generated prose being streamed before verification |

Model-provider responses are mocked in the automated planner and answer-generation tests.

The automated suite tests implementation behaviour and architectural constraints, complementing the retrieval and model-based experiments reported above.