# Data pipeline

The offline pipeline turns public web pages and PDFs into a published, immutable snapshot.
Each stage is a separate command. It can be interrupted and re-run, and it records an
outcome for every document.

```text
crawl freeze ─► crawl verify ─► crawl finalize ─► ingest load ─► parse ─► chunk ─► embed ─► snapshot --publish
   (files under $NITT_DATA_DIR)                     (rows in PostgreSQL)
```

## 1. Acquisition

`python -m ingest.crawl` is a policy-driven crawler. Each policy is a TOML file in
`config/crawl/`. `pilot-2026-12.toml` and `corpus-2026-12.toml` share scope and rules, and
differ only in budgets. A test enforces that parity.

- **Scope.**
  - Only allowlisted hosts are fetched, over https. Plain `http://` links to those hosts
    are upgraded.
  - CMS action URLs, navigation queries and unsupported media types are excluded and
    recorded.
  - Only HTML and PDF are stored. Word and Excel files are recorded as `unsupported_type`.
- **Politeness.** robots.txt is followed (RFC 9309: 4xx allows all, 5xx disallows all), including its Crawl-delay. The
  crawler sends one request at a time with at least 1 s between requests to a host, honours `Retry-After` up to a limit, and enforces
  byte, time and document budgets that hold across resumes.
- **Network safety.** The HTTP backend resolves each host itself, refuses non-public
  addresses, and connects to the address it validated, so DNS rebinding cannot redirect a
  connection. TLS verification is unchanged.
- **Order.** Seeds are fetched first. After that, the next URL comes from the category
  furthest below its weighted share of the fetches so far. A strict priority order was
  tried first: in the pilot, three categories used the entire budget and 11 of 14 seeds
  were never fetched.
- **Records.** Every URL the crawler meets gets exactly one manifest record: `fetched`,
  `excluded`, `robots_disallowed`, `failed` or `skipped`, with a reason.

### Content-addressed storage

Each fetched body is written once to `objects/sha256/ab/cd/<sha256>`. The manifest
(`manifest.jsonl`) is append-only and has a recorded checksum. A run that stops (budget, server
back-off, interruption) resumes from its checkpoint, and it cannot resume under a different
policy, because the policy hash is stored with the run.

- `verify` re-hashes every object against the manifest.
- `finalize` seals a verified run as a read-only corpus directory with `CORPUS.json`
  (policy hash, manifest hash, code commit) and `SHA256SUMS`. It refuses runs made with
  uncommitted code and runs whose manifest changed after they stopped.

### The current corpus

`corpus-2026-12` was crawled with `corpus-2026-12.toml` on 2026-12-05. It took 1.5 h and
downloaded 3.09 GB.

| Item | Count |
| --- | --- |
| Manifest records | 7,686 (fetched 4,000, excluded 3,477, failed 147, skipped 62) |
| Fetched documents | 4,000 (3,217 PDF and 783 HTML records) |
| Unique stored objects | 3,524 |
| Failed fetches | 147, all HTTP 404 |

The 404s are mostly old viva-voce notices, 2015–2018 curricula and faculty CVs. None is a
current fee, deadline, eligibility, contact or portal page. The crawl stopped at its
4,000-document cap, so coverage is not exhaustive. Known gaps:

- 223 Word files were excluded, 15 of them forms with no PDF version.
- External portals (examinations, recruitment, JoSAA/CSAB, Google Forms) are out of scope.

## 2. Loading

`ingest load` reads a selection file and inserts `source`, `fetch_log` and
`document_version` rows. The selection is a JSON `documents` list of
`{raw_sha256, source_run, source_record_id}`; see `eval/devsets/a6-dev-2026-12-v1.json`.

- The manifest is verified against its checksum, and each object against its sha256.
- Loading is idempotent: a fetch is identified by its (run, record) pair.
- Equal bytes at two URLs give one raw object and two sources. Nothing is collapsed.

## 3. Parsing

`ingest parse` converts each document version into typed blocks: heading, paragraph,
list item, table and so on. Each block has a page and a bounding box.

**PDF** goes through Docling with TableFormer in ACCURATE mode. FAST mode changed cell
counts on 2 of 3 fee tables tested. Bitmap regions are OCR'd (RapidOCR). PyMuPDF extracts
each page's text layer independently, and the numbers in every Docling table are checked
against it.

**HTML.** The site's template regions (breadcrumbs, navigation, sidebars, footer) are
removed by selector before parsing. Repeated text is never removed by heuristics.

**Dependencies.** Some blocks only make sense together. These links are recorded as block
dependencies:

- a list together with its lead-in;
- an "unless" or "provided that" paragraph together with the rule it qualifies;
- a footnote together with its table.

**Quarantine.** A revision is stored but never indexed when:

- it yields less than 40 characters of content, or less than 30 characters per PDF page;
- a table with 5 or more numbers agrees with the PyMuPDF text layer on less than 90 % of
  its digits;
- OCR confidence is below 0.5;
- conversion was partial.

Each revision is keyed by parser, parser version (Docling, docling-core, models, PyMuPDF and
implementation) and a hash of the parse settings. Re-running with the same settings reuses
the revision. Changing a setting adds a new revision beside the old one.

**Known parser limitations.** These are recorded per document in `parse_revision.diagnostics`:

- multi-row table headers are flattened in the table text;
- merged cells are not expanded into dimensions;
- tables that span pages are not stitched;
- footnotes are linked to tables, not cells;
- OCR'd tables have no second extractor;
- pictures without text are not indexed.

## 4. Chunking

`ingest chunk` builds chunks under a chunking configuration. The default is `nitt-chunk-v3`.

- **Header.** Each chunk has a deterministic header that gives its heading path:
  `document title > heading > sub-heading`.
- **Size.** A chunk targets 220 words and holds at most 380. Dependency units are packed
  whole, and only a unit over the limit is divided.
- **Token bound** (v3). Header plus body must fit the embedder's input limit of 1,024
  tokens, counted with the embedding model's own tokenizer.
- **Large tables.** A table over the bound becomes fragments:
  - header rows, caption and footnotes are repeated in each fragment;
  - rows are never cut;
  - an over-wide row is split by columns, with the row label repeated;
  - each fragment names its rows, for example `(table rows 20-24 of 24)`, and links the
    complete table block.
- **Identifiers.** Course codes, reference numbers and degree abbreviations are extracted
  into `chunk.identifiers`. The same function runs on queries.

The previous configuration, v2, had no token bound. In it, 53 chunks exceeded the
embedding input, and 390 of their 1,268 table rows never reached the embedder.

## 5. Embedding

`ingest embed` encodes `header + body` with BGE-M3 dense vectors: 1024 dimensions,
normalised, cosine. The weights are pinned to a Hugging Face commit and loaded only from
the local cache.

- The embedding config hash covers the model, revision, dimensions, normalisation, input
  template and input limit.
- Before encoding, the stage reuses the vector of any identical chunk already embedded
  under the same config. Switching from v2 to v3 copied 1,742 of 1,914 vectors and
  computed 172.
- Parsing and embedding run in separate processes, so Docling and BGE-M3 are never in
  memory together.

## 6. Snapshot publication

`ingest snapshot --publish` builds a staging snapshot from the selected documents' parse
revisions, chunking config and embedding config, validates it, and publishes it. Validation
checks:

- every member is `ok`;
- every member has chunks in the snapshot's chunking config, and every chunk has a vector;
- coverage drops by less than 2 % against the previous snapshot;
- the quarantine fraction is at most 25 %.

Checks that cannot apply yet, such as the supersession cycle check, are reported as
`not_applicable`, never as passed. Publishing makes the snapshot current. Earlier snapshots
stay published and unchanged.

## The development index

The index used by the application is snapshot 4 (`a6-dev-v3chunks`). It covers 93 documents
from `eval/devsets/a6-dev-2026-12-v1.json`, chosen by hand to cover difficult layouts and
document types: scanned PDFs, long regulations, fee tables, HTML tables and procedures. It
is a development subset, not a random sample.

| Item | Count |
| --- | --- |
| Documents | 93 (63 PDF, 30 HTML) |
| PDF pages | 785 |
| Blocks | 9,514 (966 tables) |
| Chunks / vectors | 1,914 / 1,914 (none truncated, none missing) |

Processing measurements were taken on an 8 GB Apple M-series laptop. The parse figure is
from the original v2 run of the same documents.

| Stage | Time | Peak RSS |
| --- | --- | --- |
| Parse (730 PDF pages; 12 documents reused) | 7,470 s (10.2 s per PDF page) | 1.87 GB |
| Embed (BGE-M3 on MPS, batch 16) | 1,817 s | 0.76 GB |

At the measured parse rate, the full corpus (about 40,000 PDF pages) would take on the
order of 115 hours. This is a projection, not a measurement.
