-- 0005: ingest provenance and explicit processing outcomes (SPEC 2, 4.2; D-021).
-- Additive only: new nullable or defaulted columns on version tables and one new
-- append-only table. ADD COLUMN with a constant default fires no row triggers.

-- Each fetch_log row points back at the crawl manifest record it was loaded from, so a
-- reload of the same manifest is idempotent and every fetch stays traceable to its run.
ALTER TABLE fetch_log
    ADD COLUMN crawl_run_id    text,
    ADD COLUMN crawl_record_id int CHECK (crawl_record_id >= 1),
    ADD CONSTRAINT fetch_log_crawl_record_pair
        CHECK ((crawl_run_id IS NULL) = (crawl_record_id IS NULL)),
    ADD CONSTRAINT fetch_log_crawl_record_unique UNIQUE (crawl_run_id, crawl_record_id);

-- Parser diagnostics (page counts, OCR, tables, cross-check agreement, timings, quality
-- reasons, known limitations). Written once with the revision.
ALTER TABLE parse_revision ADD COLUMN diagnostics jsonb NOT NULL DEFAULT '{}'::jsonb;

-- Typed block attributes: source label, table dimensions, list markers, OCR flag and
-- the second-extractor cross-check for tables.
ALTER TABLE block ADD COLUMN attrs jsonb NOT NULL DEFAULT '{}'::jsonb;

-- One row per processing outcome per stage. Failures that produce no derived row
-- (an exception while parsing, a missing raw object) are recorded here, so no selected
-- document disappears silently. Append-only; ids are plain columns, not FKs, so the log
-- never pins version rows against garbage collection.
CREATE TABLE ingest_event (
    event_id          bigserial PRIMARY KEY,
    run_label         text NOT NULL,
    stage             text NOT NULL CHECK (stage IN ('load', 'parse', 'chunk', 'embed', 'snapshot')),
    outcome           text NOT NULL
        CHECK (outcome IN ('created', 'reused', 'quarantined', 'failed', 'skipped')),
    raw_sha256        char(64) CHECK (raw_sha256 ~ '^[0-9a-f]{64}$'),
    doc_version_id    bigint,
    parse_revision_id bigint,
    config_hash       char(64) CHECK (config_hash ~ '^[0-9a-f]{64}$'),
    detail            jsonb NOT NULL DEFAULT '{}'::jsonb,
    recorded_at       timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX ingest_event_by_run ON ingest_event (run_label, stage);
CREATE INDEX ingest_event_by_doc ON ingest_event (doc_version_id);

CREATE TRIGGER ingest_event_immutable BEFORE UPDATE OR DELETE ON ingest_event
    FOR EACH ROW EXECUTE FUNCTION forbid_mutation();
CREATE TRIGGER ingest_event_no_truncate BEFORE TRUNCATE ON ingest_event
    FOR EACH STATEMENT EXECUTE FUNCTION forbid_truncate();

REVOKE ALL ON ingest_event FROM PUBLIC;
GRANT SELECT ON ingest_event TO nitt_app, nitt_ingest, nitt_maintenance;
GRANT INSERT ON ingest_event TO nitt_ingest;
GRANT USAGE ON ALL SEQUENCES IN SCHEMA public TO nitt_ingest;
GRANT DELETE ON ingest_event TO nitt_maintenance;
