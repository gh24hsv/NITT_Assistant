-- 0004: retrieval representations, finalised before A6 (SPEC 2 "Retrieval representations";
-- D-005, D-006, D-015, D-020).
--
-- * chunk gains generated full-text columns ('simple' and 'english') and indexes for the
--   lexical and exact-identifier channels (SPEC 5.5).
-- * embedding_config identifies one embedding representation (model, revision, dimensions,
--   input construction); chunk_embedding holds one vector per chunk per config. There is no
--   embedding column on chunk, so models are never mixed silently.
-- * snapshot_embedding_config selects exactly one embedding config per snapshot, alongside
--   snapshot.chunking_config_id. A snapshot with documents cannot be published without both.
-- All three new tables are immutable or staging-only, with the same triggers and grants as 0003.

-- Lexical channel: generated, so the FTS text can never drift from header + body.
ALTER TABLE chunk
    ADD COLUMN fts_simple tsvector
        GENERATED ALWAYS AS (to_tsvector('simple', header_det || ' ' || body)) STORED,
    ADD COLUMN fts_english tsvector
        GENERATED ALWAYS AS (to_tsvector('english', header_det || ' ' || body)) STORED;
CREATE INDEX chunk_fts_simple ON chunk USING gin (fts_simple);
CREATE INDEX chunk_fts_english ON chunk USING gin (fts_english);
CREATE INDEX chunk_identifiers ON chunk USING gin (identifiers);
CREATE INDEX chunk_by_revision_and_config ON chunk (parse_revision_id, chunking_config_id);

-- One embedding representation. config_hash is computed by the application over the
-- canonical JSON of every field that changes vectors (model, revision, dims, normalisation,
-- max input tokens, input template, params) and makes identical configs collide.
CREATE TABLE embedding_config (
    embedding_config_id bigserial PRIMARY KEY,
    model_id            text NOT NULL,
    model_revision      text NOT NULL,          -- exact weights (e.g. a Hugging Face commit)
    dims                int NOT NULL CHECK (dims > 0),
    normalized          boolean NOT NULL,
    max_input_tokens    int NOT NULL CHECK (max_input_tokens > 0),
    input_template      text NOT NULL,          -- how header and body become the model input
    params              jsonb NOT NULL DEFAULT '{}'::jsonb,
    config_hash         char(64) NOT NULL UNIQUE CHECK (config_hash ~ '^[0-9a-f]{64}$'),
    created_at          timestamptz NOT NULL DEFAULT now()
);

-- One vector per chunk per embedding config. Exact cosine search runs over these rows with
-- SQL pre-filters; an ANN index is deferred (SPEC 9: HNSW only if latency requires it).
CREATE TABLE chunk_embedding (
    chunk_id            bigint NOT NULL REFERENCES chunk,
    embedding_config_id bigint NOT NULL REFERENCES embedding_config,
    embedding           vector NOT NULL,
    PRIMARY KEY (chunk_id, embedding_config_id)
);
CREATE INDEX chunk_embedding_by_config ON chunk_embedding (embedding_config_id);

CREATE FUNCTION check_embedding_dims() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    expected int;
BEGIN
    SELECT dims INTO expected FROM embedding_config
     WHERE embedding_config_id = NEW.embedding_config_id;
    IF vector_dims(NEW.embedding) IS DISTINCT FROM expected THEN
        RAISE EXCEPTION 'embedding has % dimensions, config % expects %',
            vector_dims(NEW.embedding), NEW.embedding_config_id, expected;
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER chunk_embedding_dims
    BEFORE INSERT ON chunk_embedding
    FOR EACH ROW EXECUTE FUNCTION check_embedding_dims();

-- Exactly one embedding config per snapshot (D-015). Staging-only like other membership.
CREATE TABLE snapshot_embedding_config (
    snapshot_id         bigint PRIMARY KEY REFERENCES snapshot ON DELETE RESTRICT,
    embedding_config_id bigint NOT NULL REFERENCES embedding_config ON DELETE RESTRICT
);
CREATE TRIGGER snapshot_embedding_config_guard
    BEFORE INSERT OR UPDATE OR DELETE ON snapshot_embedding_config
    FOR EACH ROW EXECUTE FUNCTION guard_snapshot_membership();

-- Publication now also requires the embedding representation when the snapshot has
-- documents. The rest of the function is unchanged from 0002.
CREATE OR REPLACE FUNCTION guard_snapshot() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'INSERT' THEN
        IF NEW.state <> 'staging' THEN
            RAISE EXCEPTION 'I2: snapshots are created as staging, not %', NEW.state;
        END IF;
        RETURN NEW;
    END IF;

    IF TG_OP = 'DELETE' THEN
        IF NOT in_gc_maintenance() THEN
            RAISE EXCEPTION 'I2: snapshots are deleted only by garbage collection';
        END IF;
        IF OLD.state = 'published' OR cardinality(OLD.pinned_by) > 0
           OR EXISTS (SELECT 1 FROM app_state WHERE current_snapshot = OLD.snapshot_id) THEN
            RAISE EXCEPTION 'I2: snapshot % is published, pinned or current', OLD.snapshot_id;
        END IF;
        RETURN OLD;
    END IF;

    -- UPDATE
    IF NEW.snapshot_id <> OLD.snapshot_id OR NEW.created_at <> OLD.created_at THEN
        RAISE EXCEPTION 'I2: snapshot identity cannot change';
    END IF;
    IF OLD.state = 'staging' THEN
        IF NEW.state = 'retired' THEN
            RAISE EXCEPTION 'I2: a staging snapshot cannot be retired before publication';
        END IF;
        IF NEW.state = 'published'
           AND EXISTS (SELECT 1 FROM snapshot_parse_revision WHERE snapshot_id = NEW.snapshot_id) THEN
            IF NEW.chunking_config_id IS NULL THEN
                RAISE EXCEPTION 'I2: snapshot % has documents but no chunking_config_id',
                    NEW.snapshot_id;
            END IF;
            IF NOT EXISTS (SELECT 1 FROM snapshot_embedding_config
                            WHERE snapshot_id = NEW.snapshot_id) THEN
                RAISE EXCEPTION 'I2: snapshot % has documents but no embedding config',
                    NEW.snapshot_id;
            END IF;
        END IF;
        RETURN NEW;
    END IF;
    -- published or retired: frozen except retirement and GC pins
    IF NEW.published_at IS DISTINCT FROM OLD.published_at
       OR NEW.parent_id IS DISTINCT FROM OLD.parent_id
       OR NEW.chunking_config_id IS DISTINCT FROM OLD.chunking_config_id
       OR NEW.label IS DISTINCT FROM OLD.label THEN
        RAISE EXCEPTION 'I2: published snapshot % is frozen', OLD.snapshot_id;
    END IF;
    IF NEW.state <> OLD.state THEN
        IF NOT (OLD.state = 'published' AND NEW.state = 'retired') THEN
            RAISE EXCEPTION 'I2: illegal snapshot transition % -> %', OLD.state, NEW.state;
        END IF;
        IF EXISTS (SELECT 1 FROM app_state WHERE current_snapshot = OLD.snapshot_id) THEN
            RAISE EXCEPTION 'I2: the current snapshot % cannot be retired', OLD.snapshot_id;
        END IF;
    END IF;
    RETURN NEW;
END;
$$;

-- I1 for the new version tables; no TRUNCATE on any of the new tables.
CREATE TRIGGER embedding_config_immutable BEFORE UPDATE OR DELETE ON embedding_config
    FOR EACH ROW EXECUTE FUNCTION forbid_mutation();
CREATE TRIGGER chunk_embedding_immutable BEFORE UPDATE OR DELETE ON chunk_embedding
    FOR EACH ROW EXECUTE FUNCTION forbid_mutation();
CREATE TRIGGER embedding_config_no_truncate BEFORE TRUNCATE ON embedding_config
    FOR EACH STATEMENT EXECUTE FUNCTION forbid_truncate();
CREATE TRIGGER chunk_embedding_no_truncate BEFORE TRUNCATE ON chunk_embedding
    FOR EACH STATEMENT EXECUTE FUNCTION forbid_truncate();
CREATE TRIGGER snapshot_embedding_config_no_truncate BEFORE TRUNCATE ON snapshot_embedding_config
    FOR EACH STATEMENT EXECUTE FUNCTION forbid_truncate();

-- Grants follow the 0003 policy.
REVOKE ALL ON embedding_config, chunk_embedding, snapshot_embedding_config FROM PUBLIC;
GRANT SELECT ON embedding_config, chunk_embedding, snapshot_embedding_config
    TO nitt_app, nitt_ingest, nitt_maintenance;
GRANT INSERT ON embedding_config, chunk_embedding, snapshot_embedding_config TO nitt_ingest;
GRANT DELETE ON snapshot_embedding_config TO nitt_ingest;          -- staging edits only (trigger)
GRANT USAGE ON ALL SEQUENCES IN SCHEMA public TO nitt_ingest;
GRANT DELETE ON embedding_config, chunk_embedding, snapshot_embedding_config TO nitt_maintenance;
