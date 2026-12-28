-- 0001: immutable evidence layer (SPEC 2; D-005, D-006).
-- Raw identity (raw_object, fetch_log, document_version) is separated from derived
-- representations (parse_revision, block, chunk). Immutability triggers and role
-- grants are added in 0003.

CREATE EXTENSION IF NOT EXISTS vector;  -- pgvector; first vector column arrives in A6

-- Content-addressed raw bytes; the bytes live in file storage at storage_uri.
CREATE TABLE raw_object (
    sha256      char(64) PRIMARY KEY CHECK (sha256 ~ '^[0-9a-f]{64}$'),
    byte_size   bigint NOT NULL CHECK (byte_size >= 0),
    media_type  text NOT NULL,
    storage_uri text NOT NULL,
    stored_at   timestamptz NOT NULL DEFAULT now()
);

-- Sources: crawl state (availability), mutable by design; never policy validity (I4).
CREATE TYPE source_status AS ENUM ('active', 'moved', 'unreachable', 'removed');
CREATE TABLE source (
    source_id      bigserial PRIMARY KEY,
    canonical_url  text NOT NULL UNIQUE,
    host           text NOT NULL,
    source_class   text NOT NULL,
    status         source_status NOT NULL DEFAULT 'active',
    moved_to       bigint REFERENCES source,
    etag           text,
    last_modified  text,
    next_fetch_due timestamptz,
    max_interval   interval NOT NULL CHECK (max_interval > interval '0')
);

-- Fetch log: one row per HTTP fetch; immutable.
CREATE TABLE fetch_log (
    fetch_id    bigserial PRIMARY KEY,
    source_id   bigint NOT NULL REFERENCES source,
    fetched_at  timestamptz NOT NULL,
    http_status int,
    raw_sha256  char(64) REFERENCES raw_object,
    final_url   text,
    UNIQUE (fetch_id, source_id, raw_sha256)  -- target of document_version's composite FK
);

-- One immutable row per distinct raw file per source (raw identity only).
CREATE TABLE document_version (
    doc_version_id    bigserial PRIMARY KEY,
    source_id         bigint NOT NULL REFERENCES source,
    raw_sha256        char(64) NOT NULL REFERENCES raw_object,
    first_fetch_id    bigint NOT NULL,
    first_observed_at timestamptz NOT NULL,
    UNIQUE (source_id, raw_sha256),
    FOREIGN KEY (first_fetch_id, source_id, raw_sha256)
        REFERENCES fetch_log (fetch_id, source_id, raw_sha256)
);

CREATE FUNCTION check_first_observed_at() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.first_observed_at IS DISTINCT FROM
       (SELECT fetched_at FROM fetch_log WHERE fetch_id = NEW.first_fetch_id) THEN
        RAISE EXCEPTION 'first_observed_at must equal fetched_at of first_fetch_id %',
            NEW.first_fetch_id;
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER document_version_first_observed
    BEFORE INSERT ON document_version
    FOR EACH ROW EXECUTE FUNCTION check_first_observed_at();

-- A parse of one document version by one parser version and configuration.
CREATE TABLE parse_revision (
    parse_revision_id bigserial PRIMARY KEY,
    doc_version_id    bigint NOT NULL REFERENCES document_version,
    parser            text NOT NULL,
    parser_version    text NOT NULL,
    config_hash       char(64) NOT NULL CHECK (config_hash ~ '^[0-9a-f]{64}$'),
    norm_hash         char(64) NOT NULL CHECK (norm_hash ~ '^[0-9a-f]{64}$'),
    quality           text NOT NULL CHECK (quality IN ('ok', 'quarantined')),
    created_at        timestamptz NOT NULL DEFAULT now(),
    UNIQUE (doc_version_id, parser, parser_version, config_hash),
    UNIQUE (parse_revision_id, doc_version_id)  -- target of snapshot membership's composite FK
);

-- Structural units of a parse revision. char_start/char_end index the revision's
-- normalised text; page/bbox locate PDF content.
CREATE TABLE block (
    block_id          bigserial PRIMARY KEY,
    parse_revision_id bigint NOT NULL REFERENCES parse_revision,
    ord               int NOT NULL CHECK (ord >= 0),
    type              text NOT NULL,
    level             int,
    text              text NOT NULL,
    page              int CHECK (page >= 1),
    bbox              real[] CHECK (bbox IS NULL OR cardinality(bbox) = 4),
    char_start        int CHECK (char_start >= 0),
    char_end          int,
    block_hash        char(64) NOT NULL CHECK (block_hash ~ '^[0-9a-f]{64}$'),
    parent_block_id   bigint,
    UNIQUE (parse_revision_id, ord),
    UNIQUE (block_id, parse_revision_id),
    CHECK ((char_start IS NULL) = (char_end IS NULL) AND (char_end IS NULL OR char_end >= char_start)),
    CHECK (parent_block_id IS DISTINCT FROM block_id),
    FOREIGN KEY (parent_block_id, parse_revision_id) REFERENCES block (block_id, parse_revision_id)
);

-- Units that must stay together (condition/exception, step lists, table + footnote).
CREATE TABLE block_dependency (
    block_id            bigint NOT NULL,
    depends_on_block_id bigint NOT NULL,
    parse_revision_id   bigint NOT NULL,
    kind                text NOT NULL
        CHECK (kind IN ('condition_exception', 'step_list', 'table_footnote')),
    PRIMARY KEY (block_id, depends_on_block_id),
    CHECK (block_id <> depends_on_block_id),
    FOREIGN KEY (block_id, parse_revision_id) REFERENCES block (block_id, parse_revision_id),
    FOREIGN KEY (depends_on_block_id, parse_revision_id)
        REFERENCES block (block_id, parse_revision_id)
);

-- A chunker version plus its parameters; a snapshot serves exactly one (0002).
CREATE TABLE chunking_config (
    chunking_config_id bigserial PRIMARY KEY,
    chunker_version    text NOT NULL,
    params             jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at         timestamptz NOT NULL DEFAULT now(),
    UNIQUE (chunker_version, params)
);

-- Retrieval units. FTS columns and the embedding representation are added before A6 (D-005).
CREATE TABLE chunk (
    chunk_id           bigserial PRIMARY KEY,
    parse_revision_id  bigint NOT NULL REFERENCES parse_revision,
    chunking_config_id bigint NOT NULL REFERENCES chunking_config,
    ord                int NOT NULL CHECK (ord >= 0),
    header_det         text NOT NULL,
    header_llm         text,
    body               text NOT NULL,
    identifiers        text[] NOT NULL DEFAULT '{}',
    UNIQUE (parse_revision_id, chunking_config_id, ord),
    UNIQUE (chunk_id, parse_revision_id)
);

CREATE TABLE chunk_block (
    chunk_id          bigint NOT NULL,
    block_id          bigint NOT NULL,
    parse_revision_id bigint NOT NULL,
    ord               int NOT NULL CHECK (ord >= 0),
    PRIMARY KEY (chunk_id, block_id),
    UNIQUE (chunk_id, ord),
    FOREIGN KEY (chunk_id, parse_revision_id) REFERENCES chunk (chunk_id, parse_revision_id),
    FOREIGN KEY (block_id, parse_revision_id) REFERENCES block (block_id, parse_revision_id)
);

-- Every chunk must have at least one block by the end of its transaction.
CREATE FUNCTION check_chunk_has_blocks() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM chunk_block WHERE chunk_id = NEW.chunk_id) THEN
        RAISE EXCEPTION 'chunk % has no blocks', NEW.chunk_id;
    END IF;
    RETURN NULL;
END;
$$;
CREATE CONSTRAINT TRIGGER chunk_has_blocks
    AFTER INSERT ON chunk DEFERRABLE INITIALLY DEFERRED
    FOR EACH ROW EXECUTE FUNCTION check_chunk_has_blocks();
