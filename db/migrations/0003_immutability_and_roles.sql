-- 0003: I1 enforcement and roles (SPEC 1 I1, 4.7 step 6; D-007).
--
-- Roles (NOLOGIN groups; login users are granted membership at deployment):
--   nitt_app          read-only serving
--   nitt_ingest       append-only writer; may edit crawl state (source), staging
--                     snapshots and app_state, never version rows
--   nitt_maintenance  garbage collection; may DELETE unreferenced version rows, and
--                     only after `SET nitt.maintenance_mode = 'gc'` in its session
--
-- Triggers reject UPDATE on version tables for every role, owner included, and
-- DELETE except on the maintenance path. FK RESTRICT from snapshot membership keeps
-- referenced rows alive even then. Every later migration that adds a table must add
-- its grants and, for version tables, the same triggers.

DO $$
DECLARE
    r text;
BEGIN
    FOREACH r IN ARRAY ARRAY['nitt_app', 'nitt_ingest', 'nitt_maintenance'] LOOP
        IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = r) THEN
            EXECUTE format('CREATE ROLE %I NOLOGIN', r);
        END IF;
    END LOOP;
END
$$;

CREATE FUNCTION forbid_mutation() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'DELETE' AND in_gc_maintenance() THEN
        RETURN OLD;
    END IF;
    RAISE EXCEPTION 'I1: % on immutable table % is not allowed', TG_OP, TG_TABLE_NAME;
END;
$$;

CREATE FUNCTION forbid_truncate() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'I1/I2: TRUNCATE on % is not allowed', TG_TABLE_NAME;
END;
$$;

DO $$
DECLARE
    t text;
BEGIN
    FOREACH t IN ARRAY ARRAY['raw_object', 'fetch_log', 'document_version', 'parse_revision',
                             'block', 'block_dependency', 'chunking_config', 'chunk',
                             'chunk_block'] LOOP
        EXECUTE format('CREATE TRIGGER %I BEFORE UPDATE OR DELETE ON %I '
                       'FOR EACH ROW EXECUTE FUNCTION forbid_mutation()', t || '_immutable', t);
    END LOOP;
    FOREACH t IN ARRAY ARRAY['raw_object', 'source', 'fetch_log', 'document_version',
                             'parse_revision', 'block', 'block_dependency', 'chunking_config',
                             'chunk', 'chunk_block', 'snapshot', 'snapshot_parse_revision',
                             'app_state'] LOOP
        EXECUTE format('CREATE TRIGGER %I BEFORE TRUNCATE ON %I '
                       'FOR EACH STATEMENT EXECUTE FUNCTION forbid_truncate()', t || '_no_truncate', t);
    END LOOP;
END
$$;

REVOKE ALL ON ALL TABLES IN SCHEMA public FROM PUBLIC;
REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM PUBLIC;
GRANT USAGE ON SCHEMA public TO nitt_app, nitt_ingest, nitt_maintenance;

GRANT SELECT ON raw_object, source, fetch_log, document_version, parse_revision, block,
    block_dependency, chunking_config, chunk, chunk_block, snapshot, snapshot_parse_revision,
    app_state
    TO nitt_app, nitt_ingest, nitt_maintenance;

GRANT INSERT ON raw_object, source, fetch_log, document_version, parse_revision, block,
    block_dependency, chunking_config, chunk, chunk_block, snapshot, snapshot_parse_revision
    TO nitt_ingest;
GRANT UPDATE ON source, snapshot, app_state TO nitt_ingest;      -- triggers restrict snapshot/app_state
GRANT DELETE ON snapshot_parse_revision TO nitt_ingest;          -- staging edits only (trigger)
GRANT USAGE ON ALL SEQUENCES IN SCHEMA public TO nitt_ingest;

GRANT DELETE ON raw_object, fetch_log, document_version, parse_revision, block, block_dependency,
    chunking_config, chunk, chunk_block, snapshot, snapshot_parse_revision
    TO nitt_maintenance;
