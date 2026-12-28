-- 0002: snapshots, typed membership, app_state and the bootstrap snapshot
-- (SPEC 2, 4.7; I2; D-006, D-007).

CREATE TABLE snapshot (
    snapshot_id        bigserial PRIMARY KEY,
    state              text NOT NULL CHECK (state IN ('staging', 'published', 'retired')),
    created_at         timestamptz NOT NULL DEFAULT now(),
    published_at       timestamptz,
    parent_id          bigint REFERENCES snapshot,
    chunking_config_id bigint REFERENCES chunking_config,
    label              text,
    pinned_by          text[] NOT NULL DEFAULT '{}',
    CHECK ((state = 'staging') = (published_at IS NULL))
);

-- One parse revision per document version per snapshot. The composite FK makes the
-- doc_version_id agree with the parse revision; RESTRICT keeps referenced rows alive.
CREATE TABLE snapshot_parse_revision (
    snapshot_id       bigint NOT NULL REFERENCES snapshot ON DELETE RESTRICT,
    doc_version_id    bigint NOT NULL,
    parse_revision_id bigint NOT NULL,
    PRIMARY KEY (snapshot_id, doc_version_id),
    FOREIGN KEY (parse_revision_id, doc_version_id)
        REFERENCES parse_revision (parse_revision_id, doc_version_id) ON DELETE RESTRICT
);
CREATE INDEX snapshot_parse_revision_by_revision ON snapshot_parse_revision (parse_revision_id);

CREATE TABLE app_state (
    only_row         boolean PRIMARY KEY DEFAULT true CHECK (only_row),
    current_snapshot bigint NOT NULL REFERENCES snapshot,
    updated_at       timestamptz NOT NULL DEFAULT now()
);

-- True when the session is on the restricted GC maintenance path (D-007).
-- The role nitt_maintenance is created in 0003; pg_has_role resolves it at call time.
CREATE FUNCTION in_gc_maintenance() RETURNS boolean LANGUAGE sql STABLE AS $$
    SELECT coalesce(current_setting('nitt.maintenance_mode', true), '') = 'gc'
       AND pg_has_role(current_user, 'nitt_maintenance', 'MEMBER')
$$;

-- Snapshot lifecycle: inserted as staging; staging -> published -> retired.
-- After staging only `state` (published -> retired) and `pinned_by` may change.
CREATE FUNCTION guard_snapshot() RETURNS trigger LANGUAGE plpgsql AS $$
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
        IF NEW.state = 'published' AND NEW.chunking_config_id IS NULL
           AND EXISTS (SELECT 1 FROM snapshot_parse_revision WHERE snapshot_id = NEW.snapshot_id) THEN
            RAISE EXCEPTION 'I2: snapshot % has documents but no chunking_config_id', NEW.snapshot_id;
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
CREATE TRIGGER snapshot_guard
    BEFORE INSERT OR UPDATE OR DELETE ON snapshot
    FOR EACH ROW EXECUTE FUNCTION guard_snapshot();

-- Membership changes only while the snapshot is staging; GC may remove membership
-- of a retired snapshot before deleting it.
CREATE FUNCTION guard_snapshot_membership() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    snap_state text;
BEGIN
    IF TG_OP = 'UPDATE' THEN
        RAISE EXCEPTION 'I2: membership rows are never updated; delete and insert while staging';
    END IF;
    IF TG_OP = 'INSERT' THEN
        SELECT state INTO snap_state FROM snapshot WHERE snapshot_id = NEW.snapshot_id;
        IF snap_state = 'staging' THEN
            RETURN NEW;
        END IF;
    ELSE
        SELECT state INTO snap_state FROM snapshot WHERE snapshot_id = OLD.snapshot_id;
        IF snap_state = 'staging' OR (snap_state = 'retired' AND in_gc_maintenance()) THEN
            RETURN OLD;
        END IF;
    END IF;
    RAISE EXCEPTION 'I2: membership of a % snapshot cannot change', coalesce(snap_state, 'missing');
END;
$$;
CREATE TRIGGER snapshot_parse_revision_guard
    BEFORE INSERT OR UPDATE OR DELETE ON snapshot_parse_revision
    FOR EACH ROW EXECUTE FUNCTION guard_snapshot_membership();

-- app_state always points at a published snapshot and is never deleted.
CREATE FUNCTION guard_app_state() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'I2: app_state cannot be deleted';
    END IF;
    IF (SELECT state FROM snapshot WHERE snapshot_id = NEW.current_snapshot)
       IS DISTINCT FROM 'published' THEN
        RAISE EXCEPTION 'I2: current_snapshot % is not published', NEW.current_snapshot;
    END IF;
    NEW.updated_at := now();
    RETURN NEW;
END;
$$;
CREATE TRIGGER app_state_guard
    BEFORE INSERT OR UPDATE OR DELETE ON app_state
    FOR EACH ROW EXECUTE FUNCTION guard_app_state();

-- Bootstrap (D-007): an empty published snapshot is current before any ingest.
INSERT INTO snapshot (state, label) VALUES ('staging', 'bootstrap');
UPDATE snapshot SET state = 'published', published_at = now()
 WHERE snapshot_id = currval('snapshot_snapshot_id_seq');
INSERT INTO app_state (current_snapshot) VALUES (currval('snapshot_snapshot_id_seq'));
