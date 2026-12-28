"""Keep immutable imports and historical speech revisions when resolving a text conflict."""

from __future__ import annotations

VERSION = 2
NAME = "selected_utterance_source"

SQL = """
ALTER TABLE utterance ADD COLUMN selected_conflict_id TEXT REFERENCES reconciliation_conflict(id);
ALTER TABLE utterance_revision ADD COLUMN source_conflict_id TEXT
    REFERENCES reconciliation_conflict(id);

CREATE VIEW effective_utterance AS
SELECT u.*, COALESCE(c.resolved_value, u.source_text) AS effective_source_text,
       COALESCE(c.winning_source_id, u.source_id) AS effective_source_id
FROM utterance u
LEFT JOIN reconciliation_conflict c
    ON c.id = u.selected_conflict_id AND c.project_id = u.project_id
   AND c.status = 'resolved' AND c.entity_kind = 'utterance' AND c.field_name = 'source_text';

CREATE VIEW current_utterance_revision AS
SELECT r.*
FROM utterance_revision r
JOIN utterance u ON u.id = r.utterance_id
WHERE r.source_conflict_id IS u.selected_conflict_id;

CREATE TRIGGER trg_utterance_source_change
AFTER UPDATE OF selected_conflict_id ON utterance
WHEN NEW.selected_conflict_id IS NOT OLD.selected_conflict_id
BEGIN
    UPDATE render_job
       SET state = 'cancelled', lease_owner = NULL, lease_expires_at = NULL,
           error_code = 'E_SOURCE_INVALIDATED', error_message = 'Selected source text changed',
           updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
     WHERE state != 'cancelled' AND project_id = NEW.project_id
       AND utterance_revision_id IN (
           SELECT id FROM utterance_revision WHERE utterance_id = NEW.id
       );
END;

-- In v1, selection was recorded in the payload, but speech preparation still
-- read the immutable baseline. Only adopt a matching, resolved database record.
UPDATE utterance AS u
SET selected_conflict_id = (
    SELECT c.id FROM reconciliation_conflict c
    WHERE c.id = json_extract(
        CASE WHEN json_valid(u.raw_payload_json) THEN u.raw_payload_json ELSE '{}' END,
        '$.authoritative_conflict_id'
    )
      AND c.project_id = u.project_id AND c.entity_kind = 'utterance'
      AND c.field_name = 'source_text' AND c.status = 'resolved'
      AND c.winning_source_id IS NOT NULL AND c.resolved_value IS NOT NULL
      AND c.canonical_key = u.game_flavor || '|' || u.locale || '|' || u.content_type
                            || '|' || u.source_identifier || '|' || u.speaker_key
)
WHERE instr(u.raw_payload_json, 'authoritative_conflict_id') > 0;
"""
