-- Rollback for Migration 38: remove CBSE 2026-27 Mathematics Syllabus registry & metadata only.
-- Safe: does not modify or delete any rows in ncert_chunks, ncert_questions, questions, or tests.

BEGIN;

DROP VIEW IF EXISTS maths_ncert_chunks_resolved;
ALTER TABLE IF EXISTS questions DROP COLUMN IF EXISTS canonical_chapter_id;
ALTER TABLE IF EXISTS questions DROP COLUMN IF EXISTS legacy_chapter;
DROP TABLE IF EXISTS maths_syllabus_aliases;
DROP TABLE IF EXISTS maths_syllabus_topics;
DROP TABLE IF EXISTS maths_syllabus_chapters;

COMMIT;
