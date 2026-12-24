"""
A teacher's marking schemes, kept per PAPER so the same paper never pays for a second scheme build.

A scheme does not depend on the session or the student, only on the paper, the answer key, the total the teacher
typed, the builder (prompt) version and the model. Two things decide whether a new session can take an earlier
scheme instead of building one:

  fingerprints()   the keys of a paper. "source" = the files' bytes (smart_assignment_service.rubric_fingerprint).
                   "content" = what a PDF draws (its pages' drawing instructions and embedded images, without the
                   file's metadata): the same PDF exported or uploaded again gets a new /ID and date but draws the
                   same pages. A photo has no such layer: its content key is its bytes. Measured 23 Dec 2026, one
                   80-mark paper was uploaded twice a day apart, same size, different bytes, and built twice.
                   A re-photographed paper never matches (no fuzzy matching: a wrong scheme marks every copy wrong).

  load() / save()  a copy of every AI-built scheme in Storage, _scheme_cache/<teacher>/<fingerprint>.json in the
                   private answer-sheets bucket, used for TTL_DAYS (an expired copy is deleted when it is next read).
                   The teacher's own sessions are looked at first (they carry the teacher's edits); this copy is what
                   survives when those sessions are deleted. Only the same teacher's schemes, never another's.
                   The folder is NOT under <teacher>/: the bucket's policies let a teacher's browser write anything
                   under their own uid folder, and a scheme the server reuses must be one the server wrote.

Every key carries RUBRIC_BUILDER_VERSION and the checker model, so a prompt or model change starts afresh.
Nothing here may fail a scheme build: every Storage error is logged and treated as a miss.
"""

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Optional

logger = logging.getLogger("a4ai.checker.scheme_cache")

BUCKET = "answer-sheets"
FOLDER = "_scheme_cache"
TTL_DAYS = 90
CONTENT_KEY_VERSION = "c1"


def _pdf_content_digest(path: str) -> Optional[bytes]:
    """sha256 of what the PDF draws: per page its size, rotation, drawing instructions and image streams.
    None when the file is not a readable PDF (the caller then uses its bytes)."""
    try:
        import pymupdf
    except Exception:          # pragma: no cover - pymupdf is a production dependency
        return None
    try:
        doc = pymupdf.open(path)
    except Exception:
        return None
    try:
        if not doc.is_pdf or doc.page_count == 0:
            return None
        h = hashlib.sha256()
        for page in doc:
            r = page.rect
            h.update(f"|page|{round(r.width, 1)}x{round(r.height, 1)}|{page.rotation}|".encode())
            h.update(page.read_contents() or b"")
            for img in page.get_images(full=True):
                h.update(b"|img|")
                h.update(doc.xref_stream_raw(img[0]) or b"")
        return h.digest()
    except Exception:
        return None
    finally:
        doc.close()


def content_fingerprint(qp_paths: list, key_paths: list, teacher_total, builder_version: str, model: str) -> str:
    """Same as rubric_fingerprint, but a PDF counts by what it draws instead of its bytes."""
    h = hashlib.sha256(f"{CONTENT_KEY_VERSION}|{builder_version}|{model}|{teacher_total or ''}".encode())
    for label, paths in (("qp", qp_paths), ("key", key_paths)):
        for p in paths or []:
            h.update(f"|{label}|".encode())
            digest = _pdf_content_digest(p) if str(p).lower().endswith(".pdf") else None
            h.update(digest if digest is not None else hashlib.sha256(Path(p).read_bytes()).digest())
    return h.hexdigest()


def path_of(teacher_id: str, fingerprint: str) -> str:
    return f"{FOLDER}/{teacher_id}/{fingerprint}.json"


def _ok_fingerprint(fp) -> bool:
    return isinstance(fp, str) and len(fp) == 64 and all(c in "0123456789abcdef" for c in fp)


def load(storage, teacher_id, fingerprints: list, now: Optional[float] = None) -> Optional[dict]:
    """The teacher's cached scheme for any of these fingerprints, if saved within TTL_DAYS. Never raises."""
    if storage is None or not teacher_id:
        return None
    now = time.time() if now is None else now
    for fp in fingerprints:
        if not _ok_fingerprint(fp):
            continue
        try:
            raw = storage.download(BUCKET, path_of(str(teacher_id), fp))
        except Exception as e:
            logger.warning(f"[checker] scheme cache read skipped: {type(e).__name__}")
            return None
        if not raw:
            continue
        try:
            rec = json.loads(raw)
        except Exception:
            continue
        rubric = rec.get("rubric") if isinstance(rec, dict) else None
        saved = rec.get("saved_at") if isinstance(rec, dict) else None
        if not isinstance(saved, (int, float)) or now - saved > TTL_DAYS * 86400:
            try:                                  # expired: not used, and not kept either
                storage.remove(BUCKET, [path_of(str(teacher_id), fp)])
            except Exception:
                pass
            continue
        if not isinstance(rubric, dict) or not rubric.get("questions") or str(rec.get("teacher_id")) != str(teacher_id):
            continue
        return rubric
    return None


def save(storage, teacher_id, fingerprints: list, rubric: dict, now: Optional[float] = None) -> int:
    """Keep an AI-built scheme under each of its fingerprints. Returns how many were written. Never raises."""
    if storage is None or not teacher_id or not isinstance(rubric, dict) or not rubric.get("questions"):
        return 0
    body = {k: v for k, v in rubric.items() if k != "build" and not k.startswith("_")}
    rec = json.dumps({"saved_at": time.time() if now is None else now, "teacher_id": str(teacher_id),
                      "rubric": body}, ensure_ascii=False).encode("utf-8")
    written = 0
    for fp in dict.fromkeys(fingerprints):
        if not _ok_fingerprint(fp):
            continue
        try:
            storage.upload(BUCKET, path_of(str(teacher_id), fp), rec, "application/json")
            written += 1
        except Exception as e:
            logger.warning(f"[checker] scheme cache write skipped: {type(e).__name__}")
    return written
