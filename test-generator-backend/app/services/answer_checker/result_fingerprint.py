"""
Consistency guarantee (CHECKER_MAPPING=v2): what a checked result depends on, as one fingerprint, and duplicate copies.

  result fingerprint = sha256(page image hashes + scheme hash + prompt version + model id + scoring config)

- Same fingerprint as the copy's stored result and the check is not a forced re-check → the stored result is
  returned, no model call. That includes "Check again" and the same student's copy uploaded into another check:
  the same pages against the same scheme never get different marks. A new key, scheme, strictness, model or prompt
  changes the fingerprint and grades fresh, as does a stored result that was held for review (can_give_again).
- The same page images under another student row of the same teacher → the check stops with a blocking message
  ("This copy is already uploaded for <name>") instead of grading it silently. Exact file hashes, plus a 64-bit
  difference hash of each photo so a re-saved / re-compressed copy of the same photo is caught too.
Only the teacher's own rows are compared: another teacher's students are never named.
"""

import hashlib
import json
import os
from typing import Optional

VERSION = 1
DHASH_MAX_BITS = 6          # two photos of the same page differ by a few bits after re-compression; other pages by ~30
DUPLICATE_PREFIX = "This copy is already uploaded for "


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def image_dhash(path: str) -> Optional[str]:
    """64-bit difference hash (9×8 greyscale) as 16 hex chars; None for a PDF or anything PIL cannot open."""
    try:
        from PIL import Image, ImageOps
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("L").resize((9, 8), Image.LANCZOS)
            px = list(im.getdata())
    except Exception:
        return None
    bits = 0
    for row in range(8):
        for col in range(8):
            bits = (bits << 1) | (1 if px[row * 9 + col] > px[row * 9 + col + 1] else 0)
    return f"{bits:016x}"


def hamming(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def scheme_hash(rubric: dict) -> str:
    """The marking scheme as graded: questions (points, marks, sub-parts, OR groups) and the paper total."""
    rubric = rubric or {}
    core = {"questions": rubric.get("questions") or [], "total_marks": rubric.get("total_marks"),
            "teacher_total": rubric.get("teacher_total")}
    return hashlib.sha256(_canon(core).encode()).hexdigest()[:16]


def scoring_config() -> dict:
    """Switches that change marks or mapping without changing the prompt text."""
    from app.services.answer_checker import answer_mapping
    return {"mapping": "v2" if answer_mapping.enabled() else "v1",
            "mapping_version": answer_mapping.MAPPING_VERSION if answer_mapping.enabled() else None,
            "grade_output": os.getenv("CHECKER_GRADE_OUTPUT", "full").strip().lower(),
            "ambiguity_leniency": os.getenv("AMBIGUITY_LENIENCY_ENABLED", "").strip().lower(),
            "verify": os.getenv("CHECKER_VERIFY", "").strip().lower()}


def compute(paths: list, rubric: dict, strictness: str) -> dict:
    """Everything the fingerprint is made of, for the copy files at `paths` (in upload order)."""
    from app.services import smart_assignment_service as svc
    pages = [file_sha256(p) for p in paths]
    dh = [image_dhash(p) for p in paths]
    parts = {"pages": pages, "scheme": scheme_hash(rubric),
             "prompt": svc.grading_prompt_version(rubric, strictness),
             "model": svc.checker_model_id(), "config": scoring_config()}
    from app.services.answer_checker import cbse_policy
    lenient = cbse_policy.config()
    if lenient:          # only with the flag on, so every fingerprint made without it stays as it was
        parts["leniency"] = {**lenient, "level": cbse_policy.level_for(
            (rubric or {}).get("strictness") or strictness, (rubric or {}).get("leniency_level"))}
    return {"version": VERSION, **parts, "dhash": dh,
            "result": hashlib.sha256(_canon(parts).encode()).hexdigest()}


def reusable(stored: Optional[dict], fp: dict) -> bool:
    """The stored result was graded from exactly these inputs."""
    old = ((stored or {}).get("fingerprints") or {}) if isinstance(stored, dict) else {}
    return bool(old.get("result")) and old.get("result") == fp.get("result")


def can_give_again(result: Optional[dict], review_blocked) -> bool:
    """A stored result that may be handed out again for the same inputs: a complete one, marked by the primary
    model and not held for review. Anything else is exactly what a teacher re-checks to get a fresh reading."""
    r = result if isinstance(result, dict) else {}
    fallback = any((f or {}).get("code") == "FALLBACK_MODEL" for f in r.get("sheet_flags") or [])
    # key_recheck: the teacher asked for a re-mark because the answer key changed
    return (bool(r.get("graded_questions")) and not review_blocked and not fallback
            and not r.get("key_recheck"))


def same_inputs(fp: dict, others: list, student_name) -> list:
    """Ids of this student's other copies graded from exactly these inputs, oldest first."""
    name = " ".join(str(student_name or "").split()).casefold()
    return [o["id"] for o in others
            if name and " ".join(str(o.get("student_name") or "").split()).casefold() == name
            and reusable(o, fp)]


def find_duplicate(fp: dict, others: list) -> Optional[dict]:
    """The first other row (same teacher) holding the same copy: any page with the same file hash, or every page a
    near-identical photo (same page count, each within DHASH_MAX_BITS). others: [{id, session_id, student_name,
    fingerprints}], in a stable order."""
    mine, mine_dh = set(fp.get("pages") or []), [d for d in fp.get("dhash") or []]
    for o in others:
        ofp = o.get("fingerprints") or {}
        if not isinstance(ofp, dict):
            continue
        if mine & set(ofp.get("pages") or []):
            return {**o, "how": "same file"}
        odh = ofp.get("dhash") or []
        if (mine_dh and len(odh) == len(mine_dh) and all(mine_dh) and all(odh)
                and all(hamming(a, b) <= DHASH_MAX_BITS for a, b in zip(sorted(mine_dh), sorted(odh)))):
            return {**o, "how": "same photos"}
    return None


def duplicate_message(dup: dict, same_session: bool) -> str:
    name = str(dup.get("student_name") or "another student").strip()[:60]
    where = " in this check" if same_session else " in another check"
    return (f"{DUPLICATE_PREFIX}{name}{where}. Make sure it is under the right student, or tap Retry to check "
            f"it anyway.")


def override(sheet: dict) -> bool:
    """The teacher has seen the duplicate message for this copy and pressed Retry: check it."""
    return str((sheet or {}).get("error") or "").startswith(DUPLICATE_PREFIX)


def compare(old: Optional[dict], new: dict) -> dict:
    """After a forced re-check with an unchanged fingerprint: did anything move? (teacher-facing, for measurement)"""
    def marks(r):
        return {str(q.get("q_no")): q.get("marks_awarded") for q in (r or {}).get("graded_questions") or []}

    def regions(r):
        a = ((r or {}).get("mapping") or {}).get("assignment") or {}
        return {q: v.get("regions") for q, v in a.items()}

    om, nm = marks(old), marks(new)
    changed = sorted(q for q in set(om) | set(nm) if om.get(q) != nm.get(q))
    moved = sorted(q for q in set(regions(old)) | set(regions(new)) if regions(old).get(q) != regions(new).get(q))
    return {"same_inputs": True, "changed_questions": changed, "moved_questions": moved,
            "previous_total": (old or {}).get("total_marks_awarded"), "total": new.get("total_marks_awarded")}
