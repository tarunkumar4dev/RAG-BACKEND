"""
app/services/question_validator.py — Deterministic question-bank validation & safe option shuffling.

Validates NCERT/PYQ practice questions before delivery or during offline quality audits
WITHOUT mutating source database records.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence, Tuple

from app.services.ncert_options import decode_options, strip_option_labels

# Options referring to fixed positions ("All of the above", "Both A and B", etc.) must NOT be shuffled.
_UNSHUFFLEABLE_RE = re.compile(
    r"(all\s+of\s+the\s+above|none\s+of\s+the\s+above|all\s+of\s+these|none\s+of\s+these|"
    r"both\s*\(?[a-d]\)?\s*(?:and|&)\s*\(?[a-d]\)?|"
    r"neither\s*\(?[a-d]\)?\s*nor\s*\(?[a-d]\)?|"
    r"\([a-d]\)\s*(?:and|or)\s*\([a-d]\))",
    re.IGNORECASE,
)

# Basic sanity check for corrupted HTML/script fragments inside question text.
_SUSPICIOUS_HTML_RE = re.compile(r"<\s*(script|iframe|object|embed|on\w+\s*=)", re.IGNORECASE)


@dataclass(frozen=True)
class QuestionValidationResult:
    question_id: Any
    valid: bool
    issues: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    cleaned_options: List[str] = field(default_factory=list)
    can_shuffle_options: bool = False


def options_safe_to_shuffle(options: Sequence[str]) -> bool:
    """Return True only when permuting option positions preserves question semantics."""
    if len(options) < 2:
        return False
    for opt in options:
        text = str(opt or "")
        if _UNSHUFFLEABLE_RE.search(text):
            return False
    return True


def deterministic_option_order(
    count: int,
    seed: int,
    question_id: int | str,
    shuffle: bool = True,
) -> List[int]:
    """Deterministic permutation matching Postgres a4_deterministic_option_order (MD5 key sort)."""
    if count <= 0:
        return []
    if count == 1 or not shuffle:
        return list(range(count))

    def _sort_key(idx: int) -> Tuple[str, int]:
        digest = hashlib.md5(f"{seed}:{question_id}:{idx}".encode("utf-8")).hexdigest()
        return (digest, idx)

    return sorted(range(count), key=_sort_key)


def apply_option_order(options: Sequence[str], option_order: Optional[Sequence[int]]) -> List[str]:
    if not option_order or len(option_order) != len(options):
        return list(options)
    return [options[i] for i in option_order]


def map_canonical_to_display(canonical_idx: Optional[int], option_order: Optional[Sequence[int]]) -> Optional[int]:
    if canonical_idx is None:
        return None
    if not option_order:
        return canonical_idx
    try:
        return list(option_order).index(canonical_idx)
    except ValueError:
        return None


def map_display_to_canonical(display_idx: Optional[int], option_order: Optional[Sequence[int]]) -> Optional[int]:
    if display_idx is None:
        return None
    if not option_order:
        return display_idx
    if display_idx < 0 or display_idx >= len(option_order):
        return None
    return option_order[display_idx]


def normalize_option_text(opt: str) -> str:
    return re.sub(r"\s+", " ", str(opt or "").strip().lower())


def validate_question_record(row: dict[str, Any], *, require_answer_key: bool = False) -> QuestionValidationResult:
    """Inspect a raw question row for structural defects without altering it."""
    qid = row.get("id")
    issues: List[str] = []
    warnings: List[str] = []

    text = str(row.get("question_text") or "").strip()
    if not text:
        issues.append("empty_question_text")
    elif len(text) < 5:
        warnings.append("very_short_question_text")
    if _SUSPICIOUS_HTML_RE.search(text):
        issues.append("unsafe_markup")

    q_type = str(row.get("question_type") or "").strip().lower()
    raw_options = row.get("options")
    decoded = decode_options(raw_options) if not isinstance(raw_options, list) else [str(x) for x in raw_options]
    cleaned = [o.strip() for o in strip_option_labels(decoded)]

    if q_type in ("mcq", "mcq_single", "mcq_multi", "assertion_reason"):
        if len(cleaned) < 2:
            issues.append("missing_mcq_options")
        elif len(cleaned) != 4 and q_type in ("mcq", "mcq_single", "assertion_reason"):
            warnings.append(f"unexpected_option_count:{len(cleaned)}")
        if any(not o for o in cleaned):
            issues.append("empty_option_text")
        non_empty_norm = [normalize_option_text(o) for o in cleaned if o]
        if len(non_empty_norm) != len(set(non_empty_norm)):
            issues.append("duplicate_option_text")

    for opt in cleaned:
        if _SUSPICIOUS_HTML_RE.search(opt):
            issues.append("unsafe_option_markup")
            break

    fig_ref = str(row.get("figure_ref") or "").strip()
    img_url = str(row.get("image_url") or "").strip()
    if fig_ref and not img_url:
        warnings.append("missing_figure_image")

    ans = row.get("answer")
    if require_answer_key and (ans is None or not str(ans).strip()):
        issues.append("missing_answer_key")

    can_shuffle = q_type in ("mcq", "mcq_single", "mcq_multi") and not issues and options_safe_to_shuffle(cleaned)
    return QuestionValidationResult(
        question_id=qid,
        valid=len(issues) == 0,
        issues=issues,
        warnings=warnings,
        cleaned_options=cleaned,
        can_shuffle_options=can_shuffle,
    )
