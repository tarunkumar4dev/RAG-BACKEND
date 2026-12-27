"""
Encrypted question bundle for contest mode.

Students prefetch the questions BEFORE the start time as ciphertext (the blob is
the same for everyone, so a CDN / browser cache can hold it and nobody hits the
server at T0). The AES key is released only by /start once the server clock has
passed the start time.

Wire format (the frontend decrypts the same thing with WebCrypto):
    {"v": <version>, "alg": "AES-256-GCM", "iv": <base64>, "ct": <base64>}
    ct = ciphertext || 16-byte GCM tag (exactly what WebCrypto's AES-GCM produces
    and expects), no associated data.

Key storage: table contest_secrets(contest_id, bundle_key). bundle_key is BASE64
TEXT of the 32 key bytes (not bytea: PostgREST returns bytea as "\\x.." hex
strings, which is awkward to round-trip; base64 text is plain).

The plaintext is an allow-list copy of the questions: correct_answer and
explanation never enter it (at any depth), so the bundle cannot leak them even
if the key leaks.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import threading
from typing import Any, Dict, Iterable, List, Optional, Tuple

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

ALG = "AES-256-GCM"
KEY_BYTES = 32
IV_BYTES = 12
SECRETS_TABLE = "contest_secrets"

# Only these fields are ever copied from a question row.
ALLOWED_FIELDS = (
    "id",
    "question_number",
    "question_text",
    "question_type",
    "options",
    "marks",
    "difficulty",
    "chapter",
)

# Dropped from anything nested inside an allowed field (e.g. options as dicts).
FORBIDDEN_KEYS = frozenset({"correct_answer", "explanation", "is_correct"})


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def _scrub(value: Any) -> Any:
    """Copy `value`, dropping FORBIDDEN_KEYS from every dict at any depth."""
    if isinstance(value, dict):
        return {k: _scrub(v) for k, v in value.items() if k not in FORBIDDEN_KEYS}
    if isinstance(value, (list, tuple)):
        return [_scrub(v) for v in value]
    return value


def canonical_json(obj: Any) -> bytes:
    """Sorted keys, no spaces, UTF-8 (non-ASCII kept as is)."""
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def sanitize_questions(questions: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for q in questions:
        out.append({f: _scrub(q[f]) for f in ALLOWED_FIELDS if f in q})
    return out


def compute_version(clean_questions: List[Dict[str, Any]]) -> str:
    """First 16 hex chars of sha256 over the canonical JSON of the questions."""
    return hashlib.sha256(canonical_json(clean_questions)).hexdigest()[:16]


def build_plaintext(questions: Iterable[Dict[str, Any]]) -> Tuple[str, bytes]:
    """Return (version, plaintext bytes) = (v, canonical JSON of {"v", "questions"})."""
    clean = sanitize_questions(questions)
    version = compute_version(clean)
    return version, canonical_json({"v": version, "questions": clean})


def encrypt(key: bytes, plaintext: bytes, iv: Optional[bytes] = None) -> Dict[str, str]:
    if len(key) != KEY_BYTES:
        raise ValueError("key must be 32 bytes")
    if iv is None:
        iv = os.urandom(IV_BYTES)
    if len(iv) != IV_BYTES:
        raise ValueError("iv must be 12 bytes")
    ct = AESGCM(key).encrypt(iv, plaintext, None)  # ciphertext + 16-byte tag
    try:  # "v" is the version carried inside the plaintext
        version = str(json.loads(plaintext)["v"])
    except Exception:
        version = ""
    return {"v": version, "alg": ALG, "iv": _b64(iv), "ct": _b64(ct)}


def decrypt(key: bytes, iv_b64: str, ct_b64: str) -> bytes:
    return AESGCM(key).decrypt(base64.b64decode(iv_b64), base64.b64decode(ct_b64), None)


# --------------------------------------------------------------------------- #
# Key storage
# --------------------------------------------------------------------------- #

def _read_key(db, contest_id: str) -> Optional[bytes]:
    res = (
        db.table(SECRETS_TABLE)
        .select("bundle_key")
        .eq("contest_id", contest_id)
        .limit(1)
        .execute()
    )
    rows = getattr(res, "data", None) or []
    if not rows or not rows[0].get("bundle_key"):
        return None
    return base64.b64decode(rows[0]["bundle_key"])


def get_or_create_key(db, contest_id: str) -> bytes:
    """Return the contest's 32-byte key, creating and storing one on first use.

    Two instances can race on the first call: the loser's insert fails (primary
    key on contest_id), so it re-reads and uses the winner's key.
    """
    existing = _read_key(db, contest_id)
    if existing is not None:
        return existing
    key = os.urandom(KEY_BYTES)
    try:
        db.table(SECRETS_TABLE).insert(
            {"contest_id": contest_id, "bundle_key": _b64(key)}
        ).execute()
        return key
    except Exception:
        winner = _read_key(db, contest_id)
        if winner is None:
            raise
        return winner


# --------------------------------------------------------------------------- #
# Per-instance cache: (version, iv, ct) per contest id
# --------------------------------------------------------------------------- #

class BundleCache:
    """In-process cache. Reusing one iv for one (key, plaintext) is safe: the
    ciphertext is identical, so nothing new is revealed. A new version always
    gets a fresh iv."""

    def __init__(self) -> None:
        self._items: Dict[str, Tuple[str, str, str]] = {}
        self._lock = threading.Lock()

    def get(self, contest_id: str, version: str) -> Optional[Tuple[str, str, str]]:
        with self._lock:
            item = self._items.get(contest_id)
        return item if item and item[0] == version else None

    def put(self, contest_id: str, version: str, iv: str, ct: str) -> None:
        with self._lock:
            self._items[contest_id] = (version, iv, ct)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()


_cache = BundleCache()


def get_bundle(
    db,
    contest_id: str,
    questions: Iterable[Dict[str, Any]],
    cache: Optional[BundleCache] = None,
) -> Dict[str, str]:
    """Encrypted bundle for the contest; re-encrypts only when the version changes."""
    cache = cache or _cache
    version, plaintext = build_plaintext(questions)
    hit = cache.get(contest_id, version)
    if hit:
        return {"v": hit[0], "alg": ALG, "iv": hit[1], "ct": hit[2]}
    key = get_or_create_key(db, contest_id)
    enc = encrypt(key, plaintext)
    cache.put(contest_id, version, enc["iv"], enc["ct"])
    return {"v": version, "alg": ALG, "iv": enc["iv"], "ct": enc["ct"]}


def get_key_b64(db, contest_id: str) -> str:
    """Base64 key for /start to hand out once the start time has passed."""
    return _b64(get_or_create_key(db, contest_id))
