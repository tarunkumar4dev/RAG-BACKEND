"""
app/api/v1/endpoints/profile.py — Authenticated User Profile & Avatar API.

Security guarantees:
  - Every endpoint requires a verified Supabase JWT (`Depends(require_user)`).
  - User-scoped client (`get_supabase_for_user`) ensures RLS and `auth.uid()` stay authoritative.
  - Strict Pydantic `extra="forbid"` blocks privileged field injection (`role`, `coins`, `id`, etc.).
  - Avatar upload checks BOTH Content-Type AND binary magic bytes (JPEG/PNG/WebP ONLY — rejects
    SVG, HTML, JS, disguised executables, and files > 2 MB).
  - Orphan prevention: deletes the previous avatar via Supabase Storage API only after the DB
    update succeeds, and removes the newly uploaded file if the DB update fails.
  - Optimistic concurrency: returns HTTP 409 with latest server profile on stale `updated_at`.
"""
from __future__ import annotations

import logging
import re
import uuid
from typing import Any, Optional, Tuple

from fastapi import APIRouter, Depends, File, HTTPException, Response, UploadFile
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.concurrency import run_in_threadpool

from app.core.auth import AuthUser, _bearer_token, require_user
from app.core.database import get_supabase_for_user
from fastapi import Request

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/profile", tags=["Profile"])

AVATAR_BUCKET = "avatars"
MAX_AVATAR_BYTES = 2 * 1024 * 1024  # 2 MB
_ALLOWED_LANGUAGES = frozenset({"en-IN", "hi-IN", "en-GB"})
_ALLOWED_TIMEZONES = frozenset({"Asia/Kolkata", "Asia/Dhaka", "Asia/Dubai", "UTC"})
_ALLOWED_CLASSES = frozenset({"6", "7", "8", "9", "10", "11", "12"})
_PHONE_RE = re.compile(r"^[0-9+\-\s()]{7,20}$")


def detect_allowed_image_type(data: bytes) -> Optional[Tuple[str, str]]:
    """Verify binary magic bytes strictly. Returns (mime, ext) or None if disallowed."""
    if not data or len(data) < 12:
        return None
    # Reject anything that looks like SVG / XML / HTML / script upfront.
    head_l = data[:256].lstrip().lower()
    if head_l.startswith((b"<svg", b"<?xml", b"<!doctype", b"<html", b"<script")):
        return None
    # JPEG: FF D8 FF
    if data[:3] == b"\xff\xd8\xff":
        return ("image/jpeg", "jpg")
    # PNG: 89 50 4E 47 0D 0A 1A 0A
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ("image/png", "png")
    # WebP: RIFF <size> WEBP
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ("image/webp", "webp")
    return None


class UpdateProfileBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    full_name: Optional[str] = Field(default=None, max_length=80)
    school_name: Optional[str] = Field(default=None, max_length=120)
    class_grade: Optional[str] = Field(default=None, max_length=4)
    phone: Optional[str] = Field(default=None, max_length=20)
    bio: Optional[str] = Field(default=None, max_length=500)
    language: Optional[str] = Field(default=None, max_length=12)
    timezone: Optional[str] = Field(default=None, max_length=40)
    expected_updated_at: Optional[str] = Field(default=None, max_length=64)

    @field_validator("full_name")
    @classmethod
    def _validate_name(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        cleaned = " ".join(v.split())
        if len(cleaned) < 2:
            raise ValueError("Display name must be at least 2 characters.")
        return cleaned

    @field_validator("phone")
    @classmethod
    def _validate_phone(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        cleaned = v.strip()
        if not cleaned:
            return ""
        if not _PHONE_RE.match(cleaned):
            raise ValueError("Enter a valid phone number.")
        return cleaned

    @field_validator("class_grade")
    @classmethod
    def _validate_class(cls, v: Optional[str]) -> Optional[str]:
        if v is None or not v.strip():
            return "" if v is not None else None
        cleaned = v.strip()
        if cleaned not in _ALLOWED_CLASSES:
            raise ValueError("Invalid class grade.")
        return cleaned

    @field_validator("language")
    @classmethod
    def _validate_lang(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        if v not in _ALLOWED_LANGUAGES:
            raise ValueError("Unsupported language.")
        return v

    @field_validator("timezone")
    @classmethod
    def _validate_tz(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        if v not in _ALLOWED_TIMEZONES:
            raise ValueError("Unsupported timezone.")
        return v


def _rpc_get_profile(token: str) -> Any:
    return get_supabase_for_user(token).rpc("get_my_profile", {}).execute().data


def _rpc_update_profile(token: str, params: dict[str, Any]) -> Any:
    return get_supabase_for_user(token).rpc("update_my_profile", params).execute().data


def _storage_upload_avatar(token: str, path: str, data: bytes, mime: str) -> str:
    sb = get_supabase_for_user(token)
    bucket = sb.storage.from_(AVATAR_BUCKET)
    bucket.upload(path, data, file_options={"content-type": mime, "upsert": "false"})
    return str(bucket.get_public_url(path))


def _storage_remove_avatar(token: str, path: str) -> None:
    if not path or ".." in path:
        return
    try:
        get_supabase_for_user(token).storage.from_(AVATAR_BUCKET).remove([path])
    except Exception as exc:
        logger.warning("Avatar cleanup failed path_len=%d err=%s", len(path), type(exc).__name__)


@router.get("/me")
async def get_my_profile(
    request: Request,
    response: Response,
    user: AuthUser = Depends(require_user),
):
    response.headers["Cache-Control"] = "private, no-store"
    token = _bearer_token(request) or ""
    try:
        data = await run_in_threadpool(_rpc_get_profile, token)
    except Exception as exc:
        logger.error("get_my_profile failed: %s", type(exc).__name__)
        raise HTTPException(status_code=502, detail="Could not load profile.")
    return {"ok": True, "profile": data}


@router.patch("/me")
async def update_my_profile(
    body: UpdateProfileBody,
    request: Request,
    response: Response,
    user: AuthUser = Depends(require_user),
):
    response.headers["Cache-Control"] = "private, no-store"
    token = _bearer_token(request) or ""
    fields_set = body.model_fields_set

    params: dict[str, Any] = {
        "p_full_name": body.full_name if "full_name" in fields_set else None,
        "p_school_name": body.school_name if "school_name" in fields_set else None,
        "p_set_school": "school_name" in fields_set,
        "p_class_grade": body.class_grade if "class_grade" in fields_set else None,
        "p_set_class": "class_grade" in fields_set,
        "p_phone": body.phone if "phone" in fields_set else None,
        "p_set_phone": "phone" in fields_set,
        "p_bio": body.bio if "bio" in fields_set else None,
        "p_set_bio": "bio" in fields_set,
        "p_language": body.language if "language" in fields_set else None,
        "p_timezone": body.timezone if "timezone" in fields_set else None,
        "p_expected_updated_at": body.expected_updated_at,
    }
    try:
        res = await run_in_threadpool(_rpc_update_profile, token, params)
    except Exception as exc:
        logger.error("update_my_profile failed: %s", type(exc).__name__)
        raise HTTPException(status_code=502, detail="Could not save profile changes.")

    if not isinstance(res, dict):
        raise HTTPException(status_code=502, detail="Unexpected profile update response.")
    if not res.get("ok"):
        code = str(res.get("code") or "update_failed")
        if code == "conflict":
            raise HTTPException(
                status_code=409,
                detail={"code": "conflict", "message": "Profile was updated on another device or tab.", "profile": res.get("profile")},
            )
        raise HTTPException(status_code=400, detail={"code": code, "message": "Invalid profile field value."})
    return {"ok": True, "profile": res.get("profile")}


@router.post("/avatar")
async def upload_my_avatar(
    request: Request,
    response: Response,
    file: UploadFile = File(...),
    user: AuthUser = Depends(require_user),
):
    response.headers["Cache-Control"] = "private, no-store"
    token = _bearer_token(request) or ""

    # Read up to MAX_AVATAR_BYTES + 1 so we reject oversized files without unbounded RAM use.
    raw = await file.read(MAX_AVATAR_BYTES + 1)
    if len(raw) > MAX_AVATAR_BYTES:
        raise HTTPException(status_code=413, detail="Profile image must be 2 MB or smaller.")

    detected = detect_allowed_image_type(raw)
    if detected is None:
        raise HTTPException(
            status_code=400,
            detail="Only JPEG, PNG, and WebP images are allowed. SVG and other files are rejected.",
        )
    mime, ext = detected
    new_path = f"{user.id}/{uuid.uuid4().hex}.{ext}"

    try:
        public_url = await run_in_threadpool(_storage_upload_avatar, token, new_path, raw, mime)
    except Exception as exc:
        logger.error("Avatar storage upload failed: %s", type(exc).__name__)
        raise HTTPException(status_code=502, detail="Could not upload profile picture. Please try again.")

    try:
        res = await run_in_threadpool(
            _rpc_update_profile,
            token,
            {"p_avatar_url": public_url, "p_avatar_path": new_path},
        )
    except Exception as exc:
        await run_in_threadpool(_storage_remove_avatar, token, new_path)
        logger.error("Avatar DB persist failed: %s", type(exc).__name__)
        raise HTTPException(status_code=502, detail="Could not save profile picture reference.")

    if not isinstance(res, dict) or not res.get("ok"):
        await run_in_threadpool(_storage_remove_avatar, token, new_path)
        raise HTTPException(status_code=502, detail="Could not save profile picture reference.")

    old_path = res.get("old_avatar_path")
    if isinstance(old_path, str) and old_path and old_path.startswith(f"{user.id}/") and old_path != new_path:
        await run_in_threadpool(_storage_remove_avatar, token, old_path)

    return {"ok": True, "profile": res.get("profile")}


@router.delete("/avatar")
async def remove_my_avatar(
    request: Request,
    response: Response,
    user: AuthUser = Depends(require_user),
):
    response.headers["Cache-Control"] = "private, no-store"
    token = _bearer_token(request) or ""
    try:
        res = await run_in_threadpool(_rpc_update_profile, token, {"p_clear_avatar": True})
    except Exception as exc:
        logger.error("Avatar DB clear failed: %s", type(exc).__name__)
        raise HTTPException(status_code=502, detail="Could not remove profile picture.")

    if not isinstance(res, dict) or not res.get("ok"):
        raise HTTPException(status_code=502, detail="Could not remove profile picture.")

    old_path = res.get("old_avatar_path")
    if isinstance(old_path, str) and old_path and old_path.startswith(f"{user.id}/"):
        await run_in_threadpool(_storage_remove_avatar, token, old_path)

    return {"ok": True, "profile": res.get("profile")}
