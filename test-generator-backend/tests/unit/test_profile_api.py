"""
Security & unit tests for authenticated profile management & avatar uploads.
"""
from __future__ import annotations

import os
from unittest.mock import patch

from fastapi.testclient import TestClient

os.environ.setdefault("SUPABASE_URL", "https://example.supabase.co")
os.environ.setdefault("SUPABASE_ANON_KEY", "anon-test-key")
os.environ.setdefault("SUPABASE_SERVICE_KEY", "service-test-key")
os.environ.setdefault("GEMINI_API_KEY", "gemini-test-key")

from app.api.v1.endpoints.profile import MAX_AVATAR_BYTES, detect_allowed_image_type  # noqa: E402
from app.core.auth import AuthUser, require_user  # noqa: E402
from app.main import app  # noqa: E402

USER_A = AuthUser(id="aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa", email="a@example.com", is_anonymous=False, role="authenticated")
VALID_JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x01\x00\x48\x00\x48\x00\x00"
VALID_PNG = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01"
VALID_WEBP = b"RIFF\x18\x00\x00\x00WEBPVP8 \x0c\x00\x00\x00"


def test_magic_byte_validation_accepts_safe_images_and_rejects_svg_or_spoof():
    assert detect_allowed_image_type(VALID_JPEG) == ("image/jpeg", "jpg")
    assert detect_allowed_image_type(VALID_PNG) == ("image/png", "png")
    assert detect_allowed_image_type(VALID_WEBP) == ("image/webp", "webp")
    assert detect_allowed_image_type(b"<svg xmlns='http://www.w3.org/2000/svg'><script>alert(1)</script></svg>") is None
    assert detect_allowed_image_type(b"<?xml version='1.0'?><svg></svg>") is None
    assert detect_allowed_image_type(b"<!doctype html><html><body>hi</body></html>") is None
    assert detect_allowed_image_type(b"GIF89a\x01\x00\x01\x00\x00\x00\x00;") is None
    assert detect_allowed_image_type(b"tiny") is None


def test_profile_endpoints_require_authentication():
    client = TestClient(app)
    assert client.get("/api/v1/profile/me").status_code == 401
    assert client.patch("/api/v1/profile/me", json={"full_name": "Alice"}).status_code == 401
    assert client.post("/api/v1/profile/avatar", files={"file": ("a.jpg", VALID_JPEG, "image/jpeg")}).status_code == 401
    assert client.delete("/api/v1/profile/avatar").status_code == 401


def test_profile_rejects_privileged_fields_and_invalid_inputs():
    client = TestClient(app)
    app.dependency_overrides[require_user] = lambda: USER_A
    try:
        hdr = {"Authorization": "Bearer fake.jwt.token"}
        # Privileged field injection must be blocked by extra="forbid".
        for bad in (
            {"role": "admin"},
            {"coins": 99999},
            {"id": "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"},
            {"institute_id": "cccccccc-cccc-cccc-cccc-cccccccccccc"},
        ):
            r = client.patch("/api/v1/profile/me", json=bad, headers=hdr)
            assert r.status_code == 422

        assert client.patch("/api/v1/profile/me", json={"full_name": "A"}, headers=hdr).status_code == 422
        assert client.patch("/api/v1/profile/me", json={"phone": "abc!@#"}, headers=hdr).status_code == 422
        assert client.patch("/api/v1/profile/me", json={"class_grade": "99"}, headers=hdr).status_code == 422
        assert client.patch("/api/v1/profile/me", json={"language": "xx-YY"}, headers=hdr).status_code == 422
    finally:
        app.dependency_overrides.clear()


def test_profile_conflict_returns_409_with_latest_server_profile():
    client = TestClient(app)
    app.dependency_overrides[require_user] = lambda: USER_A
    try:
        with patch(
            "app.api.v1.endpoints.profile._rpc_update_profile",
            return_value={"ok": False, "code": "conflict", "profile": {"id": USER_A.id, "full_name": "Newer Name"}},
        ):
            r = client.patch(
                "/api/v1/profile/me",
                json={"full_name": "Stale Edit", "expected_updated_at": "2026-01-01T00:00:00Z"},
                headers={"Authorization": "Bearer fake.jwt.token"},
            )
            assert r.status_code == 409
            assert r.json()["detail"]["code"] == "conflict"
            assert r.json()["detail"]["profile"]["full_name"] == "Newer Name"
    finally:
        app.dependency_overrides.clear()


def test_avatar_upload_blocks_spoofed_svg_and_oversized_files():
    client = TestClient(app)
    app.dependency_overrides[require_user] = lambda: USER_A
    try:
        hdr = {"Authorization": "Bearer fake.jwt.token"}
        r_svg = client.post(
            "/api/v1/profile/avatar",
            files={"file": ("evil.png", b"<svg onload=alert(1)></svg>", "image/png")},
            headers=hdr,
        )
        assert r_svg.status_code == 400

        r_big = client.post(
            "/api/v1/profile/avatar",
            files={"file": ("big.jpg", VALID_JPEG + (b"0" * (MAX_AVATAR_BYTES + 10)), "image/jpeg")},
            headers=hdr,
        )
        assert r_big.status_code == 413
    finally:
        app.dependency_overrides.clear()


def test_avatar_replace_and_db_failure_cleanup_prevent_orphans():
    removed: list[str] = []
    client = TestClient(app)
    app.dependency_overrides[require_user] = lambda: USER_A
    try:
        hdr = {"Authorization": "Bearer fake.jwt.token"}
        # Replace success -> old file removed.
        with patch("app.api.v1.endpoints.profile._storage_upload_avatar", return_value="https://cdn.example/new.jpg"), \
             patch("app.api.v1.endpoints.profile._rpc_update_profile", return_value={
                 "ok": True,
                 "old_avatar_path": f"{USER_A.id}/old.jpg",
                 "profile": {"id": USER_A.id, "avatar_url": "https://cdn.example/new.jpg"},
             }), \
             patch("app.api.v1.endpoints.profile._storage_remove_avatar", side_effect=lambda _t, p: removed.append(p)):
            r = client.post("/api/v1/profile/avatar", files={"file": ("pic.jpg", VALID_JPEG, "image/jpeg")}, headers=hdr)
            assert r.status_code == 200
            assert removed == [f"{USER_A.id}/old.jpg"]

        # DB failure -> newly uploaded file removed.
        removed.clear()
        with patch("app.api.v1.endpoints.profile._storage_upload_avatar", return_value="https://cdn.example/orphan.png"), \
             patch("app.api.v1.endpoints.profile._rpc_update_profile", side_effect=RuntimeError("db down")), \
             patch("app.api.v1.endpoints.profile._storage_remove_avatar", side_effect=lambda _t, p: removed.append(p)):
            r_fail = client.post("/api/v1/profile/avatar", files={"file": ("pic.png", VALID_PNG, "image/png")}, headers=hdr)
            assert r_fail.status_code == 502
            assert len(removed) == 1 and removed[0].startswith(f"{USER_A.id}/") and removed[0].endswith(".png")

        # Delete avatar -> clears DB and removes old file.
        removed.clear()
        with patch("app.api.v1.endpoints.profile._rpc_update_profile", return_value={
                 "ok": True,
                 "old_avatar_path": f"{USER_A.id}/current.webp",
                 "profile": {"id": USER_A.id, "avatar_url": None},
             }), \
             patch("app.api.v1.endpoints.profile._storage_remove_avatar", side_effect=lambda _t, p: removed.append(p)):
            r_del = client.delete("/api/v1/profile/avatar", headers=hdr)
            assert r_del.status_code == 200
            assert r_del.json()["profile"]["avatar_url"] is None
            assert removed == [f"{USER_A.id}/current.webp"]
    finally:
        app.dependency_overrides.clear()
