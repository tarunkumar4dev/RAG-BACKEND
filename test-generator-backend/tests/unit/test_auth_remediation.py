"""Unit tests for Phase 2 auth & module authorization remediation (no live Supabase network)."""
from __future__ import annotations

import asyncio
import base64
import json
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.core import auth
from app.core.auth import AuthUser, require_user
from app.main import app


def _jwt(sub: str, exp: float) -> str:
    body = base64.urlsafe_b64encode(json.dumps({"sub": sub, "exp": exp}).encode()).decode().rstrip("=")
    return f"h.{body}.s"


def test_verify_token_allows_clock_skew_leeway_and_rejects_expired(monkeypatch):
    calls = []

    def get_user(token):
        calls.append(token)
        return SimpleNamespace(
            user=SimpleNamespace(id="11111111-1111-1111-1111-111111111111", email="t@example.com",
                                 is_anonymous=False, role="authenticated")
        )

    monkeypatch.setattr(auth, "get_supabase", lambda: SimpleNamespace(auth=SimpleNamespace(get_user=get_user)))
    auth._cache.clear()

    # Expired 10s ago -> within 30s leeway, should verify and succeed
    skew_tok = _jwt("11111111-1111-1111-1111-111111111111", time.time() - 10)
    u = asyncio.run(auth.verify_token(skew_tok))
    assert u is not None and u.id == "11111111-1111-1111-1111-111111111111"

    # Expired 45s ago -> past 30s leeway, rejected without calling get_user
    old_tok = _jwt("11111111-1111-1111-1111-111111111111", time.time() - 45)
    assert asyncio.run(auth.verify_token(old_tok)) is None
    assert len(calls) == 1


def test_module_endpoints_require_jwt_and_reject_mismatches(monkeypatch):
    from app.api.v1.endpoints import modules as mod_ep
    from app.services.module_service import ModuleService

    uid = "11111111-1111-1111-1111-111111111111"
    other_uid = "22222222-2222-2222-2222-222222222222"
    inst_ok = "33333333-3333-3333-3333-333333333333"
    inst_bad = "44444444-4444-4444-4444-444444444444"

    # Unauthenticated -> 401
    app.dependency_overrides.clear()
    client = TestClient(app)
    assert client.get(f"/api/v1/modules/list?teacher_id={uid}").status_code == 401
    assert client.post("/api/v1/modules/create", json={
        "storage_path": f"{uid}/a.pdf", "original_filename": "a.pdf",
        "subject": "Maths", "class_level": "10", "teacher_id": uid,
    }).status_code == 401

    # Authenticated as `uid`
    app.dependency_overrides[require_user] = lambda: AuthUser(id=uid, email="t@a4ai.in", is_anonymous=False, role="authenticated")

    class FakeAdminQ:
        def __init__(self):
            self._filters = {}

        def table(self, _name):
            return self

        def select(self, *_a):
            return self

        def eq(self, col, val):
            self._filters[col] = val
            return self

        def limit(self, _n):
            return self

        def execute(self):
            ok = self._filters.get("user_id") == uid and self._filters.get("institute_id") == inst_ok
            return SimpleNamespace(data=[{"institute_id": inst_ok}] if ok else [])

    monkeypatch.setattr("app.core.database.get_supabase_admin", lambda: FakeAdminQ())
    monkeypatch.setattr(ModuleService, "create_module", staticmethod(lambda **kw: ("mod-1", None)))
    monkeypatch.setattr(ModuleService, "list_modules", staticmethod(lambda tid, s=None, c=None: [{"id": "mod-1", "teacher_id": tid}]))
    monkeypatch.setattr(ModuleService, "get_module", staticmethod(lambda mid, tid: {"id": mid} if tid == uid and mid == "mod-1" else None))
    monkeypatch.setattr(ModuleService, "delete_module", staticmethod(lambda mid, tid: (tid == uid and mid == "mod-1", None)))
    monkeypatch.setattr(ModuleService, "process_module", staticmethod(lambda mid: {"success": True, "module_id": mid}))
    monkeypatch.setattr(ModuleService, "generate_test_from_module", staticmethod(lambda **kw: ({"questions": []}, None)))
    # plan quota has its own tests (test_entitlements_pg.py); here it always allows
    monkeypatch.setattr("app.api.v1.endpoints.modules.reserve", lambda *a: None)
    monkeypatch.setattr("app.api.v1.endpoints.modules.meter", lambda *a: None)

    try:
        # Mismatched teacher_id -> 403 across all module endpoints
        assert client.get(f"/api/v1/modules/list?teacher_id={other_uid}").status_code == 403
        assert client.get(f"/api/v1/modules/mod-1?teacher_id={other_uid}").status_code == 403
        assert client.delete(f"/api/v1/modules/mod-1?teacher_id={other_uid}").status_code == 403
        assert client.post("/api/v1/modules/mod-1/generate-test", json={"teacher_id": other_uid, "num_questions": 5}).status_code == 403
        assert client.post("/api/v1/modules/create", json={
            "storage_path": f"{other_uid}/a.pdf", "original_filename": "a.pdf",
            "subject": "Maths", "class_level": "10", "teacher_id": other_uid,
        }).status_code == 403
        # Mismatched institute_id -> 403
        assert client.post("/api/v1/modules/create", json={
            "storage_path": f"{uid}/a.pdf", "original_filename": "a.pdf",
            "subject": "Maths", "class_level": "10", "teacher_id": uid, "institute_id": inst_bad,
        }).status_code == 403
        # Non-owner storage_path -> 403
        assert client.post("/api/v1/modules/create", json={
            "storage_path": f"{other_uid}/a.pdf", "original_filename": "a.pdf",
            "subject": "Maths", "class_level": "10", "teacher_id": uid,
        }).status_code == 403
        # Non-owner process_module -> 403
        assert client.post("/api/v1/modules/process", json={"module_id": "mod-other"}).status_code == 403
        # Foreign / non-owned module_id on generate-test and download-worksheet -> 403
        assert client.post("/api/v1/modules/mod-other/generate-test", json={"teacher_id": uid, "num_questions": 5}).status_code == 403
        assert client.post("/api/v1/modules/mod-other/download-worksheet", json={
            "teacher_id": uid, "worksheet_data": {"questions": []},
        }).status_code == 403

        # Matching user + institute -> 200
        assert client.post("/api/v1/modules/create", json={
            "storage_path": f"{uid}/a.pdf", "original_filename": "a.pdf",
            "subject": "Maths", "class_level": "10", "teacher_id": uid, "institute_id": inst_ok,
        }).status_code == 200
        assert client.get("/api/v1/modules/list").status_code == 200
        assert client.post("/api/v1/modules/process", json={"module_id": "mod-1"}).status_code == 200
        assert client.post("/api/v1/modules/mod-1/generate-test", json={"teacher_id": uid, "num_questions": 5}).status_code == 200
    finally:
        app.dependency_overrides.clear()
