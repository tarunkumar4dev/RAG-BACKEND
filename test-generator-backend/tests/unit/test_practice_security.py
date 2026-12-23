"""
Unit & security tests for the hardened Student Practice Engine,
anti-cheating DTO allowlists, deterministic option shuffling,
HMAC session tokens, quiz/library auth gates, and correlation IDs.
"""
from __future__ import annotations

import os
import sys
import time
import uuid
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("SUPABASE_URL", "https://example.supabase.co")
os.environ.setdefault("SUPABASE_ANON_KEY", "anon-test-key")
os.environ.setdefault("SUPABASE_SERVICE_KEY", "service-test-key")
os.environ.setdefault("GEMINI_API_KEY", "gemini-test-key")

from app.core.auth import AuthUser, require_user, optional_user
from app.core import rate_limit
from app.main import app
from app.services import practice_security as sec
from app.services import question_validator as qv

sys.path.insert(0, str(os.path.join(os.path.dirname(__file__), "..", "..", "scripts")))
from audit_question_bank import audit_rows  # noqa: E402


STUDENT = AuthUser(id="11111111-1111-1111-1111-111111111111", email="stu@example.com", is_anonymous=False, role="authenticated")
TEACHER = AuthUser(id="22222222-2222-2222-2222-222222222222", email="tch@example.com", is_anonymous=False, role="authenticated")
SESSION_ID = "33333333-3333-3333-3333-333333333333"


def _sample_leaked_question(qid: int, *, answered: bool = False, revealed: bool = False) -> dict:
    att = None
    if answered or revealed:
        att = {"status": "answered" if answered else "revealed", "is_revealed": revealed, "is_correct": True if answered else None}
    return {
        "id": qid,
        "question_number": f"Q{qid}",
        "question_text": "What is the value of sin 30°?",
        "question_type": "mcq",
        "difficulty": "easy",
        "options": ["1/2", "1", "0", "√3/2"],
        "option_shuffled": True,
        "answer": "1/2",
        "correct_option": "A",
        "correct_index": 0,
        "correct_indices": [0],
        "accepted_answers": ["0.5"],
        "explanation": "sin 30° equals 1/2 by standard ratio table.",
        "solution_steps": ["Recall sin 30° = 1/2"],
        "marking_points": ["1 mark for 1/2"],
        "answer_mode": "mcq",
        "is_verifiable": True,
        "has_answer_key": True,
        "coin_eligible": True,
        "question_deadline_at": "2026-12-21T16:00:00Z",
        "attempt": att,
        "is_bookmarked": False,
    }


def test_pre_submit_dto_strips_every_answer_key_field():
    raw = _sample_leaked_question(101, answered=False, revealed=False)
    clean = sec.sanitize_practice_question(raw)
    assert sec.assert_no_answer_leak(clean) == []
    for forbidden in sec.FORBIDDEN_PRE_SUBMIT_FIELDS:
        assert forbidden not in clean
    assert clean["options"] == ["1/2", "1", "0", "√3/2"]
    assert clean["option_shuffled"] is True


def test_post_submit_and_revealed_dto_allow_solution_fields():
    answered = sec.sanitize_practice_question(_sample_leaked_question(102, answered=True))
    assert answered["answer"] == "1/2"
    assert answered["correct_index"] == 0
    assert answered["explanation"] is not None

    revealed = sec.sanitize_practice_question(_sample_leaked_question(103, revealed=True))
    assert revealed["answer"] == "1/2"
    assert revealed["solution_steps"] == ["Recall sin 30° = 1/2"]


def test_option_shuffle_safety_and_roundtrip_mapping():
    assert qv.options_safe_to_shuffle(["1", "2", "3", "4"]) is True
    assert qv.options_safe_to_shuffle(["1", "2", "3", "All of the above"]) is False
    assert qv.options_safe_to_shuffle(["x = 1", "x = 2", "Both A and B", "None of these"]) is False
    assert qv.options_safe_to_shuffle(["True", "(a) and (b)", "False", "0"]) is False

    order_a = qv.deterministic_option_order(4, seed=42, question_id=101, shuffle=True)
    order_b = qv.deterministic_option_order(4, seed=42, question_id=101, shuffle=True)
    order_c = qv.deterministic_option_order(4, seed=99, question_id=101, shuffle=True)
    assert order_a == order_b  # deterministic within session
    assert sorted(order_a) == [0, 1, 2, 3]
    assert order_a != order_c or sorted(order_c) == [0, 1, 2, 3]

    # Roundtrip canonical <-> display preserves exact grading identity.
    opts = ["1/2", "1", "0", "√3/2"]
    canonical_correct = 0  # "1/2"
    shuffled = qv.apply_option_order(opts, order_a)
    display_idx = qv.map_canonical_to_display(canonical_correct, order_a)
    assert display_idx is not None
    assert shuffled[display_idx] == "1/2"
    assert qv.map_display_to_canonical(display_idx, order_a) == canonical_correct


def test_hmac_session_token_binding_and_expiry():
    tok = sec.sign_session_token(STUDENT.id, SESSION_ID, ttl_seconds=120)
    assert sec.verify_session_token(tok, user_id=STUDENT.id, session_id=SESSION_ID) is True
    assert sec.verify_session_token(tok, user_id=TEACHER.id, session_id=SESSION_ID) is False
    assert sec.verify_session_token(tok, user_id=STUDENT.id, session_id=str(uuid.uuid4())) is False
    assert sec.verify_session_token(tok + "x", user_id=STUDENT.id, session_id=SESSION_ID) is False


def test_question_bank_audit_catches_defects_read_only():
    rows = [
        {"id": 1, "question_text": "Value of π?", "question_type": "mcq", "options": ["3.14", "2.14", "1.14", "4.14"], "answer": "A"},
        {"id": 2, "question_text": "", "question_type": "mcq", "options": ["1", "1"], "answer": ""},
        {"id": 3, "question_text": "See figure", "question_type": "mcq", "options": ["A", "B", "C", "All of the above"], "figure_ref": "fig3", "image_url": None, "answer": "D"},
        {"id": 4, "question_text": "<script>alert(1)</script>", "question_type": "short_answer", "answer": "x"},
    ]
    report = audit_rows(rows, require_answer_key=True)
    assert report["total_scanned"] == 4
    assert report["valid_count"] == 2  # row 1 and row 3 (missing figure is warning, not hard defect)
    assert report["invalid_count"] == 2
    assert report["shuffleable_mcq_count"] == 1  # row 3 has "All of the above" -> never shuffled
    assert "empty_question_text" in report["issues"]
    assert "duplicate_option_text" in report["issues"]
    assert "unsafe_markup" in report["issues"]
    assert "missing_figure_image" in report["warnings"]


def test_practice_endpoints_strip_answers_and_echo_correlation_id():
    def _fake_rpc(token, fn_name, params):
        if fn_name == "get_practice_questions":
            return {
                "language": "en",
                "total": 2,
                "hasMore": False,
                "timed_mode": True,
                "per_question_seconds": 90,
                "server_now": "2026-12-21T15:58:30Z",
                "questions": [
                    _sample_leaked_question(1, answered=False),
                    _sample_leaked_question(2, answered=True),
                ],
            }
        if fn_name == "get_practice_bookmarks":
            return {
                "total": 1,
                "subjects": ["Mathematics"],
                "items": [{
                    "question_id": 1,
                    "class_grade": "10",
                    "subject": "Mathematics",
                    "chapter": "Trigonometry",
                    "question_text": "Find sin 30°",
                    "answer": "LEAK_ME_NOT",
                    "explanation": "LEAK_ME_NOT",
                    "is_archived": True,
                }],
            }
        if fn_name == "get_practice_history":
            return {"total": 1, "subjects": ["Mathematics"], "items": [{"id": SESSION_ID, "status": "completed", "answer": "LEAK"}]}
        if fn_name == "get_my_practice_summary":
            return {"streak": 3, "attempted_total": 10, "correct_total": 8, "accuracy": 80}
        if fn_name == "get_my_streak_and_calendar":
            return {"current_streak": 3, "longest_streak": 5, "total_active_days": 7, "today": "2026-12-21", "days": []}
        return {"ok": True}

    app.dependency_overrides[require_user] = lambda: STUDENT
    try:
        with patch("app.api.v1.endpoints.practice._rpc_sync", side_effect=_fake_rpc):
            client = TestClient(app)

            r_q = client.get(
                f"/api/v1/practice/sessions/{SESSION_ID}/questions",
                params={"class_grade": "10", "subject": "Mathematics", "chapter": "Trigonometry"},
                headers={"Authorization": "Bearer fake.jwt.token", "X-Correlation-ID": "trace-abc-12345"},
            )
            assert r_q.status_code == 200
            assert r_q.headers.get("X-Correlation-ID") == "trace-abc-12345"
            body = r_q.json()
            assert sec.assert_no_answer_leak(body) == []
            assert "answer" not in body["questions"][0]
            assert body["questions"][1]["answer"] == "1/2"

            r_bm = client.get("/api/v1/practice/bookmarks", headers={"Authorization": "Bearer fake.jwt.token"})
            assert r_bm.status_code == 200
            bm_body = r_bm.json()
            assert sec.assert_no_answer_leak(bm_body) == []
            assert bm_body["items"][0]["is_archived"] is True

            r_h = client.get("/api/v1/practice/history", headers={"Authorization": "Bearer fake.jwt.token"})
            assert r_h.status_code == 200
            assert sec.assert_no_answer_leak(r_h.json()) == []

            r_s = client.get("/api/v1/practice/summary", headers={"Authorization": "Bearer fake.jwt.token"})
            assert r_s.status_code == 200
            assert sec.assert_no_answer_leak(r_s.json()) == []

            r_st = client.get("/api/v1/practice/streak", headers={"Authorization": "Bearer fake.jwt.token"})
            assert r_st.status_code == 200
            assert sec.assert_no_answer_leak(r_st.json()) == []

            r_meta = client.get("/api/v1/practice/metadata")
            assert r_meta.status_code == 200
            assert r_meta.json()["ok"] is True

            # Bad session ID must return clean 400 with zero leak.
            r_bad = client.get(
                "/api/v1/practice/sessions/not-a-uuid/questions",
                params={"class_grade": "10", "subject": "Mathematics", "chapter": "Trigonometry"},
                headers={"Authorization": "Bearer fake.jwt.token"},
            )
            assert r_bad.status_code == 400
            assert sec.assert_no_answer_leak(r_bad.json()) == []
    finally:
        app.dependency_overrides.clear()


def test_ncert_library_redacts_answers_for_anon_and_students():
    sample_impl = {
        "ok": True,
        "total": 1,
        "questions": [{
            "id": 99,
            "question_text": "What is 2 + 2?",
            "options": ["3", "4", "5", "6"],
            "answer": "4",
            "explanation": "Basic addition",
        }],
    }
    client = TestClient(app)
    with patch("app.api.v1.endpoints.test_generator._ncert_questions_impl", return_value=sample_impl), \
         patch("app.api.v1.endpoints.test_generator.is_verified_staff", return_value=False):
        r = client.get("/api/v1/test-generator/ncert-questions", params={"limit": 100, "offset": 9999})
        assert r.status_code == 200
        body = r.json()
        assert body["answers_redacted"] is True
        assert sec.assert_no_answer_leak(body) == []
        assert "answer" not in body["questions"][0]

    with patch("app.api.v1.endpoints.test_generator._ncert_questions_impl", return_value=sample_impl), \
         patch("app.api.v1.endpoints.test_generator.is_verified_staff", return_value=True):
        r_staff = client.get("/api/v1/test-generator/ncert-questions", params={"limit": 50})
        assert r_staff.status_code == 200
        assert r_staff.json()["questions"][0]["answer"] == "4"


def test_quiz_create_rejects_anon_and_cross_teacher():
    client = TestClient(app)
    payload = {
        "test_id": str(uuid.uuid4()),
        "teacher_id": TEACHER.id,
        "duration_minutes": 30,
        "max_marks": 50,
        "passing_marks": 17,
    }
    r_anon = client.post("/api/v1/test-generator/quiz/create", json=payload)
    assert r_anon.status_code == 401

    app.dependency_overrides[require_user] = lambda: STUDENT
    try:
        r_spoof = client.post("/api/v1/test-generator/quiz/create", json=payload)
        assert r_spoof.status_code == 403
    finally:
        app.dependency_overrides.clear()


def test_rate_limits_tightened_for_ncert_and_practice():
    assert rate_limit.ROUTE_LIMITS["GET /api/v1/test-generator/ncert-questions"] <= 120
    assert rate_limit.ROUTE_LIMITS["GET /api/v1/practice/sessions/{session_id}/questions"] <= 60
    assert rate_limit.ROUTE_LIMITS["POST /api/v1/practice/sessions/{session_id}/submit"] <= 60
    assert rate_limit.ROUTE_LIMITS["POST /api/v1/practice/sessions/{session_id}/reveal"] <= 30


def test_submit_accepts_unkeyed_long_math_answer_and_rejects_empty():
    long_math = (
        "Angle swept in 60 min = 360°\n"
        "Angle swept in 5 min (θ) = 360° / 12 = 30°\n"
        "Radius r = 14 cm\n"
        "Area = (θ/360°) × πr² = (30/360) × (22/7) × 14 × 14 = 154/3 cm² ≈ 51.33 cm²\n"
        + ("Step check: verified.\n" * 60)
    )
    assert len(long_math) > 500 and len(long_math) <= 4000

    captured: dict = {}

    def _fake_rpc(token, fn_name, params):
        captured.update(params)
        return {
            "ok": True,
            "idempotent_replay": False,
            "locked": True,
            "attempt_id": "att-1",
            "submitted_answer": params["p_submitted_answer"],
            "is_correct": None,
            "is_verifiable": False,
            "coins_awarded": 0,
            "answer": None,
        }

    app.dependency_overrides[require_user] = lambda: STUDENT
    try:
        with patch("app.api.v1.endpoints.practice._rpc_sync", side_effect=_fake_rpc):
            client = TestClient(app)
            hdr = {"Authorization": "Bearer fake.jwt.token"}

            # Empty submission must be rejected with 400 before hitting DB.
            r_empty = client.post(
                f"/api/v1/practice/sessions/{SESSION_ID}/submit",
                json={"question_id": 501, "submitted_answer": "   ", "idempotency_key": "idem-empty-001"},
                headers=hdr,
            )
            assert r_empty.status_code == 400
            assert r_empty.json()["detail"]["code"] == "empty_answer"

            # Unkeyed long math answer (>500 chars) succeeds with evaluation_unavailable & 0 coins.
            r_ok = client.post(
                f"/api/v1/practice/sessions/{SESSION_ID}/submit",
                json={"question_id": 501, "submitted_answer": long_math, "idempotency_key": "idem-math-0001"},
                headers=hdr,
            )
            assert r_ok.status_code == 200
            body = r_ok.json()
            assert body["ok"] is True
            assert body["evaluation_status"] == "evaluation_unavailable"
            assert body["is_correct"] is None
            assert body["coins_awarded"] == 0
            assert captured["p_submitted_answer"].startswith("Angle swept in 60 min")
            assert len(captured["p_submitted_answer"]) > 500
    finally:
        app.dependency_overrides.clear()
