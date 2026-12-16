"""The review gate (migration 55) on real SQL: a copy the checker could not grade safely stays at 'checked'
until the teacher who owns it approves, and a re-check takes any earlier approval and parent link away.

Before 55, a4_check_sheet_final() promoted EVERY 'checked' copy with a result straight to 'approved', with no
gate at all. That is how four zero-mark copies reached parents in December, one of them 0 out of 86 for a
sheaf that was the question paper and its answer key.
"""

import json

import pytest

from tests.integration.conftest import T1

OTHER_TEACHER = "00000000-0000-0000-0000-0000000000a3"
RESULT = {"graded_questions": [], "total_marks_awarded": 0, "max_marks": 20}


def run(db, uid, sql: str, args: tuple = ()):
    """`sql` with auth.uid() = uid, or the service role (auth.uid() null) when uid is None. Every db.q()
    opens its own connection, so the claim has to ride along with the statement."""
    claims = json.dumps({"sub": uid}) if uid else ""
    return db.q("select set_config('request.jwt.claims', %s, false); " + sql, (claims, *args))


@pytest.fixture
def copy(db):
    """A teacher's own Check Copies sheet (no submission), waiting for its result."""
    session_id = db.one("insert into check_sessions (teacher_id, title, source, total_marks)"
                        " values (%s, 'Review gate', 'test', 20) returning id", (T1,))
    sheet_id = db.one("""insert into check_sheets (session_id, teacher_id, student_name, pages, status,
                                                   source_bucket, max_marks)
                         values (%s, %s, 'Student A', array['t/s/sh/norm/p0.jpg'], 'uploaded',
                                 'answer-sheets', 20) returning id""", (session_id, T1))
    return {"session": str(session_id), "id": str(sheet_id)}


def row(db, sheet_id: str) -> dict:
    return db.one("select row_to_json(s) from check_sheets s where id = %s", (sheet_id,))


def save(db, sheet_id: str, *, blocked: bool, result=None):
    """What JobStore.save_result() writes, as the worker writes it: service role, so auth.uid() is null."""
    run(db, None, "update check_sheets set status = 'checked', ai_result = %s, ai_marks = 0,"
                  " review_blocked = %s, checked_at = now(), updated_at = now() where id = %s",
        (json.dumps(result or RESULT), blocked, sheet_id))


# ── the gate ─────────────────────────────────────────────────────────

def test_a_clean_result_is_still_published_the_moment_it_is_saved(db, copy):
    save(db, copy["id"], blocked=False)
    after = row(db, copy["id"])

    assert after["status"] == "approved"           # unchanged behaviour for every gradeable copy
    assert after["approved_at"] is not None
    assert after["final_marks"] == 0
    assert after["review_blocked"] is False


def test_a_blocked_result_stops_at_checked(db, copy):
    save(db, copy["id"], blocked=True)
    after = row(db, copy["id"])

    assert after["status"] == "checked"            # the gate: no automatic publication
    assert after["approved_at"] is None
    assert after["review_blocked"] is True


def test_the_worker_can_never_publish_a_blocked_copy_itself(db, copy):
    """The service role has no auth.uid(), which is exactly what the gate requires. Nothing the worker
    writes can release a held-back copy."""
    save(db, copy["id"], blocked=True)
    with pytest.raises(Exception, match="needs a teacher"):
        run(db, None, "update check_sheets set status = 'approved' where id = %s", (copy["id"],))
    assert row(db, copy["id"])["status"] == "checked"


def test_a_client_cannot_publish_a_blocked_copy_by_writing_the_status(db, copy):
    save(db, copy["id"], blocked=True)
    with pytest.raises(Exception, match="needs a teacher"):
        run(db, T1, "update check_sheets set status = 'approved' where id = %s", (copy["id"],))
    assert row(db, copy["id"])["status"] == "checked"


def test_a_client_cannot_switch_the_flag_off(db, copy):
    """review_blocked is not in the columns granted to `authenticated`, and even run as the owner the
    trigger puts it back: only approve_checked_copy() may clear it."""
    save(db, copy["id"], blocked=True)
    run(db, T1, "update check_sheets set review_blocked = false where id = %s", (copy["id"],))
    assert row(db, copy["id"])["review_blocked"] is True


def test_forging_the_approver_without_the_rpc_still_leaves_the_copy_held(db, copy):
    save(db, copy["id"], blocked=True)
    run(db, T1, "update check_sheets set review_approved_by = %s, review_blocked = false where id = %s",
        (T1, copy["id"]))
    after = row(db, copy["id"])
    assert after["status"] == "checked" and after["review_blocked"] is True


# ── the one authorised way through ───────────────────────────────────

def test_the_owning_teacher_can_approve_and_the_marks_do_not_move(db, copy):
    save(db, copy["id"], blocked=True)
    before = row(db, copy["id"])

    out = run(db, T1, "select public.approve_checked_copy(%s)", (copy["id"],))[0][0]
    after = row(db, copy["id"])

    assert out == {"status": "approved", "changed": True}
    assert after["status"] == "approved" and after["review_blocked"] is False
    assert after["review_approved_by"] == T1 and after["review_approved_at"] is not None
    assert after["ai_marks"] == before["ai_marks"] and after["ai_result"] == before["ai_result"]


def test_approving_twice_changes_nothing_the_second_time(db, copy):
    save(db, copy["id"], blocked=True)
    first = run(db, T1, "select public.approve_checked_copy(%s)", (copy["id"],))[0][0]
    second = run(db, T1, "select public.approve_checked_copy(%s)", (copy["id"],))[0][0]

    assert first["changed"] is True
    assert second == {"status": "approved", "changed": False}


def test_another_teacher_cannot_approve_someone_elses_copy(db, copy):
    save(db, copy["id"], blocked=True)
    with pytest.raises(Exception, match="not found"):
        run(db, OTHER_TEACHER, "select public.approve_checked_copy(%s)", (copy["id"],))
    assert row(db, copy["id"])["status"] == "checked"


def test_a_signed_out_caller_cannot_approve(db, copy):
    save(db, copy["id"], blocked=True)
    with pytest.raises(Exception, match="not found"):
        run(db, None, "select public.approve_checked_copy(%s)", (copy["id"],))
    assert row(db, copy["id"])["status"] == "checked"


def test_a_copy_without_a_result_cannot_be_approved_into_existence(db, copy):
    out = run(db, T1, "select public.approve_checked_copy(%s)", (copy["id"],))[0][0]
    assert out == {"status": "uploaded", "changed": False}
    assert row(db, copy["id"])["status"] == "uploaded"


# ── re-check lifecycle ───────────────────────────────────────────────

def test_a_re_check_that_comes_back_blocked_does_not_inherit_the_old_approval(db, copy):
    save(db, copy["id"], blocked=False)
    run(db, T1, "select public.approve_checked_copy(%s)", (copy["id"],))
    assert row(db, copy["id"])["status"] == "approved"

    save(db, copy["id"], blocked=True, result={**RESULT, "percentage": 0})   # a different ai_result
    after = row(db, copy["id"])

    assert after["status"] == "checked"
    assert after["review_approved_by"] is None and after["review_approved_at"] is None
    assert after["review_blocked"] is True


def test_a_re_upload_clears_the_approval_and_the_total(db, copy):
    save(db, copy["id"], blocked=False)
    assert row(db, copy["id"])["status"] == "approved"

    run(db, T1, "update check_sheets set pages = array['a.jpg','b.jpg'], status = 'uploaded' where id = %s",
        (copy["id"],))
    after = row(db, copy["id"])

    assert after["status"] == "uploaded"
    assert after["approved_at"] is None and after["final_marks"] is None
    assert after["review_approved_by"] is None


def test_a_new_result_takes_the_parent_link_away(db, copy):
    """resolve_parent_pdf_link() checks only the token and its expiry, never the copy, so deleting the row
    is the only way to take a shared /p/<token> back."""
    save(db, copy["id"], blocked=False)
    token = db.one("insert into parent_pdf_links (sheet_id, path, signature) values (%s, %s, 'sig')"
                   " returning token", (copy["id"], f"{T1}/{copy['session']}/{copy['id']}/rendered/x.pdf"))
    assert db.one("select public.resolve_parent_pdf_link(%s)", (token,)) is not None

    save(db, copy["id"], blocked=True, result={**RESULT, "percentage": 0})

    assert db.one("select count(*) from parent_pdf_links where sheet_id = %s", (copy["id"],)) == 0
    assert db.one("select public.resolve_parent_pdf_link(%s)", (token,)) is None


def test_a_held_back_copy_is_refused_a_parent_pdf_link(db, copy):
    save(db, copy["id"], blocked=True)
    path = f"{T1}/{copy['session']}/{copy['id']}/rendered/parent_{'a' * 64}.pdf"
    db.q("insert into storage.objects (bucket_id, name, metadata) values ('answer-sheets', %s, '{}')", (path,))

    with pytest.raises(Exception, match="PDF unavailable"):
        run(db, T1, "select public.create_parent_pdf_link(%s, %s, 'sig')",
            (copy["id"], f"parent_{'a' * 64}.pdf"))

    run(db, T1, "select public.approve_checked_copy(%s)", (copy["id"],))
    got = run(db, T1, "select public.create_parent_pdf_link(%s, %s, 'sig')",
              (copy["id"], f"parent_{'a' * 64}.pdf"))[0][0]
    assert got                                      # the same request succeeds once it is approved


# ── grace marks and history are untouched ────────────────────────────

def test_grace_marks_still_total_the_same_way_after_approval(db, copy):
    save(db, copy["id"], blocked=True, result={**RESULT, "total_marks_awarded": 12})
    db.q("update check_sheets set ai_marks = 12 where id = %s", (copy["id"],))
    run(db, T1, "select public.approve_checked_copy(%s)", (copy["id"],))

    run(db, T1, "update check_sheets set grace_marks = 2 where id = %s", (copy["id"],))
    after = row(db, copy["id"])
    assert after["final_marks"] == 14 and after["grace_marks"] == 2

    with pytest.raises(Exception, match="Grace marks can be at most"):
        run(db, T1, "update check_sheets set grace_marks = 20 where id = %s", (copy["id"],))


def test_a_copy_approved_before_the_gate_existed_keeps_its_marks(db, copy):
    """The column defaults to false, so every historically approved copy reads as publishable and nothing
    about it is recomputed."""
    save(db, copy["id"], blocked=False)
    before = row(db, copy["id"])
    assert before["review_blocked"] is False and before["status"] == "approved"

    run(db, T1, "update check_sheets set roll_no = '7' where id = %s", (copy["id"],))
    after = row(db, copy["id"])
    assert after["status"] == "approved" and after["ai_marks"] == before["ai_marks"]
    assert after["final_marks"] == before["final_marks"]
