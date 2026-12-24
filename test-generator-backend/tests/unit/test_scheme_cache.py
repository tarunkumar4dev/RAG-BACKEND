"""The marking scheme is paid once per PAPER per teacher: same paper in another session (even an exported-again PDF,
even after the first session was deleted) reuses it; another teacher, another paper, a new model / builder version or
an expired copy builds afresh."""
import json

import pymupdf
import pytest

from app.services import job_worker as jw
from app.services import smart_assignment_service as svc
from app.services.answer_checker import scheme_cache as sc


def _pdf(path, text, title="t", date="D:20261219000000"):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    doc.set_metadata({"title": title, "creationDate": date, "modDate": date})
    doc.save(str(path))
    doc.close()
    return str(path)


# ── fingerprints ──

def test_an_exported_again_pdf_keeps_its_content_key(tmp_path):
    a = _pdf(tmp_path / "a.pdf", "Q1. Define refraction. (2)")
    b = _pdf(tmp_path / "b.pdf", "Q1. Define refraction. (2)", title="exported again", date="D:20261220000000")
    assert open(a, "rb").read() != open(b, "rb").read()
    src_a, con_a = svc.paper_fingerprints([a], [], 80)
    src_b, con_b = svc.paper_fingerprints([b], [], 80)
    assert src_a != src_b                                   # bytes differ: the old key missed this
    assert con_a == con_b                                   # what the pages draw is the same


def test_content_key_still_separates_what_must_differ(tmp_path, monkeypatch):
    a = _pdf(tmp_path / "a.pdf", "Q1. Define refraction. (2)")
    other = _pdf(tmp_path / "o.pdf", "Q1. Define reflection. (2)")
    key = _pdf(tmp_path / "k.pdf", "Ans 1: bending of light")
    base = svc.paper_fingerprints([a], [], 80)[1]
    assert base != svc.paper_fingerprints([other], [], 80)[1]        # another paper
    assert base != svc.paper_fingerprints([a], [], 40)[1]            # another total typed by the teacher
    assert base != svc.paper_fingerprints([a], [key], 80)[1]         # with an answer key
    assert base != svc.paper_fingerprints([], [a], 80)[1]            # the paper as the key ≠ the paper
    monkeypatch.setattr(svc, "RUBRIC_BUILDER_VERSION", "2099-01-01")
    assert base != svc.paper_fingerprints([a], [], 80)[1]            # a prompt change starts afresh
    monkeypatch.undo()
    monkeypatch.setattr(svc, "CHECKER_MODEL", "another-model")
    assert base != svc.paper_fingerprints([a], [], 80)[1]            # so does a model change


def test_a_photo_counts_by_its_bytes(tmp_path):
    p1, p2, p3 = tmp_path / "1.jpg", tmp_path / "2.jpg", tmp_path / "3.jpg"
    p1.write_bytes(b"\xff\xd8photo-a")
    p2.write_bytes(b"\xff\xd8photo-a")
    p3.write_bytes(b"\xff\xd8photo-b")
    c = lambda p: svc.paper_fingerprints([str(p)], [], 10)[1]      # noqa: E731
    assert c(p1) == c(p2) != c(p3)


def test_an_unreadable_pdf_falls_back_to_its_bytes(tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"not really a pdf")
    src, con = svc.paper_fingerprints([str(bad)], [], 10)
    assert len(src) == 64 and len(con) == 64


# ── the Storage copy ──

class MemStorage:
    def __init__(self, fail=False):
        self.files, self.fail, self.reads, self.writes = {}, fail, [], []

    def download(self, bucket, path):
        self.reads.append((bucket, path))
        if self.fail:
            raise RuntimeError("storage down")
        return self.files.get((bucket, path))

    def remove(self, bucket, paths):
        for p in paths:
            self.files.pop((bucket, p), None)

    def upload(self, bucket, path, data, content_type):
        self.writes.append((bucket, path, content_type))
        if self.fail:
            raise RuntimeError("storage down")
        self.files[(bucket, path)] = data


FP1, FP2 = "a" * 64, "b" * 64
SCHEME = {"questions": [{"q_no": "1", "marks": 2}], "total_marks": 2, "build": {"est_cost_inr": 1.2}, "_tmp": 1}


def test_save_then_load_within_the_ttl_only_for_the_same_teacher():
    st = MemStorage()
    assert sc.save(st, "t1", [FP1, FP2, None, FP1], SCHEME, now=1000.0) == 2
    assert {w[1] for w in st.writes} == {f"_scheme_cache/t1/{FP1}.json", f"_scheme_cache/t1/{FP2}.json"}
    assert all(w[1].split("/")[0] != "t1" for w in st.writes)     # never in the folder the teacher can write
    got = sc.load(st, "t1", [FP2], now=1000.0 + 89 * 86400)
    assert got["questions"] == SCHEME["questions"] and "build" not in got and "_tmp" not in got
    assert sc.load(st, "t2", [FP1], now=1000.0) is None                        # another teacher's folder
    # a record copied into another teacher's folder is still refused
    st.files[("answer-sheets", f"_scheme_cache/t2/{FP1}.json")] = st.files[("answer-sheets", f"_scheme_cache/t1/{FP1}.json")]
    assert sc.load(st, "t2", [FP1], now=1000.0) is None
    assert sc.load(st, "t1", [FP1], now=1000.0 + 91 * 86400) is None          # older than 90 days ...
    assert ("answer-sheets", f"_scheme_cache/t1/{FP1}.json") not in st.files   # ... and deleted


def test_bad_keys_broken_records_and_storage_errors_are_misses():
    st = MemStorage()
    assert sc.save(st, "t1", ["../../x", "fp"], SCHEME) == 0 and st.writes == []
    assert sc.load(st, "t1", ["../../x"]) is None and st.reads == []
    st.files[("answer-sheets", f"_scheme_cache/t1/{FP1}.json")] = b"{not json"
    assert sc.load(st, "t1", [FP1]) is None
    st.files[("answer-sheets", f"_scheme_cache/t1/{FP1}.json")] = json.dumps({"saved_at": 1, "teacher_id": "t1",
                                                                             "rubric": {"questions": []}}).encode()
    assert sc.load(st, "t1", [FP1], now=2) is None                              # an empty scheme is no scheme
    down = MemStorage(fail=True)
    assert sc.load(down, "t1", [FP1]) is None
    assert sc.save(down, "t1", [FP1], SCHEME) == 0
    assert sc.load(None, "t1", [FP1]) is None and sc.save(None, "t1", [FP1], SCHEME) == 0


# ── two sessions, one build ──

class Sessions:
    """check_sessions in memory; reusable_rubric behaves like the SQL (same teacher, another ready session,
    either stored key matches)."""

    def __init__(self):
        self.rows = {}

    def row(self, table, row_id, key="id"):
        return self.rows.get(row_id)

    def rubric_building(self, session_id):
        pass

    def reusable_rubric(self, teacher_id, fingerprint, exclude_session_id):
        fps = [fingerprint] if isinstance(fingerprint, str) else list(fingerprint)
        for s in sorted(self.rows.values(), key=lambda s: -s["n"]):
            r = s.get("rubric") or {}
            if (s["teacher_id"] == teacher_id and s["id"] != exclude_session_id and s.get("rubric_status") == "ready"
                    and (r.get("source_fingerprint") in fps or r.get("content_fingerprint") in fps)):
                return r
        return None

    def save_rubric(self, session_id, rubric):
        self.rows[session_id].update(rubric=rubric, rubric_status="ready")

    def finish(self, job_id, ok, *a, **k):
        return {"state": "done"}


@pytest.fixture
def world(tmp_path, monkeypatch):
    store, storage, files, builds = Sessions(), MemStorage(), {}, []
    w = jw.JobWorker.__new__(jw.JobWorker)
    w.store, w.storage, w._run_usage, w._stages, w._job_tag = store, storage, {}, {}, "job=test"
    monkeypatch.setattr(w, "_sheet_file", lambda p, folder, prefix, msg, temps: files[p], raising=False)
    monkeypatch.setattr(w, "_wake_session", lambda sid: 0, raising=False)
    monkeypatch.setattr(w, "_emit", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(jw, "_cleanup", lambda paths: None)

    def build(qp, key, **kw):
        builds.append(qp)
        return {"questions": [{"q_no": "1", "marks": 80}], "total_marks": 80}

    monkeypatch.setattr(svc, "build_rubric", build)

    def check(teacher, session_id, text, exported="first", n=[0]):
        n[0] += 1
        path = f"{teacher}/{session_id}/paper/qp.pdf"
        files[path] = _pdf(tmp_path / f"{session_id}.pdf", text, title=exported, date=f"D:202612{10 + n[0]:02d}000000")
        store.rows[session_id] = {"id": session_id, "teacher_id": teacher, "source": "upload", "qp_paths": [path],
                                  "key_paths": [], "total_marks": 80, "rubric": None, "rubric_status": "building",
                                  "n": n[0]}
        w._session_rubric_job({"id": f"j-{session_id}", "teacher_id": teacher, "session_id": session_id, "usage": {}})
        return store.rows[session_id]["rubric"]

    return type("World", (), {"store": store, "storage": storage, "builds": builds, "check": staticmethod(check)})


PAPER = "Q1. If a is an odd number, show that a^2 - 1 is divisible by 8. (80 marks paper)"


def test_two_sessions_same_teacher_same_paper_pay_for_one_build(world):
    first = world.check("t1", "s1", PAPER)
    again = world.check("t1", "s2", PAPER, exported="uploaded again next day")   # new bytes, same pages
    assert len(world.builds) == 1
    assert again["reused_from_scheme"] and again["questions"] == first["questions"]
    assert again["content_fingerprint"] == first["content_fingerprint"]
    assert again["source_fingerprint"] != first["source_fingerprint"]
    assert "build" not in again                                              # not the other session's cost


def test_the_scheme_outlives_a_deleted_session(world):
    world.check("t1", "s1", PAPER)
    world.store.rows.clear()                                                  # the teacher deleted the check
    again = world.check("t1", "s3", PAPER, exported="third upload")
    assert len(world.builds) == 1 and again["reused_from_scheme"]


def test_no_reuse_across_teachers_or_papers(world):
    world.check("t1", "s1", PAPER)
    world.check("t2", "s2", PAPER)                                            # another teacher: own build
    world.check("t1", "s3", "Q1. A completely different paper. (80)")         # another paper: own build
    assert len(world.builds) == 3
    owners = {w[1].split("/")[1] for w in world.storage.writes}
    assert owners == {"t1", "t2"}                                             # each copy in its own teacher's folder


def test_a_fallback_built_scheme_is_not_kept(world, monkeypatch):
    # the build's usage says another model answered (the Gemini rescue)
    monkeypatch.setattr(jw, "add_usage", lambda total, part: {**(total or {}), **(part or {}), "fallback_used": True})
    world.check("t1", "s1", PAPER)
    assert world.storage.writes == []
