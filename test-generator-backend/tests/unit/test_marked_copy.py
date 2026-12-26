"""Server-side red-pen marked copy (answer_checker/marked_copy.py + GET /copy-checker/marked-copy/...).

Pure rendering from a stored result: every test builds page JPEGs in memory and reads the PDF back with pymupdf —
the words on it, where they sit, and the image bytes inside."""

import asyncio
import io
from types import SimpleNamespace

import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.services.answer_checker import marked_copy as mc

W_PX, H_PX = 1240, 1754


def _jpeg(color=(250, 250, 245), size=(W_PX, H_PX), quality=80) -> bytes:
    b = io.BytesIO()
    Image.new("RGB", size, color).save(b, "JPEG", quality=quality)
    return b.getvalue()


def _pages(n, blank=()):
    return [{"index": i, "path": f"u/s/c/norm/p{i}.jpg", "w": W_PX, "h": H_PX, "blank": i in blank} for i in range(n)]


def _q(q_no, got, of, page=0, y=500, **kw):
    return {"q_no": q_no, "marks_awarded": got, "max_marks": of, "page_index": page, "y_start": y, **kw}


def _build(gq, pages, images=None, total=0, max_marks=10, name=None, **kw):
    imgs = images if images is not None else {p["path"]: _jpeg() for p in pages}
    pdf = asyncio.run(mc.generate_marked_copy(gq, pages, total, max_marks, name,
                                              fetch=lambda path: imgs[path], **kw))
    return pymupdf.open(stream=pdf, filetype="pdf"), pdf


def _spans(page):
    """[(text, x0, y0)] of every text span on the page."""
    out = []
    for b in page.get_text("dict")["blocks"]:
        for line in b.get("lines", []):
            for s in line["spans"]:
                if s["text"].strip():
                    out.append((s["text"].strip(), s["bbox"][0], s["bbox"][1]))
    return out


# ── what each question gets ──────────────────────────────────────────────────────────────────────────────
def test_full_zero_partial_and_not_attempted():
    gq = [_q("1", 3, 3, y=100), _q("2", 0, 2, y=300), _q("3", 1.5, 3, y=500), _q("4", 0, 2, y=700, not_attempted=True)]
    doc, _ = _build(gq, _pages(1), total=4.5, max_marks=10)
    texts = [t for t, _, _ in _spans(doc[0])]
    for t in ("3/3", "0/2", "1.5/3", "Total: 4.5/10"):
        assert t in texts, t
    assert "~" in texts                                   # the partial-marks symbol
    assert not any(t.endswith("/2") and t != "0/2" for t in texts)   # Q4 (not attempted) prints no marks
    assert [mc.kind_of(q) for q in gq] == ["full", "zero", "partial", "none"]


def test_a_question_with_sub_parts_shows_only_the_parent_total():
    q = _q("5", 3.5, 6, y=400, has_subparts=True, subpart_grades=[
        {"sub_id": "a", "marks_awarded": 1, "max_marks": 1, "page_index": 0, "y_start": 400},
        {"sub_id": "b", "marks_awarded": 2.5, "max_marks": 5, "page_index": 0, "y_start": 600}])
    texts = [t for t, _, _ in _spans(_build([q], _pages(1))[0][0])]
    assert "3.5/6" in texts
    assert "1/1" not in texts and "2.5/5" not in texts


def test_teacher_override_is_what_is_printed():
    texts = [t for t, _, _ in _spans(_build([_q("1", 1, 3, teacher_marks=2)], _pages(1))[0][0])]
    assert "2/3" in texts and "1/3" not in texts


def test_an_or_alternative_that_does_not_count_gets_no_mark():
    texts = [t for t, _, _ in _spans(_build([_q("1", 2, 2, counted=False)], _pages(1))[0][0])]
    assert "2/2" not in texts


# ── where it goes ────────────────────────────────────────────────────────────────────────────────────────
def test_marks_stay_out_of_the_writing_area():
    gq = [_q(str(i), 12.5, 20, y=100 + i * 120) for i in range(1, 7)]   # widest realistic label
    doc, _ = _build(gq, _pages(1), total=75, max_marks=120)
    page = doc[0]
    floor = page.rect.width * mc.WRITING_FRACTION
    marks = [(t, x) for t, x, _ in _spans(page) if t == "12.5/20" or t == "~"]
    assert len(marks) == 12
    assert all(x >= floor - 0.5 for _, x in marks), marks
    right = page.rect.width - mc.RIGHT_MARGIN_PX * mc.PT_PER_PX
    for d in page.get_drawings():                       # ticks / crosses / dashes: also in the margin
        if d["rect"].y0 > 150:                          # (the total box at the top is the one exception)
            assert d["rect"].x0 >= floor - 0.5 and d["rect"].x1 <= right + 0.5


def test_close_y_starts_are_pushed_apart():
    gq = [_q("1", 1, 2, y=400), _q("2", 2, 2, y=405), _q("3", 0, 2, y=410), _q("4", 1, 2, y=415)]
    doc, _ = _build(gq, _pages(1))
    ys = sorted(y for t, _, y in _spans(doc[0]) if t in ("1/2", "2/2", "0/2"))
    assert len(ys) == 4
    gap_pt = mc.MIN_GAP_PX * mc.PT_PER_PX
    assert all(b - a >= gap_pt - 0.5 for a, b in zip(ys, ys[1:])), ys


def test_place_spreads_and_slides_up_at_the_bottom():
    assert mc.place([100, 105, 110], top=0, bottom=1000, gap=30) == [100, 130, 160]
    assert mc.place([990, 995], top=0, bottom=1000, gap=30) == [970, 1000]
    assert mc.place([-50], top=10, bottom=1000, gap=30) == [10]


def test_a_mark_at_the_very_top_of_page_one_is_not_hidden_under_the_total():
    doc, _ = _build([_q("1", 2, 2, y=0)], _pages(1), total=2, max_marks=2, name="Ranvir")
    spans = _spans(doc[0])
    box_bottom = max(y for t, _, y in spans if t in ("Total: 2/2", "Ranvir"))
    mark_y = next(y for t, _, y in spans if t == "2/2")
    assert mark_y > box_bottom


def test_a_question_spanning_pages_is_marked_where_it_starts():
    doc, _ = _build([_q("1", 4, 5, page=1, y=900)], _pages(3))
    assert "4/5" not in [t for t, _, _ in _spans(doc[0])]
    assert "4/5" in [t for t, _, _ in _spans(doc[1])]
    assert "4/5" not in [t for t, _, _ in _spans(doc[2])]


# ── page 1 ───────────────────────────────────────────────────────────────────────────────────────────────
def test_total_box_with_name_in_the_top_right():
    doc, _ = _build([_q("1", 2, 2)], _pages(2), total=31.5, max_marks=40, name="Ranvir Singh")
    spans = {t: (x, y) for t, x, y in _spans(doc[0])}
    assert "Total: 31.5/40" in spans and "Ranvir Singh" in spans
    x, y = spans["Total: 31.5/40"]
    assert x > doc[0].rect.width / 2 and y < doc[0].rect.height * 0.1
    assert "Total: 31.5/40" not in [t for t, _, _ in _spans(doc[1])]


def test_a_question_with_no_page_is_listed_under_the_total():
    doc, _ = _build([_q("7", 1, 1, page=None, y=None), _q("8", 2, 3, page=9)], _pages(1))
    texts = [t for t, _, _ in _spans(doc[0])]
    assert "Q7: 1/1" in texts and "Q8: 2/3" in texts


# ── edge cases from the brief ────────────────────────────────────────────────────────────────────────────
def test_empty_graded_questions_still_gives_every_page_and_the_total():
    doc, _ = _build([], _pages(3), total=0, max_marks=20)
    assert len(doc) == 3
    assert [t for t, _, _ in _spans(doc[0])] == ["Total: 0/20"]
    assert _spans(doc[1]) == [] and _spans(doc[2]) == []


def test_no_norm_pages_at_all_still_returns_a_one_page_total():
    doc, _ = _build([_q("1", 2, 2, page=None)], [], total=2, max_marks=2)
    assert len(doc) == 1
    assert "Total: 2/2" in [t for t, _, _ in _spans(doc[0])]


def test_a_page_that_cannot_be_fetched_becomes_a_placeholder_and_keeps_its_marks():
    pages = _pages(2)
    imgs = {pages[0]["path"]: _jpeg()}                  # page 2 missing → KeyError in fetch

    def fetch(p):
        return imgs[p]
    pdf = asyncio.run(mc.generate_marked_copy([_q("1", 3, 4, page=1, y=300)], pages, 3, 4, fetch=fetch))
    doc = pymupdf.open(stream=pdf, filetype="pdf")
    assert len(doc) == 2
    texts = [t for t, _, _ in _spans(doc[1])]
    assert "Page unavailable" in texts and "3/4" in texts


def test_a_blank_page_is_kept_but_never_marked():
    doc, _ = _build([_q("1", 2, 2, page=1, y=300)], _pages(2, blank={1}))
    assert len(doc) == 2
    assert _spans(doc[1]) == []
    assert "Q1: 2/2" in [t for t, _, _ in _spans(doc[0])]   # its mark is not lost


# ── size ─────────────────────────────────────────────────────────────────────────────────────────────────
def test_page_jpegs_go_in_as_they_are():
    src = _jpeg((240, 240, 230))
    pages = _pages(1)
    doc, pdf = _build([_q("1", 1, 1)], pages, images={pages[0]["path"]: src})
    xref = doc[0].get_images()[0][0]
    img = doc.extract_image(xref)
    assert img["ext"] == "jpeg" and img["image"] == src     # not re-encoded
    assert len(pdf) < len(src) + 20_000


def test_over_budget_is_recompressed_then_refused():
    import random
    rnd = random.Random(1)
    noisy = Image.frombytes("RGB", (W_PX, H_PX), bytes(rnd.getrandbits(8) for _ in range(W_PX * H_PX * 3)))
    b = io.BytesIO()
    noisy.save(b, "JPEG", quality=80)
    pages = _pages(2)
    imgs = {p["path"]: b.getvalue() for p in pages}
    full = len(_build([], pages, images=imgs)[1])
    doc, pdf = _build([], pages, images=imgs, budget=int(full * 0.8))
    assert len(pdf) <= full * 0.8 and len(doc) == 2
    with pytest.raises(mc.MarkedCopyTooLarge):
        _build([], pages, images=imgs, budget=10_000)


def test_pages_are_fetched_concurrently_and_a_failure_is_none():
    import threading
    import time
    active, peak, lock = [0], [0], threading.Lock()

    def fetch(p):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.05)
        with lock:
            active[0] -= 1
        if p == "bad":
            raise OSError("boom")
        return b"x"
    out = asyncio.run(mc.fetch_pages(["a", "bad", "c", "d", ""], fetch))
    assert out == [b"x", None, b"x", b"x", None]
    assert peak[0] > 1


def test_total_prefers_approved_then_teacher_then_ai():
    r = {"total_marks_awarded": 20, "teacher_total": 22, "graded_questions": []}
    assert mc.total_marks_of({"status": "approved", "final_marks": 25}, r) == 25
    assert mc.total_marks_of({"status": "approved", "final_marks": None}, r) == 22
    assert mc.total_marks_of({"status": "checked", "final_marks": 25}, r) == 22   # final_marks counts only once approved
    assert mc.total_marks_of({}, {"total_marks_awarded": 20}) == 20


def test_total_adds_grace_even_before_approval():
    """A copy held back for review stays 'checked' with no final_marks: the old rule printed 19, dropping the grace."""
    r = {"total_marks_awarded": 19, "max_marks": 40, "graded_questions": []}
    assert mc.total_marks_of({"status": "checked", "final_marks": None, "grace_marks": 2}, r, 40) == 21
    assert mc.total_marks_of({"status": "checked", "grace_marks": 2}, {**r, "total_marks_awarded": 39.5}, 40) == 40


# ── the endpoint ─────────────────────────────────────────────────────────────────────────────────────────
SESSION = "00000000-0000-0000-0000-0000000000aa"
SHEET = "00000000-0000-0000-0000-0000000000bb"


@pytest.fixture
def client(monkeypatch):
    from app import main
    from app.routers import copy_checker_router as ccr
    from app.routers import smart_assignment_router as sar
    caller = SimpleNamespace(user=SimpleNamespace(id="teacher-1"), db=None, token="t")
    main.app.dependency_overrides[sar.require_caller] = lambda: caller
    main._rate_store.clear()
    yield TestClient(main.app), ccr, monkeypatch
    main.app.dependency_overrides.clear()


def _sheet(**kw):
    folder = f"teacher-1/{SESSION}/{SHEET}/norm"
    base = {"id": SHEET, "session_id": SESSION, "student_name": "रणवीर Singh", "status": "approved",
            "final_marks": 3, "max_marks": 5,
            "ai_result": {"graded_questions": [_q("1", 3, 5)], "max_marks": 5, "total_marks_awarded": 3,
                          "norm_pages": [{"index": 0, "path": f"{folder}/p0.jpg", "w": W_PX, "h": H_PX}]}}
    base.update(kw)
    return base


def _storage(monkeypatch, ccr, files):
    store = SimpleNamespace(download=lambda path: files[path])
    monkeypatch.setattr(ccr, "get_supabase_admin",
                        lambda: SimpleNamespace(storage=SimpleNamespace(from_=lambda bucket: store)))


def test_endpoint_returns_the_pdf_with_a_safe_filename(client):
    c, ccr, mp = client
    sheet = _sheet()
    mp.setattr(ccr, "_sheet_for_marked_copy", lambda caller, sid, ref: sheet)
    _storage(mp, ccr, {sheet["ai_result"]["norm_pages"][0]["path"]: _jpeg()})
    r = c.get(f"/api/v1/copy-checker/marked-copy/{SESSION}/0")
    assert r.status_code == 200 and r.headers["content-type"] == "application/pdf"
    cd = r.headers["content-disposition"]
    assert 'filename="Marked_Copy_' in cd and "filename*=UTF-8''Marked_Copy_" in cd
    assert cd.encode("latin-1")                      # the header itself stays ASCII-safe
    texts = [t for t, _, _ in _spans(pymupdf.open(stream=r.content, filetype="pdf")[0])]
    assert "Total: 3/5" in texts and "3/5" in texts


def test_endpoint_prints_one_final_total_with_grace(client):
    """19 checked + 2 grace on a 40-mark paper: the box says "Total: 21/40" — never 19, never "19+2*"."""
    c, ccr, mp = client
    folder = f"teacher-1/{SESSION}/{SHEET}/norm"
    sheet = _sheet(status="checked", final_marks=None, grace_marks=2, max_marks=40, ai_result={
        "graded_questions": [_q("1", 10, 15), _q("2", 9, 25)], "max_marks": 40, "total_marks_awarded": 19,
        "norm_pages": [{"index": 0, "path": f"{folder}/p0.jpg", "w": W_PX, "h": H_PX}]})
    mp.setattr(ccr, "_sheet_for_marked_copy", lambda caller, sid, ref: sheet)
    _storage(mp, ccr, {f"{folder}/p0.jpg": _jpeg()})
    r = c.get(f"/api/v1/copy-checker/marked-copy/{SESSION}/0")
    assert r.status_code == 200
    texts = " ".join(t for t, _, _ in _spans(pymupdf.open(stream=r.content, filetype="pdf")[0]))
    assert "Total: 21/40" in texts
    assert "19+2" not in texts and "*" not in texts and "grace" not in texts.lower()


def test_endpoint_never_reads_a_page_outside_the_copys_folder(client):
    c, ccr, mp = client
    other = "teacher-2/x/y/norm/p0.jpg"
    sheet = _sheet(ai_result={**_sheet()["ai_result"], "norm_pages": [{"index": 0, "path": other, "w": W_PX, "h": H_PX}]})
    mp.setattr(ccr, "_sheet_for_marked_copy", lambda caller, sid, ref: sheet)
    read = []
    store = SimpleNamespace(download=lambda path: read.append(path) or _jpeg())
    mp.setattr(ccr, "get_supabase_admin", lambda: SimpleNamespace(storage=SimpleNamespace(from_=lambda b: store)))
    r = c.get(f"/api/v1/copy-checker/marked-copy/{SESSION}/0")
    assert r.status_code == 200 and read == []
    assert "Page unavailable" in [t for t, _, _ in _spans(pymupdf.open(stream=r.content, filetype="pdf")[0])]


@pytest.mark.parametrize("sheet_kw, status", [
    ({"status": "uploaded"}, 400),
    ({"ai_result": {"graded_questions": []}}, 400),
    ({"ai_result": {"graded_questions": [_q("1", 1, 1)], "norm_pages": []}}, 400),
])
def test_endpoint_refuses_a_copy_that_is_not_ready(client, sheet_kw, status):
    c, ccr, mp = client
    mp.setattr(ccr, "_sheet_for_marked_copy", lambda caller, sid, ref: _sheet(**sheet_kw))
    assert c.get(f"/api/v1/copy-checker/marked-copy/{SESSION}/0").status_code == status


def test_endpoint_404s_on_a_bad_session_id_or_sheet_reference(client):
    from fastapi import HTTPException
    c, ccr, mp = client
    assert c.get("/api/v1/copy-checker/marked-copy/not-a-uuid/0").status_code == 404
    mp.setattr(ccr, "_get_session", lambda caller, sid: {"id": sid})
    caller = SimpleNamespace(user=SimpleNamespace(id="t"), db=None)
    for ref in ("first", "-1", "99999"):              # neither an id nor a sane position: no DB read at all
        with pytest.raises(HTTPException) as e:
            ccr._sheet_for_marked_copy(caller, SESSION, ref)
        assert e.value.status_code == 404


def test_endpoint_413_when_the_copy_cannot_fit(client):
    c, ccr, mp = client
    sheet = _sheet()
    mp.setattr(ccr, "_sheet_for_marked_copy", lambda caller, sid, ref: sheet)

    async def too_big(*a, **k):
        raise mc.MarkedCopyTooLarge("x")
    mp.setattr(mc, "generate_marked_copy", too_big)
    assert c.get(f"/api/v1/copy-checker/marked-copy/{SESSION}/0").status_code == 413


def test_evidence_is_on_its_source_page_off_the_scanned_writing():
    from PIL import ImageDraw
    img = Image.new("RGB", (W_PX, H_PX), "white")
    ImageDraw.Draw(img).line((220, 370, 350, 392), fill="black", width=8)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    point = dict(verified=True, verdict="none", evidence="1+1=3", marks_awarded=0, max_marks=1,
                 region=dict(page_index=1, bbox=[100, 200, 400, 255]), reason="1+1 gives 2.")
    q = _q("Z", 0, 1, points=[point])
    pdf = mc.render_marked_copy([_jpeg(),buf.getvalue()], [q], _pages(2), 0, 1)
    with pymupdf.open(stream=pdf, filetype="pdf") as doc:
        assert "1+1" not in doc[0].get_text() and "1+1 gives 2" in doc[1].get_text()
        for page in doc:
            assert all(x[0] >= W_PX*mc.PT_PER_PX or x[1] >= H_PX*mc.PT_PER_PX for x in page.get_text("words"))
        assert len(doc[1].get_drawings()) > len(doc[0].get_drawings())
    point["region"]["bbox"] = [100,500,400,600]
    with pymupdf.open(stream=mc.render_marked_copy([_jpeg(),buf.getvalue()], [q], _pages(2), 0, 1), filetype="pdf") as doc:
        assert len(doc[1].get_drawings()) == len(doc[0].get_drawings())


def test_approval_releases_the_score_without_restoring_disputed_annotations():
    q = _q("A", 1.25, 2, points=[], review_required=True, read_status="partially_readable")
    with pymupdf.open(stream=mc.render_marked_copy([_jpeg()], [q], _pages(1), None, 2), filetype="pdf") as doc:
        text = doc[0].get_text()
        assert "Provisional review" in text and "Pending" in text and "1.25" not in text
    q["_review_released"] = True
    with pymupdf.open(stream=mc.render_marked_copy([_jpeg()], [q], _pages(1), 1.25, 2), filetype="pdf") as doc:
        text = doc[0].get_text()
        assert "Pending" not in text and text.count("1.25/2") == 2
