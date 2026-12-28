import pymupdf

from app.services.answer_checker import orientation, preprocess


def _page(i):
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 60, 80), False)
    pix.clear_with(255)
    return preprocess.NormPage(source_index=i, jpeg=pix.tobytes("jpeg"), w=60, h=80, blank=False)


def _meta(*rots):
    return [{"page_index": i, "student_page_number": None, "rotation_needed": r, "blank": False}
            for i, r in enumerate(rots)]


def _run(monkeypatch, reply, meta):
    calls = []

    def fake(client, contents, tag, retries):
        calls.append(tag)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(orientation.svc, "_generate_json", fake)
    monkeypatch.setattr(orientation.svc, "_get_client", lambda: None)
    out = orientation.confirm([_page(i) for i in range(len(meta))], list(range(len(meta))), meta)
    return [m["rotation_needed"] for m in out], calls


def test_no_page_to_turn_makes_no_call(monkeypatch):
    assert _run(monkeypatch, {}, _meta(0, 0)) == ([0, 0], [])


def test_a_wrong_turn_is_dropped_and_a_right_one_kept(monkeypatch):
    # item 1 (page 0): turned is image 2, model picks 1 = as photographed. item 2 (page 2): turned is image 1.
    reply = {"pages": [{"item": 1, "upright": 1}, {"item": 2, "upright": 1}]}
    assert _run(monkeypatch, reply, _meta(180, 0, 180)) == ([0, 0, 180], ["ORIENT"])


def test_failed_or_empty_check_keeps_the_first_report(monkeypatch):
    assert _run(monkeypatch, TimeoutError(), _meta(180))[0] == [180]
    assert _run(monkeypatch, {"pages": []}, _meta(90))[0] == [90]
