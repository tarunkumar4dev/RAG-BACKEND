"""T4 integration: the question gate (T2) and the reply schema (T3) inside the generator, and four audit fixes.

Pinned here:
  * gate in _parse_batch: enforce drops a wrong-chapter / out-of-syllabus / contradicting-echo question, shadow keeps
    it with the reasons in validation_notes, off is the old behaviour; difficulty / bloom findings never reject;
  * the reply schema reaches _call_gemini from the custom-paper, mixed-assignment and accountancy call sites;
  * a regenerate whose only question is gated out raises GenerationError and makes no second call;
  * LLM calls per paper are the same as before (the gate adds none, and a gated-out reply is not retried);
  * the audit fixes: LaTeX control characters, duplicate options written with letters, the mixed back-fill that
    swapped formats, English Grammar asked alone.
"""
import json
import re
import threading

import pytest

from app.core.config import settings
from app.models.test_generator import ChapterSection, DifficultyLevel, QuestionFormat, TestGenerationRequest
from app.services import test_generator_service as g

LIGHT = "Light - Reflection and Refraction"
ELEC = "Electricity"
BS = chr(92)
NL, TAB = chr(10), chr(9)

LIGHT_STEMS = [
    "Explain how a concave mirror forms a real and inverted image of an object placed beyond its centre of curvature.",
    "State the laws of refraction of light and explain why a ray bends towards the normal on entering glass from air.",
    "Why does a convex lens converge parallel rays at its principal focus? Describe the image of a distant object.",
    "Calculate the power of a concave lens of focal length 25 cm and explain what its sign tells about the lens.",
    "State the mirror formula and find the image distance when an object is 20 cm from a convex mirror of focal length 10 cm.",
    "Explain total internal reflection with the help of a ray diagram and give one use of it in optical fibres.",
    "Calculate the refractive index of a medium when the speed of light in the medium is 2 x 10^8 m/s.",
    "Describe the image formed by a plane mirror and state what is meant by lateral inversion.",
]
ELEC_STEMS = [
    "State Ohm's law and calculate the resistance of a wire when the potential difference across it is 6 V and the current is 2 A.",
    "Explain how the resistance of a conductor depends on its length and area of cross section.",
    "Derive the effective resistance of three resistors connected in series in an electric circuit.",
    "Why are electrical appliances in a house connected in parallel? Give two advantages of the parallel circuit.",
    "Calculate the heat produced in a resistor of 10 ohm carrying a current of 3 A for 5 minutes.",
    "Calculate the energy consumed by a 100 W bulb in 5 hours in kilowatt hour and explain how electric power is found.",
    "Explain the resistivity of a material and name two materials with high resistivity used in heating elements.",
    "Explain the function of a fuse in a domestic electric circuit and the relation of current and potential difference.",
]
STEMS = {LIGHT: LIGHT_STEMS, ELEC: ELEC_STEMS}
OHM = ELEC_STEMS[0]                       # reads like Electricity, asked on a Light chapter row


def _chunk(chapter, i, stems):
    return {"id": i, "class_grade": "10", "subject": "Science", "chapter": chapter, "request_chapters": [chapter],
            "content": f"Passage {i}: " + " ".join(stems) + " " + stems[i % len(stems)] * 2}


CHUNKS = [_chunk(LIGHT, i, LIGHT_STEMS) for i in range(8)] + [_chunk(ELEC, 20 + i, ELEC_STEMS) for i in range(8)]


def _row(chapter=LIGHT, qty=3, fmt="short_answer", marks=3, diff=DifficultyLevel.MEDIUM):
    return ChapterSection(chapter=chapter, quantity=qty, difficulty=diff, format=QuestionFormat(fmt),
                          marks_per_question=marks)


def _request(*rows, subject="Science", doc="test"):
    return TestGenerationRequest(exam_title="t", subject=subject, class_grade="10", teacher_id="u",
                                 document_type=doc, chapters=list(rows))


def _short(text, **extra):
    q = {"text": text, "format": "short_answer", "options": None,
         "correct_answer": "Step 1: write the law. Step 2: apply it to the given values and state the unit.",
         "explanation": "Marking: law 1m, working 1m, final answer with the unit 1m.", "marks": 3,
         "difficulty": "medium", "bloom_level": "apply", "topic": "t"}
    q.update(extra)
    return q


def _mcq(text, i=0, **extra):
    q = {"text": text, "format": "mcq", "options": [f"A) first {i}", f"B) second {i}", f"C) third {i}", f"D) fourth {i}"],
         "correct_answer": f"A) first {i}", "explanation": "The first option is right because of the stated law.",
         "marks": 1, "difficulty": "medium", "bloom_level": "apply", "topic": "t"}
    q.update(extra)
    return q


def _raw(*qs):
    return json.dumps({"questions": list(qs)})


@pytest.fixture(autouse=True)
def _gate_mode(monkeypatch):
    monkeypatch.setattr(settings, "QUESTION_GATE_MODE", "enforce")


def _parse(raw, row=None):
    row = row or _row()
    return g._parse_batch(raw, row, _request(row), None, CHUNKS)


# ── the gate inside _parse_batch ─────────────────────────────────────────────────────

def test_enforce_drops_a_wrong_chapter_question_and_keeps_the_good_one():
    got = _parse(_raw(_short(LIGHT_STEMS[0]), _short(OHM)))
    assert [q.text for q in got] == [LIGHT_STEMS[0]]
    assert g._gate_rejected_last() == 1


def test_enforce_drops_an_out_of_syllabus_question():
    row = _row("Acids, Bases and Salts")
    ph = _short("Define pH as the negative logarithm of the hydrogen ion concentration and find it for 0.01 M HCl.")
    ok = _short("Describe how sodium hydroxide is prepared from common salt and name its by-products.")
    got = g._parse_batch(_raw(ph, ok), row, _request(row), None, [])
    assert [q.text for q in got] == [ok["text"]]


def test_shadow_keeps_the_question_and_writes_the_reasons_into_validation_notes(monkeypatch):
    monkeypatch.setattr(settings, "QUESTION_GATE_MODE", "shadow")
    got = _parse(_raw(_short(LIGHT_STEMS[0]), _short(OHM)))
    assert [q.text for q in got] == [LIGHT_STEMS[0], OHM]
    assert got[0].validation_notes is None
    assert "wrong chapter" in got[1].validation_notes
    assert got[1].validation_status == "needs_review"          # what is stamped on a delivered question does not change


def test_off_is_the_old_output(monkeypatch):
    called = []
    with monkeypatch.context() as m:
        m.setattr(settings, "QUESTION_GATE_MODE", "off")
        m.setattr(g._question_gate, "gate_question", lambda *a, **k: called.append(1))
        off = _parse(_raw(_short(LIGHT_STEMS[0]), _short(OHM)))
    assert not called and g._gate_rejected_last() == 0
    assert [q.text for q in off] == [LIGHT_STEMS[0], OHM] and all(q.validation_notes is None for q in off)
    # a question that passes the gate comes out of "enforce" exactly as it came out of "off"
    on = _parse(_raw(_short(LIGHT_STEMS[0])))
    assert ({k: v for k, v in on[0].model_dump().items() if k != "id"}
            == {k: v for k, v in off[0].model_dump().items() if k != "id"})


def test_difficulty_and_bloom_findings_are_notes_not_rejections():
    q = _short(LIGHT_STEMS[0], difficulty="easy", bloom_level="create")
    got = _parse(_raw(q))
    assert len(got) == 1
    assert "echoed difficulty" in got[0].validation_notes and "bloom_level" in got[0].validation_notes


def test_an_echoed_format_or_chapter_that_contradicts_the_row_rejects():
    assert _parse(_raw(_short(LIGHT_STEMS[0], format="long_answer"))) == []
    assert _parse(_raw(_short(LIGHT_STEMS[0], chapter="Carbon and its Compounds"))) == []


def test_mixed_group_does_not_compare_formats():
    row = _row(LIGHT, 4, "mcq", 1)
    object.__setattr__(row, "_format_marks", {"mcq": 1, "short_answer": 3})
    got = g._parse_batch(_raw(_mcq(LIGHT_STEMS[0]), _short(LIGHT_STEMS[1])), row, _request(row), None, CHUNKS)
    assert {q.format.value for q in got} == {"mcq", "short_answer"}


# ── the reply schema reaches _call_gemini from the three call sites ──────────────────

@pytest.fixture
def llm(monkeypatch):
    """A fake _call_gemini that takes response_schema and answers with valid questions for the asked chapter."""
    rec = type("R", (), {})()
    rec.calls, rec.schemas, rec.prompts = [], [], []
    lock = threading.Lock()

    def fake(_client, prompt, model, response_schema=None):
        with lock:
            rec.calls.append(model)
            rec.schemas.append(response_schema)
            rec.prompts.append(prompt)
        n = int(m.group(1)) if (m := re.search(r"Generate (?:EXACTLY )?(\d+)", prompt)) else 1
        chapter = ELEC if re.search(r"Chapter: Electricity", prompt) else LIGHT
        stems = STEMS[chapter]
        if "REQUIRED QUESTION TYPE MIX" in prompt:                      # mixed assignment: 2 MCQ + 2 short + 1 extra
            return rec.mixed_reply(prompt, stems) if hasattr(rec, "mixed_reply") else _raw(
                *[_mcq(stems[i], i) if i % 2 == 0 else _short(stems[i]) for i in range(n)])
        return _raw(*[_short(stems[(len(rec.calls) * 3 + i) % len(stems)]) for i in range(n)])

    monkeypatch.setattr(g, "_get_gemini_client", lambda: object())
    monkeypatch.setattr(g, "_call_gemini", fake)
    monkeypatch.setattr(g, "assert_chapter_context", lambda *a, **k: None)
    return rec


def test_schema_reaches_call_gemini_from_the_custom_paper(llm):
    g.generate_questions(_request(_row(LIGHT, 3)), CHUNKS)
    assert llm.schemas and all(s is not None for s in llm.schemas)
    props = llm.schemas[0]["properties"]["questions"]["items"]["properties"]
    assert props["format"]["enum"] == ["short_answer"]


def test_schema_for_statistics_has_the_question_table(llm):
    row = _row("Statistics", 2, "short_answer", 3)
    chunks = [{"id": i, "class_grade": "10", "subject": "Mathematics", "chapter": "Statistics",
               "request_chapters": ["Statistics"], "content": "The mean, median and mode of grouped data."}
              for i in range(3)]
    g._generate_for_chapter(object(), row, _request(row, subject="Mathematics"), chunks, ["m"], overshoot=0)
    assert "question_table" in llm.schemas[0]["properties"]["questions"]["items"]["properties"]


def test_schema_for_a_cbse_section_d_has_is_or(llm):
    g._generate_for_chapter(object(), _row(LIGHT, 2), _request(_row(LIGHT, 2)), CHUNKS, ["m"], section_key="D",
                            section_info=g.CBSE_SECTIONS["D"], overshoot=0)
    props = llm.schemas[0]["properties"]["questions"]["items"]["properties"]
    assert "is_or" in props and "section" in props


def test_schema_reaches_call_gemini_from_the_mixed_assignment(llm):
    rows = [_row(LIGHT, 2, "mcq", 1), _row(LIGHT, 2, "short_answer", 3)]
    g.generate_questions(_request(*rows, doc="assignment"), CHUNKS)
    assert llm.schemas and all(s is not None for s in llm.schemas)
    enum = llm.schemas[0]["properties"]["questions"]["items"]["properties"]["format"]["enum"]
    assert set(enum) == {"mcq", "short_answer"}


def test_schema_reaches_call_gemini_from_the_accountancy_paper(llm):
    chapter = "Accounting for Share Capital"
    chunks = [{"id": i, "class_grade": "12", "subject": "Accountancy", "chapter": chapter, "request_chapters": [chapter],
               "content": "Shares are issued at par, premium or discount; calls in advance and arrears."}
              for i in range(3)]
    req = TestGenerationRequest(
        exam_title="t", subject="Accountancy", class_grade="12", teacher_id="u",
        chapters=[ChapterSection(chapter=chapter, quantity=20, difficulty=DifficultyLevel.MEDIUM,
                                 format=QuestionFormat.MCQ, marks_per_question=1)])
    with g.paper_usage():
        try:
            g.generate_cbse_accountancy_paper(req, chunks)
        except g.GenerationError:       # the fake answers with Science short answers: little or nothing is kept
            pass
    assert llm.schemas and all(s is not None for s in llm.schemas)
    assert any("is_or" in s["properties"]["questions"]["items"]["properties"] for s in llm.schemas)


def test_a_call_function_that_cannot_take_the_schema_fails_loudly(monkeypatch):
    """No silent fallback: a stand-in written before the schema existed (client, prompt, model) raises at once and is
    not called a second time without the schema. Only the explicit GENERATION_SCHEMA=off sends the old call."""
    seen = []
    monkeypatch.setattr(g, "_call_gemini", lambda c, p, m: seen.append(p) or _raw())
    with pytest.raises(TypeError, match="response_schema"):
        g._generate_call(None, "prompt", "m", {"type": "OBJECT"})
    assert seen == []
    monkeypatch.setattr(settings, "GENERATION_SCHEMA", "off")
    assert g._generate_call(None, "prompt", "m", {"type": "OBJECT"}) == _raw() and seen == ["prompt"]


def test_a_parser_that_cannot_take_the_passages_fails_loudly(monkeypatch):
    """The same for the gate's source passages: a stand-in _parse_batch without context_chunks raises and is not called
    again without them (that call would check the questions without the chapter's own text)."""
    seen = []
    monkeypatch.setattr(g, "_parse_batch", lambda raw, chapter, request, section_key=None: seen.append(raw) or [])
    row = _row()
    with pytest.raises(TypeError, match="context_chunks"):
        g._parse_with_gate(_raw(), row, _request(row), None, CHUNKS)
    assert seen == []


def test_a_type_error_inside_the_call_is_not_swallowed(monkeypatch):
    def boom(c, p, m, response_schema=None):
        raise TypeError("something else broke")
    monkeypatch.setattr(g, "_call_gemini", boom)
    with pytest.raises(TypeError):
        g._generate_call(None, "p", "m", {"type": "OBJECT"})


# ── regenerate and call counts ───────────────────────────────────────────────────────

def test_regenerate_whose_only_question_is_gated_out_raises_and_makes_no_second_call(monkeypatch, llm):
    monkeypatch.setattr(g, "_call_gemini", lambda c, p, m, response_schema=None: llm.calls.append(m) or _raw(_short(OHM)))
    monkeypatch.setattr(settings, "GEMINI_FALLBACK_MODEL", "fallback-model")
    with g.paper_usage():
        with pytest.raises(g.GenerationError) as err:
            g.generate_one_question(_request(_row(LIGHT, 1)), CHUNKS)
    assert err.value.status_code == 422 and "did not fit" in str(err.value)
    assert len(llm.calls) == 1                                # no fallback-model call


def test_regenerate_with_a_good_question_is_unchanged(llm):
    q = g.generate_one_question(_request(_row(LIGHT, 1)), CHUNKS)
    assert len(llm.calls) == 1 and q.chapter == LIGHT


def _expected_calls(rows):
    return sum(-(-(r.quantity + settings.OVERSHOOT_PER_CHAPTER) // settings.BATCH_SIZE) for r in rows)


def test_llm_calls_for_a_10_question_2_chapter_paper_equal_main(monkeypatch, llm):
    rows = [_row(LIGHT, 5), _row(ELEC, 5)]
    counts = {}
    for mode in ("off", "shadow", "enforce"):
        llm.calls.clear()
        monkeypatch.setattr(settings, "QUESTION_GATE_MODE", mode)
        qs = g.generate_questions(_request(*rows), CHUNKS)
        counts[mode] = len(llm.calls)
        assert len(qs) == 10
    assert counts == {"off": _expected_calls(rows)} | {"shadow": _expected_calls(rows), "enforce": _expected_calls(rows)}
    assert _expected_calls(rows) == 4


def test_a_reply_the_gate_empties_is_not_paid_for_again(monkeypatch, llm):
    monkeypatch.setattr(g, "_call_gemini", lambda c, p, m, response_schema=None: llm.calls.append(m) or _raw(_short(OHM)))
    monkeypatch.setattr(settings, "GEMINI_FALLBACK_MODEL", "fallback-model")
    row = _row(LIGHT, 4)                                      # 4 + 1 asked: batches of 5 -> one call
    with g.paper_usage():
        with pytest.raises(g.GenerationError):
            g.generate_questions(_request(row), CHUNKS)
    assert len(llm.calls) == _expected_calls([row]) == 1


def test_the_stats_count_what_the_gate_dropped(monkeypatch):
    with g.paper_usage() as stats:
        _parse(_raw(_short(LIGHT_STEMS[0]), _short(OHM)))
    assert stats.dropped == 1


# ── fix a: LaTeX written with one backslash decodes to control characters ────────────

def _json_text(s):
    return g._extract_json(json.dumps({"t": "X"}).replace("X", s))["t"]


def test_single_backslash_latex_that_is_valid_json_is_repaired():
    got = _json_text(f"Find {BS}frac{{1}}{{2}} and {BS}theta, {BS}times, {BS}neq 0, {BS}beta, {BS}rho, {BS}tan x")
    assert got == f"Find {BS}frac{{1}}{{2}} and {BS}theta, {BS}times, {BS}neq 0, {BS}beta, {BS}rho, {BS}tan x"
    assert not [c for c in got if ord(c) < 32]


def test_more_latex_commands_and_arrows_are_repaired():
    s = f"{BS}forall x, {BS}nabla f, {BS}rightarrow y, {BS}bar{{x}}, {BS}right) {BS}nu"
    assert _json_text(s) == s


def test_a_plain_newline_or_tab_before_an_ordinary_word_stays():
    for word in ("under the line", "equal parts", "nutrients", "not here", "result"):
        assert _json_text(f"first{BS}n{word}") == "first" + NL + word
    assert _json_text(f"a{BS}tbig and{BS}tanother") == "a" + TAB + "big and" + TAB + "another"
    assert _json_text(f"x{BS}r{BS}nright") == "x" + chr(13) + NL + "right"



def test_double_backslash_latex_is_left_as_it_was():
    # the doubled form decodes to ONE backslash, which the repair must not touch
    assert g._extract_json('{"t": "' + BS + BS + 'frac{1}{2}"}')["t"] == BS + "frac{1}{2}"


def test_repair_reaches_every_question_field():
    raw = ('{"questions":[{"text":"Find ' + BS + 'frac{a}{b} when ' + BS + 'theta is acute?","options":["A) ' + BS + 'beta","B) 2"],'
           '"explanation":"Use ' + BS + 'times to get ' + BS + 'beta for the case","sub_parts":[{"text":"' + BS + 'neq 0"}]}]}')
    got = g._extract_json(raw)["questions"][0]
    assert got["text"] == "Find " + BS + "frac{a}{b} when " + BS + "theta is acute?"
    assert got["options"][0] == "A) " + BS + "beta"
    assert got["explanation"] == "Use " + BS + "times to get " + BS + "beta for the case"
    assert got["sub_parts"][0]["text"] == BS + "neq 0"


# ── fix b: duplicate options written with letters ────────────────────────────────────

def test_options_that_differ_only_by_their_letter_are_duplicates():
    assert g._quality_issue("mcq", ["A) 2", "B) 2", "C) 3", "D) 4"], "C) 3", "ok") == "duplicate options"
    assert g._quality_issue("mcq", ["(a) 2", "(b) 2", "(c) 3", "(d) 4"], "(c) 3", "ok") == "duplicate options"
    assert g._quality_issue("mcq", ["A) 2", "B) 3", "C) 5", "D) 4"], "B) 3", "ok") is None
    assert g._quality_issue("mcq", ["2", "2", "3", "4"], "3", "ok") == "duplicate options"       # as before


def test_options_that_differ_only_by_a_sign_are_not_duplicates():
    """Found in the live smoke run: dropping signs made '$x^2+3x-10$' and '$x^2-3x+10$' the same option."""
    opts = ["A) $x^2 + 3x - 10 = 0$", "B) $2x^2 + 6x - 10 = 0$", "C) $x^2 - 3x + 10 = 0$", "D) $2x^2 - 6x - 20 = 0$"]
    assert g._quality_issue("mcq", opts, opts[3], "ok") is None
    assert g._quality_issue("mcq", ["A) $p^3 - 3pq$", "B) $p^3 + 3pq$", "C) $3pq - p^3$", "D) $p^2 - 2q$"],
                            "A) $p^3 - 3pq$", "ok") is None
    assert g._quality_issue("mcq", ["A) $-2$", "B) $2$", "C) $3$", "D) $4$"], "B) $2$", "ok") is None


def test_parse_batch_drops_the_question_with_duplicate_lettered_options():
    q = _mcq(LIGHT_STEMS[0])
    q["options"] = ["A) 2", "B) 2", "C) 3", "D) 4"]
    q["correct_answer"] = "C) 3"
    assert _parse(_raw(q), _row(LIGHT, 1, "mcq", 1)) == []


# ── fix c: the mixed back-fill does not swap formats ─────────────────────────────────

def test_mixed_shortfall_stays_a_shortfall(llm):
    llm.mixed_reply = lambda prompt, stems: _raw(*[_mcq(stems[i], i) for i in range(5)])     # all MCQ, no short answer
    rows = [_row(LIGHT, 2, "mcq", 1), _row(LIGHT, 2, "short_answer", 3)]
    got = g.generate_questions(_request(*rows, doc="assignment"), CHUNKS)
    fmts = sorted(q.format.value for q in got)
    assert fmts == ["mcq", "mcq"]                  # 2 MCQ delivered, the 2 short answers are the shortfall (not 4 MCQ)


def test_mixed_with_every_format_present_is_delivered_in_full(llm):
    rows = [_row(LIGHT, 2, "mcq", 1), _row(LIGHT, 2, "short_answer", 3)]
    llm.mixed_reply = lambda prompt, stems: _raw(
        _mcq(stems[0], 0), _mcq(stems[1], 1), _mcq(stems[2], 2), _short(stems[3]), _short(stems[4]))
    got = g.generate_questions(_request(*rows, doc="assignment"), CHUNKS)
    assert sorted(q.format.value for q in got) == ["mcq", "mcq", "short_answer", "short_answer"]


# ── fix d: English Grammar asked alone ───────────────────────────────────────────────

def test_english_grammar_alone_is_generated_without_ncert_text(monkeypatch):
    prompts = []

    def fake(_c, prompt, _m, response_schema=None):
        prompts.append(prompt)
        n = int(re.search(r"Generate (\d+)", prompt).group(1))
        return _raw(*[{"text": f"Fill in the blank number {i} with the correct tense of the verb in brackets: She ___ (go).",
                       "format": "mcq", "options": [f"A) goes {i}", f"B) go {i}", f"C) going {i}", f"D) gone {i}"],
                       "correct_answer": f"A) goes {i}", "explanation": "Simple present, third person singular.",
                       "bloom_level": "apply", "topic": "tenses"} for i in range(n)])
    monkeypatch.setattr(g, "_get_gemini_client", lambda: object())
    monkeypatch.setattr(g, "_call_gemini", fake)
    req = TestGenerationRequest(exam_title="t", subject="English", class_grade="10", teacher_id="u",
                                chapters=[_row("Grammar", 3, "mcq", 1)])
    qs = g.generate_questions(req, [])
    assert len(qs) == 3 and len(prompts) == 1


def test_a_real_chapter_without_any_text_is_still_a_404(monkeypatch):
    monkeypatch.setattr(g, "assert_chapter_context", lambda *a, **k: None)
    with pytest.raises(g.GenerationError) as err:
        g.generate_questions(_request(_row(LIGHT, 2)), [])
    assert err.value.status_code == 404


# ── the audit script's _parse_batch wrapper ──────────────────────────────────────────

def test_the_audit_wrapper_passes_context_chunks_to_the_gate_and_counts_its_drops(monkeypatch):
    import importlib.util
    import logging
    import types
    from pathlib import Path
    path = Path(__file__).resolve().parents[2] / "scripts" / "audit_generation_pipeline.py"
    spec = importlib.util.spec_from_file_location("audit_generation_pipeline_under_test", path)
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    monkeypatch.setattr(g, "_get_gemini_client", g._get_gemini_client)      # restored after install_hooks
    monkeypatch.setattr(g, "_parse_batch", g._parse_batch)
    seen = []
    real_texts = g._gate_chunk_texts
    monkeypatch.setattr(g, "_gate_chunk_texts", lambda chapter, chunks: seen.append(chunks) or real_texts(chapter, chunks))
    audit.PARSE_EVENTS.clear()
    audit.install_hooks(types.SimpleNamespace(models=object()))
    try:
        row = _row()
        got = g._parse_with_gate(_raw(_short(LIGHT_STEMS[0]), _short(OHM)), row, _request(row), None, CHUNKS)
    finally:
        for name in ("app.services.test_generator_service", "app.services.rag_service"):
            lg = logging.getLogger(name)
            for h in [h for h in lg.handlers if isinstance(h, audit._Handler)]:
                lg.removeHandler(h)
    assert [q.text for q in got] == [LIGHT_STEMS[0]]
    assert seen == [CHUNKS]                                                  # the gate got the chapter's own passages
    ev = audit.PARSE_EVENTS[-1]
    assert ev["gate_drops"] == 1 and ev["n_kept_after_quality"] == 1
    assert [e for e in audit.PARSE_EVENTS if e is ev]


def test_the_audit_tables_show_gate_drops_per_row_and_per_group(tmp_path, monkeypatch, capsys):
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[2] / "scripts" / "audit_generation_pipeline.py"
    spec = importlib.util.spec_from_file_location("audit_generation_pipeline_tables", path)
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    row = {"id": "r1", "asked_total": 4, "delivered": 3, "replies": 1, "json_failures": [], "raw_questions": 5,
           "parse_drops": {}, "quality_rejects": {}, "gate_drops": 2, "trimmed_after_parse": 0,
           "retrieval": {"wrong_chapter_after_retrieve": 0, "wrong_chapter_after_own": 0},
           "judge": {"judged": 3, "chapter_mismatch": 0, "difficulty_mismatch": 0, "out_of_syllabus": 0, "answer_wrong": 0},
           "probe": None, "calls_ok": 1, "calls_failed": 0, "models": ["gemini-x"], "token_split": {},
           "tokens": {"prompt": 1, "candidates": 1}, "calls_detail": []}
    agg = {"rows": 1, "asked": 4, "delivered": 3, "replies": 1, "json_failures": 0, "raw_questions": 5, "parse_drops": 0,
           "quality_rejects": 0, "gate_drops": 2, "stray_or_wrong_chunks": 0, "judged": 3, "judge_chapter_mismatch": 0,
           "judge_difficulty_mismatch": 0, "judge_out_of_syllabus": 0, "judge_answer_wrong": 0}
    (tmp_path / "audit-t.json").write_text(json.dumps(
        {"rows": [row], "aggregates": {"subject": {"Science 10": agg}, "format": {"mcq": agg}, "difficulty": {"medium": agg}}}),
        encoding="utf-8")
    monkeypatch.setattr(audit, "OUT_DIR", tmp_path)
    monkeypatch.setattr(audit, "STATE", tmp_path)
    audit.stage_tables("t")
    out = capsys.readouterr().out.splitlines()
    heads = [l for l in out if l.startswith("| ") and "gate drops" in l]
    assert len(heads) == 4                                                   # per row + subject + format + difficulty
    for h in heads:
        cols = [c.strip() for c in h.strip("|").split("|")]
        i = cols.index("gate drops")
        body = next(l for l in out[out.index(h) + 2:] if l.startswith("| "))
        assert [c.strip() for c in body.strip("|").split("|")][i] == "2" and len(cols) == body.count("|") - 1


# ── GENERATION_SCHEMA switch and the schema's answer descriptions ────────────────────

def _run_the_three_call_sites():
    g.generate_questions(_request(_row(LIGHT, 3)), CHUNKS)                                    # custom paper
    rows = [_row(LIGHT, 2, "mcq", 1), _row(LIGHT, 2, "short_answer", 3)]
    g.generate_questions(_request(*rows, doc="assignment"), CHUNKS)                           # mixed assignment
    chapter = "Accounting for Share Capital"
    chunks = [{"id": i, "class_grade": "12", "subject": "Accountancy", "chapter": chapter, "request_chapters": [chapter],
               "content": "Shares are issued at par, premium or discount; calls in advance and arrears."}
              for i in range(3)]
    req = TestGenerationRequest(
        exam_title="t", subject="Accountancy", class_grade="12", teacher_id="u",
        chapters=[ChapterSection(chapter=chapter, quantity=20, difficulty=DifficultyLevel.MEDIUM,
                                 format=QuestionFormat.MCQ, marks_per_question=1)])
    with g.paper_usage():
        try:
            g.generate_cbse_accountancy_paper(req, chunks)                                    # accountancy paper
        except g.GenerationError:
            pass


def test_generation_schema_off_sends_no_schema_from_any_call_site(llm, monkeypatch):
    monkeypatch.setattr(settings, "GENERATION_SCHEMA", "off")
    _run_the_three_call_sites()
    assert len(llm.schemas) >= 3 and all(s is None for s in llm.schemas)


def test_generation_schema_on_is_the_default_and_sends_it_from_every_call_site(llm, monkeypatch):
    assert settings.GENERATION_SCHEMA == "on"
    _run_the_three_call_sites()
    assert len(llm.schemas) >= 3 and all(s is not None for s in llm.schemas)


def test_generation_schema_is_read_per_call(llm, monkeypatch):
    monkeypatch.setattr(settings, "GENERATION_SCHEMA", "off")
    g.generate_questions(_request(_row(LIGHT, 3)), CHUNKS)
    monkeypatch.setattr(settings, "GENERATION_SCHEMA", "on")
    g.generate_questions(_request(_row(LIGHT, 3)), CHUNKS)
    assert llm.schemas[0] is None and llm.schemas[-1] is not None


STAT_STEM = "The mean of five observations is 18 and four of them are 15, 20, 17 and 22. Find the fifth observation and state the median of all five."


def _stat_reply(answer):
    return _raw(_short(STAT_STEM, correct_answer=answer, explanation="Sum of the five is 90, four add to 74, so the fifth is 16."))


def test_a_full_sentence_answer_from_the_schema_is_kept_and_a_bare_value_is_not():
    """The rule the schema descriptions are written for: under 10 characters is dropped, so the schema asks for the
    result as a statement ('f = 9' was dropped for 8 of 10 Statistics questions in the judge's run)."""
    row = _row("Statistics", 1, "short_answer", 3)
    req = _request(row, subject="Mathematics")
    kept = g._parse_batch(_stat_reply("The missing frequency is f = 9."), row, req, None, [])
    dropped = g._parse_batch(_stat_reply("f = 9"), row, req, None, [])
    assert len(kept) == 1 and dropped == []


def test_the_schema_tells_the_model_to_write_a_statement_and_the_working_first():
    from app.services import generation_schema as gs
    s = gs.question_reply_schema(["short_answer"])
    item = s["properties"]["questions"]["items"]
    p = item["properties"]
    assert "at least 10 characters" in p["correct_answer"]["description"] and "full statement" in p["correct_answer"]["description"]
    assert "step by step" in p["explanation"]["description"]
    order = item["propertyOrdering"]
    assert order.index("explanation") < order.index("correct_answer")
    mcq = gs.question_reply_schema(["mcq"])["properties"]["questions"]["items"]["properties"]["correct_answer"]["description"]
    assert "copied exactly" in mcq
    case = gs.question_reply_schema(["case_based"])["properties"]["questions"]["items"]["properties"]["correct_answer"]["description"]
    assert "at least 15 characters" in case


def test_every_format_keeps_what_its_schema_description_asks_for():
    """A reply that follows the descriptions passes the parser's minimum-length rules for each format."""
    row = _row("Light - Reflection and Refraction", 1, "long_answer", 5)
    long_ = _short(LIGHT_STEMS[0], format="long_answer",
                   correct_answer="Step 1: draw the ray diagram. Step 2: apply the mirror formula. Step 3: state the nature of the image.")
    assert len(g._parse_batch(_raw(long_), row, _request(row), None, CHUNKS)) == 1
    mrow = _row(LIGHT, 1, "mcq", 1)
    assert len(g._parse_batch(_raw(_mcq(LIGHT_STEMS[1])), mrow, _request(mrow), None, CHUNKS)) == 1
