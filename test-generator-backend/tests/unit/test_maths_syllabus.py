"""Unit tests for CBSE 2026-27 Maths syllabus registry, resolver edges, prompt/verify guards, export, and SQL migration."""

import io
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

BACKEND_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND_ROOT))

from app.main import app  # noqa: E402
from app.models.test_generator import ChapterSection, DifficultyLevel, QuestionFormat, TestGenerationRequest  # noqa: E402
from app.services import export_service, maths_syllabus, rag_service, test_generator_service  # noqa: E402
from scripts.check_maths_syllabus_against_pdfs import run_checks as run_pdf_crosscheck  # noqa: E402
from scripts.migrate_maths_syllabus_dryrun import classify_rows  # noqa: E402


# ───────────────────────────────────────────────────────────────────────────
# 1. Canonical Syllabus Schema & Cross-Class Separation
# ───────────────────────────────────────────────────────────────────────────

def test_syllabus_json_schema_unique_ids_and_unit_marks():
    data = maths_syllabus.load_syllabus_data()
    seen_ch_ids = set()
    seen_topic_ids = set()

    expected_units = {
        "10": [6, 20, 6, 15, 12, 10, 11],
        "11": [23, 25, 12, 8, 12],
        "12": [8, 10, 35, 14, 5, 8],
    }
    expected_ch_counts = {"10": 14, "11": 14, "12": 13}

    for cls in ("10", "11", "12"):
        cls_data = data["classes"][cls]
        units = cls_data["units"]
        assert [u["marks"] for u in units] == expected_units[cls]
        assert sum(u["marks"] for u in units) == 80

        all_summative = [ch for u in units for ch in u["chapters"]]
        assert len(all_summative) == expected_ch_counts[cls]
        assert cls_data["canonical_chapter_count"] == expected_ch_counts[cls]

        for ch in all_summative + cls_data.get("formative_only_chapters", []):
            assert ch["id"] not in seen_ch_ids, f"Duplicate chapter id: {ch['id']}"
            seen_ch_ids.add(ch["id"])
            if cls in ("11", "12"):
                assert "marks" not in ch, f"Chapter {ch['id']} must not hardcode per-chapter marks"
            topics = ch.get("topics", [])
            assert len(topics) >= 1, f"Chapter {ch['id']} has no topics"
            for t in topics:
                assert t["id"] not in seen_topic_ids, f"Duplicate topic id: {t['id']}"
                seen_topic_ids.add(t["id"])
                assert len(t.get("subtopics", [])) >= 1, f"Topic {t['id']} has empty subtopics"


def test_class10_probability_excludes_class12_subtopics():
    """REPRO BUG GUARD: Class 10 Probability must contain ONLY classical-probability subtopics."""
    payload = maths_syllabus.get_syllabus_payload("10", course="041", include_formative=False)
    cls10_subs = payload["subtopics_by_key"]["10:10-probability"]
    joined = " | ".join(cls10_subs).lower()

    assert len(cls10_subs) >= 3
    assert "classical" in joined or "complementary" in joined
    for forbidden in ("bayes", "bernoulli", "random variable", "conditional probability", "independent events", "total probability"):
        assert forbidden not in joined, f"Class 12 topic '{forbidden}' leaked into Class 10 Probability: {cls10_subs}"


def test_class10_constructions_removed_and_trig_identities_canonicalized():
    payload = maths_syllabus.get_syllabus_payload("10")
    ch_names = [c["name"] for c in payload["classes"]["10"]["chapters"]]
    assert len(ch_names) == 14
    assert "Constructions" not in ch_names
    assert "Trigonometric Identities" not in ch_names  # canonical is 14 chapters; Identities is subtopic/alias
    joined_trig = " | ".join(payload["subtopics_by_key"]["10:10-intro-trigonometry"])
    assert "sin²A + cos²A = 1" in joined_trig


def test_class11_formative_toggle_and_no_mathematical_reasoning():
    default_xi = maths_syllabus.get_syllabus_payload("11", include_formative=False)["classes"]["11"]
    xi_names = [c["name"] for c in default_xi["chapters"]]
    assert len(xi_names) == 14
    assert "Principle of Mathematical Induction" not in xi_names
    assert "Mathematical Reasoning" not in xi_names

    # No formative_only topics in default payload
    for ch in default_xi["chapters"]:
        for t in ch["topics"]:
            assert t.get("assessment_scope", "summative") != "formative_only"

    with_formative = maths_syllabus.get_syllabus_payload("11", include_formative=True)["classes"]["11"]
    assert len(with_formative["chapters"]) == 15
    assert "Principle of Mathematical Induction" in [c["name"] for c in with_formative["chapters"]]
    pmi = next(c for c in with_formative["chapters"] if c["id"] == "11-mathematical-induction")
    assert pmi["has_ncert_chunks"] is False


# ───────────────────────────────────────────────────────────────────────────
# 2. Chapter Resolver & Subject Separation Edge Cases
# ───────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("cls,raw,expected_id,expected_db", [
    ("10", "Heights and Distances", "10-some-applications-trigonometry", "Some Applications of Trigonometry"),
    ("10", "Trigonometric Identities", "10-intro-trigonometry", "Introduction to Trigonometry"),
    ("10", "Ch-5", "10-arithmetic-progressions", "Arithmetic Progressions"),
    ("10", "Chapter 5.", "10-arithmetic-progressions", "Arithmetic Progressions"),
    ("10", "५.", "10-arithmetic-progressions", "Arithmetic Progressions"),
    ("10", "Ch IV", "10-quadratic-equations", "Quadratic Equations"),
    ("10", "बहुपद", "10-polynomials", "Polynomials"),
    ("10", "  \u200bSurface  Areas \u2014 & Volumes\ufeff  ", "10-surface-areas-volumes", "Surface Areas and Volumes"),
    ("10", "Pair of Linear Equations", "10-pair-linear-equations", "Pair of Linear Equations in Two Variables"),
    ("11", "BINOMIALTHEOREM", "11-binomial-theorem", "BINOMIALTHEOREM"),
    ("11", "Sequences and Series", "11-sequence-and-series", "SEQUENCES AND SERIES"),
    ("12", "CONTINUITY AND DIFFERENTIBILITY", "12-continuity-and-differentiability", "CONTINUITY AND DIFFERENTIBILITY"),
    ("12", "VECTOR ALGEBRA", "12-vectors", "VECTOR ALGEBRA"),
    ("12", "Vectors", "12-vectors", "VECTOR ALGEBRA"),
    ("12", "Three Dimensional Geometry", "12-3d-geometry", "THREE DIMENSIONAL GEOMETRY"),
    ("12", "प्रायिकता", "12-probability", "PROBABILITY"),
])
def test_resolve_maths_chapter_aliases_and_unicode(cls, raw, expected_id, expected_db):
    res = maths_syllabus.resolve_maths_chapter(cls, raw)
    assert res.resolved is True, f"Failed resolving ({cls}, {raw!r}): {res.error_detail}"
    assert res.canonical_id == expected_id
    assert res.db_chapter == expected_db


def test_resolve_maths_chapter_rejections_and_ambiguity():
    # Ambiguous singular "Circle" stays unresolved rather than guessing
    amb = maths_syllabus.resolve_maths_chapter("10", "Circle")
    assert amb.resolved is False

    # Removed chapters return explicit removed_from_syllabus error
    rem10 = maths_syllabus.resolve_maths_chapter("10", "Constructions")
    assert rem10.resolved is False and rem10.error_code == "removed_from_syllabus"

    rem11 = maths_syllabus.resolve_maths_chapter("11", "Mathematical Reasoning")
    assert rem11.resolved is False and rem11.error_code == "removed_from_syllabus"

    # Formative-only PMI is blocked when include_formative=False, allowed when True
    pmi_off = maths_syllabus.resolve_maths_chapter("11", "Principle of Mathematical Induction", include_formative=False)
    assert pmi_off.resolved is False and pmi_off.error_code == "formative_only_excluded"

    pmi_on = maths_syllabus.resolve_maths_chapter("11", "Principle of Mathematical Induction", include_formative=True)
    assert pmi_on.resolved is True and pmi_on.canonical_id == "11-mathematical-induction"

    # Subtopic cross-class & formative guards
    ok_b, err_b = maths_syllabus.validate_subtopic_selection("10", "Probability", "Bayes' theorem")
    assert ok_b is False and "Class 12" in (err_b or "")

    ok_f, _ = maths_syllabus.validate_subtopic_selection("11", "Binomial Theorem", "General and middle terms", include_formative=False)
    assert ok_f is False

    ok_f2, _ = maths_syllabus.validate_subtopic_selection("11", "Binomial Theorem", "General and middle terms", include_formative=True)
    assert ok_f2 is True


def test_applied_mathematics_strictly_separated_from_mathematics():
    assert maths_syllabus.canonicalize_subject("Maths") == "Mathematics"
    assert maths_syllabus.canonicalize_subject("math") == "Mathematics"
    assert maths_syllabus.canonicalize_subject("Applied Mathematics") == "Applied Mathematics"
    assert maths_syllabus.canonicalize_subject("Applied Maths") == "Applied Mathematics"
    assert maths_syllabus.is_maths_subject("Applied Mathematics") is False

    class FakeQuery:
        def __init__(self):
            self.calls = []

        def in_(self, col, vals):
            self.calls.append(("in_", col, list(vals)))
            return self

        def eq(self, col, val):
            self.calls.append(("eq", col, val))
            return self

        def ilike(self, col, val):
            self.calls.append(("ilike", col, val))
            return self

    fq = rag_service._apply_subject_filter(FakeQuery(), "Mathematics")
    assert fq.calls == [("in_", "subject", ["Mathematics", "Maths", "Math"])]


def test_syllabus_endpoint_via_testclient():
    client = TestClient(app)
    resp = client.get("/api/v1/syllabus/maths?class=10&course=241")
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    assert len(body["classes"]["10"]["chapters"]) == 14
    assert body["classes"]["10"]["selected_course"]["code"] == "241"
    prob_subs = body["subtopics_by_key"]["10:10-probability"]
    assert all("bayes" not in s.lower() for s in prob_subs)

    resp11 = client.get("/api/v1/syllabus/maths?class=11")
    assert resp11.status_code == 200
    assert len(resp11.json()["classes"]["11"]["chapters"]) == 14

    resp11_f = client.get("/api/v1/syllabus/maths?class=11&include_formative=true")
    assert resp11_f.status_code == 200
    assert len(resp11_f.json()["classes"]["11"]["chapters"]) == 15


# ───────────────────────────────────────────────────────────────────────────
# 3. Generation Prompt, Statistics Bug, Distribution & Verify Guard Fixes
# ───────────────────────────────────────────────────────────────────────────

def test_no_statistics_mean_hijack():
    assert test_generator_service._is_statistics_question("Polynomials", "Geometrical meaning of zeros") is False
    assert test_generator_service._is_statistics_question("Sequence and Series", "Arithmetic Mean and Geometric Mean") is False
    assert test_generator_service._is_statistics_question("Continuity and Differentiability", "Mean Value Theorem") is False
    assert test_generator_service._is_statistics_question("Quadratic Equations", "Roots by formula") is False
    assert test_generator_service._is_statistics_question("Statistics", "Mean of grouped data") is True


def test_distribute_chapters_to_sections_never_zero_allocates():
    for n in (1, 3, 8, 14, 20):
        chapters = [
            ChapterSection(
                chapter=f"Ch {i+1}",
                quantity=1,
                marks_per_question=1,
                difficulty=DifficultyLevel.MEDIUM,
                format=QuestionFormat.MCQ,
            )
            for i in range(n)
        ]
        dist = test_generator_service._distribute_chapters_to_sections(chapters)
        per_ch = {f"Ch {i+1}": 0 for i in range(n)}
        total = 0
        for sec_key, sec_info in test_generator_service.CBSE_SECTIONS.items():
            sec_list = dist[sec_key]
            assert sum(x["count"] for x in sec_list) == sec_info["count"]
            for x in sec_list:
                per_ch[x["chapter"]] += x["count"]
                total += x["count"]
        assert total == 38
        assert all(cnt >= 1 for cnt in per_ch.values()), f"Zero allocation for n={n}: {per_ch}"


def test_chapter_prompt_includes_subtopic_and_exclusions():
    ch = ChapterSection(
        chapter="Polynomials",
        topic="Geometrical meaning of the zeros of a polynomial",
        subtopics=["Geometrical meaning of the zeros of a polynomial"],
        quantity=3,
        difficulty=DifficultyLevel.MEDIUM,
        format=QuestionFormat.MCQ,
        marks_per_question=1,
    )
    req = TestGenerationRequest(
        exam_title="Maths Basic Test",
        class_grade="10",
        subject="Mathematics",
        chapters=[ch],
        teacher_id="test-teacher",
        course="241",
    )
    prompt = test_generator_service._build_chapter_prompt(
        ch, req, [{"chapter": "Polynomials", "content": "A zero of a polynomial p(x) is a number c such that p(c)=0."}], 3
    )
    assert "Mathematics - Basic (code 241)" in prompt
    assert 'SELECTED SUBTOPIC FOCUS: Every question MUST directly test "Geometrical meaning of the zeros of a polynomial"' in prompt
    assert "STRICTLY EXCLUDED" in prompt


def test_verify_answer_key_catches_out_of_syllabus_and_duplicates():
    qs = [
        {
            "id": "q1",
            "format": "mcq",
            "marks": 1,
            "text": "Find the derivative dy/dx of x^2 + 3x.",
            "options": ["A) 2x+3", "B) 2x", "C) x^2", "D) 3"],
            "correctAnswer": "A) 2x+3",
            "explanation": "Differentiate w.r.t. x.",
        },
        {
            "id": "q2",
            "format": "mcq",
            "marks": 1,
            "text": "Using Bayes' theorem, find P(A|E).",
            "options": ["A) 1/2", "B) 1/3", "C) 1/4", "D) 1/5"],
            "correctAnswer": "A) 1/2",
            "explanation": "",
        },
        {
            "id": "q3",
            "format": "mcq",
            "marks": 1,
            "text": "Find the HCF of 12 and 18.",
            "options": ["A) 6", "B) 6", "C) 12", "D) 18"],
            "correctAnswer": "A) 6",
            "explanation": "Duplicate option",
        },
    ]
    res = test_generator_service.verify_answer_key(
        qs, "Mathematics", "10", call=lambda _p: json.dumps({"results": []}), include_ok=True
    )
    verdicts = {r["id"]: r["verdict"] for r in res["results"]}
    assert verdicts == {"q1": "reject", "q2": "reject", "q3": "reject"}


# ───────────────────────────────────────────────────────────────────────────
# 4. Devanagari & Math PDF / DOCX Export
# ───────────────────────────────────────────────────────────────────────────

def test_export_devanagari_and_statistics_pdf_docx():
    sample_qs = [
        {
            "id": "q1",
            "text": "Find the mean of the grouped data below ($\\bar{x}$).",
            "format": "short_answer",
            "marks": 3,
            "difficulty": "Medium",
            "section": "C",
            "correctAnswer": "Mean = 25.5",
            "explanation": "Using direct method $\\sum f_i x_i / \\sum f_i$.",
            "questionTable": {
                "type": "frequency_distribution",
                "headers": ["Class Interval", "Frequency"],
                "rows": [["0-10", "5"], ["10-20", "10"], ["20-30", "15"], ["30-40", "10"]],
                "caption": "Scores",
            },
        },
        {
            "id": "q2",
            "text": "Find zeros of $x^2 - 5x + 6$. (द्विघात बहुपद)",
            "format": "mcq",
            "marks": 1,
            "difficulty": "Easy",
            "section": "A",
            "options": ["A) 2, 3", "B) 1, 6", "C) -2, -3", "D) 0, 5"],
            "correctAnswer": "A) 2, 3",
            "explanation": "Factoring $(x-2)(x-3)=0$.",
        },
    ]

    common = dict(
        questions=sample_qs,
        exam_title="अर्धवार्षिक परीक्षा & Term Test",
        board="CBSE",
        class_grade="10",
        subject="Mathematics",
        topic="बहुपद (Polynomials) & सांख्यिकी",
        institute_name="सरस्वती विद्या मंदिर & Institute",
        teacher_name="Dr. शर्मा",
    )

    for tpl in ("modern", "teal", "exam_paper"):
        pdf_bytes = export_service.generate_pdf(**common, template=tpl)
        assert pdf_bytes[:5] == b"%PDF-" and len(pdf_bytes) > 1500
        docx_bytes = export_service.generate_docx(**common, template=tpl)
        assert docx_bytes[:2] == b"PK" and len(docx_bytes) > 2000
        with zipfile.ZipFile(io.BytesIO(docx_bytes)) as zf:
            doc_xml = zf.read("word/document.xml").decode("utf-8")
            assert "बहुपद" in doc_xml or "अर्धवार्षिक" in doc_xml

    ak_pdf = export_service.generate_answer_key_pdf(**{**common, "template": "teal", "include_explanations": True})
    assert ak_pdf[:5] == b"%PDF-" and len(ak_pdf) > 1000


# ───────────────────────────────────────────────────────────────────────────
# 5. Official CBSE PDF Cross-Check & SQL Migration Dry-Run / Local Postgres
# ───────────────────────────────────────────────────────────────────────────

def test_syllabus_matches_official_cbse_pdfs():
    pdf_dir = Path(r"C:\Users\login\.gemini\antigravity\brain\beac7b00-aee7-4e4a-bd27-bea15a726337\scratch")
    if not (pdf_dir / "Maths_SecP1X_2026-27.pdf").exists():
        pytest.skip("Downloaded CBSE PDFs not present in local scratch directory")
    res = run_pdf_crosscheck(pdf_dir)
    assert res["ok"] is True, f"PDF cross-check failed: {res['errors']}"


def test_migration_sql_dry_run_and_rollback(tmp_path):
    rows = [
        {"class_grade": "10", "chapter": "Heights and Distances"},
        {"class_grade": "11", "chapter": "BINOMIALTHEOREM"},
        {"class_grade": "12", "chapter": "CONTINUITY AND DIFFERENTIBILITY"},
        {"class_grade": "11", "chapter": ""},
    ]
    summary = classify_rows(rows)
    assert summary["10"]["remapped_alias"] == 1
    assert summary["11"]["remapped_alias"] == 1
    assert summary["11"]["flagged"] == 1
    assert summary["12"]["remapped_alias"] == 1
    assert all(summary[c]["untouched_chapter_strings"] == summary[c]["total"] for c in summary)
    assert (BACKEND_ROOT / "migrations" / "38_cbse_maths_syllabus.sql").exists()
    assert (BACKEND_ROOT / "migrations" / "38_cbse_maths_syllabus_rollback.sql").exists()
