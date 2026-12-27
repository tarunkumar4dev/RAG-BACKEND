"""Integration tests for CBSE 2026-27 Maths test generation (Classes 10, 11, 12) via FastAPI endpoints."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

BACKEND_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND_ROOT))

from app.core.auth import AuthUser, require_user  # noqa: E402
from app.main import app  # noqa: E402
from app.services import maths_syllabus, rag_service, test_generator_service  # noqa: E402
from app.api.v1.endpoints import test_generator as tg_ep  # noqa: E402


# Synthetic NCERT chunk corpus mimicking live Supabase rows (including uppercase/typo Class 11/12 + Applied Maths)
FAKE_CHUNKS = [
    # Class 10 Mathematics
    {"id": 1001, "class_grade": "10", "subject": "Mathematics", "chapter": "Real Numbers", "book": "maths", "chapter_type": "textbook",
     "content": "Fundamental Theorem of Arithmetic: Every composite number can be factorised as a product of primes uniquely. Proof that root 2 is irrational."},
    {"id": 1002, "class_grade": "10", "subject": "Mathematics", "chapter": "Polynomials", "book": "maths", "chapter_type": "textbook",
     "content": "Geometrical meaning of zeros of a polynomial. Relationship between zeros and coefficients of quadratic polynomials ax^2 + bx + c."},
    {"id": 1003, "class_grade": "10", "subject": "Mathematics", "chapter": "Introduction to Trigonometry", "book": "maths", "chapter_type": "textbook",
     "content": "Trigonometric ratios of an acute angle, trigonometric identities sin^2 A + cos^2 A = 1, sec^2 A = 1 + tan^2 A, cosec^2 A = 1 + cot^2 A."},
    {"id": 1004, "class_grade": "10", "subject": "Mathematics", "chapter": "Some Applications of Trigonometry", "book": "maths", "chapter_type": "textbook",
     "content": "Heights and distances: angle of elevation, angle of depression with right triangles using angles 30, 45, 60 degrees."},
    {"id": 1005, "class_grade": "10", "subject": "Mathematics", "chapter": "Probability", "book": "maths", "chapter_type": "textbook",
     "content": "Classical definition of probability P(E) = number of favourable outcomes / total outcomes, complementary event P(not E) = 1 - P(E)."},

    # Class 11 Mathematics (intentional 0 chunks for Principle of Mathematical Induction)
    {"id": 2001, "class_grade": "11", "subject": "Mathematics", "chapter": "SETS", "book": "maths", "chapter_type": "textbook",
     "content": "Sets and their representations, empty set, finite and infinite sets, subsets, intervals, Venn diagrams, union and intersection."},
    {"id": 2002, "class_grade": "11", "subject": "Mathematics", "chapter": "BINOMIALTHEOREM", "book": "maths", "chapter_type": "textbook",
     "content": "Binomial theorem for any positive integer n, Pascal's triangle, simple applications of (a + b)^n expansion."},
    {"id": 2003, "class_grade": "11", "subject": "Mathematics", "chapter": "COMPLEX NUMBERS AND QUADRATIC EQUATIONS", "book": "maths", "chapter_type": "textbook",
     "content": "Need for complex numbers i = sqrt(-1), algebra of complex numbers, modulus and conjugate of a + ib."},
    {"id": 2004, "class_grade": "11", "subject": "Mathematics", "chapter": "STRAIGHT LINES", "book": "maths", "chapter_type": "textbook",
     "content": "Slope of a line, angle between two lines, point-slope form, slope-intercept form, distance of a point from a line."},

    # Class 12 Mathematics (with DB typo & legacy names)
    {"id": 3001, "class_grade": "12", "subject": "Mathematics", "chapter": "CONTINUITY AND DIFFERENTIBILITY", "book": "maths", "chapter_type": "textbook",
     "content": "Continuity and differentiability, chain rule, derivative of inverse trigonometric functions, exponential and logarithmic functions."},
    {"id": 3002, "class_grade": "12", "subject": "Mathematics", "chapter": "VECTOR ALGEBRA", "book": "maths", "chapter_type": "textbook",
     "content": "Vectors and scalars, magnitude and direction, position vector, dot product a.b, cross product a x b."},
    {"id": 3003, "class_grade": "12", "subject": "Mathematics", "chapter": "MATRICES", "book": "maths", "chapter_type": "textbook",
     "content": "Concept, notation, order, addition, multiplication of matrices, transpose, symmetric and skew symmetric matrices."},
    {"id": 3004, "class_grade": "12", "subject": "Mathematics", "chapter": "PROBABILITY", "book": "maths", "chapter_type": "textbook",
     "content": "Conditional probability P(A|B), multiplication theorem, independent events, total probability and Bayes' theorem."},

    # Applied Mathematics (must NEVER bleed into Mathematics queries!)
    {"id": 9001, "class_grade": "11", "subject": "Applied Mathematics", "chapter": "Financial Mathematics", "book": "applied", "chapter_type": "textbook",
     "content": "Compound interest, annuities and taxation in Applied Mathematics."},
]


class _FakeQuery:
    def __init__(self, rows):
        self._rows = list(rows)
        self._start = None
        self._end = None

    def select(self, *_a, **_k):
        return self

    def eq(self, col, val):
        self._rows = [r for r in self._rows if str(r.get(col, "")) == str(val)]
        return self

    def in_(self, col, vals):
        allowed = set(vals)
        self._rows = [r for r in self._rows if r.get(col) in allowed]
        return self

    def ilike(self, col, pat):
        p = str(pat).lower()
        if p.startswith("%") and p.endswith("%"):
            sub = p[1:-1].replace("\\%", "%").replace("\\_", "_")
            self._rows = [r for r in self._rows if sub in str(r.get(col, "")).lower()]
        else:
            self._rows = [r for r in self._rows if str(r.get(col, "")).lower() == p]
        return self

    def order(self, col, desc=False):
        self._rows = sorted(self._rows, key=lambda r: r.get(col, 0), reverse=desc)
        return self

    def range(self, start, end):
        self._start, self._end = start, end
        return self

    def limit(self, n):
        self._rows = self._rows[:n]
        return self

    def insert(self, *_a, **_k):
        return self

    def update(self, *_a, **_k):
        return self

    def execute(self):
        rows = self._rows
        if self._start is not None and self._end is not None:
            rows = rows[self._start : self._end + 1]
        return SimpleNamespace(data=rows)


class _FakeSupabase:
    def __init__(self, corpus):
        self._corpus = corpus

    def table(self, name):
        if name == "ncert_chunks":
            return _FakeQuery(self._corpus)
        return _FakeQuery([])


@pytest.fixture
def patched_env(monkeypatch):
    rag_service.invalidate_chapter_list()
    fake_sb = _FakeSupabase(FAKE_CHUNKS)
    captured_prompts = []

    monkeypatch.setattr(rag_service, "get_supabase", lambda: fake_sb)
    monkeypatch.setattr(tg_ep, "get_supabase_admin", lambda: fake_sb)
    monkeypatch.setattr(tg_ep, "reserve", lambda *_a, **_k: SimpleNamespace(usage={"used": 1, "limit": 10, "remaining": 9}))
    monkeypatch.setattr(tg_ep, "consume", lambda *_a, **_k: {"used": 2, "limit": 10, "remaining": 8})
    monkeypatch.setattr(tg_ep, "release", lambda *_a, **_k: None)
    monkeypatch.setattr(tg_ep, "log_usage", lambda *_a, **_k: None)
    monkeypatch.setattr(tg_ep, "_start_tests_row", lambda *_a, **_k: False)

    def _fake_call_gemini(_client, prompt, _model, response_schema=None):
        captured_prompts.append(prompt)
        # Extract the exact chapter and count requested inside the prompt
        import re
        ch_m = re.search(r'"chapter"\s+must be exactly\s+"([^"]+)"', prompt)
        cnt_m = re.search(r"Generate EXACTLY\s+(\d+)\s+unique questions", prompt)
        ch_name = ch_m.group(1) if ch_m else "Unknown"
        cnt = int(cnt_m.group(1)) if cnt_m else 2
        qs = []
        for idx in range(cnt):
            stem_seed = {
                "Real Numbers": f"Find the HCF and LCM of {12 + idx*6} and {18 + idx*12} using prime factorisation.",
                "Polynomials": f"If alpha and beta are zeros of x^2 - {5 + idx}x + {6 + idx}, find alpha + beta.",
                "Probability": f"A fair die is thrown once; find probability of getting a number <= {2 + idx}.",
                "Sets": f"If n(A) = {10 + idx}, n(B) = {12 + idx}, n(A cap B) = 4, find n(A cup B).",
                "Binomial Theorem": f"Expand (1 + {idx + 2}x)^{idx + 3} using Binomial Theorem for positive integer n.",
                "Straight Lines": f"Find the slope of the line passing through ({idx}, {idx+2}) and ({idx+3}, {2*idx+7}).",
                "Matrices": f"If A is a {idx + 2}x{idx + 2} symmetric matrix with entry {idx+3}, compute A + A^T.",
                "Vectors": f"Find the dot product of vector a = ({idx+1})i + 2j + k and vector b = 3i - j + {idx+2}k.",
                "Complex Numbers and Quadratic Equations": f"Express (1 + i)^{idx + 2} in the form a + ib.",
            }.get(ch_name, f"Solve canonical problem #{idx + 1} strictly within {ch_name}.")
            qs.append({
                "text": stem_seed,
                "format": "mcq",
                "options": [f"A) Opt {idx+1}", "B) Opt B", "C) Opt C", "D) Opt D"],
                "correct_answer": f"A) Opt {idx+1}",
                "explanation": f"Verified explanation #{idx+1} for {ch_name}.",
                "marks": 1,
                "difficulty": "medium",
                "bloom_level": "apply",
                "chapter": ch_name,
                "topic": ch_name,
            })
        return json.dumps({"questions": qs})

    monkeypatch.setattr(test_generator_service, "_get_gemini_client", lambda: object())
    monkeypatch.setattr(test_generator_service, "_call_gemini", _fake_call_gemini)

    app.dependency_overrides[require_user] = lambda: AuthUser(
        id="11111111-1111-1111-1111-111111111111",
        email="t@test.local",
        is_anonymous=False,
        role="authenticated",
    )
    try:
        yield TestClient(app), captured_prompts, fake_sb
    finally:
        app.dependency_overrides.clear()
        rag_service.invalidate_chapter_list()


@pytest.mark.parametrize("cls,chapter_name,expected_canonical", [
    ("Class 10", "Probability", "Probability"),
    ("Class 11", "Complex Numbers and Quadratic Equations", "Complex Numbers and Quadratic Equations"),
    ("Class 12", "Matrices", "Matrices"),
])
def test_integration_single_chapter_each_class(patched_env, cls, chapter_name, expected_canonical):
    client, prompts, _ = patched_env
    payload = {
        "examTitle": f"{cls} Maths Test",
        "board": "CBSE",
        "classGrade": cls,
        "subject": "Maths" if cls == "Class 10" else "Mathematics",
        "course": "241" if cls == "Class 10" else None,
        "cbsePattern": False,
        "simpleData": [{"topic": chapter_name, "quantity": 2, "marks": 1, "difficulty": "Easy", "format": "MCQ"}],
    }
    resp = client.post("/api/v1/test-generator/generate-frontend", json=payload)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["totalQuestions"] == 2
    assert all(q["chapter"] == expected_canonical for q in body["questions"])
    if cls == "Class 10":
        assert any("Mathematics - Basic (code 241)" in p for p in prompts)
    assert not any("Applied Mathematics" in p for p in prompts)


@pytest.mark.parametrize("cls,chapters", [
    ("Class 10", ["Real Numbers", "Polynomials", "Probability"]),
    ("Class 11", ["Sets", "Binomial Theorem", "Straight Lines"]),
    ("Class 12", ["Matrices", "Vectors", "Probability"]),
])
def test_integration_multi_chapter_each_class(patched_env, cls, chapters):
    client, _prompts, _ = patched_env
    payload = {
        "examTitle": f"{cls} Multi-Chapter",
        "board": "CBSE",
        "classGrade": cls,
        "subject": "Mathematics",
        "cbsePattern": False,
        "simpleData": [
            {"topic": ch, "quantity": 2, "marks": 1, "difficulty": "Medium", "format": "MCQ"}
            for ch in chapters
        ],
    }
    resp = client.post("/api/v1/test-generator/generate-frontend", json=payload)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["totalQuestions"] == 6
    returned_chapters = {q["chapter"] for q in body["questions"]}
    assert returned_chapters == set(chapters)


def test_integration_zero_chunk_chapter_warns_without_cross_class_fabrication(patched_env):
    client, prompts, _ = patched_env
    # Case 1: Formative-only excluded by default -> 422
    blocked = client.post("/api/v1/test-generator/generate-frontend", json={
        "examTitle": "Class 11 PMI Default",
        "board": "CBSE",
        "classGrade": "Class 11",
        "subject": "Mathematics",
        "includeFormative": False,
        "cbsePattern": False,
        "simpleData": [{"topic": "Principle of Mathematical Induction", "quantity": 2, "marks": 2, "difficulty": "Medium", "format": "MCQ"}],
    })
    assert blocked.status_code == 422

    # Case 2: Formative opted-in, 0 chunks for PMI -> falls back ONLY to same class & same unit (11 Algebra) + warns explicitly!
    ok = client.post("/api/v1/test-generator/generate-frontend", json={
        "examTitle": "Class 11 PMI Opt-In",
        "board": "CBSE",
        "classGrade": "Class 11",
        "subject": "Mathematics",
        "includeFormative": True,
        "cbsePattern": False,
        "simpleData": [{"topic": "Principle of Mathematical Induction", "quantity": 2, "marks": 2, "difficulty": "Medium", "format": "MCQ"}],
    })
    assert ok.status_code == 200, ok.text
    body = ok.json()
    warnings = body["meta"].get("warnings") or []
    assert any("no direct ncert chunks" in w.lower() and "same class and unit" in w.lower() for w in warnings), (
        f"Expected explicit 0-chunk warning, got: {warnings}"
    )
    assert prompts, "Prompt should contain same-unit Algebra chunk only"
    ref_part = prompts[0].split("NCERT Reference:", 1)[-1]
    assert "complex numbers" in ref_part.lower()
    # Ensure Class 10 / Class 12 chunks never leaked into Class 11 prompt NCERT Reference
    assert "Conditional probability" not in ref_part and "Fundamental Theorem of Arithmetic" not in ref_part


@pytest.mark.parametrize("cls,legacy_name,expected_canonical", [
    ("Class 10", "Heights and Distances", "Some Applications of Trigonometry"),
    ("Class 10", "Trigonometric Identities", "Introduction to Trigonometry"),
    ("Class 11", "BINOMIALTHEOREM", "Binomial Theorem"),
    ("Class 12", "CONTINUITY AND DIFFERENTIBILITY", "Continuity and Differentiability"),
    ("Class 12", "VECTOR ALGEBRA", "Vectors"),
])
def test_integration_legacy_chapter_aliases_and_subtopic_isolation(patched_env, cls, legacy_name, expected_canonical):
    client, _prompts, _ = patched_env
    resp = client.post("/api/v1/test-generator/generate-frontend", json={
        "examTitle": f"Legacy {legacy_name}",
        "board": "CBSE",
        "classGrade": cls,
        "subject": "Mathematics",
        "cbsePattern": False,
        "simpleData": [{"topic": legacy_name, "quantity": 2, "marks": 1, "difficulty": "Easy", "format": "MCQ"}],
    })
    assert resp.status_code == 200, resp.text
    qs = resp.json()["questions"]
    assert len(qs) == 2
    assert all(q["chapter"] == expected_canonical for q in qs)

    # Also assert Class 10 Probability rejects Bayes' theorem before calling Gemini
    bad_sub = client.post("/api/v1/test-generator/generate-frontend", json={
        "examTitle": "Invalid Cross-Class Subtopic",
        "board": "CBSE",
        "classGrade": "Class 10",
        "subject": "Maths",
        "cbsePattern": False,
        "simpleData": [{"topic": "Probability", "subtopic": "Bayes' theorem", "quantity": 2, "marks": 1, "difficulty": "Easy", "format": "MCQ"}],
    })
    assert bad_sub.status_code == 422
    assert "Class 12" in bad_sub.json()["detail"]
