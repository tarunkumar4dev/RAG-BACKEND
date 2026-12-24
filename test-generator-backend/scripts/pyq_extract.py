"""
Read CBSE board papers (PDF) into reviewable JSON — step 1 of putting PYQs into the Test Builder library.

    .venv/bin/python scripts/pyq_extract.py --subject Accountancy --class 12 --year 2026 \
        ~/Downloads/Accountancy/Accountancy/67_4_3_Accountancy_cl12.pdf [more PDFs…]

One JSON per paper in data/pyq/<subject>_<class>_<year>/<paper code>.json (67_4_3.json). Review / fix it by
hand, then load with scripts/pyq_load.py. An existing JSON is skipped unless --force, so re-running never
overwrites a file you corrected.

Each paper is read by Gemini (CONTEST_IMPORT_MODELS; keys from pyq_keys: never the live app's keys) in four
calls by question range, so one reply never runs out of output tokens. The papers are bilingual: every
question comes back with its English and its Hindi version, both copied from the paper, never translated.
Internal-choice questions ("7 (a) OR 7 (b)") become two questions, "7(a)" and "7(b)"; Part B has two options
(Analysis of Financial Statements / Computerised Accounting), both are kept.
"""

import argparse
import base64
import json
import os
import re
import subprocess
import sys
import unicodedata
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

API = "https://generativelanguage.googleapis.com/v1beta/models"
DATA_DIR = ROOT / "data" / "pyq"

_SYLLABUS_PATH = ROOT / "syllabus" / "cbse_maths_2026_27.json"


def _load_maths_chapters_from_syllabus() -> dict:
    """Build {('mathematics', cls): {db_chapter_or_name: subtopic hints}} from the canonical 2026-27 syllabus."""
    if not _SYLLABUS_PATH.exists():
        return {}
    try:
        raw = json.loads(_SYLLABUS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}
    out = {}
    for cls, cls_data in (raw.get("classes") or {}).items():
        ch_map = {}
        for unit in cls_data.get("units", []):
            for ch in unit.get("chapters", []):
                key = ch.get("db_chapter") or ch["name"]
                hints = [
                    st
                    for t in ch.get("topics", [])
                    if t.get("assessment_scope", "summative") != "formative_only" and t.get("in_cbse_syllabus", True)
                    for st in t.get("subtopics", [])
                ]
                prefix = f"CBSE {cls} [{ch['id']}] {ch['name']}: "
                ch_map[key] = prefix + ", ".join(hints[:12])
        out[("mathematics", str(cls))] = ch_map
    return out


# Chapter names exactly as stored in ncert_questions, so a PYQ lands in the builder's existing chapter list.
# Topic hints tell the model which syllabus unit goes where (NCERT keeps goodwill and change in profit-sharing
# ratio inside the admission chapter).
CHAPTERS = {
    ("accountancy", "12"): {
        "Accounting for Partnership Basic Concepts":
            "partnership deed, interest on capital/drawings/loan, salary/commission, P&L appropriation account, "
            "fixed/fluctuating capital, guarantee of profit, past adjustments",
        "Reconstitution of a Partnership Firm – Admission of a Partner":
            "goodwill valuation (average/super profit/capitalisation), change in profit-sharing ratio, sacrificing/"
            "gaining ratio on change, revaluation and reserves on change in ratio, admission, new ratio, premium "
            "for goodwill, capital adjustment on admission",
        "Reconstitution of a Partnership Firm – RetirementDeath of a Partner":
            "retirement or death of a partner, gaining ratio, executors, deceased partner's share of profit, "
            "retiring partner's loan account, workmen compensation on retirement",
        "Dissolution of a Partnership Firm": "dissolution, realisation account, settlement of accounts",
        "Accounting for Share Capital":
            "issue of shares, pro-rata allotment, calls in arrears/advance, forfeiture and reissue of shares, "
            "authorised/issued/subscribed capital, share capital in the balance sheet",
        "Issue and Redemption of Debentures":
            "issue of debentures (par/premium/discount), loss on issue, interest on debentures, debentures as "
            "purchase consideration, securities premium use, types of debentures",
        "Financial Statements of a Company": "Schedule III balance sheet heads and sub-heads",
        "Analysis of Financial Statements":
            "comparative and common-size statements, tools/users/objectives of analysis",
        "Accounting Ratios": "liquidity, solvency, activity/turnover and profitability ratios",
        "Cash Flow Statement": "cash flow statement, operating/investing/financing activities, cash equivalents",
        "Computerised Accounting":
            "Part B Option II: computerised accounting system, accounting software, Excel functions, charts, "
            "errors, codes, vouchers, data vault/security",
    },
    # Class 10 Social Science is stored as four subjects (SUBJECT_OF_CHAPTER); two History chapters carry the
    # unit titles the textbook rows use.
    ("social science", "10"): {
        "The Rise of Nationalism in Europe":
            "History: French Revolution and the nation, Napoleon, liberalism, 1848, unification of Germany and "
            "Italy, Britain, Balkans, Frederic Sorrieu, Marianne/Germania, romanticism",
        "Nationalism in India":
            "History: First World War, Khilafat, Non-Cooperation, Rowlatt Act, Jallianwala Bagh, Satyagraha, "
            "Civil Disobedience, Salt March, Simon Commission, Poona Pact, Bharat Mata, sense of belonging",
        "LIVELIHOODS, ECONOMIES AND SOCIETIES":
            "History: The Making of a Global World — silk routes, food travels, conquest/disease (rinderpest), "
            "indentured labour, Corn Laws, Bretton Woods, Great Depression, G-77, post-war world economy",
        "The Age of Industrialisation":
            "History: proto-industrialisation, factories, hand labour vs steam, Indian weavers, jobbers, "
            "gomasthas, industrial growth in India, market for goods, advertisements",
        "EVERYDAY LIFE, CULTURE AND POLITICS":
            "History: Print Culture and the Modern World — Gutenberg, print in China/Japan/Europe, reading mania, "
            "print and the French Revolution, print in India, women and print, censorship, Vernacular Press Act",
        "Resources and Development":
            "Geography: resources, resource planning, land use, land degradation, soil types and erosion",
        "Forest and Wildlife Resources":
            "Geography: flora and fauna, conservation, Project Tiger, reserved/protected forests, Chipko, "
            "Beej Bachao Andolan, community conservation",
        "Water Resources":
            "Geography: water scarcity, multipurpose river projects and dams, rainwater harvesting",
        "Agriculture":
            "Geography: types of farming, cropping seasons, major crops, technological and institutional reforms",
        "Minerals and Energy Resources":
            "Geography: minerals, ores, mining, conventional and non-conventional energy, petroleum, coal, "
            "conservation of energy",
        "Manufacturing Industries":
            "Geography: industries (textile, iron and steel, IT, agro-based), location, industrial pollution",
        "Lifelines of National Economy":
            "Geography: roads, railways, pipelines, waterways, ports, airways, communication, trade, tourism",
        "Power Sharing":
            "Political Science: Belgium and Sri Lanka, majoritarianism, forms of power sharing, checks and balances",
        "Federalism":
            "Political Science: federal vs unitary, Indian federalism, lists, linguistic states, language policy, "
            "decentralisation, panchayati raj, local government",
        "Gender, Religion and Caste":
            "Political Science: gender division, women's representation, communalism, secular state, caste in "
            "politics",
        "Political Parties":
            "Political Science: functions of parties, party systems, national/state parties, challenges, reforms",
        "Outcomes of Democracy":
            "Political Science: accountable, responsive, legitimate government, economic growth, inequality, "
            "dignity and freedom, democracy vs dictatorship",
        "DEVELOPMENT":
            "Economics: income and other goals, national development, per capita income, HDI/Human Development "
            "Report, public facilities, sustainability of development",
        "SECTORS OF THE INDIAN ECONOMY":
            "Economics: primary/secondary/tertiary sectors, GDP, organised/unorganised, public/private sectors, "
            "underemployment, MGNREGA",
        "MONEY AND CREDIT":
            "Economics: money as medium of exchange, double coincidence of wants, banks, RBI, terms of credit, "
            "formal/informal credit, self-help groups",
        "GLOBALISATION AND THE INDIAN ECONOMY":
            "Economics: MNCs, foreign trade, liberalisation, WTO, SEZs, impact of globalisation, fair "
            "globalisation",
        "CONSUMER RIGHTS": "Economics: consumer rights, COPRA, consumer courts, ISI/Agmark",
    },
}
CHAPTERS.update(_load_maths_chapters_from_syllabus())

# Class 10 Science (CBSE 086): the chapters of the rationalised NCERT Class X book (the paper has had only these since
# 2023-24). Names are copied byte for byte from ncert_questions (read-only query, 17 Dec 2026), except "Carbon and its
# Compounds": the textbook rows of that chapter are not in the table, so it is a PYQ-only chapter named like the
# official syllabus (cbse_syllabus._SCIENCE_10). Hints come from the CBSE syllabus topics.
CHAPTERS[("science", "10")] = {
    "Chemical Reactions and Equations":
        "balanced chemical equations, types of reactions (combination, decomposition, displacement, double "
        "displacement, precipitation), exothermic/endothermic, oxidation and reduction, corrosion and rancidity",
    "Acids, Bases and Salts":
        "indicators, pH scale, neutralisation, acid/base reactions with metals and carbonates, sodium hydroxide, "
        "bleaching powder, baking soda, washing soda, plaster of Paris, water of crystallisation",
    "Metals and Non-metals":
        "properties of metals and non-metals, reactivity series, ionic compounds, metallurgy (extraction, refining), "
        "corrosion and its prevention, alloys",
    "Carbon and its Compounds":
        "covalent bonds, versatile nature of carbon, hydrocarbons, homologous series, nomenclature, functional groups, "
        "combustion/oxidation/addition/substitution, ethanol and ethanoic acid, esterification, soaps and detergents",
    "Life Processes":
        "nutrition, respiration, transportation (blood, heart, xylem, phloem), excretion in plants and animals",
    "Control and Coordination":
        "tropic movements, plant hormones, nervous system, reflex action, brain, endocrine glands and animal hormones",
    "How do Organisms Reproduce":
        "asexual and sexual reproduction, flower, fertilisation, human reproductive system, reproductive health, "
        "contraception, STDs",
    "Heredity":
        "Mendel's experiments, dominant and recessive traits, inheritance, sex determination, DNA",
    "Light Reflection and Refraction":
        "mirrors (concave, convex), image formation, mirror formula, magnification, refraction, refractive index, "
        "lenses, lens formula, power of a lens, ray diagrams",
    "The Human Eye and Colorful World":
        "structure of the eye, power of accommodation, defects of vision and correction, prism, dispersion, "
        "rainbow, atmospheric refraction, scattering, Tyndall effect",
    "Electricity":
        "current, potential difference, Ohm's law, resistance and resistivity, series and parallel circuits, heating "
        "effect, electric power and energy",
    "Magnetic Effects of Electric Current":
        "magnetic field and field lines, field of a straight wire/loop/solenoid, force on a conductor, Fleming's "
        "left-hand rule, electric motor, electromagnetic induction, generator, AC and DC, domestic circuits",
    "Our Environment":
        "ecosystem, food chains and webs, trophic levels, 10% law, ozone depletion, biodegradable and "
        "non-biodegradable waste",
}

# The subject a chapter is stored under, where a paper spans several subjects (Class 10 Social Science).
SUBJECT_OF_CHAPTER = {
    ("social science", "10"): {name: hint.split(":", 1)[0]
                               for name, hint in CHAPTERS[("social science", "10")].items()},
}

RANGES = [(1, 16), (17, 22), (23, 26), (27, 34)]

TEXT_RULES = (
    "Copy the wording exactly as printed (do not paraphrase, do not translate). Write amounts with the rupee sign "
    "and Indian grouping as printed, e.g. ₹ 2,10,000. Fractions as 1/5, superscripts as plain text (1st April). "
    "Put every table (balance sheet, data table) inside the text as a markdown table at the place it appears: "
    "a header row, then |---| separator, then one row per printed line; keep sub-items (e.g. capitals of each "
    "partner, 'Less: Provision') as their own rows and put sub-amounts in the amount column of that row. "
    "List sub-parts (i), (ii)… on separate lines. Do not include the question number or the marks in the text."
)


def schema(chapters: list, parts: list = ("A", "B-I", "B-II")) -> dict:
    version = {
        "type": "OBJECT",
        "properties": {
            "text": {"type": "STRING"},
            "options": {"type": "ARRAY", "items": {"type": "STRING"}},
        },
        "required": ["text", "options"],
    }
    return {
        "type": "OBJECT",
        "properties": {
            "questions": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "question_number": {"type": "STRING"},
                        "part": {"type": "STRING", "enum": list(parts)},
                        "chapter": {"type": "STRING", "enum": chapters},
                        "question_type": {"type": "STRING",
                                          "enum": ["mcq", "short_answer", "long_answer", "case_study"]},
                        "marks": {"type": "INTEGER"},
                        "difficulty": {"type": "STRING", "enum": ["easy", "medium", "hard"]},
                        "en": version,
                        "hi": version,
                        "answer": {"type": "STRING"},
                    },
                    "required": ["question_number", "part", "chapter", "question_type", "marks", "difficulty",
                                 "en", "hi", "answer"],
                },
            },
        },
        "required": ["questions"],
    }


ACCOUNTANCY_RULES = """- Part B has two options (Option I and Option II) that reuse the numbers 27–34: return both,
  part "B-I" for Option I and "B-II" for Option II. Part A questions have part "A".
- A case-based question with sub-questions (i)…(vi) is ONE question of type case_study with all sub-questions and
  their options inside the text; its marks are the total of the sub-questions.
- A passage shared by separately numbered questions ("Read the following hypothetical situation and answer
  question numbers 5 and 6") is NOT a case_study: keep each numbered question on its own (its own type and
  marks), and start EACH one's text with the full passage (without the "Read the following … answer question
  numbers …" line), then a blank line, then the question itself — every question must stand alone. Same in hi.
- question_type: mcq (one-mark choice questions, including assertion–reason and statement I/II questions),
  short_answer (3 marks), long_answer (4 or 6 marks), case_study.
- answer: for mcq, the letter of the correct option, a colon, and one short line of working, e.g.
  "C: 3,00,000 × 8% = 24,000 …". For every other type, a short answer key with the key figures (final balances,
  ratios, amounts), not full journal entries. Work it out carefully; if the printed question is ambiguous say so."""

SOCIAL_SCIENCE_RULES = """- The paper has four sections: Section A History, Section B Geography,
  Section C Political Science, Section D Economics. part = the section letter the question is printed in
  ("A", "B", "C" or "D").
- A question printed for Visually Impaired candidates only ("Note: The following question is for the Visually
  Impaired Candidates only in lieu of Q. No. 9") is its own question: question_number "9(VI)" (or "17(a)(VI)" if it
  replaces one choice), same part and chapter rules as any other question.
- Leave OUT a question that cannot be answered without seeing its picture, photograph, cartoon, poster or a map
  with marked places to identify (its Visually Impaired alternative covers it). Keep a map question that only asks
  to locate and label places on an outline map: its text is as printed. Keep data shown as a table or as numbers:
  write it as a markdown table.
- Items to arrange or compare (I., II., III., IV.; Statement I / Statement II; Column I / Column II as a markdown
  table) go on their own lines, in en and in hi. A "which pair is correctly matched" question whose pairs are its
  options has no table: the question line, then the pairs as options.
- A source-based or case-based question (sub-questions like 8.1, 8.2, 8.3) is ONE question of type case_study: the
  source passage, then each sub-question on its own line with its number and marks, e.g. "(8.1) … (1)". Its marks
  are the total (4).
- question_type: mcq (1-mark choice questions, including assertion–reason, match the columns, arrange in order,
  odd one out), short_answer (2 or 3 marks, including map questions), long_answer (5 marks), case_study.
- answer: for mcq, the letter of the correct option, a colon, and a one-line reason. For every other type, the
  value points a CBSE marking scheme would accept, one point per mark as short lines (for a map question the place
  names; for a case_study the answer to each sub-question). Be factually careful; if the printed question is
  ambiguous say so."""

MATHEMATICS_RULES = """- Extract exact mathematical expressions cleanly in plain text or LaTeX ($...$).
- Include every MCQ choice without (A)/(B) prefix in options[]; [] for subjective questions.
- question_type: mcq (1 mark), short_answer (2 or 3 marks), long_answer (5 marks), case_study (4 marks)."""

SCIENCE_RULES = """- The paper has five sections: A (questions 1-20, 1-mark multiple choice; the last four, 17-20, are
  assertion-reason), B (21-26, very short answer, 2 marks), C (27-33, short answer, 3 marks), D (34-36, long
  answer, 5 marks), E (37-39, case-based / source-based, 4 marks each). part = the section letter the question is
  printed in ("A", "B", "C", "D" or "E").
- A question printed for Visually Impaired candidates only ("Note: The following question is for the Visually
  Impaired Candidates only in lieu of Q. No. 25") is its own question: question_number "25(VI)" (or "30(a)(VI)" if it
  replaces one choice), same part and chapter rules as any other question.
- Leave OUT a question that cannot be answered without seeing its figure (a circuit, a ray diagram, a graph, a
  photograph, a labelled diagram to read): its Visually Impaired alternative, if printed, covers it. Keep a
  question that only asks the student to DRAW or LABEL something, and keep data given as a table or as numbers
  (write it as a markdown table).
- Chemical formulae and equations as plain text exactly as in a textbook row: digits written inline (H2O, CO2,
  Na2CO3), state symbols in brackets (s) (l) (g) (aq), the arrow as →, charges as Ca2+ / Cl-, superscripts as ^
  (10^6), and the symbols Ω, °, μ as printed. Never use LaTeX.
- Assertion-reason: the text is "Assertion (A): …" on one line and "Reason (R): …" on the next, and the four
  standard choices (Both A and R are true and R is the correct explanation of A, …) are the options, in order.
- Statements to arrange or compare (I., II., III.; Statement I / II; Column I / II as a markdown table) go on
  their own lines, in en and in hi.
- A source-based or case-based question (sub-questions like (i), (ii), (iii) with their own marks, one of them
  sometimes with an internal choice) is ONE question of type case_study: the passage, then each sub-question on
  its own line with its number and marks. Its marks are the total (4). An internal choice INSIDE a case study stays
  inside its text as "(iii) (a) … OR (b) …".
- question_type: mcq (1-mark choice questions, including assertion-reason), short_answer (2 or 3 marks),
  long_answer (5 marks), case_study.
- answer: for mcq, the letter of the correct option, a colon, and one short line of working. For every other type,
  the points a CBSE marking scheme would accept, one point per mark as short lines (the final value with its unit
  for a numerical; for a case_study the answer to each sub-question). Work it out carefully; if the printed
  question is ambiguous say so."""

PAPERS = {
    ("accountancy", "12"): {"parts": ["A", "B-I", "B-II"], "ranges": RANGES, "rules": ACCOUNTANCY_RULES},
    ("social science", "10"): {"parts": ["A", "B", "C", "D"],
                               "ranges": [(1, 4), (5, 9), (10, 14), (15, 19), (20, 24), (25, 28), (29, 33), (34, 38)],
                               "rules": SOCIAL_SCIENCE_RULES,
                               # ~1.5k tokens a bilingual question: a longer reply is a repetition loop, retried
                               "max_tokens": 16000,
                               "part_subject": {"A": "History", "B": "Geography", "C": "Political Science",
                                                "D": "Economics"}},
    ("science", "10"): {"parts": ["A", "B", "C", "D", "E"],
                        "ranges": [(1, 10), (11, 20), (21, 26), (27, 30), (31, 33), (34, 36), (37, 39)],
                        "rules": SCIENCE_RULES,
                        # a bilingual long answer with an internal choice is long: a longer reply is a repetition loop
                        "max_tokens": 16000},
    ("mathematics", "10"): {"parts": ["A", "B", "C", "D", "E"],
                            "ranges": [(1, 10), (11, 20), (21, 25), (26, 31), (32, 35), (36, 38)],
                            "rules": MATHEMATICS_RULES},
    ("mathematics", "11"): {"parts": ["A", "B", "C", "D", "E"],
                            "ranges": [(1, 10), (11, 20), (21, 25), (26, 31), (32, 35), (36, 38)],
                            "rules": MATHEMATICS_RULES},
    ("mathematics", "12"): {"parts": ["A", "B", "C", "D", "E"],
                            "ranges": [(1, 10), (11, 20), (21, 25), (26, 31), (32, 35), (36, 38)],
                            "rules": MATHEMATICS_RULES},
}


def prompt(first: int, last: int, chapters: dict, rules: str = ACCOUNTANCY_RULES, level: str = "Class 12",
           only: list = None) -> str:
    """only: ask for just these numbers (the others were copied from a sibling set, see reuse_from_siblings)."""
    asked = (f"Return only the questions numbered {', '.join(map(str, only))} — each with all its internal "
             f"choices and Visually Impaired alternatives — in paper order." if only
             else f"Return every question numbered {first} to {last}, in paper order.")
    chapter_lines = "\n".join(f"- {name}: {hint}" for name, hint in chapters.items())
    return f"""This PDF is a bilingual CBSE board question paper, printed in Hindi and in English.
{asked}

Rules:
- A question with an internal choice ("(a) … OR (b) …") is TWO questions: question_number "7(a)" and "7(b)".
  A question without a choice keeps its plain number, e.g. "13". Parts (a) and (b) printed WITHOUT "OR" and
  marked like "3+3=6" are both compulsory: that is ONE question ("26", marks 6) with both parts in its text.
{rules}
- marks: as printed on the right margin.
- en: the English version; hi: the Hindi version (Devanagari, exactly as printed on the Hindi page).
  options: the four choices without the (A)/(B) labels, in order; [] when there are none (same for hi).
- {TEXT_RULES}
- chapter: the one chapter below that the question tests:
{chapter_lines}
- difficulty: easy (direct recall or one-step), medium (a few steps or linking two ideas), hard (long multi-step
  working, analysis, or a common trap), judged for a {level} student.
"""


_SPENT: set = set()  # (key index, model) whose daily quota is used up


def pyq_keys() -> list:
    """Ingestion keys only: PYQ_GEMINI_API_KEYS (comma-separated), else the rotation keys GEMINI_API_KEY_2…_9.
    Never GEMINI_API_KEY / CHECKER_GEMINI_API_KEY: the live app uses them, and a bulk read can spend their daily
    quota (the checker then waits until it resets)."""
    if os.getenv("PYQ_GEMINI_API_KEYS"):
        return [k.strip() for k in os.environ["PYQ_GEMINI_API_KEYS"].split(",") if k.strip()]
    return [os.environ[f"GEMINI_API_KEY_{i}"] for i in range(2, 10) if os.getenv(f"GEMINI_API_KEY_{i}")]


def daily_quota_spent(r: httpx.Response) -> bool:
    if r.status_code != 429:
        return False
    try:
        details = r.json().get("error", {}).get("details", [])
    except ValueError:
        return False
    return any("PerDay" in (v.get("quotaId") or "") for d in details for v in d.get("violations", []))


class ReplyTooLong(RuntimeError):
    """The reply hit the output limit (finishReason MAX_TOKENS): ask for less, e.g. fewer pages per call."""


def call_gemini(pdf_b64: str, text: str, body_schema: dict, models: list, keys: list,
                max_tokens: int = 60000, media_parts: list = None, too_long_after: int = 0) -> dict:
    """media_parts: Gemini parts to send instead of the PDF (scripts/grammar_extract.py sends page images).
    too_long_after: raise ReplyTooLong after this many MAX_TOKENS replies (0 = retry like any other failure)."""
    too_long = 0
    media = media_parts or [{"inlineData": {"mimeType": "application/pdf", "data": pdf_b64}}]
    body = {
        "contents": [{"role": "user", "parts": [*media, {"text": text}]}],
        "generationConfig": {
            "responseMimeType": "application/json", "responseSchema": body_schema,
            "temperature": 0, "seed": 7, "maxOutputTokens": max_tokens,
            "thinkingConfig": {"thinkingBudget": 8192},
        },
    }
    last_error = None
    for attempt in range(8):
        # temperature 0 + a fixed seed repeats the same reply: a RECITATION block would never clear on retry
        body["generationConfig"]["seed"] = 7 + attempt
        # best model on every key before the fallback model, so one paper is read by one model where possible
        live = [(k, m) for m in models for k in range(len(keys)) if (k, m) not in _SPENT]
        if not live:
            raise RuntimeError(f"Gemini daily quota or prepaid credit used up on every PYQ key and model — re-run "
                               f"after it resets or is topped up (finished ranges are kept). Last: {last_error}")
        for k, model in live:
            try:
                r = httpx.post(f"{API}/{model}:generateContent", json=body, timeout=600,
                               headers={"x-goog-api-key": keys[k]})
            except httpx.HTTPError as e:
                last_error = f"key {k + 1} {model}: {type(e).__name__}"
                print(f"  {last_error}", flush=True)
                continue
            if r.status_code == 200:
                data = r.json()
                cand = (data.get("candidates") or [{}])[0]
                parts = (cand.get("content") or {}).get("parts") or []
                reply = "".join(p.get("text", "") for p in parts if not p.get("thought"))
                if cand.get("finishReason") not in (None, "STOP"):
                    last_error = f"key {k + 1} {model}: finishReason {cand.get('finishReason')}"
                    print(f"  {last_error}", flush=True)
                    if cand.get("finishReason") == "MAX_TOKENS":
                        too_long += 1
                        if too_long_after and too_long >= too_long_after:
                            raise ReplyTooLong(last_error)
                    continue
                return json.loads(reply)
            last_error = f"key {k + 1} {model}: HTTP {r.status_code} {r.text[:200]}"
            print(f"  {last_error[:160]!r}", flush=True)
            if daily_quota_spent(r):
                _SPENT.add((k, model))
                continue
            # 402: the key's project has no prepaid credit left; 403 billing: its billing account is blocked —
            # either way no model on that key will answer
            if r.status_code == 402 or (r.status_code == 403 and "billing" in r.text.lower()):
                _SPENT.update((k, m) for m in models)
                continue
            if r.status_code not in (404, 429, 500, 503, 504):
                raise RuntimeError(last_error)
        wait = min(30 * (attempt + 1), 180)  # 503 "high demand" spells last minutes
        print(f"  round {attempt + 1}/8 failed ({last_error[:160]}); retrying in {wait}s", flush=True)
        time.sleep(wait)
    raise RuntimeError(f"Gemini failed: {last_error}")


def in_range(questions: list, first: int, last: int, seen: set, numbers: set = None) -> list:
    """The model sometimes adds questions outside the asked range (Part B again): keep each number+part once.
    numbers: keep only these question numbers (a call that asked for a list)."""
    kept = []
    for q in questions:
        m = re.match(r"\s*(\d+)", str(q.get("question_number", "")))
        key = (str(q.get("question_number", "")).replace(" ", ""), q.get("part"))
        wanted = m and (int(m.group(1)) in numbers if numbers else first <= int(m.group(1)) <= last)
        if wanted and key not in seen:
            seen.add(key)
            kept.append(q)
    return kept


def paper_code(pdf: Path) -> str:
    m = re.match(r"(\d+)[_-](\d+)[_-](\d+)", pdf.name)
    if not m:
        raise SystemExit(f"{pdf.name}: expected a name like 67_4_3_Accountancy_cl12.pdf or 67-4-3_Accountancy.pdf")
    return "/".join(m.groups())


_EN_START = re.compile(r"^\s*(\d{1,2})\.\s+(?:\([a-z]\)\s+)?[“‘\"(]?[A-Z][a-z]+", re.M)
_PAGE_FURNITURE = re.compile(r"^.*(?:~\d+/\d+/\d+~|P\.T\.O\.).*$|^\s*\d*\s*$", re.M)
_MARGIN_MARKS = re.compile(r"\s{3,}(?:\d{1,2}|\d\s*[+×x]\s*\d(?:\s*=\s*\d{1,2})?)\s*$", re.M)  # "   3", "  2×1=2"
_REFERS_TO_A_NUMBER = re.compile(r"(?:Q(?:uestion)?\.?\s*No\.?|प्रश्न\s*संख्या)\s*\d+", re.I)


def _norm(text: str) -> str:
    return re.sub(r"[^0-9a-z]+", "", unicodedata.normalize("NFKC", text or "").lower())


def english_segments(pdf: Path) -> dict:
    """{question number: normalised English text up to the next English question}, from the PDF's text layer.
    Hindi lines do not match _EN_START (their text layer has no Devanagari), so Hindi blocks only pad a segment.
    Empty for a scanned paper."""
    try:
        text = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True,
                              timeout=120).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    text = _MARGIN_MARKS.sub("", _PAGE_FURNITURE.sub("", text))
    starts = list(_EN_START.finditer(text))
    segments = {}
    for i, m in enumerate(starts):
        chunk = text[m.start():starts[i + 1].start() if i + 1 < len(starts) else len(text)]
        segments.setdefault(int(m.group(1)), {"text": _norm(chunk), "or": bool(re.search(r"^\s*OR\s*$", chunk, re.M)),
                                              "vi": "visually impaired" in chunk.lower()})
    return segments


def _printed_in(q: dict, segment: str) -> bool:
    """The question's English text is in the segment, followed by its options in the same order (a set that
    shuffles the options would make the copied answer letter wrong)."""
    at = segment.find(_norm(q["en"]["text"]))
    if at < 0:
        return False
    for option in q["en"].get("options") or []:
        at = segment.find(_norm(option), at)
        if at < 0:
            return False
    return True


def reuse_from_siblings(pdf: Path, out_dir: Path, code: str) -> dict:
    """{question number in this paper: questions copied from an already-read set of the same exam}.

    A question group (a number with its choices and VI alternative) is copied only if every member's English text
    and options appear in this paper's segment for one number, and that segment has an OR / a VI note exactly when
    the group does. A question that names another question number (a VI note, "the map given for Q. No. 9") is
    never copied: the number may differ in this set. Everything not copied is read by Gemini as usual."""
    segments = english_segments(pdf)
    if len(segments) < 10:
        return {}
    groups = {}
    for f in sorted(out_dir.glob("*.json")):
        if f.name.endswith(".partial.json") or f.stem == code.replace("/", "_"):
            continue
        for q in json.loads(f.read_text()).get("questions", []):
            n = int(re.match(r"\s*(\d+)", q["question_number"]).group(1))
            groups.setdefault((f.stem, n), []).append(q)
    copied = {}
    for (_, n_src), group in groups.items():
        texts = [((q.get("en") or {}).get("text") or "") + " ".join((q.get("en") or {}).get("options") or [])
                 for q in group]
        if any(_REFERS_TO_A_NUMBER.search(t) or len(_norm(t)) < 20 for t in texts):
            continue
        has_or = any("(a)" in q["question_number"] for q in group)
        has_vi = any("VI" in q["question_number"] for q in group)
        for n, seg in segments.items():
            if n in copied or seg["or"] != has_or or seg["vi"] != has_vi:
                continue
            if all(_printed_in(q, seg["text"]) for q in group):
                copied[n] = [dict(q, question_number=re.sub(r"^\s*\d+", str(n), q["question_number"]))
                             for q in group]
                break
    return copied


def number_order(q: dict) -> tuple:
    m = re.match(r"\s*(\d+)(.*)", str(q.get("question_number", "")))
    return (int(m.group(1)), m.group(2)) if m else (999, "")


def number_batches(numbers: list, size: int = 5) -> list:
    """Questions still to read, a few per call."""
    return [numbers[i:i + size] for i in range(0, len(numbers), size)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdfs", nargs="+", type=Path)
    ap.add_argument("--subject", required=True)
    ap.add_argument("--class", dest="class_grade", required=True)
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--exam", default="CBSE")
    ap.add_argument("--force", action="store_true", help="overwrite an existing JSON")
    ap.add_argument("--reuse", action="store_true",
                    help="copy questions already read from a sibling set (matched on the English text layer) and "
                         "send only the rest to Gemini: far fewer calls when the daily quota is small")
    ap.add_argument("--ranges", help="question ranges per call, e.g. 1-8,9-16,17-22,23-26,27-34 (smaller ranges "
                                     "help when Gemini keeps blocking a reply with finishReason RECITATION)")
    args = ap.parse_args()

    subj_key = "mathematics" if args.subject.strip().lower() in ("maths", "math", "mathematics") else args.subject.lower()
    chapters = CHAPTERS.get((subj_key, args.class_grade))
    if not chapters:
        raise SystemExit(f"No chapter list for {args.subject} class {args.class_grade}: add it to CHAPTERS")
    keys = pyq_keys()
    if not keys:
        raise SystemExit("Set PYQ_GEMINI_API_KEYS (or the rotation keys GEMINI_API_KEY_2…) in .env")
    models = [m.strip() for m in os.getenv("CONTEST_IMPORT_MODELS", "gemini-3-flash-preview,gemini-3.8-flash")
              .split(",") if m.strip()]
    out_dir = DATA_DIR / f"{subj_key.replace(' ', '_')}_{args.class_grade}_{args.year}"
    out_dir.mkdir(parents=True, exist_ok=True)
    paper = PAPERS[(subj_key, args.class_grade)]
    body_schema = schema(list(chapters), paper["parts"])
    ranges = ([tuple(int(n) for n in r.split("-")) for r in args.ranges.split(",")] if args.ranges
              else paper["ranges"])
    level = f"Class {args.class_grade}"

    for pdf in args.pdfs:
        code = paper_code(pdf)
        out = out_dir / f"{code.replace('/', '_')}.json"
        if out.exists() and not args.force:
            print(f"{code}: {out.relative_to(ROOT)} exists, skipped (--force to redo)")
            continue
        pdf_b64 = base64.b64encode(pdf.read_bytes()).decode("ascii")
        # finished ranges are kept here, so a failed call (quota, 503) does not redo the ones already read
        partial = out.with_suffix(".partial.json")
        done = json.loads(partial.read_text()) if partial.exists() else {}
        questions, seen = [], set()
        calls = [(first, last, None) for first, last in ranges]
        if args.reuse:
            copied = reuse_from_siblings(pdf, out_dir, code)
            for n in sorted(copied):
                questions.extend(in_range(copied[n], n, n, seen))
            last_number = max(last for _, last in ranges)
            rest = [n for n in range(1, last_number + 1) if n not in copied]
            calls = [(b[0], b[-1], b) for b in number_batches(rest)]
            print(f"{code}: {len(copied)} of {last_number} numbers copied from sibling sets; "
                  f"{len(rest)} left for Gemini in {len(calls)} calls", flush=True)
        for first, last, only in calls:
            label = ",".join(map(str, only)) if only else f"{first}-{last}"
            if label in done:
                questions.extend(in_range(done[label], first, last, seen, set(only or [])))
                print(f"{code} Q{label}: kept from an earlier run")
                continue
            t = time.time()
            text = prompt(first, last, chapters, paper["rules"], level, only)
            reply = call_gemini(pdf_b64, text, body_schema, models, keys, paper.get("max_tokens", 60000))
            got = reply.get("questions") or []
            kept = in_range(got, first, last, seen, set(only or []))
            print(f"{code} Q{label}: {len(kept)} questions in {time.time() - t:.0f}s"
                  + (f" ({len(got) - len(kept)} outside the range dropped)" if len(got) > len(kept) else ""),
                  flush=True)
            questions.extend(kept)
            done[label] = kept
            partial.write_text(json.dumps(done, ensure_ascii=False))
        if args.reuse:  # copied and read questions come in two batches: put them back in paper order
            questions.sort(key=number_order)
        out.write_text(json.dumps({
            "exam": args.exam, "year": args.year, "subject": args.subject, "class_grade": args.class_grade,
            "paper": code, "source_pdf": pdf.name, "questions": questions,
        }, ensure_ascii=False, indent=1))
        partial.unlink()
        print(f"{code}: {len(questions)} questions → {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
