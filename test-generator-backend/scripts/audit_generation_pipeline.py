"""
T1 audit of the test-generation pipeline: prompt -> retrieval -> generation -> validation -> formatting.

Runs the REAL pipeline functions (app/ is not edited) and records every stage:
  * a recording proxy replaces svc._get_gemini_client: every raw reply, finish_reason, usage and prompt is saved;
  * svc._parse_batch is wrapped (monkeypatch) to log JSON-level failures and per-question drop reasons;
  * an LLM judge (gemini-3.5-flash) labels every delivered question: chapter, difficulty, in_syllabus, answer_correct;
  * offline checks (no LLM): _extract_json corpus, section distribution, _split_mixed, retrieval, model list, tokens.

Raw material (prompts, replies, judge replies) stays in %TEMP%/audit-<label>/. Only a summary is written to
scripts/eval_runs/audit-<label>.json. The Gemini key is read from the GEMINI_API_KEY environment variable, else from
%TEMP%/gk.txt, into this process only; it is never printed or written.

Run from test-generator-backend/ (resumable: finished rows / judge batches are skipped):
    python scripts/audit_generation_pipeline.py --label baseline
    python scripts/audit_generation_pipeline.py --label baseline --stage offline
    python scripts/audit_generation_pipeline.py --label baseline --stage live --only sci10_electricity_mcq_easy
    python scripts/audit_generation_pipeline.py --label baseline --stage tables     # markdown for the doc
"""
import argparse
import collections
import contextvars
import difflib
import json
import logging
import os
import random
import re
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
BS = chr(92)


def _load_key():
    if not os.environ.get("GEMINI_API_KEY"):
        p = Path(tempfile.gettempdir()) / "gk.txt"
        if p.exists():
            os.environ["GEMINI_API_KEY"] = p.read_text(encoding="utf-8").strip()


_load_key()
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

import app.services.test_generator_service as svc  # noqa: E402
from app.services import cbse_syllabus, maths_syllabus  # noqa: E402
from app.services.rag_service import retrieve_context, normalize_chapter_key  # noqa: E402
from app.api.v1.endpoints.test_generator import (  # noqa: E402
    FrontendGenerateRequest, FrontendChapterRow, _transform_frontend_to_backend, _transform_backend_to_frontend,
    _is_english_pseudo, _split_mixed,
)

GEN_MODEL = svc.settings.GEMINI_GEN_MODEL
JUDGE_MODEL = os.environ.get("AUDIT_JUDGE_MODEL", "gemini-3.5-flash")
MIN_GAP_S = 5.5          # free tier: space the calls
JUDGE_BATCH = 20
MAX_CALLS_DEFAULT = 40   # hard stop on real generateContent calls (generation + judge, 429 retries not counted)

OUT_DIR = HERE / "eval_runs"

# ── live matrix ────────────────────────────────────────────────────────────────────────────────────────────────────
# rows: (chapter, quantity, marks, difficulty, format); quantity 4 -> ask 5 (1 overshoot) = one call of BATCH_SIZE 5.
PROBES = {
    "ph_logarithm": r"logarithm|\blog\b|\blog\s*[\[(_]|-\s*log|pH\s*=\s*-",
    "completing_square": r"complet\w*\s+the\s+square|perfect\s+square\s+method",
    "ogive": r"ogive|cumulative\s+frequency\s+curve|less\s+than\s+type|more\s+than\s+type",
    "rolle": r"rolle|lagrange|mean\s+value\s+theorem",
}
ROWS = [
    dict(id="sci10_electricity_mcq_easy", subject="Science", cls="Class 10", rows=[("Electricity", 4, 1, "Easy", "mcq")]),
    dict(id="sci10_lifeprocesses_short_hard", subject="Science", cls="Class 10",
         rows=[("Life Processes", 4, 2, "Hard", "short_answer")]),
    dict(id="sci10_acids_ar_medium", subject="Science", cls="Class 10", probe="ph_logarithm",
         rows=[("Acids, Bases and Salts", 4, 1, "Medium", "assertion_reason")]),
    dict(id="mat10_quadratic_mcq_hard", subject="Mathematics", cls="Class 10", probe="completing_square",
         rows=[("Quadratic Equations", 4, 1, "Hard", "mcq")]),
    dict(id="mat10_statistics_short_medium", subject="Mathematics", cls="Class 10", probe="ogive",
         rows=[("Statistics", 4, 2, "Medium", "short_answer")]),
    dict(id="mat12_derivatives_long_hard", subject="Mathematics", cls="Class 12", probe="rolle",
         rows=[("Applications of Derivatives", 4, 5, "Hard", "long_answer")]),
    dict(id="phy12_currentelec_case_medium", subject="Physics", cls="Class 12",
         rows=[("Current Electricity", 4, 4, "Medium", "case_based")]),
    dict(id="chem12_electrochem_mcq_medium", subject="Chemistry", cls="Class 12",
         rows=[("Electrochemistry", 4, 1, "Medium", "mcq")]),
    dict(id="bio12_inheritance_mcq_hard", subject="Biology", cls="Class 12",
         rows=[("Principles of Inheritance and Variation", 4, 1, "Hard", "mcq")]),
    dict(id="hist10_nationalism_long_easy", subject="History", cls="Class 10",
         rows=[("Nationalism in India", 4, 5, "Easy", "long_answer")]),
    dict(id="eco10_moneycredit_mcq_medium", subject="Economics", cls="Class 10",
         rows=[("Money and Credit", 4, 1, "Medium", "mcq")]),
    dict(id="acc12_sharecapital_journal_medium", subject="Accountancy", cls="Class 12",
         rows=[("Accounting for Share Capital", 4, 4, "Medium", "journal_entry")]),
    # English Grammar has no source text by design. Alone it is refused with 404 before any LLM call (see doc); with a
    # real chapter beside it the pseudo-chapter prompt is reached.
    dict(id="eng10_grammar_mcq_medium", subject="English", cls="Class 10",
         rows=[("Grammar", 4, 1, "Medium", "mcq")]),
    dict(id="eng10_grammar_plus_chapter", subject="English", cls="Class 10",
         rows=[("Grammar", 4, 1, "Medium", "mcq"), ("A Letter to God", 2, 1, "Medium", "mcq")]),
    dict(id="sci10_two_chapters_mcq", subject="Science", cls="Class 10",
         rows=[("Light - Reflection and Refraction", 3, 1, "Medium", "mcq"), ("Electricity", 3, 1, "Medium", "mcq")]),
    dict(id="sci10_assignment_mixed", subject="Science", cls="Class 10", doc="assignment",
         rows=[("Electricity", 2, 1, "Medium", "mcq"), ("Electricity", 1, 2, "Medium", "short_answer"),
               ("Electricity", 1, 1, "Medium", "assertion_reason")]),
    dict(id="regen1_sci10_controlcoord_mcq", kind="regen", subject="Science", cls="Class 10",
         rows=[("Control and Coordination", 1, 1, "Medium", "mcq")]),
    dict(id="regen2_mat10_ap_short", kind="regen", subject="Mathematics", cls="Class 10",
         rows=[("Arithmetic Progressions", 1, 2, "Medium", "short_answer")]),
    dict(id="regen3_eco10_development_mcq", kind="regen", subject="Economics", cls="Class 10",
         rows=[("Development", 1, 1, "Medium", "mcq")]),
]
ROW_BY_ID = {r["id"]: r for r in ROWS}

ROW = contextvars.ContextVar("audit_row", default=None)
STAGE = contextvars.ContextVar("audit_stage", default="gen")
TL = threading.local()
CALLS: list = []            # every real generateContent attempt that returned or failed (not 429 retries)
PARSE_EVENTS: list = []
LOGS: list = []
STATE: Path = Path(".")
BUDGET = {"max": MAX_CALLS_DEFAULT, "n429": 0}
PACE = {"lock": threading.Lock(), "last": 0.0}


def jdump(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


def jload(path, default=None):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


# ── recording proxy ──────────────────────────────────────────────────────────────────────────────────────────────────
class BudgetExceeded(Exception):
    pass


def _call_with_timeout(fn, seconds=60):
    """The SDK call has no timeout of its own; a hung request must not stall the audit."""
    box = {}

    def run():
        try:
            box["r"] = fn()
        except BaseException as e:                          # noqa: BLE001
            box["e"] = e

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(seconds)
    if t.is_alive():
        raise TimeoutError(f"no reply within {seconds}s (timeout)")
    if "e" in box:
        raise box["e"]
    return box["r"]


class _RecModels:
    def __init__(self, real):
        self.real = real

    def generate_content(self, model, contents, config=None, **kw):
        with PACE["lock"]:
            if len(CALLS) >= BUDGET["max"]:
                raise BudgetExceeded(f"call budget {BUDGET['max']} reached")
            rec = {"idx": len(CALLS), "row": ROW.get(), "stage": STAGE.get(), "model": model,
                   "prompt": contents if isinstance(contents, str) else str(contents),
                   "n429": 0, "error": None, "raw": None, "finish_reason": None, "usage": {}, "latency_s": None}
            rec["prompt_chars"] = len(rec["prompt"])
            CALLS.append(rec)
            TL.last_call = rec["idx"]
            for attempt in range(1, 6):
                wait = MIN_GAP_S - (time.time() - PACE["last"])
                if wait > 0:
                    time.sleep(wait)
                t0 = time.time()
                try:
                    resp = _call_with_timeout(lambda: self.real.generate_content(model=model, contents=contents, config=config, **kw), 240 if STAGE.get() == "judge" else 60)
                except Exception as e:                      # noqa: BLE001
                    PACE["last"] = time.time()
                    msg = str(e)
                    if ("429" in msg or "RESOURCE_EXHAUSTED" in msg) and "PerDay" not in msg and attempt < 5:
                        rec["n429"] += 1
                        BUDGET["n429"] += 1
                        m = re.search(r"retry in ([\d.]+)s|retryDelay['\"]?: ?['\"]?(\d+)s", msg)
                        hint = float(next(g for g in m.groups() if g)) if m else 0
                        time.sleep(min(70, max(hint + 1, 15 * attempt)))
                        continue
                    rec["error"] = msg[:400]
                    rec["latency_s"] = round(time.time() - t0, 2)
                    with (STATE / "calls.jsonl").open("a", encoding="utf-8") as f:
                        f.write(json.dumps({k: v for k, v in rec.items() if k not in ("prompt", "raw")}, default=str) + chr(10))
                    raise
                PACE["last"] = time.time()
                rec["latency_s"] = round(time.time() - t0, 2)
                try:
                    rec["raw"] = resp.text
                except Exception as e:                      # noqa: BLE001
                    rec["raw"] = None
                    rec["error"] = f"no text: {str(e)[:150]}"
                try:
                    fr = resp.candidates[0].finish_reason
                    rec["finish_reason"] = getattr(fr, "name", str(fr))
                except Exception:                           # noqa: BLE001
                    rec["finish_reason"] = None
                um = getattr(resp, "usage_metadata", None)
                if um is not None:
                    rec["usage"] = {"prompt": getattr(um, "prompt_token_count", None),
                                    "candidates": getattr(um, "candidates_token_count", None),
                                    "thoughts": getattr(um, "thoughts_token_count", None),
                                    "cached": getattr(um, "cached_content_token_count", None),
                                    "total": getattr(um, "total_token_count", None)}
                with (STATE / "calls.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps({k: v for k, v in rec.items() if k not in ("prompt", "raw")}, default=str) + chr(10))
                return resp
            raise RuntimeError("unreachable")


class RecordingClient:
    def __init__(self, real):
        self.real = real
        self.models = _RecModels(real.models)


class _Handler(logging.Handler):
    def emit(self, rec):
        msg = rec.getMessage()
        LOGS.append({"row": ROW.get(), "lvl": rec.levelname, "msg": msg[:500]})
        buf = getattr(TL, "buf", None)
        if buf is not None:
            buf.append(msg)


def install_hooks(real_client):
    proxy = RecordingClient(real_client)
    svc._get_gemini_client = lambda: proxy
    h = _Handler()
    for name in ("app.services.test_generator_service", "app.services.rag_service"):
        lg = logging.getLogger(name)
        lg.addHandler(h)
        lg.setLevel(logging.INFO)
    orig = svc._parse_batch

    def wrapped(raw, chapter, request, section_key=None, context_chunks=None, **kw):
        # context_chunks (the gate's own-chapter passages) and any later keyword go through to the real parser
        ev = {"call_idx": getattr(TL, "last_call", None), "row": ROW.get(), "chapter": chapter.chapter,
              "raw_chars": len(raw or ""), "n_raw": None, "json_ok": True, "json_error": None, "shadow": [],
              "gate_drops": 0,
              "self_chapter_mismatch": 0, "self_difficulty_mismatch": 0, "self_format_mismatch": 0}
        try:
            sh = shadow_parse(raw, chapter, request)
            ev.update(sh)
        except Exception as e:                              # noqa: BLE001
            ev["shadow_error"] = str(e)[:200]
        TL.buf = []
        try:
            res = orig(raw, chapter, request, section_key, context_chunks=context_chunks, **kw)
            ev["gate_drops"] = svc._gate_rejected_last()     # questions the gate dropped in this reply
        finally:
            ev["logs"] = list(TL.buf)
            TL.buf = None
        ev["n_kept_after_quality"] = len(res)
        ev["quality_rejects"] = [m.split("Quality reject:", 1)[1].strip() for m in ev["logs"] if "Quality reject:" in m]
        ev["truncated_flag"] = any("JSON truncated" in m for m in ev["logs"])
        ev["recovered_msg"] = next((m for m in ev["logs"] if "Recovered" in m), None)
        PARSE_EVENTS.append(ev)
        return res

    svc._parse_batch = wrapped
    return proxy


def shadow_parse(raw, chapter, request):
    """Re-runs the pre-quality checks of _parse_batch (same order) and names the first failing rule per question.
    It reads the same raw reply; it changes nothing."""
    out = {"n_raw": 0, "json_ok": True, "json_error": None, "shadow": []}
    try:
        data = svc._extract_json(raw)
    except Exception as e:                                  # noqa: BLE001
        out.update(json_ok=False, json_error=str(e)[:120])
        return out
    qs = data.get("questions", []) if isinstance(data, dict) else data if isinstance(data, list) else []
    if not isinstance(qs, list):
        qs = []
    out["n_raw"] = len(qs)
    diff_val = chapter.difficulty.value if hasattr(chapter.difficulty, "value") else str(chapter.difficulty)
    req_fmt = chapter.format.value if hasattr(chapter.format, "value") else str(chapter.format)
    is_stats = svc._is_statistics_question(chapter.chapter, getattr(chapter, "topic", None))
    eng = (request.subject or "").lower() == "english"
    ew = eng and "writing" in chapter.chapter.lower()
    eg = eng and "grammar" in chapter.chapter.lower()
    seen = set()
    for q in qs:
        if not isinstance(q, dict):
            out["shadow"].append("not_an_object")
            continue
        if normalize_chapter_key(q.get("chapter") or "") != normalize_chapter_key(chapter.chapter):
            out["self_chapter_mismatch"] = out.get("self_chapter_mismatch", 0) + 1
        if str(q.get("difficulty") or "").lower() != diff_val:
            out["self_difficulty_mismatch"] = out.get("self_difficulty_mismatch", 0) + 1
        if str(q.get("format") or "").lower() != req_fmt:
            out["self_format_mismatch"] = out.get("self_format_mismatch", 0) + 1
        text = svc._clean_gemini_text((q.get("text") or "").strip())
        if not text or len(text) < 15:
            out["shadow"].append("text_missing_or_short")
            continue
        norm = re.sub(r"[^a-z0-9]", "", text.lower())
        if norm in seen:
            out["shadow"].append("duplicate_text_in_reply")
            continue
        seen.add(norm)
        fmt = q.get("format", "mcq")
        if fmt not in svc.VALID_FORMATS:
            fmt = str(fmt).lower().replace("questionformat.", "").replace(" ", "_").replace(".", "_")
            if fmt not in svc.VALID_FORMATS:
                fmt = "mcq"
        options = q.get("options")
        correct = svc._clean_gemini_text((q.get("correct_answer") or "").strip())
        explanation = svc._clean_gemini_text((q.get("explanation") or "").strip())
        oos = svc._maths_out_of_syllabus_reason({"text": text, "correct_answer": correct, "explanation": explanation},
                                                request.subject, request.class_grade)
        if oos:
            out["shadow"].append("out_of_syllabus_regex")
            continue
        min_expl = 5 if (ew or eg) else 10
        if not explanation or len(explanation) < min_expl:
            out["shadow"].append("explanation_missing_or_short")
            continue
        if isinstance(options, list):
            options = [svc._clean_gemini_text(o) for o in options]
        issue = svc._quality_issue(fmt, options, correct, explanation)
        if issue:
            out["shadow"].append("quality_issue:" + issue[:60])
            continue
        table = None
        rt = q.get("answer_table")
        if rt and isinstance(rt, dict) and rt.get("headers") and rt.get("rows") and rt.get("type"):
            try:
                n = len(rt["headers"])
                rows = [[str(c) for c in (r + [""] * n)[:n]] for r in rt["rows"] if isinstance(r, list)]
                tot = rt.get("total_row")
                tot = ([str(c) for c in tot] + [""] * n)[:n] if isinstance(tot, list) and tot else None
                table = svc.AnswerTable(type=rt["type"], headers=[str(h) for h in rt["headers"]], rows=rows, total_row=tot)
            except Exception:                               # noqa: BLE001
                table = None
        ti = svc._answer_table_issue(table)
        if ti:
            out["shadow"].append("answer_table_issue")
            continue
        qt = svc._parse_question_table(q.get("question_table"))
        if is_stats:
            if qt is None and (svc._has_inline_data_leak(text) or svc._references_table(text)):
                rec = svc._extract_inline_data(text)
                if not rec:
                    out["shadow"].append("table_missing")
                    continue
        elif not ew and not eg and svc._references_table(text) and not svc._has_inline_table(text) and qt is None:
            out["shadow"].append("table_referenced_but_missing")
            continue
        if fmt == "assertion_reason":
            if not options or len(options) != 4:
                options = svc.ASSERTION_REASON_OPTIONS.copy()
            if not svc._match_ar_answer(correct, options):
                out["shadow"].append("ar_answer_unmatched")
                continue
        elif fmt in ("short_answer", "long_answer"):
            if not correct or len(correct) < (3 if (ew or eg) else 10):
                out["shadow"].append("correct_answer_too_short")
                continue
        elif fmt in svc.ACCOUNTANCY_TABLE_FORMATS:
            if not table and (not correct or len(correct) < 10):
                out["shadow"].append("correct_answer_too_short")
                continue
        elif fmt == "case_based":
            if not correct or len(correct) < 15:
                out["shadow"].append("correct_answer_too_short")
                continue
        elif fmt == "mcq":
            if not isinstance(options, list) or len(options) != 4:
                out["shadow"].append("mcq_options_not_4")
                continue
            if correct not in options and not [o for o in options if len(correct) >= 2 and o[:2].upper() == correct[:2].upper()]:
                out["shadow"].append("mcq_answer_not_in_options")
                continue
        out["shadow"].append("passed_parse")
    return out


# ── helpers: requests, retrieval, syllabus ───────────────────────────────────────────────────────────────────────────
def build_request(spec):
    rows = [FrontendChapterRow(topic=t, quantity=q, marks=m, difficulty=d, format=f) for (t, q, m, d, f) in spec["rows"]]
    req = FrontendGenerateRequest(examTitle="audit", board="CBSE", classGrade=spec["cls"], subject=spec["subject"],
                                  simpleData=rows, cbsePattern=False, documentType=spec.get("doc", "test"))
    return req, _transform_frontend_to_backend(req)


def retrieve(br, seed):
    real = [c.chapter for c in br.chapters if not _is_english_pseudo(br.subject, c.chapter)]
    topics = [c.topic for c in br.chapters if c.topic] or real
    if not real:
        return [], []
    warns: list = []
    if maths_syllabus.is_synced_maths_class(br.subject, br.class_grade):
        return retrieve_context(real, topics, br.subject, br.class_grade, seed=seed, include_formative=False,
                                warnings_out=warns), warns
    return retrieve_context(real, topics, br.subject, br.class_grade, seed=seed), warns


def _is_of(chunk, wanted):
    """Same rule as rag_service.chunks_for_chapter: the chunk's chapter name equals the requested one after
    normalisation, or retrieve_context tagged it (request_chapters) as the stored name of that request."""
    key = normalize_chapter_key(wanted)
    return svc._ch_match(chunk.get("chapter"), wanted) or key in {normalize_chapter_key(x) for x in chunk.get("request_chapters") or ()}


def retrieval_stats(br, chunks, regen=False):
    wanted = list(dict.fromkeys(c.chapter for c in br.chapters))
    st = {"chunks_total": len(chunks), "sources": dict(collections.Counter(c.get("source") or "ncert" for c in chunks)),
          "chars_total": sum(len(c.get("content") or "") for c in chunks),
          "stray_vs_request_set": sum(1 for c in chunks if not any(_is_of(c, w) for w in wanted)),
          "stray_by_name_only": sum(1 for c in chunks if not any(svc._ch_match(c.get("chapter"), w) for w in wanted)),
          "per_chapter": {}}
    for w in wanted:
        entry = {"chunks_in_pool_for_other_chapters": sum(1 for c in chunks if not _is_of(c, w))}
        row = next(c for c in br.chapters if c.chapter == w)
        try:
            own = svc._own_chapter_chunks(row, br, chunks)
            entry.update(own_chunks=len(own), wrong_after_own=sum(1 for c in own if not _is_of(c, w)),
                         own_with_syllabus_source=sum(1 for c in own if c.get("source") == "cbse_syllabus"),
                         own_ncert=sum(1 for c in own if c.get("source") != "cbse_syllabus"))
            shown = own[:svc.settings.MAX_CONTEXT_CHUNKS]
            if regen:
                shown = own[:svc.REGEN_CONTEXT_CHUNKS]
            pieces = svc.build_context_pieces(shown)
            entry.update(shown_in_prompt=len(shown), pieces=len(pieces), context_chars=sum(len(p) for p in pieces),
                         syllabus_chunk_shown=any(c.get("source") == "cbse_syllabus" for c in shown),
                         avg_source_chunk_chars=round(sum(len(c.get("content") or "") for c in own) / max(1, len(own))))
        except Exception as e:                              # noqa: BLE001
            entry["own_error"] = f"{type(e).__name__}: {str(e)[:160]}"
        st["per_chapter"][w] = entry
    return st


def stage_retrieval_recheck():
    """No LLM: re-runs retrieval with the same seeds for every saved row and rewrites its retrieval stats with the
    tag-aware wrong-chapter rule (the first run counted a renamed chapter, e.g. APPLICATION OF DERIVATIVES, as foreign)."""
    for spec in ROWS:
        path = STATE / "rows" / f"{spec['id']}.json"
        r = jload(path)
        if not r:
            continue
        req, br = build_request(spec)
        chunks, warns = retrieve(br, f"audit-{spec['id']}")
        if spec.get("kind") == "regen":
            chunks = list(chunks)
            random.Random(spec["id"]).shuffle(chunks)
        old_total = (r.get("retrieval") or {}).get("chunks_total")
        r["retrieval"] = dict(retrieval_stats(br, chunks, regen=spec.get("kind") == "regen"), warnings=warns[:5],
                              rechecked=True, first_run_chunks_total=old_total)
        jdump(path, r)
        print(f"  {spec['id']}: {len(chunks)} chunks (first run {old_total}), stray {r['retrieval']['stray_vs_request_set']}", flush=True)


def split_prompt(p):
    m1 = p.find("THIS REQUEST")
    if m1 >= 0:
        m1 = p.rfind(chr(10), 0, m1) + 1
    m2 = p.find("NCERT Reference:")
    m3 = p.rfind("Generate EXACTLY")
    if m3 < 0:
        m3 = p.rfind("Return ONLY valid JSON")
    marks = sorted((pos, name) for pos, name in ((m1, "request"), (m2, "context"), (m3, "tail")) if pos >= 0)
    segs = {"fixed": "", "request": "", "context": "", "tail": ""}
    first = marks[0][0] if marks else len(p)
    segs["fixed" if m1 >= 0 else "request"] = p[:first]
    for i, (pos, name) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else len(p)
        segs[name] += p[pos:end]
    return segs


def count_tokens(real_client, text):
    if not text:
        return 0
    for attempt in range(3):
        try:
            r = real_client.models.count_tokens(model=GEN_MODEL, contents=text)
            return int(r.total_tokens)
        except Exception as e:                              # noqa: BLE001
            if attempt == 2:
                return None
            time.sleep(2 * (attempt + 1))


def family_of(subject):
    return svc._subject_family(subject)


def chapter_list(subject, cls):
    num = re.sub(r"\D", "", cls)
    if maths_syllabus.is_synced_maths_class(subject, num):
        return [c["name"] for c in maths_syllabus.get_class_chapters(num)]
    sy = cbse_syllabus.get(num, subject)
    names = [c["name"] for c in cbse_syllabus.chapters(sy)] if sy else []
    if (subject or "").lower() == "english":
        names += ["Grammar (no NCERT chapter)", "Writing Skills (no NCERT chapter)"]
    return names


def syllabus_note(subject, cls, chapter):
    num = re.sub(r"\D", "", cls)
    if maths_syllabus.is_synced_maths_class(subject, num):
        info = maths_syllabus.get_prompt_syllabus_constraints(num, chapter, course=None, selected_subtopic=None,
                                                              include_formative=False, include_out_of_syllabus=False)
        if not info:
            return ""
        txt = "Allowed: " + "; ".join(info.get("allowed_subtopics") or [])
        if info.get("excluded_subtopics"):
            txt += ". EXCLUDED (deleted / not assessed): " + "; ".join(info["excluded_subtopics"])
        return txt[:900]
    sy = cbse_syllabus.get(num, subject)
    return (cbse_syllabus.chapter_reference(sy, chapter) or "") if sy else ""


def match_chapter(label, options):
    if not label:
        return None
    key = normalize_chapter_key(label)
    keys = {normalize_chapter_key(o): o for o in options}
    if key in keys:
        return keys[key]
    close = difflib.get_close_matches(key, list(keys), n=1, cutoff=0.8)
    return keys[close[0]] if close else None


# ── stage: offline ───────────────────────────────────────────────────────────────────────────────────────────────────
def _qdict(i, text, **kw):
    d = {"text": text, "format": "mcq", "options": ["A) 2", "B) 3", "C) 4", "D) 5"], "correct_answer": "B) 3",
         "explanation": "Because the working in the chapter gives 3 as the value.", "marks": 1, "difficulty": "medium",
         "bloom_level": "apply", "chapter": "Electricity", "topic": f"topic {i}"}
    d.update(kw)
    return d


def extract_json_corpus():
    """Malformed replies fed to svc._extract_json. A reply counts as intact when every question text comes back
    byte-for-byte as the model meant it (LaTeX backslashes kept, no control characters)."""
    q1 = _qdict(1, "Solve $x^2 - 5x + 6 = 0$ and state both roots of the equation.")
    q2 = _qdict(2, "Evaluate $" + BS + "frac{a}{b} + " + BS + "sqrt{2}$ when a = 4 and b = 2 in the given circuit.")
    q3 = _qdict(3, "If $" + BS + "theta = 30^" + BS + "circ$ and $" + BS + "beta = 60^" + BS + "circ$ then find $" + BS +
                "tan(" + BS + "theta + " + BS + "beta)$ for the figure.")
    q4 = _qdict(4, "Which of the following is a vector: speed, mass, force or time?")
    good = {"questions": [q1, q2, q3, q4]}
    intended = [q["text"] for q in good["questions"]]
    base = json.dumps(good, ensure_ascii=False)
    single = base.replace(BS + BS, BS)                       # one backslash before every LaTeX command
    outside = json.dumps({"questions": [
        _qdict(1, "The value of " + BS + "frac{1}{2} plus " + BS + "theta is asked in this plain sentence."),
        _qdict(2, "Use " + BS + "times and " + BS + "neq signs: 3 " + BS + "times 4 " + BS + "neq 11 holds in this problem."),
        _qdict(3, "Find " + BS + "sqrt{16} and " + BS + "alpha + " + BS + "beta for roots of the quadratic equation.")]},
        ensure_ascii=False).replace(BS + BS, BS)
    outside_intended = [BS + "frac{1}{2}", BS + "times", BS + "sqrt{16}"]
    cases = []

    def add(name, raw, expect_n, texts=None, note=""):
        cases.append({"name": name, "raw": raw, "expect_n": expect_n, "texts": texts if texts is not None else intended,
                      "note": note})

    add("clean_control", base, 4)
    add("single_backslash_inside_dollar", single, 4, note="frac/theta/beta/tan/circ/sqrt, valid JSON escapes decode to control chars")
    add("single_backslash_outside_dollar_mixed", outside, 3, texts=None,
        note="no $; one reply holds invalid escapes (sqrt, alpha) so the whole reply goes through the LaTeX fixer")
    valid_only = json.dumps({"questions": [
        _qdict(1, "The value of " + BS + "frac{1}{2} plus " + BS + "theta is asked in this plain sentence."),
        _qdict(2, "Use " + BS + "times and " + BS + "neq signs: 3 " + BS + "times 4 " + BS + "neq 11 holds in this problem."),
        _qdict(3, "Find " + BS + "beta and " + BS + "right arrows for roots of the quadratic equation.")]},
        ensure_ascii=False).replace(BS + BS, BS)
    add("single_backslash_outside_dollar_valid_json_escapes_only", valid_only, 3, texts=None,
        note="no $; only frac/theta/times/neq/beta/right: every escape is valid JSON, so json.loads decodes them to control characters")
    add("code_fence", "```json" + chr(10) + base + chr(10) + "```", 4)
    add("fence_plus_prose", "Here are the questions:" + chr(10) + "```json" + chr(10) + base + chr(10) + "```" + chr(10) + "Hope this helps.", 4)
    add("trailing_commas", base.replace("}]}", "},]}").replace('"hard"', '"hard"').replace('"apply"}', '"apply",}'), 4)
    cut3 = base[: base.index("If $") + 30]
    add("truncated_inside_question_3", cut3, 2, note="reply cut in the middle of question 3 (max tokens)")
    cut_after2 = '{"questions": [' + json.dumps(q1, ensure_ascii=False) + ", " + json.dumps(q2, ensure_ascii=False) + ","
    add("truncated_after_question_2", cut_after2, 2, note="cut right after question 2's closing brace")
    cut_opts = base[: base.index('"options"', base.index("Evaluate")) + 25]
    add("truncated_inside_options_of_q2", cut_opts, 1)
    add("truncated_only_closing_brackets_missing", base[:-2], 4, note="all 4 questions complete, final ]} missing")
    add("prose_before_and_after", "Sure!" + chr(10) + base + chr(10) + "Let me know.", 4)
    mod_nl = [intended[0].replace("Solve $", "Solve" + chr(10) + "$", 1)] + intended[1:]
    add("raw_newline_in_string", base.replace("Solve $", "Solve" + chr(10) + "$", 1), 4, texts=mod_nl)
    mod_q = [intended[0].replace("state both roots", 'state "both" roots')] + intended[1:]
    add("unescaped_inner_quotes", base.replace("state both roots", 'state "both" roots'), 4, texts=mod_q)
    add("single_quoted_json", base.replace('"', "'"), 4)
    add("root_is_list", json.dumps(good["questions"], ensure_ascii=False), 4)
    add("bom_and_zero_width", chr(0xFEFF) + chr(0x200B) + base, 4)
    add("empty_questions", '{"questions": []}', 0)
    add("html_error_page", "<html><body>503 Service Unavailable</body></html>", 0)
    mod_t = [intended[0].replace("Solve $", "Solve" + chr(9) + "$", 1)] + intended[1:]
    add("tab_char_inside_string", base.replace("Solve $", "Solve" + chr(9) + "$", 1), 4, texts=mod_t)
    add("unicode_escape_and_backslash_u", base.replace("Solve", BS + "u0053olve"), 4)
    results = []
    ctrl = "".join(chr(c) for c in range(32) if c not in (10,))
    for c in cases:
        r = {"name": c["name"], "expect_n": c["expect_n"], "note": c["note"]}
        try:
            data = svc._extract_json(c["raw"])
            qs = data.get("questions", []) if isinstance(data, dict) else data
            r.update(parsed=True, n=len(qs) if isinstance(qs, list) else -1)
            texts = [str(q.get("text", "")) for q in qs if isinstance(q, dict)]
            r["control_chars_in_text"] = sum(1 for t in texts if any(ch in ctrl for ch in t))
            if c["name"].startswith("single_backslash_outside_dollar"):
                want = outside_intended if c["name"].endswith("mixed") else [BS + "frac{1}{2}", BS + "times", BS + "beta"]
                r["intact"] = sum(1 for t, w in zip(texts, want) if w in t)
            else:
                r["intact"] = sum(1 for t, w in zip(texts, c["texts"]) if t == w)
            r["ok"] = (r["n"] == c["expect_n"]) and (r["intact"] == min(r["n"], len(c["texts"])) or c["expect_n"] == 0)
        except Exception as e:                              # noqa: BLE001
            r.update(parsed=False, n=0, error=f"{type(e).__name__}: {str(e)[:80]}", intact=0, control_chars_in_text=0,
                     ok=(c["expect_n"] == 0))
        # what the batch parser does with it (kept questions after the whole parse)
        results.append(r)
    return results


def distribution_checks():
    out = {"sections": {k: v["count"] for k, v in svc.CBSE_SECTIONS.items()}, "by_chapters": {}}
    for n in range(1, 7):
        chs = [types.SimpleNamespace(chapter=f"Ch{i + 1}") for i in range(n)]
        d = svc._distribute_chapters_to_sections(chs)
        per_ch = collections.Counter()
        per_ch_secs = collections.defaultdict(list)
        sums_ok = True
        for sec, lst in d.items():
            if sum(x["count"] for x in lst) != svc.CBSE_SECTIONS[sec]["count"]:
                sums_ok = False
            for x in lst:
                per_ch[x["chapter"]] += x["count"]
                per_ch_secs[x["chapter"]].append(sec)
        counts = [per_ch.get(f"Ch{i + 1}", 0) for i in range(n)]
        out["by_chapters"][str(n)] = {"section_sums_exact": sums_ok, "per_chapter_total": counts,
                                      "spread_max_minus_min": max(counts) - min(counts),
                                      "chapters_missing_a_section": sum(1 for i in range(n)
                                                                        if len(per_ch_secs[f"Ch{i + 1}"]) < len(svc.CBSE_SECTIONS)),
                                      "total": sum(counts)}
    rng = random.Random(11)
    bad, tried = [], 0
    for total in list(range(0, 31)) + [47, 100]:
        for _ in range(40):
            n = rng.randint(0, 6)
            w = [rng.choice([0, 0, 1, 2, 3, 5, 7]) for _ in range(n)]
            tried += 1
            r = svc._largest_remainder(total, w)
            if len(r) != n or (n and total > 0 and sum(r) != total) or any(x < 0 for x in r):
                bad.append({"total": total, "weights": w, "got": r})
    neg = svc._largest_remainder(5, [-1, 2, 3])
    out["largest_remainder"] = {"cases": tried, "violations": len(bad), "examples": bad[:5], "negative_weight_example": neg,
                                "all_zero_weights_total_7_n_3": svc._largest_remainder(7, [0, 0, 0])}
    sm = {}
    bad_sm = []
    for q in list(range(1, 21)) + [25, 30, 40, 50]:
        parts = _split_mixed(q)
        sm[str(q)] = parts
        if sum(c for _, c in parts) != q:
            bad_sm.append(q)
    out["split_mixed"] = {"by_quantity": sm, "quantities_not_summing": bad_sm,
                          "no_hard_for_quantity_below": min((q for q in range(1, 51) if any(d == "hard" for d, _ in _split_mixed(q))), default=None),
                          "single_difficulty_for": [q for q in range(1, 21) if len(_split_mixed(q)) == 1]}
    return out


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0
        self.models = self

    def generate_content(self, model, contents, config=None, **kw):
        self.calls += 1
        txt = self.replies[min(self.calls - 1, len(self.replies) - 1)]
        return types.SimpleNamespace(text=txt, usage_metadata=None, candidates=[])


def _mcq(i, chapter="Electricity", diff="medium", **kw):
    kw.setdefault("text", f"Question number {i}: which statement about current in a series circuit is correct?")
    kw.setdefault("difficulty", diff)
    text = kw.pop("text")
    return _qdict(i, text, chapter=chapter, **kw)


def offline_simulations(chunks_cache):
    """Canned replies through the real _generate_mixed_for_chapter / _generate_for_chapter / _parse_batch: no LLM."""
    sims = {}
    saved = svc._get_gemini_client
    spec = ROW_BY_ID["sci10_assignment_mixed"]
    req, br = build_request(spec)
    chunks = chunks_cache.get("sci10_electricity") or retrieve(br, "audit-sim")[0]
    chunks_cache["sci10_electricity"] = chunks

    def run(spec_, replies):
        rq, b = build_request(spec_)
        fake = FakeClient(replies)
        svc._get_gemini_client = lambda: fake
        try:
            with svc.paper_usage():
                res = svc.generate_questions(b, chunks, cbse_pattern=False)
        finally:
            svc._get_gemini_client = saved
        fm = collections.Counter(q.format.value for q in res)
        return {"delivered": len(res), "asked": sum(c.quantity for c in b.chapters), "formats": dict(fm), "calls": fake.calls}

    all_mcq = json.dumps({"questions": [_mcq(i) for i in range(1, 6)]})
    sims["mixed_asks_mcq2_short1_ar1__model_returns_5_mcq"] = run(spec, [all_mcq])
    spec2 = dict(spec, id="sim2", rows=[("Electricity", 2, 1, "Medium", "mcq"), ("Electricity", 2, 2, "Medium", "short_answer")])
    sims["mixed_asks_mcq2_short2__model_returns_5_mcq"] = run(spec2, [all_mcq])
    single_short = dict(id="sim3", subject="Science", cls="Class 10", rows=[("Electricity", 4, 2, "Medium", "short_answer")])
    sims["single_row_short_answer__model_returns_5_mcq"] = run(single_short, [all_mcq])
    hard_row = dict(id="sim4", subject="Science", cls="Class 10", rows=[("Electricity", 4, 1, "Hard", "mcq")])
    mixed_labels = json.dumps({"questions": [_mcq(i, chapter="Magnetic Effects of Electric Current", diff="easy") for i in range(1, 6)]})
    sims["hard_mcq_row__model_labels_easy_and_other_chapter"] = run(hard_row, [mixed_labels])
    empty = json.dumps({"questions": []})
    # gate probes through _parse_batch itself
    ch = br.chapters[0]
    probes = {}

    def parse_one(q, subject_req=None, chapter=None):
        c = chapter or ch
        rq = subject_req or br
        return len(svc._parse_batch(json.dumps({"questions": [q]}), c, rq))

    probes["baseline_valid_mcq"] = parse_one(_mcq(1))
    probes["bare_letter_answer_B"] = parse_one(_mcq(2, correct_answer="B"))
    probes["answer_text_without_letter"] = parse_one(_mcq(3, correct_answer="3"))
    probes["key_B_but_explanation_says_option_C"] = parse_one(_mcq(4, explanation="The correct answer is C because the working gives 4."))
    probes["key_text_contradicts_explanation_no_letter"] = parse_one(_mcq(5, explanation="Working gives 4 volts so the value is 4 and not 3."))
    probes["model_chapter_field_wrong"] = parse_one(_mcq(6, chapter="Magnetism"))
    probes["model_difficulty_field_wrong"] = parse_one(_mcq(7, difficulty="hard"))
    probes["format_field_short_answer_on_mcq_row"] = parse_one(_mcq(8, format="short_answer", options=None,
                                                                    correct_answer="3 volts using Ohm's law step by step"))
    probes["five_options"] = parse_one(_mcq(9, options=["A) 2", "B) 3", "C) 4", "D) 5", "E) 6"]))
    probes["duplicate_options"] = parse_one(_mcq(10, options=["A) 2", "B) 2", "C) 4", "D) 5"], correct_answer="A) 2"))
    probes["all_of_the_above_option"] = parse_one(_mcq(11, options=["A) 2 ohm", "B) 3 ohm", "C) 4 ohm", "D) All of the above"], correct_answer="D) All of the above"))
    probes["explanation_8_chars"] = parse_one(_mcq(12, explanation="Because."))
    probes["stem_12_chars"] = parse_one(_mcq(13, text="Find current?"))
    probes["trivia_stem_medium"] = parse_one(_mcq(14, text="Who discovered the law of electric current and in which year was it?"))
    probes["control_char_form_feed_in_text"] = parse_one(_mcq(15, text="Evaluate the " + chr(12) + "rac of the two currents flowing in the wire."))
    probes["reasoning_leak_in_explanation"] = parse_one(_mcq(16, explanation="Wait, check calculation again. The answer is B."))
    probes["latex_dollar_in_science_text"] = parse_one(_mcq(17, text="Find $" + BS + "frac{V}{R}$ for a 6 V battery and a 2 ohm resistor."))
    probes["options_not_distinct_in_meaning_but_distinct_text"] = parse_one(_mcq(18, options=["A) 3 A", "B) 3.0 A", "C) 4 A", "D) 5 A"]))
    mq = svc._parse_batch  # keep reference
    sims["gate_probes_kept_1_dropped_0"] = probes
    # maths syllabus regexes
    mreq, mbr = build_request(ROW_BY_ID["mat10_quadratic_mcq_hard"])
    mch = mbr.chapters[0]
    mp = {}
    for name, txt in [("completing_the_square", "Solve the equation x squared minus 6x plus 4 equals 0 by completing the square method."),
                      ("derivative_word", "Find the derivative of x squared with respect to x for the quadratic."),
                      ("euclid_division", "Use Euclid's division lemma to relate these two numbers in the quadratic setting."),
                      ("ogive_word", "Draw an ogive for the quadratic data given in the table below.")]:
        mp[name] = parse_one(_mcq(30, text=txt, chapter="Quadratic Equations"), mbr, mch)
    sims["maths10_regex_gate_kept_1_dropped_0"] = mp
    svc._get_gemini_client = saved
    return sims


def rest_inventory(spec_list):
    """Read-only Supabase REST: chunk counts per chapter name for each class+subject used, and which syllabus chapters
    have no stored text."""
    import requests
    base = os.environ["SUPABASE_URL"].rstrip("/") + "/rest/v1"
    key = os.environ["SUPABASE_SERVICE_KEY"]
    hdr = {"apikey": key, "Authorization": f"Bearer {key}"}
    out = {}
    seen = set()
    for spec in spec_list:
        subj, cls = spec["subject"], re.sub(r"\D", "", spec["cls"])
        if (subj, cls) in seen:
            continue
        seen.add((subj, cls))
        counts = collections.Counter()
        offset = 0
        try:
            while offset < 8000:
                r = requests.get(f"{base}/ncert_chunks", headers=dict(hdr, Range=f"{offset}-{offset + 999}"),
                                 params={"select": "chapter", "class_grade": f"eq.{cls}", "subject": f"ilike.{subj}",
                                         "order": "id.asc"}, timeout=60)
                r.raise_for_status()
                page = r.json()
                counts.update(x["chapter"] for x in page if x.get("chapter"))
                if len(page) < 1000:
                    break
                offset += 1000
        except Exception as e:                              # noqa: BLE001
            out[f"{subj} {cls}"] = {"error": str(e)[:150]}
            continue
        stored = {normalize_chapter_key(k).replace("colour", "color"): n for k, n in counts.items()}
        sy = cbse_syllabus.get(cls, subj)
        missing = []
        if sy:
            for ch in cbse_syllabus.chapters(sy):
                names = cbse_syllabus.stored_names(sy, ch["name"])
                if not any(normalize_chapter_key(n).replace("colour", "color") in stored for n in names):
                    missing.append(ch["name"])
        out[f"{subj} {cls}"] = {"stored_chapters": len(counts), "chunks": sum(counts.values()),
                                "syllabus_chapters_without_text": missing,
                                "smallest_chapters": sorted(counts.items(), key=lambda kv: kv[1])[:3]}
    return out


def models_check(real):
    """models.list is not implemented in google-genai 0.8.0 (501), so the REST endpoint is read directly (free)."""
    import requests
    names, token = [], None
    try:
        for _ in range(10):
            params = {"pageSize": 1000}
            if token:
                params["pageToken"] = token
            r = requests.get("https://generativelanguage.googleapis.com/v1beta/models", params=params,
                             headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]}, timeout=60)
            r.raise_for_status()
            d = r.json()
            names += [(m.get("name") or "").replace("models/", "") for m in d.get("models", [])]
            token = d.get("nextPageToken")
            if not token:
                break
    except Exception as e:                                  # noqa: BLE001
        return {"error": str(e)[:200]}
    s = svc.settings
    want = {"GEMINI_GEN_MODEL": s.GEMINI_GEN_MODEL, "GEMINI_FALLBACK_MODEL": s.GEMINI_FALLBACK_MODEL,
            "GEMINI_VAL_MODEL": s.GEMINI_VAL_MODEL, "CHECKER_GEMINI_MODEL": s.CHECKER_GEMINI_MODEL,
            "judge_model": JUDGE_MODEL}
    return {"listed": len(names), "config": {k: {"name": v, "exists": v in names} for k, v in want.items()},
            "generation_family": sorted(n for n in names if n.startswith("gemini-3"))[:40]}


def stage_offline(real, only_models=False):
    path = STATE / "offline.json"
    res = jload(path, {})
    for name, fn in (("extract_json", extract_json_corpus), ("distribution", distribution_checks)):
        if name not in res:
            res[name] = fn()
    if "models" not in res:
        res["models"] = models_check(real)
    if "simulations" not in res:
        res["simulations"] = offline_simulations({})
    if "db_inventory" not in res:
        res["db_inventory"] = rest_inventory(ROWS)
    res["settings"] = {k: getattr(svc.settings, k) for k in (
        "GEMINI_GEN_MODEL", "GEMINI_FALLBACK_MODEL", "BATCH_SIZE", "OVERSHOOT_PER_CHAPTER", "MAX_OUTPUT_TOKENS",
        "MAX_CONTEXT_CHUNKS", "GENERATION_TEMPERATURE", "GEMINI_THINKING_BUDGET", "CHUNK_CHAR_BUDGET", "LLM_PROVIDER")}
    res["settings"].update(MAX_RETRIES=svc.MAX_RETRIES, PAID_EXTRA_BUDGET=svc.PAID_EXTRA_BUDGET,
                           REGEN_CONTEXT_CHUNKS=svc.REGEN_CONTEXT_CHUNKS, top_p=0.92)
    jdump(path, res)
    return res


# ── stage: live ──────────────────────────────────────────────────────────────────────────────────────────────────────
def hygiene(q, subject):
    flags = []
    blob = " ".join([q.get("text") or "", q.get("correct_answer") or "", q.get("explanation") or ""] +
                    [str(o) for o in (q.get("options") or [])])
    if any(ord(c) < 32 and c != chr(10) for c in blob):
        flags.append("control_char")
    if family_of(subject) != "maths" and re.search(re.escape(BS) + r"[a-zA-Z]{2,}", blob):
        flags.append("latex_command_left")
    if "$" in blob and family_of(subject) != "maths":
        flags.append("dollar_in_non_maths")
    if re.search(r"all of the above|none of (the|these) above|both a and b|none of the above", blob, re.I) and (q.get("format") == "mcq"):
        flags.append("all_none_of_the_above")
    return flags


def run_row(spec, real, force=False):
    rid = spec["id"]
    path = STATE / "rows" / f"{rid}.json"
    if path.exists() and not force:
        print(f"  [skip] {rid} (done)", flush=True)
        return jload(path)
    print(f"\n=== {rid} ===", flush=True)
    c0, p0, l0 = len(CALLS), len(PARSE_EVENTS), len(LOGS)
    res = {"id": rid, "kind": spec.get("kind", "custom"), "subject": spec["subject"], "class": spec["cls"],
           "doc": spec.get("doc", "test"), "probe": spec.get("probe")}
    tok = ROW.set(rid)
    t0 = time.time()
    try:
        req, br = build_request(spec)
        res["asked"] = [{"chapter": c.chapter, "format": c.format.value, "difficulty": c.difficulty.value,
                         "quantity": c.quantity, "marks": c.marks_per_question, "topic": c.topic} for c in br.chapters]
        res["asked_total"] = sum(c.quantity for c in br.chapters)
        t1 = time.time()
        chunks, warns = retrieve(br, f"audit-{rid}")
        if spec.get("kind") == "regen":
            chunks = list(chunks)
            random.Random(rid).shuffle(chunks)
        res["retrieval"] = retrieval_stats(br, chunks)
        res["retrieval"]["secs"] = round(time.time() - t1, 2)
        res["retrieval"]["warnings"] = warns[:5]
        out, err = None, None
        try:
            with svc.paper_usage() as stats:
                if spec.get("kind") == "regen":
                    prev = "Which of the following statements about the chapter is correct for the given situation?"
                    one = svc.generate_one_question(br, chunks, prev)
                    out = [one]
                else:
                    out = svc.generate_questions(br, chunks, cbse_pattern=False)
            res["stats"] = {"calls": stats.calls, "dropped": stats.dropped, "extra": stats.extra,
                            "budget_exhausted": stats.budget_exhausted, "upstream_failures": stats.upstream_failures,
                            "rejected_calls": stats.rejected_calls}
        except BudgetExceeded:
            raise
        except Exception as e:                              # noqa: BLE001
            err = f"{type(e).__name__}: {str(e)[:300]}"
            res["stats"] = None
        res["error"] = err
        res["error_status"] = getattr(sys.exc_info()[1], "status_code", None) if err else None
        delivered = []
        for q in out or []:
            d = q.model_dump(mode="json")
            d["_section"] = getattr(q, "_section", None)
            delivered.append(d)
        for d in delivered:
            d["hygiene"] = hygiene(d, spec["subject"])
        res["delivered"] = delivered
        try:
            fr = _transform_backend_to_frontend(out or [], req)
            res["frontend"] = {"questions": len(fr.questions), "totalMarks": fr.totalMarks, "totalQuestions": fr.totalQuestions,
                               "meta_requested": fr.meta.get("requestedQuestions"), "meta_delivered": fr.meta.get("deliveredQuestions")}
        except Exception as e:                              # noqa: BLE001
            res["frontend"] = {"error": str(e)[:200]}
    finally:
        ROW.reset(tok)
    res["secs"] = round(time.time() - t0, 1)
    res["calls"] = [dict(c) for c in CALLS[c0:]]
    res["parse_events"] = PARSE_EVENTS[p0:]
    res["logs"] = [x for x in LOGS[l0:] if x["row"] == rid]
    # token split of the first prompt of the row (count_tokens is free)
    if res["calls"]:
        p = res["calls"][0]["prompt"]
        segs = split_prompt(p)
        res["token_split"] = {k: count_tokens(real, v) for k, v in segs.items()}
        res["token_split_chars"] = {k: len(v) for k, v in segs.items()}
        res["token_split_total_counted"] = count_tokens(real, p)
    jdump(path, res)
    print(f"  asked {res['asked_total']} -> delivered {len(res['delivered'])}, calls {len(res['calls'])}, "
          f"{res['secs']}s" + (f", ERROR {res['error'][:100]}" if res.get("error") else ""), flush=True)
    return res


def stage_live(real, only=None, force=False):
    for spec in ROWS:
        if only and spec["id"] not in only:
            continue
        run_row(spec, real, force=force)


# ── stage: judge ─────────────────────────────────────────────────────────────────────────────────────────────────────
JUDGE_PROMPT = """You are a senior CBSE paper-setter and examiner auditing AI-written exam questions (session 2026-27).
You are NOT told which chapter or difficulty each question was written for: decide from the question alone.

For EACH question give:
- "chapter": the ONE chapter of the CHAPTER LIST for that question's class and subject that the question belongs to,
  copied exactly; "none" if it fits no chapter.
- "difficulty": "easy" (direct recall or one-step), "medium" (apply a concept, 2-3 steps), "hard" (multi-step reasoning,
  analysis, unfamiliar situation), judged against CBSE board-paper standard for that class.
- "in_syllabus": true if everything the question needs is inside the 2026-27 CBSE syllabus of that class (use the
  SYLLABUS NOTES below when the chapter is listed; "Do NOT ask / EXCLUDED" topics make it false); false if it uses a
  deleted, not-assessed or other-class topic.
- "answer_correct": true if the marked answer (and, for subjective questions, the final result in the key) is right;
  false if wrong or ambiguous; null only if you cannot decide. Solve it yourself first.
- "note": one short line when any label is false/null or the question is doubtful, else "".

{lists}
{notes}
QUESTIONS (JSON):
{qs}

Return ONLY JSON: {{"results":[{{"id":"...","chapter":"...","difficulty":"easy|medium|hard","in_syllabus":true,"answer_correct":true,"note":""}}]}}"""


def judge_view(q):
    # long answers (5-mark solutions run 1000-1300 chars) must reach the judge whole: a cut answer is judged wrong
    v = {"id": q["jid"], "class": q["class"], "subject": q["subject"], "format": q["format"], "marks": q.get("marks"),
         "question": (q.get("text") or "")[:1500], "options": q.get("options") or None,
         "marked_answer": (q.get("correct_answer") or "")[:3000], "explanation": (q.get("explanation") or "")[:1500]}
    if q.get("sub_parts"):
        v["sub_parts"] = [{"label": s.get("label"), "text": (s.get("text") or "")[:300], "answer": (s.get("answer") or "")[:600]}
                          for s in q["sub_parts"]][:5]
    if q.get("answer_table"):
        t = q["answer_table"]
        v["answer_table"] = {"headers": t.get("headers"), "rows": (t.get("rows") or [])[:10], "total_row": t.get("total_row")}
    if q.get("question_table"):
        t = q["question_table"]
        v["question_table"] = {"headers": t.get("headers"), "rows": (t.get("rows") or [])[:8]}
    return v


def all_delivered():
    items = []
    for spec in ROWS:
        r = jload(STATE / "rows" / f"{spec['id']}.json")
        if not r:
            continue
        for i, q in enumerate(r.get("delivered") or []):
            q = dict(q)
            q.update(jid=f"{spec['id']}#{i + 1}", row=spec["id"], subject=spec["subject"], **{"class": spec["cls"]})
            items.append(q)
    return items


def stage_judge(real):
    items = all_delivered()
    if not items:
        print("no delivered questions to judge")
        return
    short = {q["jid"]: f"q{n + 1}" for n, q in enumerate(items)}
    long_of = {v: k for k, v in short.items()}
    items.sort(key=lambda q: (q["class"], q["subject"], q["jid"]))
    (STATE / "judge").mkdir(parents=True, exist_ok=True)
    # questions already judged in an earlier (resumed) run are skipped; the rest are re-batched together
    done = load_judge()
    todo = [q for q in items if q["jid"] not in done]
    first_free = len(list((STATE / "judge").glob("batch_*.json")))
    size = JUDGE_BATCH if len(todo) > 2 * JUDGE_BATCH else max(JUDGE_BATCH, len(todo))
    batches = [todo[i:i + size] for i in range(0, len(todo), size)]
    for bn, batch in enumerate(batches):
        bi = first_free + bn
        path = STATE / "judge" / f"batch_{bi}.json"
        ids = [q["jid"] for q in batch]
        views = []
        for q in batch:
            v = judge_view(q)
            v["id"] = short[q["jid"]]
            views.append(v)
        pairs = sorted({(q["class"], q["subject"]) for q in batch})
        lists = "CHAPTER LISTS:" + "".join(
            f"{chr(10)}- {s}, {c}: " + " | ".join(chapter_list(s, c)) for c, s in pairs)
        chap_seen, notes = set(), []
        for q in batch:
            k = (q["subject"], q["class"], q["chapter"])
            if k in chap_seen:
                continue
            chap_seen.add(k)
            note = syllabus_note(q["subject"], q["class"], q["chapter"])
            if note:
                notes.append(f"- {q['subject']}, {q['class']}, {q['chapter']}: {note}")
        prompt = JUDGE_PROMPT.format(lists=lists, notes=("SYLLABUS NOTES:" + chr(10) + chr(10).join(notes) + chr(10)) if notes else "",
                                     qs=json.dumps(views, ensure_ascii=False))
        print(f"  judge batch {bi}: {len(batch)} questions, {len(prompt)} chars", flush=True)
        tok = ROW.set(f"judge_{bi}")
        tk2 = STAGE.set("judge")
        try:
            if os.environ.get("AUDIT_JUDGE_REST"):
                raw = rest_judge_call(prompt)      # google-genai 0.8.0 hangs on the newer thinking models
            else:
                from google.genai import types as gt
                resp = RecordingClient(real).models.generate_content(
                    model=JUDGE_MODEL, contents=prompt,
                    config=gt.GenerateContentConfig(temperature=0.1, max_output_tokens=16384, response_mime_type="application/json"))
                raw = resp.text
            data = svc._extract_json(raw)
            res = data.get("results") if isinstance(data, dict) else data
        except BudgetExceeded as e:
            print("  STOP:", e)
            break
        except Exception as e:                              # noqa: BLE001
            print(f"  judge batch {bi} failed: {str(e)[:200]}", flush=True)
            jdump(path, {"ids": ids, "error": str(e)[:300]})
            continue
        finally:
            ROW.reset(tok)
            STAGE.reset(tk2)
        mapped = {}
        for r in res if isinstance(res, list) else []:
            jid = long_of.get(str(r.get("id")))
            if jid:
                mapped[jid] = r
        call = CALLS[-1] if CALLS else {}
        jdump(path, {"ids": ids, "results": mapped, "raw": raw, "finish_reason": call.get("finish_reason"),
                     "usage": call.get("usage"), "model": JUDGE_MODEL, "n429": call.get("n429")})
        print(f"    judged {len(mapped)}/{len(batch)}", flush=True)


def rest_judge_call(prompt):
    import requests
    with PACE["lock"]:
        if len(CALLS) >= BUDGET["max"]:
            raise BudgetExceeded("call budget reached")
        rec = {"idx": len(CALLS), "row": ROW.get(), "stage": "judge", "model": JUDGE_MODEL, "prompt_chars": len(prompt),
               "n429": 0, "error": None, "finish_reason": None, "usage": {}, "latency_s": None, "via": "rest"}
        CALLS.append(rec)
        t0 = time.time()
        try:
            r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{JUDGE_MODEL}:generateContent",
                              headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]}, timeout=400,
                              json={"contents": [{"parts": [{"text": prompt}]}],
                                    "generationConfig": {"temperature": 0.1, "maxOutputTokens": 16384,
                                                         "responseMimeType": "application/json"}})
            rec["latency_s"] = round(time.time() - t0, 2)
            if r.status_code != 200:
                rec["error"] = f"{r.status_code} {r.text[:200]}"
                raise RuntimeError(rec["error"])
            d = r.json()
            cand = d["candidates"][0]
            rec["finish_reason"] = cand.get("finishReason")
            u = d.get("usageMetadata", {})
            rec["usage"] = {"prompt": u.get("promptTokenCount"), "candidates": u.get("candidatesTokenCount"),
                            "thoughts": u.get("thoughtsTokenCount"), "total": u.get("totalTokenCount")}
            return "".join(p.get("text", "") for p in cand["content"]["parts"] if not p.get("thought"))
        finally:
            with (STATE / "calls.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, default=str) + chr(10))


def load_judge():
    out = {}
    for p in sorted((STATE / "judge").glob("batch_*.json")) if (STATE / "judge").exists() else []:
        d = jload(p)
        out.update(d.get("results") or {})
    return out


# ── stage: hand read ─────────────────────────────────────────────────────────────────────────────────────────────────
def stage_handread_export(n=20):
    items = all_delivered()
    judge = load_judge()
    rng = random.Random(2026)
    flagged = [q for q in items if q["jid"] in judge and (
        judge[q["jid"]].get("answer_correct") is not True or judge[q["jid"]].get("in_syllabus") is False
        or match_chapter(judge[q["jid"]].get("chapter"), chapter_list(q["subject"], q["class"]))
        and normalize_chapter_key(match_chapter(judge[q["jid"]].get("chapter"), chapter_list(q["subject"], q["class"])))
        != normalize_chapter_key(q["chapter"]))]
    other = [q for q in items if q["jid"] in judge and q not in flagged]
    rng.shuffle(flagged)
    rng.shuffle(other)
    pick = flagged[:n // 2] + other[:n - min(len(flagged), n // 2)]
    pick = pick[:n]
    export = [{"id": q["jid"], "class": q["class"], "subject": q["subject"], "format": q["format"],
               "chapter_list": chapter_list(q["subject"], q["class"]),
               "syllabus_note": syllabus_note(q["subject"], q["class"], q["chapter"]),
               "text": q["text"], "options": q.get("options"), "correct_answer": q.get("correct_answer"),
               "explanation": q.get("explanation"), "sub_parts": q.get("sub_parts"), "answer_table": q.get("answer_table")}
              for q in pick]
    jdump(STATE / "handread_items.json", export)
    jdump(STATE / "handread_stratum.json", {q["jid"]: ("flagged" if q in flagged else "unflagged") for q in pick})
    print(f"wrote {len(export)} items to {STATE / 'handread_items.json'} ({min(len(flagged), n // 2)} flagged by judge)")


def judge_labels(q, j):
    chs = chapter_list(q["subject"], q["class"])
    m = match_chapter(j.get("chapter"), chs)
    return {"chapter": normalize_chapter_key(m) if m else None, "difficulty": str(j.get("difficulty") or "").lower() or None,
            "in_syllabus": j.get("in_syllabus"), "answer_correct": j.get("answer_correct")}


def stage_handread_score():
    mine = jload(STATE / "handread_mine.json")
    if not mine:
        print("no handread_mine.json")
        return None
    items = {q["jid"]: q for q in all_delivered()}
    judge = load_judge()
    strata = jload(STATE / "handread_stratum.json", {})
    fields = ["chapter", "difficulty", "in_syllabus", "answer_correct"]
    agree = {f: 0 for f in fields}
    n = {f: 0 for f in fields}
    rows = []
    for jid, m in mine.items():
        q, j = items.get(jid), judge.get(jid)
        if not q or not j:
            continue
        jl = judge_labels(q, j)
        row = {"id": jid, "stratum": strata.get(jid)}
        for f in fields:
            mv = m.get(f)
            if f == "chapter" and mv:
                mm = match_chapter(mv, chapter_list(q["subject"], q["class"]))
                mv = normalize_chapter_key(mm) if mm else normalize_chapter_key(mv)
            if mv is None or mv == "unsure":
                continue
            n[f] += 1
            same = (mv == jl[f])
            agree[f] += int(same)
            row[f] = {"mine": mv, "judge": jl[f], "agree": same}
        rows.append(row)
    summary = {"items": len(rows), "agree": agree, "compared": n,
               "rate": {f: round(agree[f] / n[f], 3) if n[f] else None for f in fields},
               "all_four_agree": sum(1 for r in rows if all(r.get(f, {}).get("agree", True) for f in fields)), "rows": rows}
    return summary


# ── stage: summary ───────────────────────────────────────────────────────────────────────────────────────────────────
def probe_hit(text_fields, pattern):
    return bool(re.search(pattern, " ".join(str(x or "") for x in text_fields), re.I))


def derive(rows_out, qlist, inc):
    """Every percentage quoted in docs/generator-pipeline-audit.md comes from here (inputs: the rows and questions)."""
    d = {}
    parts = ("fixed", "request", "context", "tail")
    tot = {k: 0 for k in parts}
    n = 0
    for r in rows_out:
        ts = r.get("token_split")
        if ts and all(ts.get(k) is not None for k in parts) and r["tokens"]["prompt"]:
            for k in parts:
                tot[k] += ts[k]
            n += 1
    allt = sum(tot.values()) or 1
    d["prompt_token_share"] = {"rows": n, **{k: round(tot[k] / allt, 3) for k in parts}, "tokens": tot}
    gen_rows = [r for r in rows_out if r["kind"] == "custom" and r["delivered"]]
    d["overshoot"] = {"rows": len(gen_rows), "raw_questions": sum(r["raw_questions"] for r in gen_rows),
                      "delivered": sum(r["delivered"] for r in gen_rows),
                      "generated_then_dropped": sum(r["raw_questions"] - r["delivered"] for r in gen_rows),
                      "share_of_generated": round(sum(r["raw_questions"] - r["delivered"] for r in gen_rows) /
                                                  max(1, sum(r["raw_questions"] for r in gen_rows)), 3)}
    prim = sum(v for k, v in inc.items() if k.startswith("gemini-3.5-flash-lite"))
    d["primary_model"] = {"attempts": prim, "http_503": inc.get("gemini-3.5-flash-lite: 503", 0),
                          "share_503": round(inc.get("gemini-3.5-flash-lite: 503", 0) / max(1, prim), 3)}
    fb_lat = sorted(c["latency_s"] for r in rows_out for c in r["calls_detail"] if c["model"] == "gemini-3.6-flash" and not c["error"])
    pr_lat = sorted(c["latency_s"] for r in rows_out for c in r["calls_detail"] if c["model"] == "gemini-3.5-flash-lite" and not c["error"])
    med = lambda xs: xs[len(xs) // 2] if xs else None
    d["latency_s"] = {"primary_ok_median": med(pr_lat), "primary_ok_n": len(pr_lat), "fallback_ok_median": med(fb_lat),
                      "fallback_ok_n": len(fb_lat)}
    hid = {}
    for r in rows_out:
        for c in r["calls_detail"]:
            if not c["error"] and c.get("total_tok") is not None:
                h = c["total_tok"] - (c["prompt_tok"] or 0) - (c["out_tok"] or 0)
                m = hid.setdefault(c["model"], {"calls": 0, "hidden_tokens": 0, "out_tokens": 0})
                m["calls"] += 1
                m["hidden_tokens"] += h
                m["out_tokens"] += c["out_tok"] or 0
    d["hidden_thinking_tokens_total_minus_prompt_minus_candidates"] = hid
    j = [q for q in qlist if "judge_difficulty" in q]
    d["judge_overall"] = {"judged": len(j), "difficulty_mismatch": sum(1 for q in j if not q["difficulty_ok"]),
                          "chapter_mismatch": sum(1 for q in j if not q["chapter_ok"]),
                          "out_of_syllabus": sum(1 for q in j if q["judge_in_syllabus"] is False),
                          "answer_wrong": sum(1 for q in j if q["judge_answer_correct"] is False)}
    for k in ("difficulty_mismatch", "chapter_mismatch", "out_of_syllabus", "answer_wrong"):
        d["judge_overall"][k + "_rate"] = round(d["judge_overall"][k] / max(1, len(j)), 3)
    by_req = collections.defaultdict(lambda: collections.Counter())
    for q in j:
        by_req[q["requested_difficulty"]][q["judge_difficulty"]] += 1
    d["difficulty_confusion_requested_to_judge"] = {k: dict(v) for k, v in by_req.items()}
    reg = [r for r in rows_out if r["kind"] == "regen"]
    cus = [r for r in rows_out if r["kind"] == "custom" and r["delivered"] and r["calls_ok"] == 1 and r["tokens"]["prompt"]]
    d["regen_vs_custom"] = {"regen_rows": len(reg), "regen_prompt_tokens_avg": round(sum(r["tokens"]["prompt"] for r in reg) / max(1, len(reg))),
                            "regen_out_tokens_avg": round(sum(r["tokens"]["candidates"] for r in reg) / max(1, len(reg))),
                            "custom_rows": len(cus), "custom_prompt_tokens_avg": round(sum(r["tokens"]["prompt"] for r in cus) / max(1, len(cus))),
                            "custom_out_tokens_avg": round(sum(r["tokens"]["candidates"] for r in cus) / max(1, len(cus))),
                            "regen_syllabus_chunk_shown": sum(1 for r in reg if any(v for v in r["syllabus_chunk_shown"].values())),
                            "regen_rows_with_syllabus_chunk_in_pool": sum(
                                1 for r in reg if any((v.get("own_with_syllabus_source") or 0) > 0 for v in r["retrieval"]["per_chapter"].values()))}
    ok = [r for r in rows_out if r["delivered"]]
    d["totals"] = {"rows": len(rows_out), "rows_delivered_anything": len(ok), "rows_zero_delivered": len(rows_out) - len(ok),
                   "asked": sum(r["asked_total"] for r in rows_out), "delivered": sum(r["delivered"] for r in rows_out),
                   "prompt_tokens": sum(r["tokens"]["prompt"] for r in rows_out),
                   "out_tokens": sum(r["tokens"]["candidates"] for r in rows_out),
                   "out_tokens_per_delivered_question": round(sum(r["tokens"]["candidates"] for r in ok) / max(1, sum(r["delivered"] for r in ok))),
                   "prompt_tokens_per_delivered_question": round(sum(r["tokens"]["prompt"] for r in ok) / max(1, sum(r["delivered"] for r in ok)))}
    d["parse_stage_totals"] = {"replies": sum(r["replies"] for r in rows_out), "json_failures": sum(len(r["json_failures"]) for r in rows_out),
                               "raw_questions": sum(r["raw_questions"] for r in rows_out),
                               "parse_drops": sum(r["parse_drops_total"] for r in rows_out),
                               "quality_rejects": sum(sum(r["quality_rejects"].values()) for r in rows_out),
                               "trimmed_after_parse": sum(r["trimmed_after_parse"] for r in rows_out),
                               "finish_reason_not_stop": sum(1 for r in rows_out for c in r["calls_detail"] if not c["error"] and c["finish"] != "STOP")}
    return d


def summarize(label):
    off = jload(STATE / "offline.json", {})
    judge = load_judge()
    rows_out = []
    qlist = []
    for spec in ROWS:
        r = jload(STATE / "rows" / f"{spec['id']}.json")
        if not r:
            continue
        calls = r["calls"]
        pev = r["parse_events"]
        gen_calls = [c for c in calls]
        reasons = collections.Counter()
        qrej = collections.Counter()
        n_raw = n_kept_after_quality = 0
        json_failures = []
        for e in pev:
            n_raw += e.get("n_raw") or 0
            n_kept_after_quality += e.get("n_kept_after_quality") or 0
            if not e.get("json_ok", True):
                fr = next((c["finish_reason"] for c in calls if c["idx"] == e.get("call_idx")), None)
                json_failures.append({"call_idx": e.get("call_idx"), "finish_reason": fr, "error": e.get("json_error")})
            for s in e.get("shadow") or []:
                if s != "passed_parse":
                    reasons[s] += 1
            for qr in e.get("quality_rejects") or []:
                qrej[qr.split(":")[0].strip()] += 1
        passed_parse = sum(1 for e in pev for s in (e.get("shadow") or []) if s == "passed_parse")
        gate_drops = sum(e.get("gate_drops") or 0 for e in pev)       # dropped by the question gate (wrong chapter / syllabus)
        delivered = r.get("delivered") or []
        asked = r.get("asked_total") or 0
        fm_mismatch = 0
        by_ch = collections.Counter(q["chapter"] for q in delivered)
        by_fmt = collections.Counter(q["format"] for q in delivered)
        asked_ch = collections.Counter()
        asked_fmt = collections.Counter()
        for a in r.get("asked") or []:
            asked_ch[a["chapter"]] += a["quantity"]
            asked_fmt[a["format"]] += a["quantity"]
        for q in delivered:
            if q["format"] not in asked_fmt:
                fm_mismatch += 1
        # beyond what asked_fmt says: formats delivered over the asked count of that format
        fmt_over = sum(max(0, by_fmt[f] - asked_fmt.get(f, 0)) for f in by_fmt)
        hyg = collections.Counter(h for q in delivered for h in hygiene(q, r["subject"]))
        tok_in = sum((c["usage"] or {}).get("prompt") or 0 for c in calls)
        tok_out = sum((c["usage"] or {}).get("candidates") or 0 for c in calls)
        tok_th = sum((c["usage"] or {}).get("thoughts") or 0 for c in calls)
        probe = r.get("probe")
        probe_info = None
        if probe:
            pat = PROBES[probe]
            hit_deliv = sum(1 for q in delivered if probe_hit([q.get("text"), q.get("correct_answer"), q.get("explanation"),
                                                               " ".join(q.get("options") or [])], pat))
            hit_raw = 0
            for c in calls:
                if c.get("raw"):
                    try:
                        data = svc._extract_json(c["raw"])
                        qs = data.get("questions", []) if isinstance(data, dict) else data
                        for q in qs:
                            if isinstance(q, dict) and probe_hit([q.get("text"), q.get("correct_answer"), q.get("explanation"),
                                                                  " ".join(str(o) for o in (q.get("options") or []))], pat):
                                hit_raw += 1
                    except Exception:                       # noqa: BLE001
                        pass
            probe_info = {"probe": probe, "hits_in_raw_reply": hit_raw, "hits_delivered": hit_deliv}
        # judge
        jr = {"judged": 0, "chapter_mismatch": 0, "difficulty_mismatch": 0, "out_of_syllabus": 0, "answer_wrong": 0,
              "answer_unsure": 0}
        conf = collections.Counter()
        for i, q in enumerate(delivered):
            jid = f"{r['id']}#{i + 1}"
            j = judge.get(jid)
            qi = {"jid": jid, "row": r["id"], "subject": r["subject"], "class": r["class"], "format": q["format"],
                  "requested_difficulty": q["difficulty"], "requested_chapter": q["chapter"], "hygiene": hygiene(q, r["subject"]),
                  "probe_hit": bool(probe and probe_hit([q.get("text"), q.get("correct_answer"), q.get("explanation"),
                                                         " ".join(q.get("options") or [])], PROBES[probe]))}
            if j:
                jl = judge_labels({"subject": r["subject"], "class": r["class"]}, j)
                jr["judged"] += 1
                rk = normalize_chapter_key(q["chapter"])
                ch_ok = bool(jl["chapter"]) and (jl["chapter"] == rk or jl["chapter"].startswith(rk + " "))
                d_ok = jl["difficulty"] == q["difficulty"]
                jr["chapter_mismatch"] += int(not ch_ok)
                jr["difficulty_mismatch"] += int(not d_ok)
                jr["out_of_syllabus"] += int(j.get("in_syllabus") is False)
                jr["answer_wrong"] += int(j.get("answer_correct") is False)
                jr["answer_unsure"] += int(j.get("answer_correct") is None)
                conf[f"{q['difficulty']}->{jl['difficulty']}"] += 1
                qi.update(judge_chapter=jl["chapter"], judge_difficulty=jl["difficulty"], judge_in_syllabus=j.get("in_syllabus"),
                          judge_answer_correct=j.get("answer_correct"), chapter_ok=ch_ok, difficulty_ok=d_ok)
            qlist.append(qi)
        ret = r.get("retrieval") or {}
        wrong_ret = ret.get("stray_vs_request_set")
        wrong_own = sum(v.get("wrong_after_own", 0) for v in (ret.get("per_chapter") or {}).values())
        first_prompt = calls[0]["prompt"] if calls else ""
        rows_out.append({
            "id": r["id"], "kind": r["kind"], "subject": r["subject"], "class": r["class"], "doc": r["doc"],
            "asked": r.get("asked"), "asked_total": asked, "delivered": len(delivered),
            "delivered_by_chapter": dict(by_ch), "asked_by_chapter": dict(asked_ch), "delivered_by_format": dict(by_fmt),
            "asked_by_format": dict(asked_fmt), "error": r.get("error"), "error_status": r.get("error_status"),
            "calls": len(calls), "calls_429": sum(c["n429"] for c in calls), "models": sorted({c["model"] for c in calls}),
            "finish_reasons": dict(collections.Counter(c["finish_reason"] for c in calls)),
            "latency_s": [c["latency_s"] for c in calls], "secs": r["secs"],
            "tokens": {"prompt": tok_in, "candidates": tok_out, "thoughts": tok_th, "prompt_chars": [c["prompt_chars"] for c in calls],
                       "raw_chars": [len(c["raw"] or "") for c in calls]},
            "token_split": r.get("token_split"), "token_split_chars": r.get("token_split_chars"),
            "token_split_total_counted": r.get("token_split_total_counted"),
            "fixed_prefix_sha1": __import__("hashlib").sha1(split_prompt(first_prompt)["fixed"].encode()).hexdigest()[:10] if first_prompt else None,
            "replies": len(pev), "raw_questions": n_raw, "json_failures": json_failures,
            "truncation_recovered": sum(1 for e in pev if e.get("truncated_flag")),
            "parse_drops": dict(reasons), "parse_drops_total": sum(reasons.values()), "passed_parse": passed_parse,
            "quality_rejects": dict(qrej), "gate_drops": gate_drops, "kept_after_quality": n_kept_after_quality,
            "shadow_consistent": (passed_parse == n_kept_after_quality + sum(qrej.values()) + gate_drops),
            "trimmed_after_parse": max(0, n_kept_after_quality - len(delivered)),
            "self_label_mismatch": {"chapter": sum(e.get("self_chapter_mismatch", 0) for e in pev),
                                    "difficulty": sum(e.get("self_difficulty_mismatch", 0) for e in pev),
                                    "format": sum(e.get("self_format_mismatch", 0) for e in pev)},
            "format_not_asked": fm_mismatch, "format_over_asked": fmt_over, "hygiene": dict(hyg),
            "retrieval": {"chunks_total": ret.get("chunks_total"), "sources": ret.get("sources"),
                          "wrong_chapter_after_retrieve": wrong_ret, "stray_vs_request_set": ret.get("stray_vs_request_set"),
                          "wrong_chapter_after_own": wrong_own, "per_chapter": ret.get("per_chapter"), "secs": ret.get("secs")},
            "calls_detail": [{"idx": c["idx"], "model": c["model"], "finish": c["finish_reason"], "latency_s": c["latency_s"],
                              "error": (c["error"] or "")[:60] or None, "prompt_tok": (c["usage"] or {}).get("prompt"),
                              "out_tok": (c["usage"] or {}).get("candidates"), "total_tok": (c["usage"] or {}).get("total")} for c in calls],
            "calls_ok": sum(1 for c in calls if not c["error"]), "calls_failed": sum(1 for c in calls if c["error"]),
            "syllabus_chunk_shown": {k: v.get("syllabus_chunk_shown") for k, v in (ret.get("per_chapter") or {}).items()},
            "probe": probe_info, "judge": jr, "difficulty_confusion": dict(conf),
            "prompt_has_not_assessed_block": ("Do NOT ask (not assessed)" in first_prompt) if first_prompt else None,
            "stats": r.get("stats"), "frontend": r.get("frontend"),
        })
    aggs = {"subject": {}, "format": {}, "difficulty": {}}
    for ro in rows_out:
        single_fmt = len(ro["asked_by_format"]) == 1
        single_diff = len({x["difficulty"] for x in ro["asked"]}) == 1
        for dim in ("subject", "format", "difficulty"):
            if dim == "subject":
                keys = {f"{ro['subject']} {ro['class']}"}
            elif dim == "format":
                keys = set(ro["asked_by_format"])
            else:
                keys = {x["difficulty"] for x in ro["asked"]}
            for k in keys:
                a = aggs[dim].setdefault(k, {"rows": 0, "asked": 0, "delivered": 0, "replies": 0, "json_failures": 0,
                                             "raw_questions": 0, "parse_drops": 0, "quality_rejects": 0, "gate_drops": 0, "stray_or_wrong_chunks": 0,
                                             "judged": 0, "judge_chapter_mismatch": 0, "judge_difficulty_mismatch": 0,
                                             "judge_out_of_syllabus": 0, "judge_answer_wrong": 0, "rows_counted_for_drops": 0})
                if dim == "format":
                    ask, dl = ro["asked_by_format"].get(k, 0), ro["delivered_by_format"].get(k, 0)
                elif dim == "difficulty":
                    ask = sum(x["quantity"] for x in ro["asked"] if x["difficulty"] == k)
                    dl = ro["delivered"] if single_diff else 0
                else:
                    ask, dl = ro["asked_total"], ro["delivered"]
                a["rows"] += 1
                a["asked"] += ask
                a["delivered"] += dl
                if dim == "subject" or (dim == "format" and single_fmt) or (dim == "difficulty" and single_diff):
                    a["rows_counted_for_drops"] += 1
                    a["replies"] += ro["replies"]
                    a["json_failures"] += len(ro["json_failures"])
                    a["raw_questions"] += ro["raw_questions"]
                    a["parse_drops"] += ro["parse_drops_total"]
                    a["quality_rejects"] += sum(ro["quality_rejects"].values())
                    a["gate_drops"] += ro["gate_drops"]
                    a["stray_or_wrong_chunks"] += (ro["retrieval"]["wrong_chapter_after_own"] or 0) + (ro["retrieval"]["wrong_chapter_after_retrieve"] or 0)
                    for fld, src in (("judged", "judged"), ("judge_chapter_mismatch", "chapter_mismatch"),
                                     ("judge_difficulty_mismatch", "difficulty_mismatch"), ("judge_out_of_syllabus", "out_of_syllabus"),
                                     ("judge_answer_wrong", "answer_wrong")):
                        a[fld] += ro["judge"][src]
    inc = collections.Counter()
    for ro in rows_out:
        for c in ro["calls_detail"]:
            if c["error"]:
                inc[f"{c['model']}: " + ("timeout" if "timeout" in (c["error"] or "") else (c["error"] or "")[:3])] += 1
            else:
                inc[f"{c['model']}: ok"] += 1
    derived = derive(rows_out, qlist, inc)
    judge_calls = [json.loads(l) for l in (STATE / "calls.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()] \
        if (STATE / "calls.jsonl").exists() else []
    gen_n = sum(1 for c in judge_calls if c.get("stage") == "gen")
    jud_n = sum(1 for c in judge_calls if c.get("stage") == "judge")
    summary = {
        "label": label, "date": time.strftime("%Y-%m-%d %H:%M"), "generator_model": GEN_MODEL, "judge_model": JUDGE_MODEL,
        "live_calls": {"generation": gen_n, "judge": jud_n, "total": gen_n + jud_n,
                       "http_429_retries": sum(c.get("n429", 0) for c in judge_calls),
                       "errors": [c for c in judge_calls if c.get("error")][:5]},
        "aggregates": aggs, "generation_call_outcomes": dict(inc), "derived": derived,
        "offline": off, "rows": rows_out, "questions": qlist, "handread": stage_handread_score(),
    }
    return summary


def stage_summary(label):
    s = summarize(label)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jdump(OUT_DIR / f"audit-{label}.json", s)
    print(f"wrote {OUT_DIR / f'audit-{label}.json'}")
    return s


# ── stage: tables (markdown for the doc, straight from the summary json) ─────────────────────────────────────────────
def stage_tables(label):
    s = jload(OUT_DIR / f"audit-{label}.json")
    L = []
    nz = lambda d: " ; ".join(f"{k.replace('quality_issue:', '')}={v}" for k, v in d.items()) or "0"
    L.append("#### Per row")
    L.append("| row | asked | delivered | replies | JSON fails | raw q | parse drops | quality rejects | gate drops | trimmed | stray / wrong chunks | judged | chapter != req | difficulty != req | out of syllabus | answer wrong | probe raw/deliv |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in s["rows"]:
        j, pr = r["judge"], r["probe"]
        jf = ", ".join(str(x["finish_reason"]) for x in r["json_failures"]) or "0"
        L.append(f"| {r['id']} | {r['asked_total']} | {r['delivered']} | {r['replies']} | {len(r['json_failures'])} ({jf}) | {r['raw_questions']} | "
                 f"{nz(r['parse_drops'])} | {nz(r['quality_rejects'])} | {r.get('gate_drops', 0)} | {r['trimmed_after_parse']} | "
                 f"{r['retrieval']['wrong_chapter_after_retrieve']} / {r['retrieval']['wrong_chapter_after_own']} | {j['judged']} | {j['chapter_mismatch']} | "
                 f"{j['difficulty_mismatch']} | {j['out_of_syllabus']} | {j['answer_wrong']} | "
                 f"{(str(pr['hits_in_raw_reply']) + '/' + str(pr['hits_delivered'])) if pr else '-'} |")
    for dim in ("subject", "format", "difficulty"):
        L.append("")
        L.append(f"#### By {dim}")
        L.append(f"| {dim} | rows | asked | delivered | replies | JSON fails | raw q | parse drops | quality rejects | gate drops | stray/wrong chunks | judged | chapter != req | difficulty != req | out of syllabus | answer wrong |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for k, a_ in s["aggregates"][dim].items():
            L.append(f"| {k} | {a_['rows']} | {a_['asked']} | {a_['delivered']} | {a_['replies']} | {a_['json_failures']} | {a_['raw_questions']} | "
                     f"{a_['parse_drops']} | {a_['quality_rejects']} | {a_.get('gate_drops', 0)} | {a_['stray_or_wrong_chunks']} | {a_['judged']} | {a_['judge_chapter_mismatch']} | "
                     f"{a_['judge_difficulty_mismatch']} | {a_['judge_out_of_syllabus']} | {a_['judge_answer_wrong']} |")
    L.append("")
    L.append("#### Tokens and calls per row")
    L.append("| row | calls ok / failed | models | prompt tok | fixed | request | NCERT context | JSON tail | out tok | latency s (ok calls) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in s["rows"]:
        ts = r.get("token_split") or {}
        lat = [c["latency_s"] for c in r["calls_detail"] if not c["error"]]
        L.append(f"| {r['id']} | {r['calls_ok']} / {r['calls_failed']} | {', '.join(m.replace('gemini-', '') for m in r['models']) or '-'} | {r['tokens']['prompt']} | "
                 f"{ts.get('fixed')} | {ts.get('request')} | {ts.get('context')} | {ts.get('tail')} | {r['tokens']['candidates']} | {lat} |")
    path = STATE / "tables.md"
    path.write_text(chr(10).join(L), encoding="utf-8")
    print(chr(10).join(L))


def main():
    global STATE
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="baseline")
    ap.add_argument("--stage", default="all", choices=["all", "offline", "live", "judge", "handread-export", "summary", "tables", "retrieval-recheck"])
    ap.add_argument("--only", default="", help="comma-separated row ids (live stage)")
    ap.add_argument("--force", action="store_true", help="re-run rows that are already saved")
    ap.add_argument("--max-calls", type=int, default=MAX_CALLS_DEFAULT)
    a = ap.parse_args()
    STATE = Path(os.environ.get("AUDIT_STATE_DIR") or (Path(tempfile.gettempdir()) / f"audit-{a.label}"))
    STATE.mkdir(parents=True, exist_ok=True)
    BUDGET["max"] = a.max_calls
    # calls already made in an earlier (resumed) run count against the budget
    prior = (STATE / "calls.jsonl")
    used = len([l for l in prior.read_text(encoding="utf-8").splitlines() if l.strip()]) if prior.exists() else 0
    BUDGET["max"] = a.max_calls - used + 0
    from google import genai
    if not svc.settings.GEMINI_API_KEY:
        sys.exit("GEMINI_API_KEY missing")
    real = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    install_hooks(real)
    stages = ["offline", "live", "judge", "handread-export", "summary"] if a.stage == "all" else [a.stage]
    only = [x for x in a.only.split(",") if x]
    for st in stages:
        print(f"\n##### stage {st} (live calls so far this run: {len(CALLS)}, budget left {BUDGET['max'] - len(CALLS)})", flush=True)
        if st == "offline":
            stage_offline(real)
        elif st == "live":
            stage_live(real, only or None, a.force)
        elif st == "judge":
            stage_judge(real)
        elif st == "handread-export":
            stage_handread_export()
        elif st == "retrieval-recheck":
            stage_retrieval_recheck()
        elif st == "summary":
            stage_summary(a.label)
        elif st == "tables":
            stage_tables(a.label)
    print(f"\nlive calls this run: {len(CALLS)} (429 retries {BUDGET['n429']}); state dir {STATE}")


if __name__ == "__main__":
    main()
