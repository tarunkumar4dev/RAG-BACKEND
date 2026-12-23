"""Reply schema for the question-generation call (Gemini `response_schema`) and a small validator.

The schema is in the OpenAPI subset Gemini accepts: type / properties / required / nullable / enum / items /
minItems / maxItems / propertyOrdering. No additionalProperties, no anyOf, no $ref.

What it does: the model can no longer emit a wrong "format", a "bloom_level" outside the six levels, an options
list that is not 4 long, or text where a table row should be. What it does NOT do: fix LaTeX escaping ("\\frac" is
valid JSON and decodes to a form feed), so every reply still goes through _extract_json / protect_math_json.

Cost: only fields _parse_batch reads are listed. Constrained decoding makes the model write every listed field,
so a field the parser ignores ("chapter", "difficulty", "marks") is left out: it would only cost output tokens.
`model_answer` / `common_mistakes` are opt-in (with_extras) for the same reason.
"""
from typing import Iterable, List, Optional

_BLOOMS = ["remember", "understand", "apply", "analyze", "evaluate", "create"]
_MCQ_LIKE = {"mcq", "assertion_reason"}
_ACCOUNTANCY = {"journal_entry", "ledger", "trial_balance"}

_STR = {"type": "STRING"}

_EXPLANATION_HELP = ("the working, step by step (at least 10 characters); for a marking-scheme question the marks "
                     "split, for a fill-in the rule applied")


def _answer_help(fset: set) -> str:
    """What "correct_answer" must hold. The parser drops an answer shorter than 10 characters (15 for case_based),
    so a bare value ("f = 9") is not acceptable: the description asks for a full statement."""
    if fset <= _MCQ_LIKE:
        return "the correct option copied exactly, with its letter"
    text = ("the final answer as a full statement with the value and unit, at least 10 characters "
            "(for a numerical: the result sentence; for an MCQ: the correct option copied exactly)")
    if "case_based" in fset:
        text += "; for a case-based question a labelled summary (i) ... (ii) ..., at least 15 characters"
    return text
_STR_ROW = {"type": "ARRAY", "items": {"type": "STRING"}}


def _table(with_total: bool, with_caption: bool) -> dict:
    props = {"type": _STR, "headers": _STR_ROW, "rows": {"type": "ARRAY", "items": _STR_ROW}}
    order = ["type", "headers", "rows"]
    if with_total:
        props["total_row"] = {"type": "ARRAY", "items": {"type": "STRING"}, "nullable": True}
        order.append("total_row")
    if with_caption:
        props["caption"] = {"type": "STRING", "nullable": True}
        order.append("caption")
    return {"type": "OBJECT", "properties": props, "required": ["type", "headers", "rows"],
            "nullable": True, "propertyOrdering": order}


def question_reply_schema(formats: Iterable[str], *, section_key: Optional[str] = None,
                          with_answer_table: bool = False, with_question_table: bool = False,
                          with_sub_parts: bool = False, with_extras: bool = False) -> dict:
    """Schema of one generation reply: {"questions": [ {...}, ... ]}.

    formats: the formats this call may produce (enum of "format"). Fields that no listed format uses are left out:
    options only for mcq / assertion_reason, marking_scheme only for long_answer, sub_parts for case_based (or
    with_sub_parts), answer_table for the accountancy formats (or with_answer_table).
    section_key: a CBSE section letter; adds "section", and "is_or" for sections D and E.
    """
    fmts = list(dict.fromkeys(str(f) for f in formats))
    if not fmts:
        raise ValueError("formats must not be empty")
    fset = set(fmts)

    props = {
        "text": _STR,
        "format": {"type": "STRING", "enum": fmts},
    }
    order = ["text", "format"]
    if fset & _MCQ_LIKE:
        props["options"] = {"type": "ARRAY", "items": {"type": "STRING"}, "minItems": 4, "maxItems": 4,
                            "nullable": True}
        order.append("options")
    # Descriptions reach the model on every google-genai version (propertyOrdering does not on 0.8.0). Without them a
    # schema-shaped reply wrote "f = 9" for a Statistics answer and the parser's 10-character minimum dropped it.
    # The working comes first so the answer is written after it (audit section 8).
    props["explanation"] = {"type": "STRING", "description": _EXPLANATION_HELP}
    props["correct_answer"] = {"type": "STRING", "description": _answer_help(fset)}
    order += ["explanation", "correct_answer"]
    if with_sub_parts or "case_based" in fset:
        props["sub_parts"] = {
            "type": "ARRAY", "nullable": True,
            "items": {"type": "OBJECT",
                      "properties": {"label": _STR, "text": _STR, "marks": {"type": "INTEGER"},
                                     "answer": {"type": "STRING", "nullable": True}},
                      "required": ["label", "text", "marks"],
                      "propertyOrdering": ["label", "text", "marks", "answer"]}}
        order.append("sub_parts")
    if "long_answer" in fset:
        props["marking_scheme"] = {
            "type": "ARRAY", "nullable": True,
            "items": {"type": "OBJECT",
                      "properties": {"step": _STR, "marks": {"type": "INTEGER"}},
                      "required": ["step", "marks"], "propertyOrdering": ["step", "marks"]}}
        order.append("marking_scheme")
    if with_answer_table or (fset & _ACCOUNTANCY):
        props["answer_table"] = _table(with_total=True, with_caption=False)
        order.append("answer_table")
    if with_question_table:
        props["question_table"] = _table(with_total=False, with_caption=True)
        order.append("question_table")
    if with_extras:
        props["model_answer"] = {"type": "STRING", "nullable": True}
        props["common_mistakes"] = {"type": "ARRAY", "items": {"type": "STRING"}, "nullable": True}
        order += ["model_answer", "common_mistakes"]
    props["bloom_level"] = {"type": "STRING", "enum": list(_BLOOMS)}
    props["topic"] = _STR
    order += ["bloom_level", "topic"]
    if section_key:
        props["section"] = _STR
        order.append("section")
        if section_key in ("D", "E"):
            props["is_or"] = {"type": "BOOLEAN"}
            order.append("is_or")

    required = ["text", "format", "correct_answer", "explanation", "bloom_level", "topic"]
    question = {"type": "OBJECT", "properties": props, "required": required, "propertyOrdering": order}
    return {"type": "OBJECT",
            "properties": {"questions": {"type": "ARRAY", "items": question}},
            "required": ["questions"], "propertyOrdering": ["questions"]}


def without_property_ordering(schema):
    """Copy of `schema` with every propertyOrdering removed. google-genai 0.8.0 refuses that key for the Gemini API
    on the client side (1.14.0, the pinned version, sends it); the hint only fixes the order fields are written in."""
    if isinstance(schema, dict):
        return {k: without_property_ordering(v) for k, v in schema.items() if k != "propertyOrdering"}
    if isinstance(schema, list):
        return [without_property_ordering(v) for v in schema]
    return schema


_PY = {"STRING": str, "BOOLEAN": bool, "ARRAY": list, "OBJECT": dict}


def _ok_type(value, typ: str) -> bool:
    if typ == "INTEGER":
        return isinstance(value, int) and not isinstance(value, bool)
    if typ == "NUMBER":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, _PY.get(typ, object))


def _check(value, schema: dict, path: str, out: List[str]) -> None:
    if value is None:
        if not schema.get("nullable"):
            out.append(f"{path}: null not allowed")
        return
    typ = schema.get("type")
    if typ and not _ok_type(value, typ):
        out.append(f"{path}: expected {typ}, got {type(value).__name__}")
        return
    if "enum" in schema and value not in schema["enum"]:
        out.append(f"{path}: {value!r} not in {schema['enum']}")
    if typ == "ARRAY":
        lo, hi = schema.get("minItems"), schema.get("maxItems")
        if lo is not None and len(value) < int(lo):
            out.append(f"{path}: {len(value)} items, need at least {lo}")
        if hi is not None and len(value) > int(hi):
            out.append(f"{path}: {len(value)} items, at most {hi}")
        item = schema.get("items")
        if item:
            for i, v in enumerate(value):
                _check(v, item, f"{path}[{i}]", out)
    elif typ == "OBJECT":
        for key in schema.get("required", []):
            if key not in value:
                out.append(f"{path}.{key}: missing")
        for key, sub in (schema.get("properties") or {}).items():
            if key in value:
                _check(value[key], sub, f"{path}.{key}", out)


def check_reply(data, schema: dict) -> List[str]:
    """Violations of `schema` by a parsed reply (empty list = the reply fits). Used on DeepSeek replies, which
    only have json_object mode, and in tests. Keys the schema does not list are ignored (the parser ignores them)."""
    out: List[str] = []
    _check(data, schema, "$", out)
    return out
