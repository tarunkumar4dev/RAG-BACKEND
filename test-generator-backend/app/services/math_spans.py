"""Delimited math shared by generated question cleanup and paper export."""
import re

MATH_SPAN = re.compile(
    r"(?<!\\)(?:\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\\([\s\S]+?\\\)"
    r"|\$(?!\$)(?:\\.|[^$\\\n])+?(?:(?<!\s)\$(?!\d)|\$(?=\s|[.,;:!?)]|$)))"
)


def unwrap_math(match: re.Match) -> str:
    expression = match.group()
    n = 1 if expression.startswith("$") and not expression.startswith("$$") else 2
    return expression[n:-n]


def protect_math_json(text: str) -> str:
    """Some model responses use a single backslash for TeX inside dollar math.
    JSON silently decodes beta, frac and theta as backspace, form feed and tab.
    Leave already escaped commands, JSON whitespace and Unicode escapes alone.
    """
    if "$" not in text or "\\" not in text:
        return text
    return MATH_SPAN.sub(
        lambda span: re.sub(r"(?<!\\)\\(?!u[0-9a-fA-F]{4})(?=[a-zA-Z]{2,})", r"\\\\", span.group()),
        text,
    )
