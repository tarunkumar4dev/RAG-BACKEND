"""LaTeX → readable text for paper exports (PDF / DOCX). No images, no network.

Question text, options and answers (NCERT, PYQ, generated papers) carry LaTeX in `$…$`, `$$…$$`, `\\(…\\)`,
`\\[…\\]`, and sometimes as bare commands outside any delimiter ("\\triangle ABC"). `latex_to_text` turns all of
it into plain text a paper can print:

    \\frac{AB+BC}{AC}      → (AB+BC)/AC        parentheses only where a part is more than one token
    \\sqrt{2}, \\sqrt{x+1}  → √2, √(x+1)       \\sqrt[3]{x} → ³√x
    x^{2}, a_{n}, e^{x+1}  → x², aₙ, e^(x+1)   Unicode when every character has one (markup=True: <super>/<sub>)
    \\triangle ABC          → △ABC              symbols, Greek, relations, arrows, set signs (see the tables)
    \\text{if }, \\left( \\right)  → "if ", ( )
    \\vec{a}, \\hat{i}, \\overline{AB} → a⃗, î, A̅B̅
    cases / matrices / aligned → "{ x, x ≥ 0; −x, x < 0 }", "[1, 2; 3, 4]", one line per row

Rules the exporter relies on:
- Plain text (English, Hindi) comes back unchanged: only `$…$`-style segments, backslash commands and `^` / `_`
  right after a letter or digit are touched. A run of underscores (a fill-in blank) is never a subscript.
- Idempotent: latex_to_text(latex_to_text(s)) == latex_to_text(s).
- Precedence is kept: a fraction gets parentheses when it is followed by a factor ("(1/2)x"), divided again
  ("x/(a/b)") or is the argument of a function ("sin(π/2)"); a numerator/denominator of more than one token
  is parenthesised; "2\\frac{1}{3}" (a mixed number) prints "2 1/3".
- An unknown command is left exactly as written (with its brace arguments) and reported once per export
  (`collect_unknown`), never raised.
"""

import contextvars
import functools
import logging
import re
import unicodedata
from contextlib import contextmanager
from typing import Optional

logger = logging.getLogger(__name__)

# ── tables ───────────────────────────────────────────────────────────────────

GREEK = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ε", "zeta": "ζ",
    "eta": "η", "theta": "θ", "vartheta": "ϑ", "iota": "ι", "kappa": "κ", "lambda": "λ", "mu": "μ", "nu": "ν",
    "xi": "ξ", "omicron": "ο", "pi": "π", "varpi": "ϖ", "rho": "ρ", "varrho": "ϱ", "sigma": "σ", "varsigma": "ς",
    "tau": "τ", "upsilon": "υ", "phi": "φ", "varphi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω",
    "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ", "Pi": "Π", "Sigma": "Σ",
    "Upsilon": "Υ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
}

# ordinary symbols: printed as they are, the space that ends the command name is dropped before an operand
ORD = {
    **GREEK,
    "infty": "∞", "partial": "∂", "nabla": "∇", "hbar": "ħ", "ell": "ℓ", "Re": "ℜ", "Im": "ℑ", "aleph": "ℵ",
    "angle": "∠", "measuredangle": "∡", "triangle": "△", "bigtriangleup": "△", "square": "□", "Box": "□",
    "diamond": "⋄", "degree": "°", "prime": "′", "emptyset": "∅", "varnothing": "∅", "forall": "∀",
    "exists": "∃", "nexists": "∄", "neg": "¬", "lnot": "¬", "top": "⊤", "bot": "⊥",
    "sum": "∑", "prod": "∏", "coprod": "∐", "int": "∫", "iint": "∬", "iiint": "∭", "oint": "∮",
    "bigcup": "⋃", "bigcap": "⋂", "dots": "…", "ldots": "…", "cdots": "⋯", "vdots": "⋮", "ddots": "⋱",
    "checkmark": "✓", "dagger": "†", "ddagger": "‡", "S": "§", "P": "¶", "copyright": "©", "pounds": "£",
    "langle": "⟨", "rangle": "⟩", "lfloor": "⌊", "rfloor": "⌋", "lceil": "⌈", "rceil": "⌉",
    "vert": "|", "lvert": "|", "rvert": "|", "Vert": "‖", "lVert": "‖", "rVert": "‖", "|": "‖",
    "frown": "⌢", "smile": "⌣", "star": "⋆", "ast": "∗", "bullet": "•", "therefore": "∴", "because": "∵",
    "{": "{", "}": "}", "%": "%", "$": "$", "&": "&", "#": "#", "_": "_",
}

# binary operators: spaced ("a × b"), except in a unary place ("= ±2", "(−x")
BIN = {
    "times": "×", "div": "÷", "pm": "±", "mp": "∓", "cdot": "·", "cup": "∪", "cap": "∩", "setminus": "∖",
    "wedge": "∧", "land": "∧", "vee": "∨", "lor": "∨", "oplus": "⊕", "otimes": "⊗", "odot": "⊙",
    "bmod": "mod",
}

# relations and arrows: always spaced
REL = {
    "le": "≤", "leq": "≤", "leqslant": "≤", "ge": "≥", "geq": "≥", "geqslant": "≥", "ne": "≠", "neq": "≠",
    "lt": "<", "gt": ">", "ll": "≪", "gg": "≫", "approx": "≈", "equiv": "≡", "sim": "~", "simeq": "≃",
    "cong": "≅", "propto": "∝", "parallel": "∥", "nparallel": "∦", "perp": "⊥", "mid": "|", "nmid": "∤",
    "in": "∈", "notin": "∉", "ni": "∋", "subset": "⊂", "subseteq": "⊆", "supset": "⊃", "supseteq": "⊇",
    "nsubseteq": "⊈", "to": "→", "rightarrow": "→", "longrightarrow": "→", "leftarrow": "←",
    "longleftarrow": "←", "gets": "←", "Rightarrow": "⇒", "Longrightarrow": "⇒", "implies": "⇒",
    "Leftarrow": "⇐", "Longleftarrow": "⇐", "impliedby": "⇐", "Leftrightarrow": "⇔", "Longleftrightarrow": "⇔",
    "iff": "⇔", "leftrightarrow": "↔", "longleftrightarrow": "↔", "rightleftharpoons": "⇌",
    "leftrightharpoons": "⇋", "uparrow": "↑", "downarrow": "↓", "mapsto": "↦", "models": "⊨", "vdash": "⊢",
    "colon": ":",
}

FUNCS = {
    "sin", "cos", "tan", "cot", "sec", "csc", "cosec", "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh",
    "coth", "log", "ln", "lg", "exp", "lim", "max", "min", "sup", "inf", "det", "gcd", "deg", "dim", "ker",
    "arg", "Pr", "mod",
}

SPACES = {",": " ", ";": " ", ":": " ", ">": " ", " ": " ", "!": "", "quad": " ", "qquad": " ",
          "enspace": " ", "thinspace": " ", "medspace": " ", "thickspace": " ", "negthinspace": ""}

DROP = {"left", "right", "big", "Big", "bigg", "Bigg", "bigl", "bigr", "Bigl", "Bigr", "biggl", "biggr",
        "Biggl", "Biggr", "middle", "limits", "nolimits", "displaystyle", "textstyle", "scriptstyle",
        "scriptscriptstyle", "nonumber", "notag", "hline", "centering", "noindent", "par", "allowbreak"}
DROP_WITH_ARG = {"hspace", "vspace", "phantom", "hphantom", "vphantom", "label", "tag", "color"}
TEXT_ARG = {"text", "textrm", "textnormal", "mbox", "textit", "textbf", "textsf", "texttt", "emph"}
MATH_ARG = {"mathrm", "mathbf", "mathit", "mathsf", "mathtt", "boldsymbol", "bm", "operatorname", "mathcal",
            "mathscr", "mathfrak", "boxed", "fbox", "cancel", "bcancel", "xcancel", "overbrace", "underbrace"}
BLACKBOARD = {"R": "ℝ", "Z": "ℤ", "N": "ℕ", "Q": "ℚ", "C": "ℂ", "P": "ℙ", "I": "𝕀"}
ACCENTS = {"hat": "\u0302", "widehat": "\u0302", "vec": "\u20d7", "overrightarrow": "\u20d7",
           "bar": "\u0304", "overline": "\u0305", "tilde": "\u0303", "widetilde": "\u0303", "dot": "\u0307",
           "ddot": "\u0308", "underline": "\u0332", "check": "\u030c", "acute": "\u0301", "grave": "\u0300",
           "breve": "\u0306", "overleftarrow": "\u20d6"}
FRACS = {"frac", "dfrac", "tfrac", "cfrac"}
BINOMS = {"binom", "dbinom", "tbinom"}
ENV_BRACKETS = {"bmatrix": ("[", "]"), "pmatrix": ("(", ")"), "vmatrix": ("|", "|"), "Vmatrix": ("‖", "‖"),
                "Bmatrix": ("{", "}"), "matrix": ("", ""), "smallmatrix": ("", ""), "array": ("", ""),
                "tabular": ("", "")}
ENV_LINES = {"aligned", "align", "align*", "alignat", "alignat*", "gather", "gather*", "gathered", "split",
             "eqnarray", "eqnarray*", "multline", "multline*", "equation", "equation*"}
ENV_CASES = {"cases", "dcases", "rcases"}

SUP = dict(zip("0123456789+-−=()niabcdefghjklmoprstuvwxyzABDEGHIJKLMNOPRTUVWαβγδεθιφχ",
               "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁻⁼⁽⁾ⁿⁱᵃᵇᶜᵈᵉᶠᵍʰʲᵏˡᵐᵒᵖʳˢᵗᵘᵛʷˣʸᶻᴬᴮᴰᴱᴳᴴᴵᴶᴷᴸᴹᴺᴼᴾᴿᵀᵁⱽᵂᵅᵝᵞᵟᵋᶿᶥᵠᵡ"))
SUB = dict(zip("0123456789+-−=()aehijklmnoprstuvxβγρφχ",
               "₀₁₂₃₄₅₆₇₈₉₊₋₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓᵦᵧᵨᵩᵪ"))
SCRIPT_CHARS = set(SUP.values()) | set(SUB.values())

_ALL_KNOWN = (set(ORD) | set(BIN) | set(REL) | FUNCS | set(SPACES) | DROP | DROP_WITH_ARG | TEXT_ARG | MATH_ARG
              | set(ACCENTS) | FRACS | BINOMS | {"sqrt", "mathbb", "begin", "end", "choose", "over", "not",
                                                  "pmod", "xrightarrow", "xleftarrow", "overset", "underset",
                                                  "stackrel", "textsuperscript", "textsubscript", "circ",
                                                  "textcolor", "\\", "n"})
COMMANDS = frozenset(_ALL_KNOWN)

# `$$…$$`, `$…$` (not `\$`), `\(…\)`, `\[…\]`
_MATH = re.compile(r"(?<!\\)\$\$(.+?)(?<!\\)\$\$|(?<!\\)\$(.+?)(?<!\\)\$|\\\((.+?)\\\)|\\\[(.+?)\\\]", re.S)
_TAGS = re.compile(r"</?(?:super|sub)>")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_LETTER = r"A-Za-zα-ωΑ-Ωϑϕϖϱς"
_WORD = re.compile(rf"[{_LETTER}]+[′']*")
_OPERAND = re.compile(rf"[0-9{_LETTER}(\[{{\\]")

# ── unknown-command reporting ────────────────────────────────────────────────

_sink: contextvars.ContextVar = contextvars.ContextVar("latex_to_text_unknown", default=None)
_logged_outside: set = set()


@contextmanager
def collect_unknown(label: str = "export"):
    """Collect unknown commands while a paper is exported; log them once at the end (nested calls share one)."""
    if _sink.get() is not None:
        yield
        return
    token = _sink.set(set())
    try:
        yield
    finally:
        found = _sink.get()
        _sink.reset(token)
        if found:
            logger.warning("latex_to_text: %d unknown LaTeX command(s) printed as written in %s: %s",
                           len(found), label, ", ".join(sorted(found)[:40]))


def logs_unknown_commands(fn):
    """Decorator for an export entry point: unknown commands are logged once per call."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with collect_unknown(fn.__name__):
            return fn(*args, **kwargs)
    return wrapper


def _report_unknown(name: str) -> None:
    sink = _sink.get()
    if sink is not None:
        sink.add("\\" + name)
    elif name not in _logged_outside and len(_logged_outside) < 500:
        _logged_outside.add(name)
        logger.warning("latex_to_text: unknown LaTeX command printed as written: \\%s", name)


# ── helpers ──────────────────────────────────────────────────────────────────

def _strip_tags(s: str) -> str:
    """Scripts written as tags (markup=True) count like Unicode scripts: x<super>3</super> is the token x."""
    return _TAGS.sub("", re.sub(r"<(super|sub)>.*?</\1>", "", s))


def _balanced_parens(s: str) -> bool:
    if len(s) < 2 or s[0] not in "([" or s[-1] != {"(": ")", "[": "]"}[s[0]]:
        return False
    depth = 0
    for i, ch in enumerate(s):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
            if depth == 0 and i != len(s) - 1:
                return False
    return depth == 0


def is_atom(s: str, numerator: bool = False) -> bool:
    """One token: a number, a run of letters (AB, dx, π), a symbol, √ of a token, something already in brackets,
    each optionally with scripts / accents. A leading minus is allowed in a numerator (−a/b = (−a)/b)."""
    t = _strip_tags(s).strip()
    t = "".join(ch for ch in t if not unicodedata.combining(ch) and ch not in SCRIPT_CHARS and ch not in "′'")
    if not t:
        return bool(s.strip())
    if numerator and t[0] in "-−" and len(t) > 1:
        return is_atom(t[1:])
    if t[0] == "√":
        return is_atom(t[1:])
    if _NUMBER.fullmatch(t) or _WORD.fullmatch(t) or _balanced_parens(t):
        return True
    if len(t) > 2 and t[0] == t[-1] == "|" and t.count("|") == 2:      # |x − 3|
        return True
    return len(t) == 1 and not t.isspace() and t not in "+-−=<>/,;:|"


def _script(body: str, sup: bool, markup: bool) -> str:
    body = body.strip()
    if not body:
        return ""
    if body in ("°", "∘"):
        return "°"
    if body == "′" or set(body) <= {"′", "'"}:
        return "′" * len(body)
    if markup:
        tag = "super" if sup else "sub"
        return f"<{tag}>{body}</{tag}>"
    table = SUP if sup else SUB
    if all(ch in table for ch in body):
        return "".join(table[ch] for ch in body)
    mark = "^" if sup else "_"
    return f"{mark}{body}" if len(body) == 1 else f"{mark}({body})"


def _accent(body: str, name: str) -> str:
    mark = ACCENTS[name]
    t = body.strip()
    if not t:
        return t
    if name in ("overline", "underline") or (name == "bar" and len(t) > 1):
        return "".join(unicodedata.normalize("NFC", ch + mark) if not ch.isspace() else ch for ch in t)
    return t[:-1] + unicodedata.normalize("NFC", t[-1] + mark)


def _split_top(s: str, sep: str) -> list:
    """Split on `sep` outside braces (sep = '\\\\' for rows, '&' for columns)."""
    parts, depth, cur, i = [], 0, [], 0
    while i < len(s):
        if s[i] == "\\" and sep != "\\\\" and i + 1 < len(s):
            cur.append(s[i:i + 2])
            i += 2
            continue
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
        if depth == 0 and s.startswith(sep, i):
            parts.append("".join(cur))
            cur = []
            i += len(sep)
            continue
        cur.append(s[i])
        i += 1
    parts.append("".join(cur))
    return parts


# ── parser ───────────────────────────────────────────────────────────────────

class _Parser:
    def __init__(self, src: str, markup: bool, math: bool):
        self.s = src
        self.i = 0
        self.markup = markup
        self.math = math

    # small readers
    def _skip_spaces(self) -> None:
        blanks = " \t\n" if self.math else " \t"
        while self.i < len(self.s) and self.s[self.i] in blanks:
            self.i += 1

    def _next_nonspace(self) -> str:
        j = self.i
        while j < len(self.s) and self.s[j] in " \t":
            j += 1
        return self.s[j] if j < len(self.s) else ""

    def _raw_group(self) -> Optional[str]:
        """Raw text of the {…} group at the cursor (cursor moves past it), or None."""
        j = self.i
        while j < len(self.s) and self.s[j] == " ":
            j += 1
        if j >= len(self.s) or self.s[j] != "{":
            return None
        depth, k = 0, j
        while k < len(self.s):
            ch = self.s[k]
            if ch == "\\":
                k += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    self.i = k + 1
                    return self.s[j + 1:k]
            k += 1
        self.i = len(self.s)
        return self.s[j + 1:]

    def _sub(self, src: str, math: bool = True) -> str:
        return _Parser(src, self.markup, math).run()

    def arg(self) -> str:
        """One argument, converted: {group}, a command, or one character."""
        self._skip_spaces() if self.math else None
        if self.i >= len(self.s):
            return ""
        ch = self.s[self.i]
        if ch == "{":
            return self._sub(self._raw_group() or "")
        if ch == "\\":
            return self.command(standalone=True)
        self.i += 1
        return ch

    def _peek_command(self) -> str:
        m = re.match(r"\\([A-Za-z]+)", self.s[self.i:])
        return m.group(1) if m else ""

    # main loop
    def run(self) -> str:
        out: list = []
        while self.i < len(self.s):
            ch = self.s[self.i]
            if ch == "\\":
                name = self._peek_command()
                if name in ("choose", "over"):
                    self.i += 1 + len(name)
                    left = "".join(out).strip()
                    right = self._sub(self.s[self.i:])
                    self.i = len(self.s)
                    return self._binom(left, right) if name == "choose" else self._fraction(left, right, "", "")
                piece = self.command(out=out)
                if piece.startswith(" ") and out:          # a spaced operator: drop the source space before it
                    while out and not out[-1].strip(" \t"):
                        out.pop()
                    if out:
                        out[-1] = out[-1].rstrip(" \t")
                out.append(piece)
            elif not self.math:
                if ch in "^_" and self._text_script_ok(ch):
                    out.append(self.script(ch == "^", text_mode=True))
                else:
                    out.append(ch)
                    self.i += 1
            elif ch == "{":
                out.append(self._sub(self._raw_group() or ""))
            elif ch == "}":
                self.i += 1
            elif ch in "^_":
                out.append(self.script(ch == "^"))
            elif ch == "&":
                out.append(" ")
                self.i += 1
            else:
                out.append(ch)
                self.i += 1
        res = "".join(out)
        if self.math:
            res = re.sub(r"[ \t]{2,}", " ", res)
            res = re.sub(r"([(\[]) +", r"\1", res)
            res = re.sub(r" +([)\],])", r"\1", res).strip(" \t")
        return res

    # scripts
    def _text_script_ok(self, ch: str) -> bool:
        """Outside math only x^2, x^{…}, a_1, H_{2}: after a letter/digit/bracket, never in a run of '_'."""
        prev = self.s[self.i - 1] if self.i else ""
        nxt = self.s[self.i + 1] if self.i + 1 < len(self.s) else ""
        if not prev or not (prev.isalnum() or prev in ")]}′'") or prev == "_" or nxt == "_":
            return False
        if nxt == "{":
            return True
        if nxt.isdigit():
            return True
        after = self.s[self.i + 2] if self.i + 2 < len(self.s) else ""
        return nxt.isascii() and nxt.isalpha() and not (after.isalpha())

    def script(self, sup: bool, text_mode: bool = False) -> str:
        self.i += 1
        if text_mode and self.i < len(self.s) and self.s[self.i].isdigit():
            m = re.match(r"\d+", self.s[self.i:])
            self.i += m.end()
            body = m.group(0)
        else:
            body = self.arg()
        return _script(body, sup, self.markup)

    # fractions
    def _fraction(self, a: str, b: str, before: str, after: str) -> str:
        num = a.strip() if is_atom(a, numerator=True) else f"({a.strip()})"
        den = b.strip() if is_atom(b) else f"({b.strip()})"
        res = f"{num}/{den}"
        prev = before.rstrip()
        last_word = re.search(r"([A-Za-z]+)\s*$", prev)
        if self.math:
            factor_follows = bool(after[:1] and _OPERAND.match(after[:1]) and not self._after_is_operator())
        else:                                          # outside $…$ a following English word is not a factor
            factor_follows = bool(re.match(r"(?:[A-Z]{1,4}|[a-z]|\d|\(|\{)(?![A-Za-z])", after)
                                  or (after[:1] == "\\" and not self._after_is_operator()))
        wrap = (prev.endswith(("/", "÷"))
                or (last_word is not None and last_word.group(1) in FUNCS)
                or after[:1] in ("^", "_")
                or factor_follows)
        if wrap:
            return f"({res})"
        if prev and before[-1:].isdigit() and res[:1].isdigit():
            return " " + res          # mixed number 2\frac{1}{3} → "2 1/3"
        return res

    def _after_is_operator(self) -> bool:
        name = self._peek_command() if self._next_nonspace() == "\\" else ""
        return bool(name) and (name in BIN or name in REL or name in SPACES or name in ("right", "end", "qquad"))

    def _binom(self, n: str, r: str) -> str:
        n, r = n.strip(), r.strip()
        if self.markup:
            return f"<super>{n}</super>C<sub>{r}</sub>"
        if n and r and all(c in SUP for c in n) and all(c in SUB for c in r):
            return "".join(SUP[c] for c in n) + "C" + "".join(SUB[c] for c in r)
        return f"C({n}, {r})"

    # environments
    def _env(self, name: str) -> str:
        start = self.i
        depth, pos = 1, self.i
        opener, closer = "\\begin{" + name + "}", "\\end{" + name + "}"
        while depth and pos < len(self.s):
            nb, ne = self.s.find(opener, pos), self.s.find(closer, pos)
            if ne == -1:
                pos = len(self.s)
                break
            if nb != -1 and nb < ne:
                depth += 1
                pos = nb + len(opener)
            else:
                depth -= 1
                pos = ne + len(closer)
        body = self.s[start:(pos - len(closer)) if depth == 0 else pos]
        self.i = pos
        is_table = False
        if name in ("array", "tabular", "alignat", "alignat*"):
            spec = re.match(r"^\s*\{([^{}]*)\}", body)
            if spec:                                                     # column spec / count
                is_table = name in ("array", "tabular") and ("|" in spec.group(1) or "\\hline" in body)
                body = body[spec.end():]
        rows = [re.sub(r"^\s*\[[^\]]*\]", "", r) for r in _split_top(body, "\\\\")]   # "\\[2pt]" spacing
        rows = [r for r in rows if r.strip() and _strip_hline(r).strip()]
        cells = [[self._sub(_strip_hline(c)) for c in _split_top(r, "&")] for r in rows]
        if name in ENV_CASES:
            lines = [", ".join(c.strip().rstrip(",").strip() for c in row if c.strip()) for row in cells]
            return "{ " + "; ".join(lines) + " }"
        if name in ENV_LINES:
            return "\n".join(" ".join(c for c in row if c) for row in cells)
        if is_table:                                   # a ruled table (frequency tables): one row per line
            return "\n".join(" | ".join(c.strip() for c in row) for row in cells)
        lb, rb = ENV_BRACKETS.get(name, ("", ""))
        return lb + "; ".join(", ".join(row) for row in cells) + rb

    # commands
    def command(self, standalone: bool = False, out: Optional[list] = None) -> str:
        s = self.s
        start = self.i
        j = self.i + 1
        if j >= len(s):
            self.i = j
            return "\\"
        if s[j].isascii() and s[j].isalpha():
            k = j
            while k < len(s) and s[k].isascii() and s[k].isalpha():
                k += 1
            name = s[j:k]
        else:
            name = s[j]
            k = j + 1
        self.i = k
        before = "".join(out) if out is not None else ""
        if name not in COMMANDS:
            split = self._split_glued(name)
            if split is not None:
                return split
            _report_unknown(name)
            raw = s[start:self.i]
            while True:                               # keep its arguments exactly as written
                g = self._raw_group()
                if g is None:
                    break
                raw += "{" + g + "}"
            return raw
        return self._known(name, before, standalone)

    def _split_glued(self, name: str) -> Optional[str]:
        """"\\nLet" (a newline written as text) and "\\rightarrowFormula" (two words run together)."""
        if name[0] == "n" and (len(name) == 1 or name[1].isupper()):
            return "\n" + name[1:]
        for cut in range(len(name) - 1, 1, -1):
            head, tail = name[:cut], name[cut:]
            sym = ORD.get(head) or BIN.get(head) or REL.get(head) or (head if head in FUNCS else None)
            if sym and tail[0].isupper():
                return f" {sym} {tail}" if head in REL else f"{sym} {tail}"
        return None

    def _symbol_space(self) -> None:
        """The space that ends a command name ("\\triangle ABC") goes when an operand follows."""
        j = self.i
        while j < len(self.s) and self.s[j] == " ":
            j += 1
        if j == self.i or j >= len(self.s):
            return
        if self.math:
            if self.s[j].isalnum() or self.s[j] == "\\":
                self.i = j
        elif re.match(r"(?:[A-Z]{1,4}|[a-z]|\d+(?:\.\d+)?)(?![A-Za-z])", self.s[j:]):
            self.i = j                                 # "\triangle ABC" → △ABC, but "\pi is" keeps its space

    def _known(self, name: str, before: str, standalone: bool) -> str:
        if name == "n":
            return "\n"
        if name == "\\":
            return "\n"
        if name in SPACES:
            return SPACES[name]
        if name in DROP:
            if name in ("left", "right", "middle", "bigl", "bigr", "Bigl", "Bigr", "big", "Big", "bigg", "Bigg",
                        "biggl", "biggr", "Biggl", "Biggr"):
                self._skip_spaces()
                if self.i < len(self.s) and self.s[self.i] == ".":
                    self.i += 1
            return ""
        if name in DROP_WITH_ARG:
            self._raw_group()
            return ""
        if name == "circ":
            prev = before.rstrip()[-1:]
            if prev.isdigit():                         # 30\circ = 30°
                self._symbol_space()
                return "°"
            if standalone:                             # ^\circ → the caller turns ∘ into °
                return "∘"
            self._skip_spaces()
            return " ∘ "                               # f \circ g: composition
        if name in ORD:
            self._symbol_space()
            return ORD[name]
        if name in BIN:
            sym = BIN[name]
            prev = before.rstrip()
            self._skip_spaces()
            if name == "bmod":
                return " mod "
            if not prev or prev[-1] in "([{=<>,;:+-−×÷±∓·≤≥≠≈→⇒⇔∈|^_":
                return sym
            return f" {sym} "
        if name in REL:
            self._skip_spaces()
            return f" {REL[name]} "
        if name in FUNCS:
            self._skip_spaces()
            nxt = self.s[self.i] if self.i < len(self.s) else ""
            space = " " if (nxt.isalnum() or nxt in "\\{") and not (nxt == "\\" and self._peek_command() in
                                                                      ("left", "big", "Big", "bigl")) else ""
            return name + space
        if name == "mathbb":
            body = self.arg().strip()
            return "".join(BLACKBOARD.get(ch, ch) for ch in body)
        if name in TEXT_ARG:
            g = self._raw_group()
            res = self._sub(g, math=False) if g is not None else ""
            if res.endswith(" "):                      # "\text{cosec } x": one space, not two
                self._skip_spaces()
            return res
        if name in MATH_ARG:
            return self.arg()
        if name == "textcolor":
            self._raw_group()
            return self.arg()
        if name in ("textsuperscript", "textsubscript"):
            return _script(self.arg(), name == "textsuperscript", self.markup)
        if name in ACCENTS:
            return _accent(self.arg(), name)
        if name in FRACS:
            a = self.arg()
            b = self.arg()
            after = self.s[self.i:].lstrip(" ")
            return self._fraction(a, b, before, after)
        if name in BINOMS:
            n = self.arg()
            r = self.arg()
            return self._binom(n, r)
        if name == "sqrt":
            self._skip_spaces()
            index = ""
            if self.i < len(self.s) and self.s[self.i] == "[":
                end = self.s.find("]", self.i)
                end = len(self.s) if end == -1 else end
                index = self._sub(self.s[self.i + 1:end]).strip()
                self.i = end + 1
            x = self.arg().strip()
            body = f"√{x}" if is_atom(x) else f"√({x})"
            if index:
                body = _script(index, True, self.markup) + body
            if (self.s[self.i:self.i + 1] not in (" ", "\t") and _OPERAND.match(self._next_nonspace() or " ")
                    and not self._after_is_operator()):
                body += " "                            # √2 n, not √2n
            return body
        if name == "not":
            nxt = self.arg()
            negated = {"=": "≠", "∈": "∉", "∥": "∦", "⊆": "⊈", "|": "∤", "<": "≮", ">": "≯", "≤": "≰", "≥": "≱"}
            core = nxt.strip()
            return f" {negated[core]} " if core in negated else nxt + "\u0338"
        if name == "pmod":
            return f" (mod {self.arg().strip()})"
        if name in ("xrightarrow", "xleftarrow"):
            if self.i < len(self.s) and self.s[self.i] == "[":
                end = self.s.find("]", self.i)
                self.i = len(self.s) if end == -1 else end + 1
            label = self.arg().strip()
            arrow = "→" if name == "xrightarrow" else "←"
            return f" {arrow}({label}) " if label else f" {arrow} "
        if name in ("overset", "stackrel", "underset"):
            top = self.arg().strip()
            base = self.arg().strip()
            if top == "⌢":
                return "⌢" + base
            return base + _script(top, name != "underset", self.markup)
        if name == "begin":
            env = (self._raw_group() or "").strip()
            return self._env(env)
        if name == "end":
            self._raw_group()
            return ""
        return ""


def _strip_hline(s: str) -> str:
    return re.sub(r"\\(?:hline|cline\{[^}]*\})", "", s)


# ── public ───────────────────────────────────────────────────────────────────

def latex_to_text(text, markup: bool = False):
    """LaTeX in `text` → readable text. markup=True writes scripts as ReportLab <super>/<sub> tags (PDF)."""
    if not isinstance(text, str) or not text:
        return text
    if "\\" not in text and "$" not in text and "^" not in text and "_" not in text:
        return text
    out, pos = [], 0
    for m in _MATH.finditer(text):
        body = next(g for g in m.groups() if g is not None)
        if "\\" not in body and re.match(r"\d[\d,.]*\s", body) and body[-1:].isspace():
            continue                                   # "$5 and $10": two prices, not maths
        out.append(_Parser(text[pos:m.start()], markup, math=False).run())
        out.append(_Parser(body, markup, math=True).run())
        pos = m.end()
    out.append(_Parser(text[pos:], markup, math=False).run())
    return "".join(out)


# supported = every command this module converts; used by tests and the export check
SUPPORTED_COMMANDS = frozenset(c for c in COMMANDS if c.isalpha() and c not in ("n",))
