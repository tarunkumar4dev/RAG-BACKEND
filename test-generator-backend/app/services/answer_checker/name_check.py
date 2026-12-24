"""
Name written on the sheet vs the roster name of the row it was filed under (incident D4: "Name - Arjun" on a copy
filed as "Vivaan"). No extra model call: the grade prompt already asks for student_info.name; this keeps it.

Deliberately forgiving: Hindi/English spellings (Preeti / Priti, Verma / Varma, Shreya / Sreya), Devanagari on the
sheet against a Latin roster name (अर्जुन / Arjun), initials (A. Sharma, Aarav S.), Mohd / Mohammad. It flags only a
clear mismatch — and a different FIRST name with the same surname (a sibling) is a mismatch.
"no_name" (nothing readable written) never warns.
"""

import re
import unicodedata

VERSION = 1

_DEV_CONS = {"क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n", "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "n",
             "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n", "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
             "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m", "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh",
             "ष": "sh", "स": "s", "ह": "h", "ळ": "l", "क़": "q", "ख़": "kh", "ग़": "g", "ज़": "z", "ड़": "r", "ढ़": "rh",
             "फ़": "f"}
_DEV_VOW = {"अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo", "ऋ": "ri", "ए": "e", "ऐ": "ai", "ओ": "o",
            "औ": "au", "ऑ": "o"}
_DEV_MATRA = {"ा": "aa", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo", "ृ": "ri", "े": "e", "ै": "ai", "ो": "o", "ौ": "au",
              "ॅ": "e", "ॉ": "o"}
_VIRAMA, _NUKTA = "्", "़"
_NASAL = {"ं": "n", "ँ": "n", "ः": "h"}

_NOISE = {"name", "naam", "nam", "student", "roll", "no", "class", "sec", "section", "div", "mr", "ms", "miss", "kumari",
          "km", "shri", "sri", "smt", "master", "std"}
_MOHD = {"md", "mohd", "mohammad", "mohammed", "muhammad", "mohamad", "mohmmad", "mohamed", "muhammed"}


def transliterate(text: str) -> str:
    """Basic Devanagari → Latin (inherent 'a', matras, virama, end-of-word schwa dropped). Latin passes through."""
    s = unicodedata.normalize("NFC", str(text or ""))
    out, pending_a = [], False
    i = 0
    while i < len(s):
        ch = s[i]
        nxt = s[i + 1] if i + 1 < len(s) else ""
        if nxt == _NUKTA and (ch + nxt) in _DEV_CONS:
            ch, i = ch + nxt, i + 1
            nxt = s[i + 1] if i + 1 < len(s) else ""
        if ch in _DEV_CONS:
            if pending_a:
                out.append("a")
            out.append(_DEV_CONS[ch])
            pending_a = True
        elif ch in _DEV_MATRA:
            out.append(_DEV_MATRA[ch])
            pending_a = False
        elif ch == _VIRAMA:
            pending_a = False
        elif ch in _NASAL:
            if pending_a:
                out.append("a")
            out.append(_NASAL[ch])
            pending_a = False
        elif ch in _DEV_VOW:
            if pending_a:
                out.append("a")
            out.append(_DEV_VOW[ch])
            pending_a = False
        else:
            pending_a = False                  # word end: the inherent vowel is not spoken ("राहुल" → "rahul")
            out.append(ch)
        i += 1
    return "".join(out)


def _key(token: str) -> str:
    t = token.lower()
    for a, b in (("chh", "c"), ("ch", "c"), ("ph", "f"), ("sh", "s"), ("kh", "k"), ("gh", "g"), ("th", "t"), ("dh", "d"),
                 ("bh", "b"), ("jh", "j"), ("ck", "k"), ("w", "v"), ("z", "j"), ("q", "k"), ("x", "ks"), ("y", "i"),
                 ("ee", "i"), ("oo", "u"), ("aa", "a"), ("ii", "i"), ("uu", "u")):
        t = t.replace(a, b)
    t = re.sub(r"(.)\1+", r"\1", t)
    if len(t) > 3 and t.endswith("a"):
        t = t[:-1]
    return t


def _skeleton(key: str) -> str:
    return key[:1] + re.sub(r"[aeiou]", "", key[1:])


def _lev(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def tokens(name: str) -> list:
    words = re.findall(r"[a-z]+", unicodedata.normalize("NFKD", transliterate(name)).encode("ascii", "ignore")
                       .decode().lower())
    out = []
    for w in words:
        if w in _NOISE or (len(w) > 1 and set(w) <= set("ivx")):
            continue
        out.append("mhd" if w in _MOHD else w)
    return out


def same(a: str, b: str) -> bool:
    """Two name tokens that are the same name, spelt differently."""
    if len(a) == 1 or len(b) == 1:
        return a[0] == b[0]
    ka, kb = _key(a), _key(b)
    if ka == kb:
        return True
    sa, sb = _skeleton(ka), _skeleton(kb)
    if len(sa) >= 2 and sa == sb:
        return True
    return min(len(ka), len(kb)) >= 5 and _lev(ka, kb) <= 1


def check(on_sheet, roster) -> str:
    """"match" | "mismatch" | "no_name"."""
    if not clean_name(on_sheet):
        return "no_name"
    s = [t for t in tokens(on_sheet or "")]
    r = [t for t in tokens(roster or "") if len(t) > 1]
    if not s or not r:
        return "no_name"
    full = [t for t in s if len(t) > 1]
    inits = [t for t in s if len(t) == 1]
    r_first = next((t for t in r if t != "mhd"), r[0])
    if not full:                                   # only initials: "A. S."
        return "match" if inits[0] == r_first[0] else "mismatch"
    if len(r) == 1 or (len(full) == 1 and not inits):
        return "match" if any(same(f, x) for f in full for x in r) else "mismatch"
    if any(same(f, r_first) for f in full if f != "mhd"):
        return "match"
    rest = [x for x in r if x != r_first and x != "mhd"]
    if any(i == r_first[0] for i in inits) and any(same(f, x) for f in full for x in rest):
        return "match"                             # "A. Sharma" for "Aarav Sharma"
    return "mismatch"


def clean_name(raw) -> str:
    """What the grader read as the student's name, fit to store: trimmed, one line, ≤ 60 chars; "" when nothing
    readable (empty, [illegible], no letters)."""
    s = re.sub(r"\s+", " ", str(raw or "")).strip()
    if not s or "illegible" in s.lower() or not re.search(r"[^\W\d_]", s):
        return ""
    return s[:60]


def for_result(result: dict, roster_name) -> dict:
    """{"name_on_sheet", "name_check"} to store on ai_result (teacher-facing). Empty dict when nothing was read."""
    info = result.get("student_info") if isinstance(result.get("student_info"), dict) else {}
    name = clean_name(info.get("name"))
    if not name:
        return {}
    return {"name_on_sheet": name,
            "name_check": {"status": check(name, roster_name), "roster": str(roster_name or "")[:120],
                           "version": VERSION}}
