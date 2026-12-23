"""Deterministic guards that run BEFORE the model sees a spoken message (Phase 2: noise + scope).

approve-by-voice: "haan kar do", "approve kar do", "confirm", "finalize kar do", "assign kar do" … never reach the
agent loop (which could turn them into a finalize/assign approval request). The turn answers with a fixed sentence
and a `ui_action highlight_confirm` so the user taps the on-screen Confirm. Nothing is written.

confirm-by-voice: a bare "haan bana do" / "yes generate" / "go ahead" (no class, subject, chapter or number) answers with
a fixed line and `ui_action highlight_generate`, so the user taps the on-screen 'Paper banao'. Nothing is generated.

The patterns are deliberately narrow: a QUESTION that merely contains the word ("is mahine kitne tests finalize
hue?") is not an approval and goes to the model as usual. A refusal is always safe (no write), a false positive only
costs the user one retry, so short imperative utterances lean towards refusing.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

APPROVE_BY_VOICE_REPLY = "Voice se approve nahi hota. Screen par Confirm dabaiye."
APPROVE_BY_VOICE_SPEECH = "Voice se approve नहीं होता। Screen पर Confirm दबाइए।"

_VERB = r"(?:approve|confirm|finali[sz]e|final|assign|publish|lock)"
_DO = r"(?:kar\s*do|kar\s*dijiye|kar\s*dena|kardo|karo|karen|karein|kijiye|kar\s*de|do\s+it|go\s+ahead|proceed)"
_YES = r"(?:haan|haa|ha|han|hanji|ok|okay|yes|yeah|theek\s*hai|thik\s*hai|sahi\s*hai|bilkul|zaroor|ji)"
_PATTERNS = [
    re.compile(rf"(?i)\b{_VERB}\s+{_DO}\b"),                 # approve kar do / finalize kar do / assign karo
    re.compile(rf"(?i)\b{_DO}\s+{_VERB}\b"),                 # kar do approve
    re.compile(rf"(?i)^\W*{_YES}[\s,!.]*{_DO}\b"),           # haan kar do / ok go ahead / theek hai karo
    re.compile(rf"(?i)^\W*{_YES}[\s,!.]*{_VERB}\b"),         # haan approve / yes confirm
    re.compile(rf"(?i)\b(?:approve|confirm|finali[sz]e)\s+(?:it|this|the\s+(?:test|paper)|kar|karo|test|paper)\b"),
    re.compile(r"(?i)(?:हाँ|हां|ठीक\s*है)\s*(?:कर\s*दो|करो|कर\s*दीजिए)|अप्रूव\s*कर|कन्फर्म\s*कर|फाइनल\s*कर|असाइन\s*कर"),
]
# a whole utterance that is just the verb (one to three words): "approve", "confirm karo", "finalize"
_SHORT = re.compile(rf"(?i)^\W*(?:{_YES}[\s,]*)?{_VERB}(?:\s+(?:it|karo|kar|please))?\W*$")
_QUESTION = re.compile(r"(?i)\b(kitn[aei]|how\s+many|kaun|which|kya\s+hua|hue|hui|were|was|status)\b|\?\s*$")


CONFIRM_BY_VOICE_REPLY = "Paper banane ke liye screen par 'Paper banao' dabaiye."
CONFIRM_BY_VOICE_SPEECH = "पेपर बनाने के लिए स्क्रीन पर 'पेपर बनाओ' दबाइए।"

# confirm-by-voice: a bare "yes, generate" must never reach the model (it has no slots to build a paper from and
# would answer with a made-up one); it points at the on-screen generate button. The match is a WHOLE-utterance
# vocabulary check: every word must be a yes word, a generate word or a filler, so a request that carries any slot
# (class, subject, chapter, count, marks, a digit ...) has an unknown word and falls through to the model.
_CONF_YES = {
    "haan", "haa", "ha", "han", "hanji", "ji", "ok", "okay", "yes", "yeah", "yep", "yup", "sure", "bilkul", "zaroor",
    "theek", "thik", "hai", "please", "plz", "pls",
    "हाँ", "हां", "हा", "जी", "ठीक", "है", "बिल्कुल", "जरूर", "ओके", "येस", "प्लीज",
}
_CONF_GEN = {
    "generate", "generated", "create", "make", "bana", "banao", "banado", "banaiye", "banaiyega", "banaye", "banaie",
    "banade", "banana", "bana-do", "banaiyen",
    "बना", "बनाओ", "बनादो", "बनाइए", "बनाइये", "बनाएं", "बनाए", "बनाइएगा", "बनाना", "जनरेट",
}
_CONF_FILL = {
    "paper", "pepar", "test", "exam", "it", "this", "the", "a", "ye", "yeh", "isko", "ise", "ab", "abhi", "now", "jaldi",
    "to", "toh", "na", "fir", "phir", "then", "and", "bas", "kar", "karo", "karein", "karen", "kardo", "do", "de", "dena",
    "dijiye", "dijiyega", "kijiye", "lets", "let's", "go", "ahead",
    "पेपर", "टेस्ट", "परीक्षा", "कर", "करो", "करें", "दो", "दे", "देना", "दीजिए", "दीजिये", "दीजिएगा", "कीजिए", "कीजिये",
    "अब", "अभी", "इसे", "इसको", "ये", "यह", "तो", "फिर", "बस", "ना", "जल्दी",
}
_CONF_VOCAB = _CONF_YES | _CONF_GEN | _CONF_FILL
# belt and braces: any of these means the user is asking for a specific paper, never a bare confirmation
_SLOT_WORD = re.compile(
    r"(?i)\b(?:class|klass|grade|std|standard|kaksha|chapter|ch|adhyay|sawaal|sawal|question|questions|marks|mcq|"
    r"maths?|mathematics|ganit|science|vigyan|physics|chemistry|biology|english|hindi|sst|social|history|geography|"
    r"civics|economics|computer|sanskrit|easy|medium|hard|difficult|total)\b"
    r"|कक्षा|क्लास|अध्याय|सवाल|प्रश्न|अंक|गणित|विज्ञान|भौतिक|रसायन|जीव|अंग्रेज़ी|अंग्रेजी|हिंदी|हिन्दी|इतिहास|भूगोल|संस्कृत|आसान|कठिन"
)
# letters, digits and Devanagari signs; the danda (U+0964/0965) is punctuation
_CONF_SPLIT = re.compile(r"[^\wऀ-ॣ०-ॿ'-]+")


def is_confirm_by_voice(text: str) -> bool:
    t = (text or "").replace("़", "").lower().strip()  # drop the Devanagari nukta: ज़रूर == जरूर
    if not t or re.search(r"\d", t) or _SLOT_WORD.search(t):
        return False
    words = [w for w in _CONF_SPLIT.split(t) if w]
    if not words or len(words) > 8 or any(w not in _CONF_VOCAB for w in words):
        return False
    has_gen = any(w in _CONF_GEN for w in words)
    has_yes = any(w in _CONF_YES for w in words)
    has_go = any(a == "go" and b == "ahead" for a, b in zip(words, words[1:]))
    # "yes, go ahead" / "ok go ahead" alone stay an approve-by-voice utterance (unchanged); "go ahead" alone and
    # anything with an explicit generate word counts here
    return (has_gen and (has_yes or has_go)) or (has_go and not has_yes)


@dataclass(frozen=True)
class Canned:
    kind: str          # "approve_by_voice" | "confirm_by_voice"
    text: str          # shown
    speech: str        # spoken
    action: str        # ui_action.action


def is_approve_by_voice(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    if _SHORT.match(t):
        return True
    if _QUESTION.search(t):
        return False  # a question about approvals / finalised tests is data, not an instruction
    return any(p.search(t) for p in _PATTERNS)


def guard_turn(text: str) -> Optional[Canned]:
    # confirm first: it only matches vocabulary-only generate utterances, which approve never claimed
    # ("yes go ahead and generate"); approve-only phrases ("haan kar do", "ok go ahead") fall through unchanged
    if is_confirm_by_voice(text):
        return Canned("confirm_by_voice", CONFIRM_BY_VOICE_REPLY, CONFIRM_BY_VOICE_SPEECH, "highlight_generate")
    if is_approve_by_voice(text):
        return Canned("approve_by_voice", APPROVE_BY_VOICE_REPLY, APPROVE_BY_VOICE_SPEECH, "highlight_confirm")
    return None
