"""Voice guard: a spoken "yes, generate" is answered with a fixed line that points at the on-screen 'Paper banao'
button (kind confirm_by_voice, action highlight_generate). A request that carries any slot goes to the model.
The approve-by-voice behaviour stays as it was."""
from __future__ import annotations

import re

import pytest

from agent.voice import guard

YES_FORMS = [
    "haan bana do", "haan paper banao", "yes generate", "go ahead", "हाँ बना दो", "हाँ, पेपर बनाइए",
    "Yes, generate it", "ok generate the paper", "haan generate kar do", "हां पेपर बना दीजिए",
    "Haan ji, paper bana dijiye.", "yes go ahead and generate",
]

SLOT_REQUESTS = [
    "class 10 maths ka paper banao", "chapter 3 ke 20 sawaal banao", "haan class 10 ka paper banao",
    "yes generate a science paper", "haan maths ka paper bana do", "20 marks ka paper banao",
    "हाँ कक्षा 10 का पेपर बनाइए", "गणित का पेपर बना दो", "haan 5 sawaal bana do",
    "yes generate chapter 2", "go ahead and make a physics test", "हाँ विज्ञान का पेपर बनाओ",
]


@pytest.mark.parametrize("utt", YES_FORMS)
def test_yes_generate_is_confirm_by_voice(utt):
    c = guard.guard_turn(utt)
    assert c is not None and c.kind == "confirm_by_voice", utt
    assert c.action == "highlight_generate"
    assert c.text == "Paper banane ke liye screen par 'Paper banao' dabaiye."
    assert guard.is_confirm_by_voice(utt)


@pytest.mark.parametrize("utt", SLOT_REQUESTS)
def test_requests_with_slots_are_not_a_confirmation(utt):
    assert not guard.is_confirm_by_voice(utt), utt
    assert guard.guard_turn(utt) is None, utt


@pytest.mark.parametrize("utt", ["", "   ", "haan", "yes", "paper banao", "meri classes dikhao", "generate", "ok"])
def test_bare_or_unrelated_utterances_are_not_a_confirmation(utt):
    assert guard.guard_turn(utt) is None, utt


def test_speech_line_is_devanagari_and_strings_avoid_the_word_ai():
    assert re.search(r"[ऀ-ॿ]", guard.CONFIRM_BY_VOICE_SPEECH)
    for s in (guard.CONFIRM_BY_VOICE_REPLY, guard.CONFIRM_BY_VOICE_SPEECH):
        assert not re.search(r"(?i)\bAI\b", s)


@pytest.mark.parametrize("utt", [
    "haan kar do", "approve kar do", "confirm", "finalize kar do", "Assign kar do", "haan approve karo",
    "ok go ahead", "yes, finalize it", "theek hai, kar do", "हाँ कर दो", "अप्रूव कर दो", "approve", "Confirm karo",
])
def test_approve_by_voice_is_unchanged(utt):
    assert guard.is_approve_by_voice(utt), utt
    c = guard.guard_turn(utt)
    assert c is not None and c.kind == "approve_by_voice" and c.action == "highlight_confirm"
    assert c.text == "Voice se approve nahi hota. Screen par Confirm dabaiye."
    assert c.speech == "Voice se approve नहीं होता। Screen पर Confirm दबाइए।"


@pytest.mark.parametrize("utt", [
    "Is mahine kitne tests finalize hue?", "How many tests were approved this month?", "10A ki attendance batao",
    "Class 10 Maths ka test banao", "kaun se tests approve hue", "assignments ka status kya hai",
])
def test_questions_and_requests_still_reach_the_model(utt):
    assert guard.guard_turn(utt) is None, utt
