"""Official CBSE syllabus, as data: which chapters a class + subject has, in what order, under which unit, and
what is (not) assessed. The test generator lists chapters from here and gives the model the syllabus text of each
chapter, so a paper stays inside what the board examines.

Source: CBSE Curriculum 2026-27, Secondary, Science (Code 086), Class X —
https://cbseacademic.nic.in/web_material/CurriculumMain27/SecPart1/Science_SecP1_2026-27.pdf
(topic text below is CBSE's own wording, shortened only where marked). Chapter titles and numbers are those of the
rationalised NCERT Class X Science textbook (13 chapters).

Add another class / subject by adding an entry to SYLLABUS; everything else (chapter list, retrieval, prompt) picks
it up. A class + subject without an entry keeps the old behaviour (chapters as stored in ncert_chunks).
"""
from __future__ import annotations

import re
from typing import Optional

SESSION = "2026-27"

# Each chapter: number in the NCERT book, official title, names it is stored under in ncert_chunks / older clients
# (aliases), CBSE topic text, and what CBSE says is not assessed in the year-end examination.
_SCIENCE_10 = {
    "subject": "Science",
    "class_grade": "10",
    "source": "https://cbseacademic.nic.in/web_material/CurriculumMain27/SecPart1/Science_SecP1_2026-27.pdf",
    "theory_marks": 80,
    "units": [
        {"number": "I", "name": "Chemical Substances - Nature and Behaviour", "marks": 25, "chapters": [
            {"number": 1, "name": "Chemical Reactions and Equations", "aliases": [],
             "topics": "Chemical reactions, chemical equation, balanced chemical equation; types of chemical "
                       "reactions: combination, decomposition, displacement, double displacement, precipitation, "
                       "endothermic and exothermic reactions, oxidation and reduction."},
            {"number": 2, "name": "Acids, Bases and Salts", "aliases": ["Acids Bases and Salts"],
             "topics": "Acids and bases - definitions in terms of furnishing of H+ and OH- ions, identification "
                       "using indicators, chemical properties, examples and uses, neutralization; concept of pH "
                       "scale, importance of pH in everyday life; preparation and uses of sodium hydroxide, "
                       "bleaching powder, baking soda, washing soda and plaster of Paris.",
             "not_assessed": "Definition of pH relating to logarithm."},
            {"number": 3, "name": "Metals and Non-metals", "aliases": [],
             "topics": "Properties of metals and non-metals; reactivity series; formation and properties of ionic "
                       "compounds; basic metallurgical processes; corrosion and its prevention."},
            {"number": 4, "name": "Carbon and its Compounds", "aliases": ["Carbon and Its Compounds"],
             "topics": "Covalent bonds - formation and properties of covalent compounds; versatile nature of carbon; "
                       "hydrocarbons - saturated and unsaturated; homologous series; nomenclature of alkanes, "
                       "alkenes, alkynes and carbon compounds containing functional groups (halogens, alcohol, "
                       "ketones, aldehydes); chemical properties of carbon compounds (combustion, oxidation, "
                       "addition and substitution reactions); ethanol and ethanoic acid (only properties and uses); "
                       "soaps and detergents."},
        ]},
        {"number": "II", "name": "World of Living", "marks": 25, "chapters": [
            {"number": 5, "name": "Life Processes", "aliases": [],
             "topics": "'Living being'; basic concept of nutrition, respiration, transport and excretion in plants "
                       "and animals."},
            {"number": 6, "name": "Control and Coordination", "aliases": ["Control and Co-ordination"],
             "topics": "Tropic movements in plants; introduction of plant hormones; control and coordination in "
                       "animals: nervous system; voluntary, involuntary and reflex action; chemical coordination: "
                       "animal hormones."},
            {"number": 7, "name": "How do Organisms Reproduce?", "aliases": ["How do Organisms Reproduce"],
             "topics": "Reproduction in animals and plants (asexual and sexual); reproductive health - need and "
                       "methods of family planning; safe sex vs HIV/AIDS; child bearing and women's health."},
            {"number": 8, "name": "Heredity", "aliases": ["Heredity and Evolution"],
             "topics": "Heredity; Mendel's contribution - laws for inheritance of traits; sex determination: brief "
                       "introduction.",
             "not_assessed": "Evolution (acquired and inherited traits, speciation, fossils, human evolution) - "
                             "formative only."},
        ]},
        {"number": "III", "name": "Natural Phenomena", "marks": 12, "chapters": [
            {"number": 9, "name": "Light - Reflection and Refraction",
             "aliases": ["Light Reflection and Refraction", "Light – Reflection and Refraction"],
             "topics": "Reflection of light by curved surfaces; images formed by spherical mirrors, centre of "
                       "curvature, principal axis, principal focus, focal length, mirror formula, magnification; "
                       "refraction, laws of refraction, refractive index; refraction by spherical lenses, images "
                       "formed by lenses, lens formula, magnification, power of a lens; applications of spherical "
                       "mirrors and lenses.",
             "not_assessed": "Derivation of the mirror formula and of the lens formula."},
            {"number": 10, "name": "The Human Eye and the Colourful World",
             "aliases": ["The Human Eye and Colorful World", "Human Eye and Colorful World",
                         "The Human Eye and the Colorful World"],
             "topics": "Functioning of a lens in the human eye, defects of vision and their corrections; refraction "
                       "of light through a prism, dispersion of light, scattering of light, applications in daily "
                       "life.",
             "not_assessed": "Colour of the sun at sunrise and sunset."},
        ]},
        {"number": "IV", "name": "Effects of Current", "marks": 13, "chapters": [
            {"number": 11, "name": "Electricity", "aliases": [],
             "topics": "Electric current, potential difference; Ohm's law; resistance, resistivity, factors on which "
                       "the resistance of a conductor depends; series and parallel combination of resistors and "
                       "their applications in daily life; heating effect of electric current and its applications; "
                       "electric power, interrelation between P, V, I and R."},
            {"number": 12, "name": "Magnetic Effects of Electric Current", "aliases": [],
             "topics": "Magnetic field, field lines, field due to a current carrying conductor, field due to a "
                       "current carrying coil or solenoid; force on a current carrying conductor, Fleming's left hand "
                       "rule; direct current, alternating current, frequency of AC, advantage of AC over DC; domestic "
                       "electric circuits.",
             "not_assessed": "Electric motor, electromagnetic induction, electric generator - formative only."},
        ]},
        {"number": "V", "name": "Natural Resources", "marks": 5, "chapters": [
            {"number": 13, "name": "Our Environment", "aliases": [],
             "topics": "Ecosystem; environmental problems; ozone depletion; waste production and their solutions; "
                       "biodegradable and non-biodegradable substances."},
        ]},
    ],
    # Applies to every chapter (CBSE "Note for Teachers"). Periodic Classification of Elements is formative only,
    # but it is not one of the 13 chapters, so it is simply never listed.
    "general_not_assessed": "information in boxes of the NCERT book",
}

SYLLABUS = {("10", "science"): _SCIENCE_10}


def _key(class_grade, subject) -> tuple:
    return re.sub(r"\D", "", str(class_grade or "")), (subject or "").strip().lower()


def get(class_grade, subject) -> Optional[dict]:
    """The syllabus for a class + subject ("10", "Science"; "Class 10" works too), or None."""
    return SYLLABUS.get(_key(class_grade, subject))


def _norm(name: str) -> str:
    """Chapter name for comparison: case, punctuation, dashes and spelling of colour/color ignored."""
    s = (name or "").lower().replace("colour", "color").replace("co-ordination", "coordination")
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def chapters(syllabus: dict) -> list:
    """Every chapter in book order, each with its unit."""
    return [dict(ch, unit=u) for u in syllabus["units"] for ch in u["chapters"]]


def find_chapter(syllabus: dict, name: str) -> Optional[dict]:
    """The chapter called `name` (its official title or any alias), or None when it is not in the syllabus."""
    n = _norm(name)
    for ch in chapters(syllabus):
        if n == _norm(ch["name"]) or any(n == _norm(a) for a in ch["aliases"]):
            return ch
    return None


def official_name(syllabus: dict, name: str) -> str:
    ch = find_chapter(syllabus, name)
    return ch["name"] if ch else name


def stored_names(syllabus: dict, name: str) -> list:
    """Every name the chapter may be stored under (official title first, then aliases)."""
    ch = find_chapter(syllabus, name)
    return [ch["name"], *ch["aliases"]] if ch else [name]


# The prompt cuts every reference passage at settings.CONTEXT_CHARS_PER_CHUNK (750); the syllabus text must fit,
# so "not assessed" comes first and the whole text is kept under this (checked by a unit test).
REFERENCE_MAX_CHARS = 740


def chapter_reference(syllabus: dict, name: str) -> Optional[str]:
    """CBSE's syllabus text for one chapter, for the generation prompt (fits one reference slot)."""
    ch = find_chapter(syllabus, name)
    if not ch:
        return None
    not_assessed = "; ".join(x for x in (ch.get("not_assessed"), syllabus.get("general_not_assessed")) if x)
    return (f"CBSE {SESSION} syllabus, Class {syllabus['class_grade']} {syllabus['subject']}, Unit {ch['unit']['number']}, "
            f"Ch {ch['number']} {ch['name']}. Do NOT ask (not assessed): {not_assessed}. "
            f"Assessed: {ch['topics']}")
