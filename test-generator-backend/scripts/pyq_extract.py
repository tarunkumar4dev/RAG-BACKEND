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
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pyq_meta  # noqa: E402

API ="https://generativelanguage.googleapis.com/v1beta/models"
DATA_DIR = ROOT / "data" / "pyq"
# This published collection predates variant-specific folders and question IDs.
COMBINED_MATHS_DIR = DATA_DIR / "mathematics_10_2025"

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

# Class 12 Chemistry (CBSE 043, 70 marks): the ten textbook chapters, names copied byte for byte from ncert_questions
# (read-only query, 26 Dec 2026; identical to the names of the 131 Chemistry PYQ rows already loaded from commit
# 752bcbc of add/pyq-chemistry-2026, whose hints and paper layout are ported here to the current PAPERS shape).
CHAPTERS[("chemistry", "12")] = {
    "Solutions":
        "concentration terms (molarity, molality, mole fraction), Henry's law, Raoult's law, ideal/non-ideal "
        "solutions, deviations, azeotropes, colligative properties (lowering of vapour pressure, elevation of "
        "boiling point, depression of freezing point, osmotic pressure, isotonic, reverse osmosis), van't Hoff "
        "factor, abnormal molar mass, association/dissociation",
    "Electrochemistry":
        "galvanic cells, electrode potential, E°cell, Nernst equation, ΔG° and K from E°, conductivity, molar "
        "and limiting molar conductivity, Kohlrausch's law, degree of dissociation, products of electrolysis, "
        "Faraday's laws, batteries (dry, mercury, lead storage), fuel cells, corrosion",
    "Chemical Kinetics":
        "rate of reaction, rate law, order and molecularity, integrated rate equations, half-life, zero/first/"
        "pseudo first order, Arrhenius equation, activation energy, collision theory, effective collisions",
    "The d- and f-Block Elements":
        "transition elements, electronic configuration, oxidation states, E° trends, ionisation and atomisation "
        "enthalpy, melting points, magnetic moment, colour, catalytic property, interstitial compounds, alloys, "
        "KMnO4, K2Cr2O7, chromate–dichromate, lanthanoids, actinoids, lanthanoid contraction",
    "Coordination Compounds":
        "Werner's theory, ligands (denticity, ambidentate, chelate), coordination number, IUPAC names and "
        "formulas, isomerism, valence bond theory, hybridisation, crystal field theory, splitting, magnetic "
        "behaviour, colour, chelate effect, double salt vs complex, complexes in biological systems",
    "Haloalkanes and Haloarenes":
        "SN1/SN2, reactivity towards nucleophilic substitution, elimination, Wurtz/Fittig, Finkelstein, "
        "chirality, racemisation, haloarene reactivity, ortho/para direction by halogen, chloroform/phosgene, "
        "ambident nucleophiles, KCN vs AgCN, Grignard reagent preparation, IUPAC names of halides",
    "Alcohols, Phenols and Ethers":
        "acidity of alcohols and phenols, Lucas test, dehydration and its mechanism, oxidation of alcohols, "
        "Reimer–Tiemann, Kolbe, aspirin, nitration/bromination of phenol, ethers, Williamson synthesis, "
        "cleavage of ethers by HI, anisole reactions, hydroboration, boiling points of alcohols",
    "Aldehydes, Ketones and Carboxylic Acids":
        "nucleophilic addition, reactivity towards HCN, iodoform, Tollens'/Fehling's tests, aldol, Cannizzaro, "
        "Rosenmund, Stephen, Etard, Clemmensen/Wolff–Kishner, HVZ, 2,4-DNP, semicarbazone, acetal, acidity "
        "of carboxylic acids, alpha-hydrogen acidity, conversions to/from carbonyl compounds",
    "Amines":
        "basicity and pKb order, Hinsberg reagent, carbylamine, Gabriel phthalimide, Hoffmann bromamide, "
        "reduction of nitro compounds/nitriles/amides, diazonium salts and their reactions, azo coupling, "
        "acetylation and nitration of aniline, boiling points and solubility of amines",
    "Biomolecules":
        "glucose structure and evidence, open-chain/cyclic, anomers, reducing sugars, sucrose/lactose/maltose, "
        "starch (amylose/amylopectin), cellulose, glycogen, amino acids (essential, acidic/basic), peptide bond, "
        "protein structures, denaturation, vitamins, nucleic acids (DNA/RNA, nucleoside/nucleotide)",
}

# Class 12 Physics (CBSE 042) and Biology (044): names copied byte for byte from ncert_questions (26 Dec 2026), the
# same names the PYQ rows already in the bank use.
CHAPTERS[("physics", "12")] = {
    "Electric Charges and Fields": "Coulomb's law, electric field and field lines, dipole, Gauss's law and its uses",
    "Electrostatic Potential and Capacitance":
        "potential, equipotential surfaces, dipole in a field, capacitors, dielectrics, energy stored",
    "Current Electricity":
        "drift velocity, Ohm's law, resistivity, cells, Kirchhoff's laws, Wheatstone bridge, meter bridge, potentiometer",
    "Moving Charges and Magnetism":
        "Lorentz force, Biot-Savart, Ampere's law, solenoid, force between wires, torque on a loop, cyclotron, "
        "galvanometer, ammeter and voltmeter",
    "Magnetism and Matter": "bar magnet, magnetic dipole, Earth's magnetism, dia/para/ferromagnetism, hysteresis",
    "Electromagnetic Induction (EMI)":
        "Faraday's and Lenz's laws, motional emf, eddy currents, self and mutual inductance",
    "Alternating Current (AC)":
        "rms values, LCR circuits, resonance, power factor, transformer, LC oscillations, AC generator",
    "Electromagnetic Waves (EM Waves)": "displacement current, properties and spectrum of electromagnetic waves",
    "Ray Optics and Optical Instruments":
        "reflection, refraction, total internal reflection, lenses, lens maker's formula, prism, microscope, telescope",
    "Wave Optics": "Huygens principle, interference, Young's experiment, diffraction, polarisation, Brewster's law",
    "Dual Nature of Radiation and Matter":
        "photoelectric effect, Einstein's equation, de Broglie wavelength, Davisson-Germer",
    "Atoms": "Rutherford and Bohr models, hydrogen spectrum, energy levels",
    "Nuclei": "nuclear size, mass defect, binding energy, radioactivity, fission and fusion",
    "Semiconductor Electronics Materials, Devices and Simple Circuits":
        "p-n junction, diode, rectifier, Zener, LED, photodiode, solar cell, logic gates, transistor",
}
CHAPTERS[("biology", "12")] = {
    "Sexual Reproduction in Flowering Plants":
        "flower, pollination, double fertilisation, endosperm, embryo, seed, apomixis, polyembryony",
    "Human Reproduction":
        "male and female reproductive systems, gametogenesis, menstrual cycle, fertilisation, implantation, pregnancy, "
        "parturition, lactation",
    "Reproductive Health":
        "contraception, MTP, STDs, infertility, ART (IVF, ZIFT, GIFT, ICSI, AI), amniocentesis, population control",
    "Principles of Inheritance and Variation":
        "Mendel's laws, incomplete dominance, co-dominance, multiple alleles, sex determination, linkage, "
        "pedigree, genetic disorders",
    "Molecular Basis of Inheritance":
        "DNA structure, replication, transcription, genetic code, translation, lac operon, Human Genome Project, "
        "DNA fingerprinting",
    "Evolution": "origin of life, evidence, Darwin, Hardy-Weinberg, adaptive radiation, human evolution",
    "Human Health and Disease":
        "pathogens, immunity, vaccination, allergy, AIDS, cancer, drugs and alcohol abuse",
    "Microbes in Human Welfare":
        "household and industrial products, sewage treatment, biogas, biocontrol agents, biofertilisers",
    "Biotechnology Principles and Processes":
        "recombinant DNA technology, restriction enzymes, vectors, PCR, gel electrophoresis, bioreactors",
    "Biotechnology and its Applications":
        "Bt crops, RNAi, gene therapy, transgenic animals, biopiracy, insulin, molecular diagnosis",
    "Organisms and Populations":
        "ecology, adaptations, population attributes, growth models, life history, interactions between species",
    "Ecosystem":
        "structure and function, productivity, decomposition, energy flow, ecological pyramids, succession, "
        "nutrient cycling, ecosystem services",
    "Biodiversity and Conservation":
        "patterns of biodiversity, species-area relationship, loss of biodiversity, conservation, hotspots, "
        "Ramsar, sacred groves",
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


def schema(chapters: list, parts: list = ("A", "B-I", "B-II"), figures: bool = False) -> dict:
    """figures: ask, per question, whether it has a printed figure (cut from the page by scripts/pyq_figures.py)."""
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
                        **({"figure": {"type": "BOOLEAN"}} if figures else {}),
                    },
                    "required": ["question_number", "part", "chapter", "question_type", "marks", "difficulty",
                                 "en", "hi", "answer"] + (["figure"] if figures else []),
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

MATHEMATICS_RULES = """- Write EVERY mathematical expression in LaTeX between dollar signs, e.g. $x^2 + 5x + 6 = 0$, $\\frac{a}{b}$,
  $\\sqrt{3}$, $\\angle ABC = 90^\\circ$; a LaTeX command (backslash) is never written outside $...$, and words stay
  plain text outside the dollars.
- Include every MCQ choice without (A)/(B) prefix in options[]; [] for subjective questions.
- question_type: mcq (1 mark), short_answer (2 or 3 marks), long_answer (4 or 5 marks), case_study (4 marks).
- part: the section letter the question is printed in ("A" … "E"); a Term 2 paper has only some of them.
- An internal choice ("… OR …", अथवा) is TWO questions: question_number "21(a)" and "21(b)" (lower-case letters). A case-based
  question (a passage, then (i), (ii), … with their own marks) is ONE question of type case_study; an "OR" inside one of
  its sub-questions stays in its text.
- Leave OUT a question that cannot be answered without its figure ("in the adjoining figure", a drawn network, a graph,
  a table that is a picture): never write a placeholder like "[Diagram omitted]". Keep a question that gives all its data
  in words or in a table.
- answer: for mcq the letter of the correct option, a colon, and the option; for every other type the working a CBSE
  marking scheme would accept, short, with the final value; for a case_study the answer to each sub-question."""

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
  inside its text as "(iii) (a) … OR (b) …" — even when the paper prints it as "(iii) (A) … अथवा/OR (iii) (B) …":
  Q37, Q38 and Q39 are therefore never split into 37(a) / 37(b); the answer then gives both alternatives.
- Internal choices of the other questions ("(A) … OR (B) …", printed in capitals or not) are two questions whose
  question_number always uses lower-case letters: "23(a)" and "23(b)", never "23(A)".
- question_type: mcq (1-mark choice questions, including assertion-reason), short_answer (2 or 3 marks),
  long_answer (5 marks), case_study.
- answer: for mcq, the letter of the correct option, a colon, and one short line of working. For every other type,
  the points a CBSE marking scheme would accept, one point per mark as short lines (the final value with its unit
  for a numerical; for a case_study the answer to each sub-question). Work it out carefully; if the printed
  question is ambiguous say so."""

CHEMISTRY_TEXT_RULES = (
    "Copy the wording exactly as printed (do not paraphrase, do not translate). Write chemistry as plain text the "
    "way it is printed: formulas with inline digits (H2SO4, C6H5NH2, [Co(NH3)6]3+, Zn2+(aq), 2OH–(aq)); when a "
    "charge follows a subscript digit put ^ before the charge (Cr2O7^2–, MnO4^–, SO4^2–); E° as E°, E°(cell), "
    "E°(Cu2+/Cu); ΔrG°, Λm°, λ°, α, Δ, ⇌ as these characters; units as printed (mol L–1, K kg mol–1, "
    "S cm2 mol–1). Reaction arrows as →, with reagents/conditions in brackets after the arrow, e.g. "
    "\"CH3CONH2 →(NaOBr) A →(C6H5COCl, base) B\". A structure drawn in the paper (a benzene, cyclohexane or "
    "naphthalene ring with groups) is written as a condensed formula, e.g. O2N–C6H4–NH2 (para), C6H5–CH2NH2, "
    "C6H11–CH2OH, C10H7–N(CH3)2, cyclohexanone as C6H10O (cyclohexanone). Keep 'Given :' data and atomic numbers "
    "in the text. Put every data table inside the text as a markdown table at the place it appears (header row, "
    "|---| separator, one row per printed line). List sub-parts (a), (b), (i), (ii), (I), (II)… on separate lines. "
    "Do not include the question number or the marks in the text."
)

# Class 12 Chemistry, 33 questions, 70 marks: A 1-16 (1 mark), B 17-21 (2), C 22-28 (3), D 29-30 (case, 4), E 31-33 (5).
CHEMISTRY_RULES = """- part: the section letter, "A" (Q1–16), "B" (Q17–21), "C" (Q22–28), "D" (Q29–30), "E" (Q31–33).
- A question printed for Visually Impaired candidates only is its own question: question_number "21(VI)".
- Parts (a) and (b) with NO "OR" line between them and a margin mark like "1+1" or "1 + 2" are both compulsory:
  that is ONE question (plain number, e.g. "18"), marks = the sum (2, 3), both parts in its text. Only a line
  "OR" / "अथवा" between the parts makes two questions "18(a)" and "18(b)", each with the marks printed once.
- A case-based question (Section D: a passage, then (a), (b), (c)) is ONE question of type case_study with the
  passage and all sub-questions in the text; its marks are the total printed for it (4). An "OR" INSIDE a
  case-based question (e.g. "(b) … OR (b) …") does NOT split it: keep both alternatives in the text, with the
  word OR (अथवा in hi) on its own line between them.
- Questions 13–16 are assertion–reason questions. The four answer codes (A)–(D) are printed once, above Q13:
  copy those four codes as the options of EACH of Q13, 14, 15 and 16 (the hi options from the Hindi codes).
  The text is "Assertion (A) : … " then a new line "Reason (R) : …" (hi: "अभिकथन (A) : …", "कारण (R) : …").
- If the four options of an MCQ are graphs or pictures that cannot be written as text, leave that question out.
- question_type: mcq (all 1-mark questions, Q1–16), short_answer (2 or 3 marks), long_answer (5 marks),
  case_study (Section D).
- marks: as printed on the right margin ("2 × 1" means 2, "3 + 2" means 5).
- answer: for mcq, the letter of the correct option, a colon, and one short line of reasoning or working,
  e.g. "B: CaCl2 gives i = 3, the largest ΔTf". For assertion–reason, the code letter and why. For every other
  type, a short answer key: the key equations, products, structures (condensed formulas) and final numerical
  values with units — for an alternative with sub-parts, one line per sub-part. Work it out carefully; if the
  printed question is ambiguous or flawed say so."""

# Added to the end of the prompt when a CBSE marking scheme PDF is sent with the paper (--scheme).
SCHEME_NOTE = """
The second PDF is the official CBSE marking scheme of this same paper. For every question, answer = what the
marking scheme gives: for mcq the letter it gives, a colon, and the option text; for every other type its value
points, one per line, in the scheme's own words (no extra points, no working of your own). Where the scheme gives
"Any two" choose the first two it lists. For a question with an internal choice give the scheme's answer to that
alternative."""

# Layout rules shared by the papers whose question numbers change from year to year (Class 12 Physics / Biology, Term 2
# papers): nothing here names a question number, the model reads the sections from the paper.
COMMON_SECTION_RULES = """- part: the section letter the question is printed in ("A", "B", "C", "D" or "E").
- A question printed for Visually Impaired candidates only is its own question: question_number "21(VI)".
- A question with an internal choice ("(a) … OR (b) …", also printed "(A) … OR (B) …", or अथवा) is TWO questions:
  question_number "17(a)" and "17(b)", always lower-case letters, each with the marks printed once.
- Parts (a) and (b) with NO "OR" line between them and a margin mark like "1+1" or "1 + 2" are both compulsory: ONE
  question (plain number, marks = the sum), both parts in its text.
- A case-based / source-based question (a passage, then sub-questions with their own marks) is ONE question of type
  case_study; its marks are the total. An "OR" INSIDE a case-based question stays in its text on its own line.
- Assertion–reason questions: the four codes are printed once above the first of them; copy them as the options of EACH
  assertion–reason question. The text is "Assertion (A) : …" then a new line "Reason (R) : …".
- Leave OUT a question that cannot be answered without its figure (a circuit, ray diagram, graph, picture, labelled
  diagram, map): its Visually Impaired alternative covers it. Keep a question that only asks the student to DRAW or
  LABEL something. Never write a placeholder like "[Diagram omitted]". Keep data given as a table (markdown table).
- question_type: mcq (1-mark choice questions, including assertion–reason), short_answer (2 or 3 marks), long_answer
  (4 or 5 marks), case_study.
- marks: as printed on the right margin.
- answer: for mcq, the letter of the correct option, a colon, and one short line. For every other type, the points a
  CBSE marking scheme would accept, one point per mark as short lines, the final value with its unit for a numerical.
  Work it out carefully; if the printed question is ambiguous say so."""

PHYSICS_TEXT_RULES = (
    "Copy the wording exactly as printed (do not paraphrase, do not translate). Write physics as plain text: "
    "superscripts as ^ (10^–19 C, m s^–2), subscripts inline (R1, V_rms), fractions as a/b, square roots as sqrt(), "
    "Greek letters, Ω, μ, °, ×, ± as these characters, units as printed. Vectors as plain letters. Never use LaTeX. "
    "Put every data table inside the text as a markdown table (header row, |---| separator, one row per printed "
    "line). List sub-parts (a), (b), (i), (ii)… on separate lines. Do not include the question number or the marks."
)
BIOLOGY_TEXT_RULES = (
    "Copy the wording exactly as printed (do not paraphrase, do not translate). Plain text: scientific names as "
    "printed, superscripts as ^, fractions as a/b. Put every table inside the text as a markdown table (header row, "
    "|---| separator, one row per printed line). List sub-parts (a), (b), (i), (ii)… on separate lines. Do not "
    "include the question number or the marks in the text."
)

# Class 10 Mathematics (Standard), CBSE 2025: five sections, LaTeX notation like the 2026 rows, figures cut from the
# page by scripts/pyq_figures.py (the builder and the export show image_url; figure_ref without one = "figure missing").
MATHS_10_TEXT_RULES = (
    "Copy the wording exactly as printed (do not paraphrase, do not translate). Write every mathematical expression "
    "in inline LaTeX between $…$, e.g. $\\sqrt{5}$, $\\frac{1}{4}$, $x^2 + 2x = 0$, $\\sin^2 A$, $30^\\circ$, "
    "$\\triangle ABC \\sim \\triangle PQR$, $\\angle PQR$, $PQ \\parallel BC$, $AD \\perp BC$, $10\\sqrt{3}$ m, "
    "$\\pi = \\frac{22}{7}$; words, names, plain numbers with units (2 cm, 4.5 cm) and single letters naming points stay "
    "plain text. Use the same LaTeX in the Hindi version. Put a data table (class intervals and frequencies) inside "
    "the text as a markdown table at the place it appears: a header row, a |---| separator, then one row per printed "
    "row (a table printed as two long rows stays two rows). List sub-parts (i), (ii)… on separate lines. Do not "
    "include the question number or the marks of the whole question in the text."
)

MATHS_10_RULES = """- Five sections: A (Q1–20, 1 mark each), B (Q21–25, 2 marks), C (Q26–31, 3 marks), D (Q32–35,
  5 marks), E (Q36–38, case study, 4 marks). part = the section letter the question is printed in.
- Q1–18 are MCQs. Q19 and Q20 are Assertion–Reason MCQs: the text is any lead-in line printed before the assertion
  (e.g. "In an experiment of throwing a die,"), then "Assertion (A) : …" and "Reason (R) : …" each on its own line
  (hi: "अभिकथन (A) : …", "तर्क (R) : …"). Their four options are printed only once, in the Directions above Q19:
  copy those four options into EACH of Q19 and Q20, in en and in hi.
- A case-study question (Q36–38) is ONE question of type case_study, marks 4: the passage, then each sub-question on
  its own line — "(i) … (1 mark)", "(ii) … (1 mark)", "(iii) (a) … (2 marks)", "OR", "(iii) (b) … (2 marks)"; in hi
  "(1 अंक)", "(2 अंक)" and "अथवा". Its (iii)(a) / (iii)(b) choice stays inside this one question.
- figure: true when the question (or its case-study passage) has a printed figure, diagram, graph or picture, false
  otherwise. Keep every figure question. Copy its text exactly as printed ("In the adjoining figure, …") and never
  describe the figure in words: the figure itself is cut from the page separately.
- question_type: mcq (Q1–20), short_answer (Q21–31), long_answer (Q32–35), case_study (Q36–38).
- answer (in English): for mcq, the letter of the correct option, a colon and one line of working in LaTeX, e.g.
  "B: $\\frac{AP}{PB} = \\frac{AQ}{QC}$ gives $AQ = 3$ cm". For every other type, a short answer key: the key steps
  and the final values in LaTeX; for a proof, its main steps; for a case study (i), (ii), (iii)(a) and (iii)(b), each
  on its own line. Work every answer out carefully and check it; if the printed question is ambiguous or flawed,
  say so in one line."""

PAPERS = {
    ("accountancy", "12"): {"parts": ["A", "B-I", "B-II"], "ranges": RANGES, "rules": ACCOUNTANCY_RULES},
    ("physics", "12"): {"parts": ["A", "B", "C", "D", "E"], "ranges": pyq_meta.auto_ranges(33),
                        "rules": COMMON_SECTION_RULES, "text_rules": PHYSICS_TEXT_RULES, "max_tokens": 16000},
    ("biology", "12"): {"parts": ["A", "B", "C", "D", "E"], "ranges": pyq_meta.auto_ranges(33),
                        "rules": COMMON_SECTION_RULES, "text_rules": BIOLOGY_TEXT_RULES, "max_tokens": 16000},
    ("chemistry", "12"): {"parts": ["A", "B", "C", "D", "E"],
                          "ranges": [(1, 16), (17, 23), (24, 30), (31, 33)],
                          "rules": CHEMISTRY_RULES, "text_rules": CHEMISTRY_TEXT_RULES, "total_marks": 70},
    ("social science", "10"): {"parts": ["A", "B", "C", "D"],
                               "ranges": [(1, 4), (5, 9), (10, 14), (15, 19), (20, 24), (25, 28), (29, 33), (34, 38)],
                               "rules": SOCIAL_SCIENCE_RULES,
                               # ~1.5k tokens a bilingual question: a longer reply is a repetition loop, retried
                               "max_tokens": 16000,
                               "part_subject": {"A": "History", "B": "Geography", "C": "Political Science",
                                                "D": "Economics"}},
    ("science", "10"): {"parts": ["A", "B", "C", "D", "E"],
                        "ranges": [(1, 10), (11, 20), (21, 26), (27, 30), (31, 33), (34, 36), (37, 39)],
                        "rules": SCIENCE_RULES, "total_marks": 80,
                        # a bilingual long answer with an internal choice is long: a longer reply is a repetition loop
                        "max_tokens": 16000},
    ("mathematics", "10"): {"parts": ["A", "B", "C", "D", "E"],
                            "ranges": [(1, 10), (11, 20), (21, 25), (26, 31), (32, 35), (36, 38)],
                            "rules": MATHS_10_RULES, "text_rules": MATHS_10_TEXT_RULES, "figures": True},
    ("mathematics", "11"): {"parts": ["A", "B", "C", "D", "E"],
                            "ranges": [(1, 10), (11, 20), (21, 25), (26, 31), (32, 35), (36, 38)],
                            "rules": MATHEMATICS_RULES},
    ("mathematics", "12"): {"parts": ["A", "B", "C", "D", "E"],
                            "ranges": [(1, 10), (11, 20), (21, 25), (26, 31), (32, 35), (36, 38)],
                            "rules": MATHEMATICS_RULES},
}


def prompt(first: int, last: int, chapters: dict, rules: str = ACCOUNTANCY_RULES, level: str = "Class 12",
           only: list = None, text_rules: str = TEXT_RULES, scheme: bool = False) -> str:
    """only: ask for just these numbers (the others were copied from a sibling set, see reuse_from_siblings).
    scheme: a marking-scheme PDF follows the paper; its note goes at the END of the prompt."""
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
- {text_rules}
- chapter: the one chapter below that the question tests:
{chapter_lines}
- difficulty: easy (direct recall or one-step), medium (a few steps or linking two ideas), hard (long multi-step
  working, analysis, or a common trap), judged for a {level} student.
""" + (SCHEME_NOTE if scheme else "")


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


USAGE = {"calls": 0, "failed": 0, "input_tokens": 0, "output_tokens": 0, "by_model": {}}  # this run's paid calls
CALL_LOG = None  # a path: one JSON line per Gemini request (model, status, tokens, what was asked)
CALL_LABEL = ""  # "31/5/1 Q1-10", set by main() for the log line and the ai_events row
AI_EVENTS_FEATURE = None  # "pyq_extract" once main() runs: other callers (grammar_extract.py) write no ai_events row


def _est_cost_usd(tin: int, tout: int) -> float:
    """Same list price the other paid paths use (app/api/v1/endpoints/modules.py); the free tier bills 0."""
    return round((tin * 0.30 + tout * 2.50) / 1e6, 6)


def record_call(model: str, status: int, usage_md: dict = None, outcome: str = "ok") -> None:
    """Count the request, append it to CALL_LOG, and (once it was answered) write one ai_events row, feature
    'pyq_extract', so the cost dashboard sees ingestion spend. Best effort: telemetry never stops an extraction."""
    usage_md = usage_md or {}
    tin = int(usage_md.get("promptTokenCount") or 0)
    tout = int(usage_md.get("candidatesTokenCount") or 0) + int(usage_md.get("thoughtsTokenCount") or 0)
    USAGE["calls"] += 1
    if status != 200:
        USAGE["failed"] += 1
    USAGE["input_tokens"] += tin
    USAGE["output_tokens"] += tout
    per = USAGE["by_model"].setdefault(model, [0, 0, 0])
    per[0] += 1
    per[1] += tin
    per[2] += tout
    if CALL_LOG:
        with open(CALL_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": model, "status": status,
                                "in": tin, "out": tout, "what": CALL_LABEL}) + "\n")
    if status != 200 or not AI_EVENTS_FEATURE or os.getenv("PYQ_LOG_AI_EVENTS", "1") == "0":
        return  # only an answered call spends tokens
    url, key = os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_SERVICE_KEY")
    if not (url and key):
        return
    try:
        httpx.post(url.rstrip("/") + "/rest/v1/ai_events", timeout=30,
                   headers={"apikey": key, "Authorization": f"Bearer {key}", "Prefer": "return=minimal"},
                   json={"feature": AI_EVENTS_FEATURE, "outcome": outcome, "calls": 1, "input_tokens": tin,
                         "output_tokens": tout, "extra_attempts": 0, "est_cost_usd": _est_cost_usd(tin, tout),
                         "models": {model: [1, tin, tout]}, "request_id": CALL_LABEL or None})
    except httpx.HTTPError as e:
        print(f"  ai_events insert skipped: {type(e).__name__}", flush=True)


def call_gemini(pdf_b64: str, text: str, body_schema: dict, models: list, keys: list,
                max_tokens: int = 60000, media_parts: list = None, too_long_after: int = 0,
                scheme_b64: str = None) -> dict:
    """media_parts: Gemini parts to send instead of the PDF (scripts/grammar_extract.py sends page images).
    too_long_after: raise ReplyTooLong after this many MAX_TOKENS replies (0 = retry like any other failure).
    scheme_b64: the marking scheme PDF, sent after the paper."""
    too_long = 0
    media = media_parts or [{"inlineData": {"mimeType": "application/pdf", "data": pdf_b64}}]
    if scheme_b64:
        media = [*media, {"inlineData": {"mimeType": "application/pdf", "data": scheme_b64}}]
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
            if r.status_code != 200:
                record_call(model, r.status_code)
            if r.status_code == 200:
                data = r.json()
                cand = (data.get("candidates") or [{}])[0]
                parts = (cand.get("content") or {}).get("parts") or []
                reply = "".join(p.get("text", "") for p in parts if not p.get("thought"))
                record_call(model, 200, data.get("usageMetadata"),
                            "ok" if cand.get("finishReason") in (None, "STOP") else "truncated")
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
        # the same number with another text is another question (both choices of "1" returned as "1"): kept, and
        # renumbered 1(a) / 1(b) by fix_repeated_numbers
        key = (str(q.get("question_number", "")).replace(" ", ""), q.get("part"), _norm((q.get("en") or {}).get("text"))[:80])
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


_EN_START = re.compile(r"^\s*(\d{1,2})\.\s+(?:\([a-z]\)\s+)?[“‘\"(]?[A-Z](?:[a-z]+|\s+[a-z])", re.M)  # "A brooch"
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


_MARK_NOTE = re.compile(r"\(\s*\d+\s*(?:marks?|अंक)\s*\)")  # "(1 mark)" added to case-study sub-parts in review
_SEGMENT_START = 8  # normalised chars before a question's text in its segment: the number, "(a)"
_LATEX_COMMAND = re.compile(r"\\[A-Za-z]+")  # \circ, \text, \frac: not in the PDF's text layer


def _plain(text: str) -> str:
    """Question text as the text layer prints it: without sub-part mark notes and LaTeX command names."""
    return _LATEX_COMMAND.sub("", _MARK_NOTE.sub("", text or ""))


def _printed_in(q: dict, segment: str) -> bool:
    """The question's English text is in the segment, followed by its options in the same order (a set that
    shuffles the options would make the copied answer letter wrong)."""
    at = segment.find(_norm(_plain(q["en"]["text"])))
    if at < 0:
        return False
    for option in q["en"].get("options") or []:
        at = segment.find(_norm(_plain(option)), at)
        if at < 0:
            return False
    return True


def _copy_for(q: dict, n: int) -> dict:
    """A sibling's question renumbered for this paper. Its cut figure (file + boxes on the sibling's pages) is not
    copied: "figure": true stays, so pyq_figures.py cuts it from this paper's own pages."""
    c = dict(q, question_number=re.sub(r"^\s*\d+", str(n), q["question_number"]))
    for lang in ("en", "hi"):
        if isinstance(c.get(lang), dict):
            c[lang] = {k: v for k, v in c[lang].items() if k not in ("figure", "figure_box")}
    return c


def reuse_from_siblings(pdf: Path, out_dir: Path, code: str, more_dirs: list = ()) -> dict:
    """{question number in this paper: questions copied from an already-read set of the same exam}.

    A question group (a number with its choices and VI alternative) is copied only if every member's English text
    and options appear in this paper's segment for one number, and that segment has an OR / a VI note exactly when
    the group does. A question that names another question number (a VI note, "the map given for Q. No. 9") is
    never copied: the number may differ in this set. Everything not copied is read by Gemini as usual."""
    segments = english_segments(pdf)
    if len(segments) < 10:
        return {}
    groups = {}
    for f in sorted(f for d in (out_dir, *more_dirs) for f in Path(d).glob("*.json")):
        if f.name.endswith(".partial.json") or f.stem == code.replace("/", "_"):
            continue
        for q in json.loads(f.read_text(encoding="utf-8")).get("questions", []):
            n = int(re.match(r"\s*(\d+)", q["question_number"]).group(1))
            groups.setdefault((f.stem, n), []).append(q)
    copied = {}
    for (_, n_src), group in groups.items():
        texts = [((q.get("en") or {}).get("text") or "") + " ".join((q.get("en") or {}).get("options") or [])
                 for q in group]
        if any(_REFERS_TO_A_NUMBER.search(t) or len(_norm(t)) < 20 for t in texts):
            continue
        has_or = any("(a)" in q["question_number"] or re.search(r"^\s*OR\s*$", (q.get("en") or {}).get("text") or "", re.M)
                     for q in group)  # a choice between questions, or inside a case study
        has_vi = any("VI" in q["question_number"] for q in group)
        for n, seg in segments.items():
            if n in copied or seg["or"] != has_or or seg["vi"] != has_vi:
                continue
            # the group's first question must open the segment: a segment that runs on into the next question
            # (its start not found) must not lend that next question to this number
            if seg["text"].find(_norm(_plain(group[0]["en"]["text"]))) <= _SEGMENT_START and all(
                    _printed_in(q, seg["text"]) for q in group):
                copied[n] = [_copy_for(q, n) for q in group]
                break
    return copied


def reconcile_mcq_keys(questions: list, keys: dict, replace: bool = True) -> list:
    """The marking scheme's letter wins over the model's. Only plain numbers ("7", not "7(a)" or "25(VI)") are
    touched. Returns [(number, model's letter or '', official letter)] for every answer that was changed.
    replace=False: change nothing, only report the disagreements (a scheme layout the parser has not been checked
    on can give a wrong letter: a person decides)."""
    changed = []
    for q in questions:
        m = re.fullmatch(r"\s*(\d+)\s*", str(q.get("question_number", "")))
        n = int(m.group(1)) if m else None
        if q.get("question_type") != "mcq" or n not in keys:
            continue
        got = re.match(r"\s*([A-D])\b", q.get("answer") or "")
        options = (q.get("en") or {}).get("options") or []
        i = "ABCD".index(keys[n])
        if not replace:
            if not (got and got.group(1) == keys[n]):
                changed.append((n, got.group(1) if got else "", keys[n]))
            continue
        # always the clean form "C: option text": the scheme prints "(C) / option" and the model copies the artefact
        q["answer"] = f"{keys[n]}: {options[i] if i < len(options) else ''}".strip()
        if not (got and got.group(1) == keys[n]):
            changed.append((n, got.group(1) if got else "", keys[n]))
    return changed


def rasterized_pdf_b64(pdf: Path, dpi: int = 110, quality: int = 72) -> str:
    """The paper as an image-only PDF (base64). A paper printed from a legacy Hindi font has a text layer of
    mojibake ('{X {H$gr C\\xcemb b|g'); while it is there the model copies the mojibake into the Hindi fields instead
    of reading the Devanagari on the page. Pages that are already scans are sent as they are."""
    import fitz  # PyMuPDF

    src = fitz.open(str(pdf))
    if not any(page.get_text().strip() for page in src):
        return base64.b64encode(pdf.read_bytes()).decode("ascii")
    out = fitz.open()
    for page in src:
        pix = page.get_pixmap(dpi=dpi)
        new = out.new_page(width=page.rect.width, height=page.rect.height)
        new.insert_image(new.rect, stream=pix.tobytes("jpeg", jpg_quality=quality))
    return base64.b64encode(out.tobytes(deflate=True)).decode("ascii")


def pdf_head_text(path: Path, pages: int = 3) -> str:
    import fitz  # PyMuPDF
    doc = fitz.open(str(path))
    return chr(10).join(doc[i].get_text() for i in range(min(pages, doc.page_count)))


def pdf_text(path: Path) -> str:
    import fitz  # PyMuPDF
    doc = fitz.open(str(path))
    return "\n".join(page.get_text() for page in doc)


def fix_repeated_numbers(questions: list) -> list:
    """Two different questions with the same plain number and part are the two choices of that number: "1", "1" ->
    "1(a)", "1(b)" (in the order they came). Returns the numbers that were renamed."""
    groups = {}
    for q in questions:
        groups.setdefault((str(q.get("question_number", "")).replace(" ", ""), q.get("part")), []).append(q)
    renamed = []
    for (number, _part), group in groups.items():
        if len(group) > 1 and re.fullmatch(r"\d+", number):
            for letter, q in zip("abcdef", group):
                q["question_number"] = f"{number}({letter})"
            renamed.append(number)
    return renamed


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
    ap.add_argument("--out-root", type=Path, default=DATA_DIR,
                    help="folder that gets <subject>_<class>_<year>/ (default data/pyq; docs/audit/pyq for batches)")
    ap.add_argument("--reuse-from", type=Path, action="append", default=[],
                    help="with --reuse: more folders of already-read sets of the same exam (e.g. the loaded sets)")
    ap.add_argument("--variant", help="paper variant, e.g. Basic or Standard. New batches use separate folders.")
    ap.add_argument("--questions", type=int, help="number of questions of this paper (page 1: 'contains N questions'): "
                                                  "question ranges are chosen automatically (Term 2 papers, new subjects)")
    ap.add_argument("--total-marks", type=int, help="maximum marks printed on the paper (read from page 1 when it has a text layer)")
    ap.add_argument("--keys", choices=("replace", "flag"), default="replace",
                    help="marking-scheme MCQ keys: replace the model's letters, or only list the disagreements")
    ap.add_argument("--max-tokens", type=int, help="output limit per call (default: the paper config, else 60000); "
                                                   "a repetition loop runs to the limit, so keep it low")
    ap.add_argument("--generic-rules", action="store_true",
                    help="use the section rules that name no question number (a year whose layout differs from the configured one)")
    ap.add_argument("--rasterize", action="store_true",
                    help="send the paper as page images (no text layer): use when the Hindi comes back as mojibake")
    ap.add_argument("--scheme", action="append", default=[], metavar="CODE=PDF",
                    help="CBSE marking scheme PDF for a paper, e.g. 31/5/1=scheme.pdf; its answers replace the "
                         "model's own, and every MCQ letter is checked against its key")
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
    out_dir = args.out_root.resolve() / f"{subj_key.replace(' ', '_')}_{args.class_grade}_{args.year}"
    if args.variant and out_dir != COMBINED_MATHS_DIR:
        out_dir = out_dir.with_name(f"{out_dir.name}_{args.variant.lower()}")
    out_dir.mkdir(parents=True, exist_ok=True)
    global CALL_LOG, CALL_LABEL, AI_EVENTS_FEATURE
    CALL_LOG = out_dir.parent / "_gemini_calls.jsonl"
    AI_EVENTS_FEATURE = "pyq_extract"
    schemes = {}
    for item in args.scheme:
        scheme_code, _, scheme_path = item.partition("=")
        schemes[scheme_code.strip()] = Path(scheme_path.strip())
    paper = PAPERS[(subj_key, args.class_grade)]
    if subj_key == "mathematics" and args.class_grade == "10" and args.year != 2025:
        # Earlier batches have different layouts and omit diagrams. Keep their section rules.
        paper = {**paper, "rules": MATHEMATICS_RULES, "figures": False}
    if args.generic_rules:
        paper = {**paper, "rules": COMMON_SECTION_RULES, "figures": False}
    body_schema = schema(list(chapters), paper["parts"], paper.get("figures", False))
    ranges = ([tuple(int(n) for n in r.split("-")) for r in args.ranges.split(",")] if args.ranges
              else pyq_meta.auto_ranges(args.questions) if args.questions else paper["ranges"])
    level = f"Class {args.class_grade}"

    for pdf in args.pdfs:
        code = paper_code(pdf)
        out = out_dir / f"{code.replace('/', '_')}.json"
        if out.exists() and not args.force:
            print(f"{code}: {out.relative_to(ROOT) if ROOT in out.parents else out} exists, skipped (--force to redo)")
            continue
        total_marks = args.total_marks or pyq_meta.max_marks_from_text(pdf_head_text(pdf))
        pdf_b64 = rasterized_pdf_b64(pdf) if args.rasterize else base64.b64encode(pdf.read_bytes()).decode("ascii")
        scheme_pdf = schemes.get(code)
        scheme_b64 = base64.b64encode(scheme_pdf.read_bytes()).decode("ascii") if scheme_pdf else None
        # finished ranges are kept here, so a failed call (quota, 503) does not redo the ones already read
        partial = out.with_suffix(".partial.json")
        done = json.loads(partial.read_text(encoding="utf-8")) if partial.exists() else {}
        questions, seen = [], set()
        calls = [(first, last, None) for first, last in ranges]
        if args.reuse:
            copied = reuse_from_siblings(pdf, out_dir, code, args.reuse_from)
            # A previous run may have used different batches. Prefer this paper's own complete groups.
            resumed = {}
            for kept in done.values():
                for q in kept:
                    resumed.setdefault(number_order(q)[0], []).append(q)
            copied.update(resumed)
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
            CALL_LABEL = f"{code} Q{label}"
            text = prompt(first, last, chapters, paper["rules"], level, only,
                          paper.get("text_rules", TEXT_RULES), bool(scheme_b64))
            reply = call_gemini(pdf_b64, text, body_schema, models, keys, args.max_tokens or paper.get("max_tokens", 60000),
                                scheme_b64=scheme_b64)
            got = reply.get("questions") or []
            kept = in_range(got, first, last, seen, set(only or []))
            print(f"{code} Q{label}: {len(kept)} questions in {time.time() - t:.0f}s"
                  + (f" ({len(got) - len(kept)} outside the range dropped)" if len(got) > len(kept) else ""),
                  flush=True)
            questions.extend(kept)
            done[label] = kept
            partial.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")
        if args.reuse:  # copied and read questions come in two batches: put them back in paper order
            questions.sort(key=number_order)
        merged = pyq_meta.split_or_questions(questions)
        if merged:
            print(f"{code}: a choice that came back as one question, split into (a)/(b): {merged}", flush=True)
        for q in questions:
            if q.get("question_type") == "mcq":
                q["answer"] = pyq_meta.normalize_mcq_answer(q.get("answer"))
        renamed = fix_repeated_numbers(questions)
        if renamed:
            print(f"{code}: the same number twice, renamed (a)/(b): {renamed}", flush=True)
        for q in questions:
            q["question_number"] = pyq_meta.canonical_number(q.get("question_number"))
            for lang in ("en", "hi"):
                v = q.get(lang) or {}
                v["text"] = pyq_meta.delatex_outside_math(v.get("text"))
                v["options"] = [pyq_meta.delatex_outside_math(o) for o in v.get("options") or []]
            q["answer"] = pyq_meta.delatex_outside_math(q.get("answer"))
        key_changes = []
        if scheme_pdf:
            official = pyq_meta.scheme_mcq_keys(pdf_text(scheme_pdf))
            key_changes = reconcile_mcq_keys(questions, official, replace=args.keys == "replace")
            print(f"{code}: marking scheme keys for {len(official)} numbers; {len(key_changes)} model answers "
                  f"{'replaced' if args.keys == 'replace' else 'DISAGREE (not changed)'} {key_changes}", flush=True)
        out.write_text(json.dumps({
            "exam": args.exam, "year": args.year, "subject": "Mathematics" if subj_key == "mathematics" else args.subject,
            "class_grade": args.class_grade,
            "paper": code, "source_pdf": pdf.name, "questions": questions,
            **({"marking_scheme": scheme_pdf.name, "scheme_key_changes" if args.keys == "replace" else "key_disagreements":
                key_changes} if scheme_pdf else {}),
            **({"variant": args.variant} if args.variant else {}),
            **({"total_marks": total_marks} if total_marks else {}),
        }, ensure_ascii=False, indent=1), encoding="utf-8")
        partial.unlink()
        print(f"{code}: {len(questions)} questions → {out.relative_to(ROOT) if ROOT in out.parents else out}")
    print(f"Gemini requests this run: {USAGE['calls']} ({USAGE['failed']} not answered), tokens in/out "
          f"{USAGE['input_tokens']}/{USAGE['output_tokens']}, by model {USAGE['by_model']}")


if __name__ == "__main__":
    main()
