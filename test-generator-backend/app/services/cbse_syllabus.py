"""Official CBSE syllabus, as data: which chapters a class + subject has, in what order, under which unit, and
what is (not) assessed. The test generator lists chapters from here and gives the model the syllabus text of each
chapter, so a paper stays inside what the board examines.

Sources: CBSE Curriculum 2026-27, Secondary, Class X —
- Science (086): https://cbseacademic.nic.in/web_material/CurriculumMain27/SecPart1/Science_SecP1_2026-27.pdf
  (topic text is CBSE's own wording). Chapter titles and numbers: rationalised NCERT Class X Science (13 chapters).
- Social Science (087): https://cbseacademic.nic.in/web_material/CurriculumMain27/SecPart1/SocialScience_SecP1X_2026-27.pdf
  — History, Geography, Political Science and Economics are separate subjects here (as in the test generator).
  CBSE prints learning outcomes, not topics, for these, so `topics` are the NCERT section headings; what the board
  examines (board_note / not_assessed) and the map list are CBSE's.
- English Language and Literature (184):
  https://cbseacademic.nic.in/web_material/CurriculumMain27/SecPart1/English_LL_SecP1_2026-27.pdf — the prescribed
  chapters of First Flight and Footprints Without Feet; Writing Skills and Grammar stay pseudo-chapters
  (rag_service._SOURCELESS_CHAPTERS).
Class IX (2026-27) follows the new NCF-2023 courses and new NCERT books: Science (Standard course), English (Kaveri)
and the integrated Social Science (16 themes) — sources and notes at _SCIENCE_9, _ENGLISH_9, _sst9.

Add another class / subject by adding an entry to SYLLABUS; everything else (chapter list, retrieval, prompt) picks
it up. A class + subject without an entry keeps the old behaviour (chapters as stored in ncert_chunks).

A unit has a `name` and optionally a `number` (Science "I"), a `kind` ("Section" for History; default "Unit"),
`marks`, a `book` / `chapter_type` (the /chapters group keys, kept as before for English) and `assessed` (what the
board asks of every chapter of the unit, when the chapters have no topics of their own). A chapter may add a
`board_note` (how the board examines it: periodic assessment only, map pointing only, project work) and `map_work`.
"""
from __future__ import annotations

import re
from typing import Optional

from app.services.cbse_syllabus_xi_xii import SYLLABUS_XI_XII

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

_SST_SOURCE = "https://cbseacademic.nic.in/web_material/CurriculumMain27/SecPart1/SocialScience_SecP1X_2026-27.pdf"
_PROJECT = "the interdisciplinary project (History ch 3, Geography ch 7, Economics ch 4; internally assessed)"

_HISTORY_10 = {
    "subject": "History",
    "class_grade": "10",
    "source": _SST_SOURCE,
    "theory_marks": 20,          # of the 80-mark Social Science paper, incl. 2 marks map pointing
    "units": [
        {"kind": "Section", "number": "I", "name": "Events and Processes", "chapters": [
            {"number": 1, "name": "The Rise of Nationalism in Europe", "aliases": [],
             "topics": "The French Revolution and the idea of the nation; the making of nationalism in Europe; "
                       "the age of revolutions 1830-1848; the making of Germany and Italy; visualising the nation; "
                       "nationalism and imperialism"},
            {"number": 2, "name": "Nationalism in India", "aliases": [],
             "topics": "The First World War, Khilafat and Non-Cooperation; differing strands within the movement; "
                       "towards Civil Disobedience; the sense of collective belonging",
             "map_work": "Congress sessions 1920 Calcutta, 1920 Nagpur, 1927 Madras; satyagrahas at Kheda, "
                         "Champaran, Ahmedabad (mill workers); Jallianwala Bagh; Dandi March"},
        ]},
        {"kind": "Section", "number": "II", "name": "Livelihoods, Economies and Societies", "chapters": [
            {"number": 3, "name": "The Making of a Global World",
             # stored under the NCERT section heading
             "aliases": ["LIVELIHOODS, ECONOMIES AND SOCIETIES"],
             "topics": "The pre-modern world; silk routes link the world; food travels: spaghetti and potato; "
                       "conquest, disease and trade",
             "not_assessed": "subtopics 2 to 4.4 - the nineteenth century (1815-1914), the inter-war economy, "
                             "rebuilding a world economy, Bretton Woods, the beginning of globalisation - they are "
                             f"part of {_PROJECT}"},
            {"number": 4, "name": "The Age of Industrialisation", "aliases": [],
             "topics": "Before the Industrial Revolution: proto-industrialisation; hand labour and steam power; "
                       "industrialisation in the colonies; factories come up; the peculiarities of industrial "
                       "growth; market for goods",
             "board_note": "periodic assessment only, not in the board examination"},
        ]},
        {"kind": "Section", "number": "III", "name": "Everyday Life, Culture and Politics", "chapters": [
            {"number": 5, "name": "Print Culture and the Modern World",
             "aliases": ["EVERYDAY LIFE, CULTURE AND POLITICS"],
             "topics": "The first printed books; print comes to Europe; the print revolution and its impact; the "
                       "reading mania; the nineteenth century; India and the world of print; religious reform and "
                       "public debates; new forms of publication; print and censorship"},
        ]},
    ],
}

_GEOGRAPHY_10 = {
    "subject": "Geography",
    "class_grade": "10",
    "source": _SST_SOURCE,
    "theory_marks": 20,          # incl. 3 marks map pointing
    "units": [
        {"name": "Contemporary India - II", "marks": 20, "chapters": [
            {"number": 1, "name": "Resources and Development", "aliases": [],
             "topics": "Types of resources; development of resources; resource planning in India; land resources "
                       "and land utilisation; land degradation and conservation measures; soil as a resource: "
                       "classification of soils; soil erosion and soil conservation",
             "map_work": "identify the major soil types"},
            {"number": 2, "name": "Forest and Wildlife Resources", "aliases": [],
             "topics": "Flora and fauna in India; conservation of forest and wildlife in India; types and "
                       "distribution of forest and wildlife resources; community and conservation"},
            {"number": 3, "name": "Water Resources", "aliases": [],
             "topics": "Water scarcity and the need for water conservation and management; multi-purpose river "
                       "projects and integrated water resources management; rainwater harvesting",
             "map_work": "dams Salal, Bhakra Nangal, Tehri, Rana Pratap Sagar, Sardar Sarovar, Hirakud, "
                         "Nagarjuna Sagar, Tungabhadra"},
            {"number": 4, "name": "Agriculture", "aliases": [],
             "topics": "Types of farming; cropping pattern: rabi, kharif and zaid; major crops; technological and "
                       "institutional reforms",
             "map_work": "major areas of rice and wheat; largest / major producer states of sugarcane, tea, coffee, "
                         "rubber, cotton and jute"},
            {"number": 5, "name": "Minerals and Energy Resources", "aliases": [],
             "topics": "What is a mineral; mode of occurrence of minerals; ferrous, non-ferrous and non-metallic "
                       "minerals; conservation of minerals; conventional and non-conventional sources of energy; "
                       "conservation of energy resources",
             "map_work": "iron ore mines Mayurbhanj, Durg, Bailadila, Bellary, Kudremukh; coal mines Raniganj, "
                         "Bokaro, Talcher, Neyveli; oil fields Digboi, Naharkatia, Mumbai High, Bassien, Kalol, "
                         "Ankaleshwar; thermal power plants Namrup, Singrauli, Ramagundam; nuclear power plants "
                         "Narora, Kakrapara, Tarapur, Kalpakkam"},
            {"number": 6, "name": "Manufacturing Industries", "aliases": [],
             "topics": "Importance of manufacturing; industrial location; classification of industries; "
                       "agro-based industries; mineral-based industries; industrial pollution and environmental "
                       "degradation; control of environmental degradation",
             "map_work": "cotton textile: Mumbai, Indore, Surat, Kanpur, Coimbatore; iron and steel: Durgapur, "
                         "Bokaro, Jamshedpur, Bhilai, Vijayanagar, Salem; software technology parks: Noida, "
                         "Gandhinagar, Mumbai, Pune, Hyderabad, Bengaluru, Chennai, Thiruvananthapuram"},
            {"number": 7, "name": "Lifelines of National Economy", "aliases": ["Life Lines of National Economy"],
             "topics": "Roadways; railways; pipelines; waterways; major sea ports; airways; communication; "
                       "international trade; tourism as a trade",
             "board_note": f"the board examination asks only map pointing (the places below); the rest is {_PROJECT}",
             "map_work": "sea ports Kandla, Mumbai, Marmagao, New Mangalore, Kochi, Tuticorin, Chennai, "
                         "Visakhapatnam, Paradip, Haldia; international airports Amritsar, Delhi, Mumbai, Chennai, "
                         "Kolkata, Hyderabad"},
        ]},
    ],
}

_POLITICAL_SCIENCE_10 = {
    "subject": "Political Science",
    "class_grade": "10",
    "source": _SST_SOURCE,
    "theory_marks": 20,
    "units": [
        {"name": "Democratic Politics - II", "marks": 20, "chapters": [
            {"number": 1, "name": "Power-sharing", "aliases": ["Power Sharing"],
             "topics": "Belgium and Sri Lanka; majoritarianism in Sri Lanka; accommodation in Belgium; why power "
                       "sharing is desirable; forms of power sharing"},
            {"number": 2, "name": "Federalism", "aliases": [],
             "topics": "What is federalism; what makes India a federal country; how is federalism practised: "
                       "linguistic states, language policy, centre-state relations; decentralisation in India"},
            {"number": 3, "name": "Gender, Religion and Caste", "aliases": [],
             "topics": "Gender and politics: public / private division, women's political representation; religion, "
                       "communalism and politics; secular state; caste and politics"},
            {"number": 4, "name": "Political Parties", "aliases": [],
             "topics": "Why do we need political parties; how many parties should we have; national and state "
                       "parties; challenges to political parties; how can parties be reformed"},
            {"number": 5, "name": "Outcomes of Democracy", "aliases": [],
             "topics": "How do we assess democracy's outcomes; accountable, responsive and legitimate government; "
                       "economic growth and development; reduction of inequality and poverty; accommodation of "
                       "social diversity; dignity and freedom of the citizens"},
        ]},
    ],
}

_ECONOMICS_10 = {
    "subject": "Economics",
    "class_grade": "10",
    "source": _SST_SOURCE,
    "theory_marks": 20,
    "units": [
        {"name": "Understanding Economic Development", "marks": 20, "chapters": [
            # stored in capitals
            {"number": 1, "name": "Development", "aliases": ["DEVELOPMENT"],
             "topics": "What development promises: different people, different goals; income and other goals; "
                       "national development; how to compare different countries or states; income and other "
                       "criteria: per capita income, infant mortality, literacy, HDI; public facilities; "
                       "sustainability of development"},
            {"number": 2, "name": "Sectors of the Indian Economy", "aliases": ["SECTORS OF THE INDIAN ECONOMY"],
             "topics": "Primary, secondary and tertiary sectors; comparing the three sectors; the three sectors in "
                       "India; organised and unorganised sectors; how to protect workers in the unorganised sector; "
                       "public and private sectors"},
            {"number": 3, "name": "Money and Credit", "aliases": ["MONEY AND CREDIT"],
             "topics": "Money as a medium of exchange; modern forms of money; loan activities of banks; two "
                       "different credit situations; terms of credit; formal sector credit in India; self help "
                       "groups for the poor"},
            {"number": 4, "name": "Globalisation and the Indian Economy",
             "aliases": ["GLOBALISATION AND THE INDIAN ECONOMY"],
             "topics": "What is globalisation; factors that have enabled globalisation: technology, liberalisation "
                       "of foreign trade and foreign investment policy",
             "not_assessed": "production across countries, Chinese toys in India, World Trade Organisation, the "
                             f"struggle for a fair globalisation - they are part of {_PROJECT}"},
            {"number": 5, "name": "Consumer Rights", "aliases": ["CONSUMER RIGHTS"],
             "topics": "The consumer in the marketplace; consumer movement; consumer rights; consumer protection "
                       "and consumer courts; taking the consumer movement forward",
             "board_note": "project work only (internal assessment), not in the board examination"},
        ]},
    ],
}

_ENGLISH_10 = {
    "subject": "English",
    "class_grade": "10",
    "source": "https://cbseacademic.nic.in/web_material/CurriculumMain27/SecPart1/English_LL_SecP1_2026-27.pdf",
    "theory_marks": 80,
    "units": [
        {"book": "first_flight", "chapter_type": "prose", "name": "First Flight — Prose",
         "assessed": "extract from the text (MCQ, one word / one sentence, 30-40 word answers on inference, "
                     "analysis, interpretation, vocabulary); short answers in 40-50 words; long answer in 100-120 "
                     "words (creativity, extrapolation beyond and across the text, may start from a situation in "
                     "the text)", "chapters": [
            {"number": 1, "name": "A Letter to God", "aliases": []},
            {"number": 2, "name": "Nelson Mandela - Long Walk to Freedom",
             "aliases": ["Nelson Mandela: Long Walk to Freedom"]},
            {"number": 3, "name": "Stories About Flying", "aliases": ["Two Stories About Flying"]},
            {"number": 4, "name": "From the Diary of Anne Frank", "aliases": []},
            {"number": 5, "name": "Glimpses of India", "aliases": []},
            {"number": 6, "name": "Mijbil the Otter", "aliases": []},
            {"number": 7, "name": "Madam Rides the Bus", "aliases": []},
            {"number": 8, "name": "The Sermon at Benares", "aliases": []},
            {"number": 9, "name": "The Proposal (Play)", "aliases": ["The Proposal"]},
        ]},
        {"book": "first_flight", "chapter_type": "poem", "name": "First Flight — Poems",
         "assessed": "extract from the poem (MCQ, one word / one sentence, 30-40 word answers on inference, "
                     "interpretation, vocabulary, poetic devices); short answers in 40-50 words; long answer in "
                     "100-120 words", "chapters": [
            {"number": 1, "name": "Dust of Snow", "aliases": []},
            {"number": 2, "name": "Fire and Ice", "aliases": []},
            {"number": 3, "name": "A Tiger in the Zoo", "aliases": []},
            {"number": 4, "name": "How to Tell Wild Animals", "aliases": []},
            {"number": 5, "name": "The Ball Poem", "aliases": []},
            {"number": 6, "name": "Amanda!", "aliases": []},             # _norm drops the "!": "Amanda" matches
            {"number": 7, "name": "The Trees", "aliases": []},
            {"number": 8, "name": "Fog", "aliases": []},
            {"number": 9, "name": "The Tale of Custard the Dragon", "aliases": ["The Tale of Custard Dragon"]},
            {"number": 10, "name": "For Anne Gregory", "aliases": []},
        ]},
        {"book": "footprints_without_feet", "chapter_type": "prose", "name": "Footprints Without Feet",
         "assessed": "short answers in 40-50 words; long answer in 100-120 words on theme or plot (interpretation, "
                     "extrapolation beyond the text, inference) or a character sketch", "chapters": [
            {"number": 1, "name": "A Triumph of Surgery", "aliases": []},
            {"number": 2, "name": "The Thief's Story", "aliases": []},
            {"number": 3, "name": "The Midnight Visitor", "aliases": []},
            {"number": 4, "name": "A Question of Trust", "aliases": []},
            {"number": 5, "name": "Footprints Without Feet", "aliases": []},
            {"number": 6, "name": "The Making of a Scientist", "aliases": []},
            {"number": 7, "name": "The Necklace", "aliases": []},
            {"number": 8, "name": "Bholi", "aliases": []},
            {"number": 9, "name": "The Book that Saved the Earth", "aliases": []},
        ]},
    ],
}

# ── Class IX (2026-27): new NCF-2023 courses and new NCERT books ───────────────────────────────────────────────
# Science: CBSE Science (086) Standard course, Class IX — the new NCERT Class IX Science book; topics are CBSE's "Key
# Concepts". Ch 1 (Exploration: Entering the World of Secondary Science) is in no examined unit, so it is not listed,
# and nor is the old book (Motion, Gravitation, ...), still stored in ncert_chunks.
_SCIENCE_9 = {
    "subject": "Science",
    "class_grade": "9",
    "source": "https://cbseacademic.nic.in/web_material/CurriculumMain27/SecPart1/ScienceSt_SecP1_2026-27.pdf",
    "theory_marks": 80,
    "units": [
        {"number": "I", "name": "World of Living", "marks": 27, "chapters": [
            {"number": 2, "name": "Cell: The Building Block of Life", "aliases": [],
             "topics": "Discovery of cell; plant and animal cells; prokaryotic and eukaryotic cells; cell as a "
                       "structural and functional unit of life; structure and function of nucleus, mitochondria, "
                       "chloroplast, endoplasmic reticulum, vacuoles, plasma membrane, cell wall; permeability of "
                       "cell membranes, diffusion and osmosis; cell division and cancer; recent advancement in cell "
                       "biology"},
            {"number": 3, "name": "Tissues in Action", "aliases": [],
             "topics": "Levels of organisation in living organisms; plant tissues: meristematic and permanent "
                       "(types, structure, function); animal tissues: epithelial, connective, muscular, nervous "
                       "(types, structure, function); elementary idea of the musculoskeletal system, joints; care "
                       "of the musculoskeletal system: injuries, posture, nutrition, exercise"},
            {"number": 11, "name": "Reproduction: How Life Continues", "aliases": [],
             "topics": "Sexual and asexual reproduction; types of asexual reproduction with examples; sexual "
                       "reproduction in flowering plants: flower, pollination, fertilisation, seed dispersal; human "
                       "reproductive systems, gametes, fertilisation, pregnancy, embryo development, menstrual "
                       "cycle; reproductive health and hygiene; birth control methods and their importance"},
            {"number": 12, "name": "Patterns in Life: Diversity and Classification", "aliases": [],
             "topics": "Importance of classification; five kingdoms and their key features with examples; major "
                       "divisions of plants and animals; binomial nomenclature; acellular entities: viruses"},
        ]},
        {"number": "II", "name": "Matter - Its Nature and Behaviour", "marks": 25, "chapters": [
            {"number": 5, "name": "Exploring Mixtures and their Separation", "aliases": [],
             "topics": "Homogeneous and heterogeneous mixtures; solutions, suspensions, colloids and their "
                       "properties; concentration of solutions: mass by mass, mass by volume, volume by volume "
                       "percentage; separation techniques: crystallisation, distillation, paper chromatography, "
                       "sublimation, centrifugation, coagulation"},
            {"number": 8, "name": "Journey Inside the Atom", "aliases": [],
             "topics": "Atoms as the basic units of elements; subatomic particles; atomic models: Thomson, "
                       "Rutherford, Bohr; distribution of electrons (first 18 elements); symbols; valency; atomic "
                       "number; mass number; isotopes; isobars"},
            {"number": 9, "name": "Atomic Foundations of Matter", "aliases": [],
             "topics": "Law of conservation of mass; law of constant proportions; Dalton's atomic theory; molecules "
                       "of elements and covalent compounds and their properties; ions, ionic compounds and their "
                       "properties; writing chemical formulae; molecular mass; formula unit mass"},
        ]},
        {"number": "III", "name": "Motion, Force, Work and Sound", "marks": 23, "chapters": [
            {"number": 4, "name": "Describing Motion Around Us", "aliases": [],
             "topics": "Displacement, velocity, acceleration; graphs of motion in a straight line with constant "
                       "velocity and constant acceleration; kinematic equations by the graphical method; elementary "
                       "idea of uniform circular motion"},
            {"number": 6, "name": "How Forces Affect Motion", "aliases": [],
             "topics": "Force; balanced and unbalanced forces; friction; Newton's first, second and third laws of "
                       "motion"},
            {"number": 7, "name": "Work, Energy, and Simple Machines", "aliases": [],
             "topics": "Work done by a constant force; work-energy theorem; kinetic and potential energy and their "
                       "conversion; conservation of energy; power; simple machines and mechanical advantage: "
                       "pulley, inclined plane, lever"},
            {"number": 10, "name": "Sound Waves: Characteristics and Applications", "aliases": ["Sound Waves"],
             "topics": "Production of sound; propagation as a longitudinal wave through a medium; graphical "
                       "representation of a sound wave; wavelength, frequency, time period, amplitude, intensity, "
                       "speed; pitch and loudness; sound in solids and liquids; reflection of sound: echo, "
                       "reverberation; echolocation"},
        ]},
        {"number": "IV", "name": "Earth as a System", "marks": 5, "chapters": [
            {"number": 13, "name": "Earth as a System: Energy, Matter, and Life", "aliases": ["Earth as a System"],
             "topics": "Earth as an interconnected system; solar radiation, electromagnetic spectrum, speed of "
                       "light; solar energy and differential heating of the Earth; differential warming causes "
                       "winds; water, carbon, nitrogen and oxygen cycles; human impact on the Earth system"},
        ]},
    ],
}

# English: CBSE English Language, Class IX — prescribed book "Kaveri: Textbook of English for Grade 9" (8 units, each
# a prose text and a poem). CBSE does not list the titles; they are Kaveri's contents (the 8 prose texts are stored
# in ncert_chunks under these names). The old Beehive / Moments chapters still stored are not listed.
_ENGLISH_9 = {
    "subject": "English",
    "class_grade": "9",
    "source": "https://cbseacademic.nic.in/web_material/CurriculumMain27/SecPart1/English_LL_SecP1IX_2026-27.pdf",
    "theory_marks": 80,
    "units": [
        {"book": "kaveri", "chapter_type": "prose", "name": "Kaveri — Prose",
         "assessed": "extract from the prose / drama (MCQ, objective, very short answers); short answers in 40-50 "
                     "words; long answer in 120-150 words (extrapolation beyond and across the texts, or theme, "
                     "plot or character)", "chapters": [
            {"number": 1, "name": "How I Taught My Grandmother to Read", "aliases": []},
            {"number": 2, "name": "The Pot Maker", "aliases": []},
            {"number": 3, "name": "Winds of Change", "aliases": []},
            {"number": 4, "name": "Vitamin-M", "aliases": []},                 # _norm: "Vitamin M" matches
            {"number": 5, "name": "The World of Limitless Possibilities", "aliases": []},
            {"number": 6, "name": "Twin Melodies", "aliases": []},
            {"number": 7, "name": "Carrier of Words", "aliases": []},
            {"number": 8, "name": "Follow That Dream", "aliases": []},
        ]},
        {"book": "kaveri", "chapter_type": "poem", "name": "Kaveri — Poems",
         "assessed": "extract from the poem (MCQ, objective, very short answers on inference, interpretation, "
                     "vocabulary, poetic devices); short answers in 40-50 words; long answer in 120-150 words",
         "chapters": [
            {"number": 1, "name": "Bharat Our Land", "aliases": []},
            {"number": 2, "name": "Gifts of Grace: Honouring Our Vocations", "aliases": []},
            {"number": 3, "name": "Canvas of Soil", "aliases": []},
            {"number": 4, "name": "I Cannot Remember My Mother", "aliases": []},
            {"number": 5, "name": "Nine Gold Medals", "aliases": []},
            {"number": 6, "name": "A Friend Found in Music", "aliases": []},
            {"number": 7, "name": "Words", "aliases": []},
            {"number": 8, "name": "Believe in Yourself", "aliases": []},
        ]},
    ],
}

# Social Science: CBSE Social Science (087), Class IX 2026-27 — one integrated course in the new NCERT book
# "Understanding Society: India and Beyond", Part 1 (9 chapters) and Part 2 (6). Chapters, numbers and titles are
# the printed book's (Contents pages, iest1ps / iest2ps on ncert.nic.in); where CBSE's theme list words a title
# differently ("Understanding Democracy", "Smart Ways to Manage Your Finances") that name is an alias. CBSE's themes
# "Authority" and "India and the World-I" are not in the book (Part 2 has "Governance and Public Policy" instead), so
# they are not listed. The generator keeps History / Geography / Political Science / Economics as subjects, so each
# chapter is listed under the discipline the book files it under; Ch 1 (Understanding Social Science) introduces all
# four and is listed, and stored, under each. Topics: the book's section headings with CBSE's outline. CBSE has not
# published the marks per chapter yet.
_SST9_SOURCE = "https://cbseacademic.nic.in/web_material/CurriculumMain27/SecPart1/SocialScience_SecP1IX_2026-27.pdf"
_SST9_INTRO = {"number": 1, "name": "Understanding Social Science", "aliases": [],
               "topics": "Meaning, scope and relevance of Social Science; Social Science from an Indian perspective; "
                         "Geography, History, Political Science and Economics as disciplines and their "
                         "interconnections; the two-year learning journey of Grades 9 and 10"}


def _sst9(subject: str, part1: list, part2: list) -> dict:
    return {"subject": subject, "class_grade": "9", "source": _SST9_SOURCE, "theory_marks": None, "units": [
        {"book": "social_science_part_1", "chapter_type": "theme", "name": "Social Science Part 1",
         "chapters": [dict(_SST9_INTRO), *part1]},
        {"book": "social_science_part_2", "chapter_type": "theme", "name": "Social Science Part 2", "chapters": part2},
    ]}


_GEOGRAPHY_9 = _sst9("Geography", [
    {"number": 2, "name": "Shaping of the Earth's Surface", "aliases": [],
     "topics": "Interior of the Earth; plate tectonics; weathering and erosion; agents of gradation: running water "
               "(waterfalls, meanders, deltas), waves and currents, glaciers, wind, underground water; landforms and "
               "disasters: earthquakes, landslides, avalanches, glacial lake outburst floods (GLOFs), dust storms"},
    {"number": 3, "name": "Atmosphere and Climate", "aliases": [],
     "topics": "Composition of the atmosphere; structure of the atmosphere; elements of weather and climate; seasons "
               "of India and the monsoon: causes and effects; floods; climate change and carbon footprint"},
], [
    {"number": 1, "name": "Oceans and Life", "aliases": [],
     "topics": "Ocean relief; waves; tides: spring and neap tides; ocean currents; significance of marine resources, "
               "navigation, fishing and livelihoods; cyclones and tsunamis, early warning systems; important "
               "maritime rules and regulations"},
    {"number": 2, "name": "Life on Earth", "aliases": [],
     "topics": "Terrestrial biomes: forest, grassland, desert, tundra; aquatic biomes; biome pyramid; ecological "
               "balance and biodiversity; biosphere reserves in India; forest ecotourism; forests and livelihoods, "
               "forest dwellers, GI-tagged forest products; challenges and government efforts to support forest "
               "dwellers; ecological commons"},
])

_HISTORY_9 = _sst9("History", [
    {"number": 4, "name": "Early Humans and Beginning of Civilisation",
     "aliases": ["Early Humans and Beginning of Civilization"],
     "topics": "The invention of writing: before and after; Palaeolithic hunter-gatherers; Mesolithic "
               "hunter-gatherers; the Neolithic revolution; the Neolithic period in the Indian subcontinent; "
               "Harappan and contemporary cultures; Mesopotamian civilisation: Sumerians, Akkadians, Assyrians, "
               "Babylonians; Egyptian civilisation; the Chinese civilisation"},
    {"number": 5, "name": "State and Society up to 1000 CE",
     "aliases": ["State and Society (up to 1000 CE)", "State and Society (upto 1000 CE)", "State and Society"],
     "topics": "The Vedic period and the four Vedas; early kingdoms and republics; Kautilya's saptanga; varna and "
               "jati; family and society, role of women; religious life and the emergence of Bhakti; the quest for "
               "knowledge; agriculture and land revenue, irrigation; trade routes and ports; guilds"},
], [
    {"number": 3, "name": "Resistance and Resilience (1000-1700 CE)",
     "aliases": ["Resistance and Resilience (1000–1700 CE)", "Resistance and Resilience (1000 CE - 1700 CE)",
                 "Resistance and Resilience (1000 CE–1700 CE)", "Resistance and Resilience"],
     "topics": "Safeguarding sovereignty: resistance, alliances and confederacies; Rajput-Mughal dynamics (1500-1700 "
               "CE); Mewar's resistance against the Mughals; art and architecture, languages and literature; the "
               "Bhakti tradition; forts and fortifications; expansion of the Indian economy and state"},
])

_POLITICAL_SCIENCE_9 = _sst9("Political Science", [
    {"number": 6, "name": "Democracy", "aliases": ["Understanding Democracy"],
     "topics": "Meaning and roots of democracy in India; popular sovereignty; rule of law; fundamental rights; "
               "separation of powers; accountability and transparency; multi-party system; safeguarding the rights "
               "of vulnerable groups; parliamentary and presidential systems; democracy and you"},
    {"number": 7, "name": "Elections", "aliases": [],
     "topics": "Importance of elections; the electoral system; the laws: Representation of the People Acts; "
               "Delimitation Commission; Election Commission of India (ECI); constituency, electoral rolls, "
               "enumerators; political parties, coalition government, anti-defection law"},
], [
    {"number": 4, "name": "Governance and Public Policy", "aliases": [],
     "topics": "Government and governance; evolution of governance in India; good governance; challenges to good "
               "governance; e-governance: technology for better governance; the meaning of public policy; what is "
               "'public' about public policy; participants in the public policy process; the making of a public "
               "policy: key stages"},
])

_ECONOMICS_9 = _sst9("Economics", [
    {"number": 8, "name": "Building Blocks in Economics: The Problem of Choice",
     "aliases": ["Building Blocks in Economics"],
     "topics": "Scarcity; choices and opportunity cost; what economists do; what to produce and for whom; how to "
               "produce; planned economy; market economy; mixed economy; welfare economy and social safety nets"},
    {"number": 9, "name": "The Price Puzzle: What Drives the Market", "aliases": [],
     "topics": "Law of demand and its determinants: price of related goods, income, tastes, seasonality, future price "
               "expectations; law of supply and its determinants: number of sellers, technology; market equilibrium, "
               "surplus and shortage; real-world deviations; price ceilings; market failures: externalities, "
               "information asymmetry, public goods; regulation of unfair practices; limits of government "
               "intervention"},
], [
    {"number": 5, "name": "Managing Your Personal Finances", "aliases": ["Smart Ways to Manage Your Finances"],
     "topics": "Income; budgeting and its steps; saving; investing and the power of early investments; inflation and "
               "purchasing power; simple and compound interest; protection and risk management, insurance; "
               "borrowing and credit; risk, return, time horizon, liquidity; personal income tax"},
    {"number": 6, "name": "From Ideas to Startups", "aliases": [],
     "topics": "Entrepreneurship and the resources needed to start a business; functional areas of a business: "
               "management and operations, finance and accounting, human resources, marketing and sales; "
               "successful entrepreneurs; creative destruction; start-up ecosystem in India, Make in India; MSMEs and "
               "the unorganised sector; stages of a business plan; profit and loss, balance sheet"},
])

SYLLABUS = {
    ("9", "science"): _SCIENCE_9,
    ("9", "english"): _ENGLISH_9,
    ("9", "history"): _HISTORY_9,
    ("9", "geography"): _GEOGRAPHY_9,
    ("9", "political science"): _POLITICAL_SCIENCE_9,
    ("9", "economics"): _ECONOMICS_9,
    ("10", "science"): _SCIENCE_10,
    ("10", "history"): _HISTORY_10,
    ("10", "geography"): _GEOGRAPHY_10,
    ("10", "political science"): _POLITICAL_SCIENCE_10,
    ("10", "economics"): _ECONOMICS_10,
    ("10", "english"): _ENGLISH_10,
    **SYLLABUS_XI_XII,              # Classes XI and XII: app/services/cbse_syllabus_xi_xii.py
}


def _key(class_grade, subject) -> tuple:
    return re.sub(r"\D", "", str(class_grade or "")), " ".join(re.split(r"[\s_]+", (subject or "").strip().lower()))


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


def unit_title(unit: dict) -> str:
    """"Unit I · World of Living", "Section II · Livelihoods, Economies and Societies", "Footprints Without Feet"."""
    return f"{unit.get('kind', 'Unit')} {unit['number']} · {unit['name']}" if unit.get("number") else unit["name"]


def chapter_reference(syllabus: dict, name: str) -> Optional[str]:
    """CBSE's syllabus text for one chapter, for the generation prompt (fits one reference slot). How the board
    examines it and what it does not assess come first, so the cut at the slot size can never lose them."""
    ch = find_chapter(syllabus, name)
    if not ch:
        return None
    marks = f" ({ch['marks']} marks)" if ch.get("marks") else ""
    parts = [f"CBSE {SESSION} syllabus, Class {syllabus['class_grade']} {syllabus['subject']}, "
             f"{unit_title(ch['unit'])}, Ch {ch['number']} {ch['name']}{marks}"
             + ("" if (marks or ch["name"])[-1] in "?!" else ".")]
    if ch.get("board_note"):
        parts.append(f"Board note: {ch['board_note']}.")
    not_assessed = "; ".join(x.rstrip(".") for x in (ch.get("not_assessed"), syllabus.get("general_not_assessed"))
                             if x)
    if not_assessed:
        parts.append(f"Do NOT ask (not assessed): {not_assessed}.")
    tail = f" Map work: {ch['map_work']}." if ch.get("map_work") else ""
    assessed = (ch.get("topics") or ch["unit"].get("assessed") or "").rstrip(".")
    if assessed:
        # CBSE's longer topic lists are cut at a topic boundary so the reference fits one slot
        room = REFERENCE_MAX_CHARS - len(" ".join(parts)) - len(" Assessed: .") - len(tail)
        if len(assessed) > room:
            cut = assessed[:room - 4]
            assessed = cut[:max(cut.rfind("; "), cut.rfind(", "), 0)].rstrip(" ;,") + " ..."
        parts.append(f"Assessed: {assessed}.")
    return " ".join(parts) + tail
