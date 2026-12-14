"""Official CBSE 2026-27 syllabus for Classes XI and XII, as data (same format as cbse_syllabus.py, which merges these
into its SYLLABUS). Mathematics keeps maths_syllabus.

Source: CBSE Curriculum 2026-27, Senior Secondary (Part 2) — one PDF per subject at
https://cbseacademic.nic.in/web_material/CurriculumMain27/SecPart2/<Subject>_SecP2_2026-27.pdf
Chapters, units and marks are CBSE's; topics are CBSE's course content, shortened. Aliases are the names the chapters
are stored under in ncert_chunks (subjects "Physics", "Chemistry", "Political Science": the duplicate copies stored as
"Physics-I" / "Physics-II" / "Chemistry-I" / "Chemistry-II" / "Political_Science" are never listed or read).

Economics: CBSE examines Statistics + Introductory Microeconomics in Class XI and Introductory Macroeconomics + Indian
Economic Development in Class XII, while NCERT labels "Introductory Microeconomics" a Class XII book and "Indian Economic
Development" a Class XI book; their text is stored under the CBSE class too.
"""
from __future__ import annotations

_SRC = "https://cbseacademic.nic.in/web_material/CurriculumMain27/SecPart2/{}_SecP2_2026-27.pdf"


def _ch(number, name, topics="", aliases=(), **extra) -> dict:
    return {"number": number, "name": name, "aliases": list(aliases), "topics": topics, **extra}


def _syl(subject, class_grade, source, theory_marks, units, **extra) -> dict:
    return {"subject": subject, "class_grade": class_grade, "source": _SRC.format(source),
            "theory_marks": theory_marks, "units": units, **extra}


# ── Physics (042) ──────────────────────────────────────────────────
# CBSE gives marks per group of units; each group is one unit here ("Units I-III ... (23 marks)").
_PHYSICS_11 = _syl("Physics", "11", "Physics", 70, [
    {"kind": "Units", "number": "I-III", "name": "Physical World and Measurement; Kinematics; Laws of Motion",
     "marks": 23, "chapters": [
        _ch(1, "Units and Measurements", "Need for measurement; units of measurement; systems of units; SI units, "
            "fundamental and derived units; significant figures; uncertainty in results; dimensions of physical "
            "quantities, dimensional analysis and its applications", ["Units and Measurement"]),
        _ch(2, "Motion in a Straight Line", "Frame of reference; elementary differentiation and integration for "
            "describing motion; uniform and non-uniform motion; average speed, average and instantaneous velocity; "
            "uniformly accelerated motion; velocity-time and position-time graphs; relations for uniformly "
            "accelerated motion (graphical and calculus treatment)"),
        _ch(3, "Motion in a Plane", "Scalar and vector quantities; position and displacement vectors; equality of "
            "vectors; multiplication by a real number; addition and subtraction of vectors; unit vector; resolution "
            "of a vector, rectangular components; scalar and vector products; motion in a plane with uniform velocity "
            "and uniform acceleration; projectile motion; uniform circular motion"),
        _ch(4, "Laws of Motion", "Force and inertia; Newton's first law; momentum and Newton's second law; impulse; "
            "Newton's third law; conservation of linear momentum and its applications; equilibrium of concurrent "
            "forces; static and kinetic friction, laws of friction, rolling friction, lubrication; dynamics of "
            "uniform circular motion: centripetal force, vehicle on a level and on a banked road"),
    ]},
    {"kind": "Units", "number": "IV-VI",
     "name": "Work, Energy and Power; Motion of System of Particles and Rigid Body; Gravitation", "marks": 17,
     "chapters": [
        _ch(5, "Work, Energy and Power", "Work done by a constant and a variable force; kinetic energy; work-energy "
            "theorem; power; potential energy, potential energy of a spring; conservative and non-conservative "
            "forces; motion in a vertical circle; elastic and inelastic collisions in one and two dimensions"),
        _ch(6, "System of Particles and Rotational Motion", "Centre of mass of a two-particle system and of a rigid "
            "body, uniform rod; momentum conservation and centre of mass motion; moment of a force, torque; angular "
            "momentum and its conservation; equilibrium of rigid bodies; equations of rotational motion; comparison "
            "of linear and rotational motion; moment of inertia, radius of gyration, values for simple objects (no "
            "derivation)", ["Systems of Particles and Rotational Motion"]),
        _ch(7, "Gravitation", "Kepler's laws of planetary motion; universal law of gravitation; acceleration due to "
            "gravity and its variation with altitude and depth; gravitational potential energy and gravitational "
            "potential; escape speed; orbital velocity of a satellite; energy of an orbiting satellite"),
    ]},
    {"kind": "Units", "number": "VII-IX",
     "name": "Properties of Bulk Matter; Thermodynamics; Behaviour of Perfect Gases and Kinetic Theory of Gases",
     "marks": 20, "chapters": [
        _ch(8, "Mechanical Properties of Solids", "Elasticity; stress-strain relationship; Hooke's law; Young's "
            "modulus, bulk modulus, shear modulus of rigidity (qualitative); Poisson's ratio; elastic energy; "
            "applications of elastic behaviour of materials (qualitative)"),
        _ch(9, "Mechanical Properties of Fluids", "Pressure due to a fluid column; Pascal's law and its applications "
            "(hydraulic lift, hydraulic brakes); effect of gravity on fluid pressure; viscosity, Stokes' law, terminal "
            "velocity; streamline and turbulent flow, critical velocity; Bernoulli's theorem and applications "
            "(Torricelli's law, dynamic lift); surface energy and surface tension, angle of contact, excess pressure "
            "across a curved surface, drops, bubbles and capillary rise"),
        _ch(10, "Thermal Properties of Matter", "Heat, temperature; thermal expansion of solids, liquids and gases, "
            "anomalous expansion of water; specific heat capacity, Cp, Cv, calorimetry; change of state, latent heat; "
            "conduction, convection and radiation, thermal conductivity; blackbody radiation (qualitative), Wien's "
            "displacement law, Stefan's law"),
        _ch(11, "Thermodynamics", "Thermal equilibrium and temperature; zeroth law of thermodynamics; heat, work and "
            "internal energy; first law of thermodynamics; second law of thermodynamics; state variables and "
            "equation of state; isothermal, adiabatic, reversible, irreversible and cyclic processes"),
        _ch(12, "Kinetic Theory", "Equation of state of a perfect gas; work done in compressing a gas; kinetic theory "
            "of gases: assumptions, concept of pressure; kinetic interpretation of temperature; rms speed; degrees of "
            "freedom, law of equipartition of energy (statement) and specific heat capacities of gases; mean free "
            "path; Avogadro's number"),
    ]},
    {"kind": "Unit", "number": "X", "name": "Oscillations and Waves", "marks": 10, "chapters": [
        _ch(13, "Oscillations", "Periodic motion: time period, frequency, displacement as a function of time, "
            "periodic functions; simple harmonic motion and its equation; phase; oscillations of a loaded spring, "
            "restoring force and force constant; energy in SHM, kinetic and potential energies; simple pendulum, "
            "expression for its time period"),
        _ch(14, "Waves", "Transverse and longitudinal waves; speed of a travelling wave; displacement relation for a "
            "progressive wave; principle of superposition; reflection of waves; standing waves in strings and organ "
            "pipes, fundamental mode and harmonics; beats"),
    ]},
])

_PHYSICS_12 = _syl("Physics", "12", "Physics", 70, [
    {"kind": "Units", "number": "I-II", "name": "Electrostatics; Current Electricity", "marks": 16, "chapters": [
        _ch(1, "Electric Charges and Fields", "Electric charges, conservation of charge; Coulomb's law, forces "
            "between multiple charges, superposition principle, continuous charge distribution; electric field, "
            "field due to a point charge, field lines; electric dipole, field due to a dipole, torque on a dipole in "
            "a uniform field; electric flux; Gauss's theorem and its applications to an infinitely long straight "
            "wire, an infinite plane sheet and a thin spherical shell"),
        _ch(2, "Electrostatic Potential and Capacitance", "Electric potential and potential difference due to a point "
            "charge, a dipole and a system of charges; equipotential surfaces; potential energy of a system of two "
            "charges and of a dipole in a field; conductors and insulators; dielectrics and polarisation; capacitors "
            "and capacitance, series and parallel combination; parallel plate capacitor with and without dielectric; "
            "energy stored in a capacitor (formula only)"),
        _ch(3, "Current Electricity", "Electric current; drift velocity, mobility and their relation with current; "
            "Ohm's law; V-I characteristics (linear and non-linear); electrical energy and power; resistivity and "
            "conductivity; temperature dependence of resistance; internal resistance, potential difference and emf "
            "of a cell; cells in series and in parallel; Kirchhoff's rules; Wheatstone bridge"),
    ]},
    {"kind": "Units", "number": "III-IV",
     "name": "Magnetic Effects of Current and Magnetism; Electromagnetic Induction and Alternating Currents",
     "marks": 17, "chapters": [
        _ch(4, "Moving Charges and Magnetism", "Magnetic field, Oersted's experiment; Biot-Savart law, circular loop; "
            "Ampere's law, infinitely long straight wire; straight solenoid (qualitative); force on a moving charge in "
            "magnetic and electric fields; force on a current-carrying conductor; force between parallel conductors, "
            "definition of ampere; torque on a current loop; current loop as a magnetic dipole; moving coil "
            "galvanometer, its current sensitivity and conversion to ammeter and voltmeter"),
        _ch(5, "Magnetism and Matter", "Bar magnet, bar magnet as an equivalent solenoid (qualitative); field of a "
            "magnetic dipole along and perpendicular to its axis (qualitative); torque on a magnetic dipole "
            "(qualitative); magnetic field lines; para-, dia- and ferromagnetic substances; magnetisation; effect of "
            "temperature on magnetic properties"),
        _ch(6, "Electromagnetic Induction", "Electromagnetic induction; Faraday's laws, induced emf and current; Lenz's "
            "law; self and mutual induction", ["Electromagnetic Induction (EMI)"]),
        _ch(7, "Alternating Current", "Alternating currents, peak and rms value; reactance and impedance; LCR series "
            "circuit (phasors only); resonance; power in AC circuits, power factor, wattless current; AC generator; "
            "transformer", ["Alternating Current (AC)"]),
    ]},
    {"kind": "Units", "number": "V-VI", "name": "Electromagnetic Waves; Optics", "marks": 18, "chapters": [
        _ch(8, "Electromagnetic Waves", "Displacement current (basic idea); electromagnetic waves and their "
            "characteristics, transverse nature (qualitative); electromagnetic spectrum: radio waves, microwaves, "
            "infrared, visible, ultraviolet, X-rays, gamma rays and their uses",
            ["Electromagnetic Waves (EM Waves)"]),
        _ch(9, "Ray Optics and Optical Instruments", "Reflection, spherical mirrors, mirror formula; refraction, total "
            "internal reflection and optical fibres; refraction at spherical surfaces, lenses, thin lens formula, "
            "lens maker's formula; magnification, power of a lens, thin lenses in contact; refraction through a "
            "prism; microscopes and astronomical telescopes (reflecting and refracting) and their magnifying powers"),
        _ch(10, "Wave Optics", "Wavefront and Huygens' principle; reflection and refraction of a plane wave using "
            "wavefronts, proof of the laws; interference, Young's double slit experiment, fringe width (final "
            "expression only); coherent sources, sustained interference; diffraction due to a single slit, width of "
            "the central maximum (qualitative)"),
    ]},
    {"kind": "Units", "number": "VII-VIII", "name": "Dual Nature of Radiation and Matter; Atoms and Nuclei",
     "marks": 12, "chapters": [
        _ch(11, "Dual Nature of Radiation and Matter", "Dual nature of radiation; photoelectric effect, Hertz and "
            "Lenard's observations; Einstein's photoelectric equation, particle nature of light; experimental study "
            "of photoelectric effect; matter waves, de Broglie relation"),
        _ch(12, "Atoms", "Alpha-particle scattering experiment; Rutherford's model of atom; Bohr model of hydrogen "
            "atom, radius, velocity and energy of the electron in the nth orbit; hydrogen line spectra (qualitative)"),
        _ch(13, "Nuclei", "Composition and size of nucleus; nuclear force; mass-energy relation, mass defect; binding "
            "energy per nucleon and its variation with mass number; nuclear fission and fusion"),
    ]},
    {"kind": "Unit", "number": "IX", "name": "Electronic Devices", "marks": 7, "chapters": [
        _ch(14, "Semiconductor Electronics: Materials, Devices and Simple Circuits", "Energy bands in conductors, "
            "semiconductors and insulators (qualitative); intrinsic and extrinsic (p and n type) semiconductors; p-n "
            "junction; semiconductor diode, I-V characteristics in forward and reverse bias; diode as a rectifier"),
    ]},
])

# ── Chemistry (043): one unit per chapter, each with its own marks ────────────────────────────────────────────
_CHEM_NOTE_11 = "s- and p-block elements (formative assessment only)"
_CHEMISTRY_11 = _syl("Chemistry", "11", "Chemistry", 70, [
    {"name": "Chemistry Part I", "chapters": [
        _ch(1, "Some Basic Concepts of Chemistry", "Importance of chemistry; nature and properties of matter and their "
            "measurement; uncertainty in measurement; laws of chemical combination; Dalton's atomic theory; atomic "
            "and molecular masses; mole concept and molar masses; percentage composition; stoichiometry and "
            "stoichiometric calculations", marks=7),
        _ch(2, "Structure of Atom", "Discovery of sub-atomic particles; atomic models; developments leading to Bohr's "
            "model; Bohr's model for hydrogen atom; towards the quantum mechanical model; quantum mechanical model of "
            "atom", marks=9),
        _ch(3, "Classification of Elements and Periodicity in Properties", "Need to classify elements; genesis of "
            "periodic classification; modern periodic law and present form of the periodic table; nomenclature of "
            "elements with Z > 100; electronic configuration and the periodic table; s-, p-, d-, f-blocks; periodic "
            "trends in properties", marks=6),
        _ch(4, "Chemical Bonding and Molecular Structure", "Kossel-Lewis approach; ionic or electrovalent bond; bond "
            "parameters; VSEPR theory; valence bond theory; hybridisation; molecular orbital theory; bonding in "
            "homonuclear diatomic molecules; hydrogen bonding", marks=7),
        _ch(5, "Thermodynamics", "Thermodynamic terms; applications; measurement of change in U and H: calorimetry; "
            "enthalpy change of a reaction; enthalpies for different types of reactions; spontaneity; Gibbs energy "
            "change and equilibrium", ["Chemical Thermodynamics"], marks=9),
        _ch(6, "Equilibrium", "Equilibrium in physical and chemical processes; law of chemical equilibrium and "
            "equilibrium constant; homogeneous and heterogeneous equilibria; applications of K; relation of K, Q and "
            "G; factors affecting equilibria; ionic equilibrium; acids, bases and salts; ionisation of acids and "
            "bases; buffer solutions; solubility equilibria of sparingly soluble salts", marks=7),
    ]},
    {"name": "Chemistry Part II", "chapters": [
        _ch(7, "Redox Reactions", "Classical idea of redox reactions; redox reactions in terms of electron transfer; "
            "oxidation number; redox reactions and electrode processes", marks=4),
        _ch(8, "Organic Chemistry: Some Basic Principles and Techniques", "Tetravalence of carbon, shapes of organic "
            "compounds; structural representations; classification and nomenclature; isomerism; fundamental concepts "
            "of reaction mechanism; methods of purification; qualitative and quantitative analysis",
            ["Organic Chemistry – Some Basic Principles and Techniques"], marks=11),
        _ch(9, "Hydrocarbons", "Classification; alkanes; alkenes; alkynes; aromatic hydrocarbons; carcinogenicity and "
            "toxicity", marks=10),
    ]},
], general_not_assessed=_CHEM_NOTE_11)

_CHEMISTRY_12 = _syl("Chemistry", "12", "Chemistry", 70, [
    {"name": "Chemistry Part I", "chapters": [
        _ch(1, "Solutions", "Types of solutions; expressing concentration; solubility; vapour pressure of liquid "
            "solutions; ideal and non-ideal solutions; colligative properties and determination of molar mass; "
            "abnormal molecular masses", marks=7),
        _ch(2, "Electrochemistry", "Electrochemical and galvanic cells; Nernst equation; conductance of electrolytic "
            "solutions; electrolytic cells and electrolysis; batteries; fuel cells; corrosion", marks=9),
        _ch(3, "Chemical Kinetics", "Rate of a chemical reaction; factors influencing rate; integrated rate equations; "
            "temperature dependence of the rate; collision theory", marks=7),
        _ch(4, "The d- and f-Block Elements", "Position in the periodic table; electronic configuration of d-block "
            "elements; general properties of transition elements; important compounds of transition elements; the "
            "lanthanoids; the actinoids; applications of d- and f-block elements",
            ["d and f Block Elements", "The d and f block elements"], marks=7),
        _ch(5, "Coordination Compounds", "Werner's theory; important terms; nomenclature; isomerism in coordination "
            "compounds; bonding in coordination compounds; bonding in metal carbonyls; importance and applications",
            marks=7),
    ]},
    {"name": "Chemistry Part II", "chapters": [
        _ch(6, "Haloalkanes and Haloarenes", "Classification; nomenclature; nature of the C-X bond; preparation of "
            "haloalkanes and haloarenes; physical properties; chemical reactions; polyhalogen compounds", marks=6),
        _ch(7, "Alcohols, Phenols and Ethers", "Classification; nomenclature; structures of functional groups; "
            "alcohols and phenols: preparation, properties, reactions; commercially important alcohols; ethers",
            marks=6),
        _ch(8, "Aldehydes, Ketones and Carboxylic Acids", "Nomenclature and structure of the carbonyl group; "
            "preparation, physical properties, chemical reactions and uses of aldehydes and ketones; structure of the "
            "carboxyl group; preparation, properties, reactions and uses of carboxylic acids", marks=8),
        _ch(9, "Amines", "Structure, classification and nomenclature of amines; preparation, physical properties and "
            "chemical reactions; preparation, properties and reactions of diazonium salts; their importance in the "
            "synthesis of aromatic compounds", marks=6),
        _ch(10, "Biomolecules", "Carbohydrates; proteins; enzymes; vitamins; nucleic acids; hormones", marks=7),
    ]},
], general_not_assessed="surface chemistry and the other topics CBSE marks as formative assessment only")

# ── Biology (044) ──────────────────────────────────────────────────
_BIOLOGY_11 = _syl("Biology", "11", "Biology", 70, [
    {"number": "I", "name": "Diversity of Living Organisms", "marks": 15, "chapters": [
        _ch(1, "The Living World", "Biodiversity; need for classification; three domains of life; taxonomy and "
            "systematics; concept of species and taxonomical hierarchy; binomial nomenclature"),
        _ch(2, "Biological Classification", "Five kingdom classification; salient features and classification of "
            "Monera, Protista and Fungi; lichens, viruses and viroids"),
        _ch(3, "Plant Kingdom", "Classification of plants into major groups; salient features and examples of algae, "
            "bryophyta, pteridophyta, gymnospermae and angiosperms"),
        _ch(4, "Animal Kingdom", "Salient features and classification of animals; non-chordates up to phyla and "
            "chordates up to class level, with examples"),
    ]},
    {"number": "II", "name": "Structural Organisation in Plants and Animals", "marks": 10, "chapters": [
        _ch(5, "Morphology of Flowering Plants", "Morphology of root, stem, leaf, inflorescence, flower, fruit and "
            "seed; description of family Solanaceae"),
        _ch(6, "Anatomy of Flowering Plants", "Anatomy and functions of tissue systems in dicots and monocots"),
        _ch(7, "Structural Organisation in Animals", "Morphology, anatomy and functions of the digestive, "
            "circulatory, respiratory, nervous and reproductive systems of frog"),
    ]},
    {"number": "III", "name": "Cell: Structure and Function", "marks": 15, "chapters": [
        _ch(8, "Cell: The Unit of Life", "Cell theory; prokaryotic and eukaryotic cells; plant and animal cells; cell "
            "envelope, membrane, wall; cell organelles: endomembrane system, ER, Golgi bodies, lysosomes, vacuoles, "
            "mitochondria, ribosomes, plastids, microbodies; cytoskeleton, cilia, flagella, centrioles; nucleus"),
        _ch(9, "Biomolecules", "Chemical constituents of living cells; structure and function of proteins, "
            "carbohydrates, lipids and nucleic acids; enzymes: types, properties, enzyme action",
            not_assessed="nature of the bond linking monomers in a polymer; dynamic state of body constituents, "
                         "concept of metabolism; metabolic basis of living; the living state"),
        _ch(10, "Cell Cycle and Cell Division", "Cell cycle; mitosis; meiosis; their significance"),
    ]},
    {"number": "IV", "name": "Plant Physiology", "marks": 12, "chapters": [
        _ch(11, "Photosynthesis in Higher Plants", "Photosynthesis as autotrophic nutrition; site and pigments; "
            "photochemical and biosynthetic phases; cyclic and non-cyclic photophosphorylation; chemiosmotic "
            "hypothesis; photorespiration; C3 and C4 pathways; factors affecting photosynthesis"),
        _ch(12, "Respiration in Plants", "Exchange of gases; cellular respiration: glycolysis, fermentation, TCA cycle "
            "and electron transport system; ATP generated; amphibolic pathways; respiratory quotient"),
        _ch(13, "Plant Growth and Development", "Seed germination; phases and rate of plant growth; conditions of "
            "growth; differentiation, dedifferentiation, redifferentiation; developmental sequence; plant growth "
            "regulators: auxin, gibberellin, cytokinin, ethylene, ABA"),
    ]},
    {"number": "V", "name": "Human Physiology", "marks": 18, "chapters": [
        _ch(14, "Breathing and Exchange of Gases", "Respiratory system in humans; mechanism and regulation of "
            "breathing; exchange and transport of gases; respiratory volumes; disorders: asthma, emphysema, "
            "occupational respiratory disorders"),
        _ch(15, "Body Fluids and Circulation", "Composition of blood, blood groups, coagulation; lymph; human heart and "
            "blood vessels; cardiac cycle, cardiac output, ECG; double circulation; regulation of cardiac activity; "
            "disorders: hypertension, coronary artery disease, angina pectoris, heart failure"),
        _ch(16, "Excretory Products and their Elimination", "Ammonotelism, ureotelism, uricotelism; human excretory "
            "system; urine formation; osmoregulation; regulation of kidney function: renin-angiotensin, ANF, ADH, "
            "diabetes insipidus; role of other organs; disorders; dialysis, artificial kidney, kidney transplant"),
        _ch(17, "Locomotion and Movement", "Ciliary, flagellar and muscular movement; skeletal muscle, contractile "
            "proteins and muscle contraction; skeletal system and functions; joints; disorders: myasthenia gravis, "
            "tetany, muscular dystrophy, arthritis, osteoporosis, gout"),
        _ch(18, "Neural Control and Coordination", "Neuron and nerves; central, peripheral and visceral nervous "
            "systems; generation and conduction of nerve impulse"),
        _ch(19, "Chemical Coordination and Integration", "Endocrine glands and hormones; hypothalamus, pituitary, "
            "pineal, thyroid, parathyroid, adrenal, pancreas, gonads; mechanism of hormone action; hypo- and "
            "hyperactivity and disorders: dwarfism, acromegaly, cretinism, goitre, diabetes, Addison's disease"),
    ]},
], general_not_assessed="digestion and absorption (formative assessment only)")

_BIOLOGY_12 = _syl("Biology", "12", "Biology", 70, [
    {"number": "VI", "name": "Reproduction", "marks": 16, "chapters": [
        _ch(1, "Sexual Reproduction in Flowering Plants", "Flower structure; male and female gametophytes; "
            "pollination: types, agencies, examples; outbreeding devices; pollen-pistil interaction; double "
            "fertilisation; endosperm and embryo, seed and fruit; apomixis, parthenocarpy, polyembryony; seed "
            "dispersal and fruit formation"),
        _ch(2, "Human Reproduction", "Male and female reproductive systems; microscopic anatomy of testis and ovary; "
            "spermatogenesis and oogenesis; menstrual cycle; fertilisation, embryo development up to blastocyst, "
            "implantation; pregnancy and placenta (elementary); parturition and lactation (elementary)"),
        _ch(3, "Reproductive Health", "Reproductive health and prevention of STDs; birth control: need and methods, "
            "contraception, MTP; amniocentesis; infertility and assisted reproductive technologies: IVF, ZIFT, GIFT"),
    ]},
    {"number": "VII", "name": "Genetics and Evolution", "marks": 20, "chapters": [
        _ch(4, "Principles of Inheritance and Variation", "Mendelian inheritance; incomplete dominance, co-dominance, "
            "multiple alleles, blood groups, pleiotropy; polygenic inheritance; chromosome theory; sex determination "
            "in humans, birds, honey bee; linkage and crossing over; haemophilia, colour blindness; thalassemia; "
            "Down's, Turner's and Klinefelter's syndromes"),
        _ch(5, "Molecular Basis of Inheritance", "DNA as genetic material; structure of DNA and RNA; DNA packaging; "
            "replication; central dogma; transcription, genetic code, translation; gene regulation: lac operon; human "
            "and rice genome projects; DNA fingerprinting"),
        _ch(6, "Evolution", "Origin of life; evidences of evolution; Darwin's contribution; modern synthetic theory; "
            "variation and natural selection, types of natural selection; gene flow and genetic drift; Hardy-Weinberg "
            "principle; adaptive radiation; human evolution"),
    ]},
    {"number": "VIII", "name": "Biology and Human Welfare", "marks": 12, "chapters": [
        _ch(7, "Human Health and Disease", "Pathogens and parasites causing malaria, dengue, chikungunya, filariasis, "
            "ascariasis, typhoid, pneumonia, common cold, amoebiasis, ringworm and their control; immunology, "
            "vaccines; cancer; HIV and AIDS; adolescence, drug and alcohol abuse", ["Human Health and Diseases"]),
        _ch(8, "Microbes in Human Welfare", "Microbes in food processing, industrial production, sewage treatment and "
            "energy generation; biocontrol agents and biofertilisers; antibiotics, production and judicious use"),
    ]},
    {"number": "IX", "name": "Biotechnology and its Applications", "marks": 12, "chapters": [
        _ch(9, "Biotechnology: Principles and Processes", "Genetic engineering (recombinant DNA technology)",
            ["Biotechnology Principles and Processes"]),
        _ch(10, "Biotechnology and its Applications", "Biotechnology in health and agriculture: human insulin and "
            "vaccine production, stem cell technology, gene therapy; GMOs, Bt crops; transgenic animals; biosafety, "
            "biopiracy and patents"),
    ]},
    {"number": "X", "name": "Ecology and Environment", "marks": 10, "chapters": [
        _ch(11, "Organisms and Populations", "Population interactions: mutualism, competition, predation, parasitism; "
            "population attributes: growth, birth rate and death rate, age distribution"),
        _ch(12, "Ecosystem", "Patterns and components; productivity and decomposition; energy flow; pyramids of "
            "number, biomass, energy"),
        _ch(13, "Biodiversity and its Conservation", "Concept, patterns and importance of biodiversity; loss and "
            "conservation; hotspots, endangered organisms, extinction, Red Data Book; sacred groves, biosphere "
            "reserves, national parks, sanctuaries, Ramsar sites", ["Biodiversity and Conservation"]),
    ]},
], general_not_assessed="environmental issues (formative assessment only)")

# ── Economics (030) ────────────────────────────────────────────────
_ECONOMICS_11 = _syl("Economics", "11", "Economics", 80, [
    {"name": "Statistics for Economics", "marks": 40, "chapters": [
        _ch(1, "Introduction (Statistics)", "What is economics; meaning, scope, functions and importance of statistics "
            "in economics", ["Introduction"]),
        _ch(2, "Collection of Data", "Primary and secondary sources; how data is collected, concepts of sampling; "
            "methods of collecting data; Census of India and National Sample Survey Organisation"),
        _ch(3, "Organisation of Data", "Meaning and types of variables; frequency distribution"),
        _ch(4, "Presentation of Data", "Tabular presentation; diagrammatic presentation: bar diagrams and pie "
            "diagrams, histogram, polygon and ogive, arithmetic line graphs (time series)"),
        _ch(5, "Measures of Central Tendency", "Arithmetic mean, median and mode, with economic interpretation"),
        _ch(6, "Correlation", "Meaning and properties; scatter diagram; Karl Pearson's method (two variables, ungrouped "
            "data); Spearman's rank correlation (non-repeated and repeated ranks)"),
        _ch(7, "Index Numbers", "Meaning and types: wholesale price index, consumer price index, index of industrial "
            "production; uses; inflation and index numbers; simple aggregative method"),
    ]},
    {"name": "Introductory Microeconomics", "marks": 40, "chapters": [
        _ch(1, "Introduction (Microeconomics)", "Microeconomics and macroeconomics; positive and normative economics; "
            "what is an economy; central problems: what, how and for whom to produce; production possibility "
            "frontier and opportunity cost", marks=4),
        _ch(2, "Theory of Consumer Behaviour", "Utility, marginal utility, law of diminishing marginal utility, "
            "consumer's equilibrium by utility analysis; indifference curve analysis: budget set and line, "
            "indifference curve and map, equilibrium; demand, market demand, determinants, schedule and curve, "
            "movements and shifts; price elasticity of demand: factors, percentage and total expenditure methods",
            marks=14),
        _ch(3, "Production and Costs", "Production function, short and long run; total, average and marginal "
            "product; returns to a factor; short-run costs: total, fixed, variable, average and marginal costs and "
            "their relationships"),
        _ch(4, "The Theory of the Firm under Perfect Competition", "Total, average and marginal revenue; producer's "
            "equilibrium (MR = MC); supply, market supply, determinants, schedule and curve, movements and shifts; "
            "price elasticity of supply, percentage-change method"),
        _ch(5, "Market Equilibrium", "Perfect competition: features; market equilibrium and effects of shifts in "
            "demand and supply (short run only); simple applications: price ceiling and price floor", marks=8),
    ]},
], general_not_assessed="Use of Statistical Tools (project work)")

_ECONOMICS_12 = _syl("Economics", "12", "Economics", 80, [
    {"name": "Introductory Macroeconomics", "marks": 40, "chapters": [
        _ch(1, "Introduction (Macroeconomics)", "What is macroeconomics; consumption, capital, final and intermediate "
            "goods; stocks and flows; gross investment and depreciation; circular flow of income (two sector)",
            ["Introduction_2"]),
        _ch(2, "National Income Accounting", "Methods of calculating national income: value added (product), "
            "expenditure, income; GNP, NNP, GDP, NDP at market price and factor cost; real and nominal GDP; GDP "
            "deflator; GDP and welfare"),
        _ch(3, "Money and Banking", "Money: meaning and functions; money supply: currency with the public and net "
            "demand deposits; money creation by commercial banks; central bank (RBI) functions; credit control: bank "
            "rate, CRR, SLR, repo and reverse repo, open market operations, margin requirement", marks=6),
        _ch(4, "Determination of Income and Employment", "Aggregate demand and its components; average and marginal "
            "propensity to consume and save; short-run equilibrium output; investment multiplier; full employment and "
            "involuntary unemployment; excess and deficient demand and measures to correct them", marks=12),
        _ch(5, "Government Budget and the Economy", "Government budget: meaning, objectives, components; revenue and "
            "capital receipts; revenue and capital expenditure; balanced, surplus and deficit budget; measures of "
            "government deficit", marks=6),
        _ch(6, "Open Economy Macroeconomics", "Balance of payments: meaning, components, surplus and deficit; foreign "
            "exchange rate: fixed, flexible and managed floating; determination in a free market; merits and "
            "demerits of flexible and fixed rates", marks=6),
    ]},
    {"name": "Indian Economic Development", "marks": 40, "chapters": [
        _ch(1, "Indian Economy on the Eve of Independence", "State of the Indian economy on the eve of independence"),
        _ch(2, "Indian Economy (1950–1990)", "Indian economic system and common goals of Five Year Plans; agriculture: "
            "institutional aspects and new agricultural strategy; industry: IPR 1956, SSI; foreign trade",
            ["Indian Economy (1950-1990)"]),
        _ch(3, "Liberalisation, Privatisation and Globalisation: An Appraisal", "Economic reforms since 1991: features "
            "and appraisal of liberalisation, privatisation and globalisation; demonetisation and GST"),
        _ch(4, "Human Capital Formation in India", "How people become a resource; role of human capital in economic "
            "development; growth of the education sector in India"),
        _ch(5, "Rural Development", "Key issues: credit and marketing, role of cooperatives; agricultural "
            "diversification; alternative farming: organic farming"),
        _ch(6, "Employment: Growth, Informalisation and Other Issues", "Growth and changes in work force participation "
            "in formal and informal sectors; problems and policies", ["Employment Growth, Informalisation and Other "
                                                                      "Issues"]),
        _ch(7, "Environment and Sustainable Development", "Sustainable economic development: meaning; effects of "
            "economic development on resources and environment, including global warming"),
        _ch(8, "Comparative Development Experiences of India and its Neighbours", "India and Pakistan; India and "
            "China; economic growth, population, sectoral development and other human development indicators",
            marks=8),
    ]},
])

# ── Accountancy (055) ──────────────────────────────────────────────
_ACCOUNTANCY_11 = _syl("Accountancy", "11", "Accountancy", 80, [
    {"number": "1", "name": "Theoretical Framework", "marks": 12, "chapters": [
        _ch(1, "Introduction to Accounting", "Meaning, objectives, advantages and limitations of accounting; types and "
            "users of accounting information; qualitative characteristics; role of accounting in business; basic "
            "accounting terms"),
        _ch(2, "Theory Base of Accounting", "GAAP; basic accounting concepts: business entity, money measurement, "
            "going concern, accounting period, cost, dual aspect, revenue recognition, matching, full disclosure, "
            "consistency, conservatism, materiality, objectivity; cash and accrual basis; AS and Ind AS; GST: "
            "characteristics and advantages", ["Conceptual Framework of Accounting"]),
    ]},
    {"number": "2", "name": "Accounting Process", "marks": 44, "chapters": [
        _ch(3, "Recording of Transactions - I", "Source documents and vouchers; accounting equation; rules of debit and "
            "credit; journal; ledger; posting and balancing; simple GST in journal entries",
            ["Recording of Transactions - I (Covers Accounting Equation, Journal, and Ledger)"]),
        _ch(4, "Recording of Transactions - II", "Special purpose books: simple cash book, cash book with bank column, "
            "petty cash book; purchases, sales, purchases return and sales return books; journal proper",
            ["Recording of Transactions - II (Covers Cash Book and other Special Purpose Subsidiary Books)"]),
        _ch(5, "Bank Reconciliation Statement", "Need and preparation of a bank reconciliation statement",
            ["Bank Reconciliation Statement (BRS)"]),
        _ch(6, "Trial Balance and Rectification of Errors", "Objectives and preparation of trial balance; types of "
            "errors; rectification of errors, suspense account"),
        _ch(7, "Depreciation, Provisions and Reserves", "Depreciation: meaning, causes, factors; SLM and WDV methods "
            "and their comparison; recording by charging to asset account or creating provision; disposal of asset; "
            "provisions and reserves, types of reserves", not_assessed="change of method of depreciation"),
    ]},
    {"number": "3", "name": "Financial Statements of Sole Proprietorship", "marks": 24, "chapters": [
        _ch(8, "Financial Statements - I", "Capital and revenue expenditure and receipts; trading and profit and loss "
            "account; balance sheet; opening and closing entries (without adjustments)",
            ["Financial Statements - I (Covers Financial Statements of Sole Proprietorship without adjustments)"]),
        _ch(9, "Financial Statements - II", "Adjustments: closing stock, outstanding and prepaid expenses, accrued and "
            "unearned income, depreciation, bad debts, provision for doubtful debts, provision for discount on "
            "debtors, manager's commission, abnormal loss, goods taken for personal use or distributed as samples",
            ["Financial Statements - II (Covers Financial Statements with adjustments)"]),
    ]},
])

_ACCOUNTANCY_12 = _syl("Accountancy", "12", "Accountancy", 80, [
    {"number": "1", "name": "Accounting for Partnership Firms", "marks": 36, "chapters": [
        _ch(1, "Accounting for Partnership: Basic Concepts", "Partnership features and deed; Indian Partnership Act 1932 "
            "provisions without a deed; fixed and fluctuating capital; profit and loss appropriation account, "
            "guarantee of profits; past adjustments; goodwill: meaning, factors, valuation by average profit, super "
            "profit and capitalisation", not_assessed="interest on partner's loan is a charge against profits, not "
                                                      "an appropriation"),
        _ch(2, "Reconstitution of a Partnership Firm – Admission of a Partner", "Change in profit sharing ratio, "
            "sacrificing and gaining ratio; revaluation of assets and reassessment of liabilities; reserves and "
            "accumulated profits; admission: new ratio, goodwill (AS 26), capital adjustment, balance sheet"),
        _ch(3, "Reconstitution of a Partnership Firm – Retirement/Death of a Partner", "Effect on profit sharing ratio; "
            "goodwill (AS 26); revaluation; accumulated profits, losses and reserves; capital adjustment; loan "
            "account of the retiring partner; deceased partner's share till date of death, executor's account",
            ["Reconstitution of a Partnership Firm – RetirementDeath of a Partner"]),
        _ch(4, "Dissolution of a Partnership Firm", "Meaning and types of dissolution; settlement of accounts: "
            "realisation account, partners' capital accounts, cash/bank account",
            not_assessed="piecemeal distribution, sale to a company and insolvency of partners"),
    ]},
    {"number": "2", "name": "Accounting for Companies", "marks": 24, "chapters": [
        _ch(5, "Accounting for Share Capital", "Features and types of companies; share and share capital, types of "
            "shares; issue of shares at par and premium, for consideration other than cash; private placement, ESOP, "
            "sweat equity; over and under subscription; forfeiture and re-issue; disclosure in the balance sheet"),
        _ch(6, "Issue and Redemption of Debentures", "Debentures: meaning and types; issue at par, premium and discount; "
            "for consideration other than cash; with terms of redemption; as collateral security; interest on "
            "debentures; writing off discount or loss on issue",
            not_assessed="redemption of debentures; TDS on debenture interest"),
    ]},
    {"number": "3", "name": "Analysis of Financial Statements", "marks": 12, "chapters": [
        _ch(7, "Financial Statements of a Company", "Meaning, nature, uses and importance; statement of profit and loss "
            "and balance sheet in the prescribed form with major headings and sub-headings (Schedule III, Companies "
            "Act 2013)", not_assessed="exceptional and extraordinary items, discontinued operations"),
        _ch(8, "Analysis of Financial Statements", "Meaning, significance, objectives, importance and limitations; "
            "tools: comparative statements, common size statements, ratio analysis, cash flow analysis"),
        _ch(9, "Accounting Ratios", "Liquidity: current, quick; solvency: debt-equity, total assets to debt, "
            "proprietary, interest coverage, debt to capital employed; activity: inventory, trade receivables, trade "
            "payables, fixed asset, net asset and working capital turnover; profitability: gross profit, operating, "
            "net profit, return on investment"),
    ]},
    {"number": "4", "name": "Cash Flow Statement", "marks": 8, "chapters": [
        _ch(10, "Cash Flow Statement", "Meaning, objectives, benefits; cash and cash equivalents; classification of "
            "activities; preparation by the indirect method (AS 3 revised); adjustments for depreciation and "
            "amortisation, profit or loss on sale of assets, dividends and tax"),
    ]},
])

# ── Political Science (028) ────────────────────────────────────────
_POLITICAL_SCIENCE_11 = _syl("Political Science", "11", "PoliticalScience", 80, [
    {"name": "Indian Constitution at Work", "marks": 40, "chapters": [
        _ch(1, "Constitution: Why and How?", "Why we need a constitution; the authority of a constitution; how the "
            "Indian Constitution was made: Constituent Assembly, procedures, inheritance of the nationalist "
            "movement, institutional arrangements; provisions adapted from other constitutions",
            ["Constitution Why and How"]),
        _ch(2, "Rights in the Indian Constitution", "Importance of rights, bill of rights; fundamental rights: equality, "
            "freedom, against exploitation, freedom of religion, cultural and educational, constitutional remedies; "
            "directive principles; relationship between fundamental rights and directive principles"),
        _ch(3, "Election and Representation", "Elections and democracy; FPTP and proportional representation; why "
            "India adopted FPTP; reservation of constituencies; free and fair elections, universal franchise, "
            "independent Election Commission; electoral reforms"),
        _ch(4, "Executive", "What is an executive; types of executives; parliamentary executive in India: President, "
            "discretionary powers; Prime Minister and Council of Ministers; permanent executive: bureaucracy"),
        _ch(5, "Legislature", "Why we need a parliament; why two houses: Rajya Sabha and Lok Sabha; powers and functions "
            "of Parliament; how Parliament makes laws; control over the executive; parliamentary committees; "
            "self-regulation of Parliament"),
        _ch(6, "Judiciary", "Why an independent judiciary; independence, appointment and removal of judges; structure "
            "of the judiciary; judicial activism; judiciary and rights; judiciary and Parliament"),
        _ch(7, "Federalism", "What is federalism; federalism in the Indian Constitution, division of powers; federalism "
            "with a strong centre; conflicts: centre-state relations, demands for autonomy, Governors and "
            "President's rule, new states, interstate conflicts; special provisions"),
        _ch(8, "Local Governments", "Why local governments; growth of local government in India; 73rd and 74th "
            "amendments: three-tier structure, elections, reservations, transfer of subjects, State Election "
            "Commissioners, State Finance Commission; implementation"),
        _ch(9, "Constitution as a Living Document", "Are constitutions static; how to amend the constitution; why so "
            "many amendments; contents of amendments; basic structure and evolution of the constitution; role of the "
            "judiciary and of political leadership", ["Consitution As A Living Document"]),
        _ch(10, "The Philosophy of the Constitution", "Meaning of the philosophy of the constitution; why go back to "
            "the Constituent Assembly; political philosophy: individual freedom, social justice, minority rights, "
            "secularism, universal franchise, federalism, national identity; procedural achievements; criticisms and "
            "limitations"),
    ]},
    {"name": "Political Theory", "marks": 40, "chapters": [
        _ch(1, "Political Theory: An Introduction", "What is politics; what we study in political theory; putting "
            "political theory into practice; why study political theory", ["Political Theory An Introduction"]),
        _ch(2, "Freedom", "The ideal of freedom; sources of constraints and why we need them; the harm principle; "
            "negative and positive liberty"),
        _ch(3, "Equality", "Why equality matters; equality of opportunities; natural and social inequalities; three "
            "dimensions of equality; feminism, socialism; how to promote equality"),
        _ch(4, "Social Justice", "What is justice: equal treatment, proportionate justice, special needs; just "
            "distribution; John Rawls' theory of justice; pursuing social justice; free markets versus state "
            "intervention"),
        _ch(5, "Rights", "What are rights; where rights come from; legal rights and the state; kinds of rights; rights "
            "and responsibilities"),
        _ch(6, "Citizenship", "Full and equal membership; equal rights; citizen and nation; universal citizenship; "
            "global citizenship"),
        _ch(7, "Nationalism", "Nations and nationalism: shared beliefs, history and identity; national "
            "self-determination; nationalism and pluralism"),
        _ch(8, "Secularism", "What is secularism; inter- and intra-religious domination; secular state; western and "
            "Indian models of secularism; criticisms of Indian secularism"),
    ]},
])

_POLITICAL_SCIENCE_12 = _syl("Political Science", "12", "PoliticalScience", 80, [
    {"name": "Contemporary World Politics", "marks": 40, "chapters": [
        _ch(1, "The End of Bipolarity", "The Soviet system; Gorbachev and the disintegration; causes and consequences "
            "of the disintegration of the Soviet Union; shock therapy; new entities: Russia, Balkan and Central Asian "
            "states; India's relations with Russia and post-communist countries", marks=6),
        _ch(2, "Contemporary Centres of Power", "European Union; ASEAN; rise of China as an economic power; Japan and "
            "South Korea as emerging powers", marks=6),
        _ch(3, "Contemporary South Asia", "Military and democracy in Pakistan and Bangladesh; monarchy and democracy in "
            "Nepal; ethnic conflict and democracy in Sri Lanka; India-Pakistan conflicts; India and its neighbours; "
            "peace and cooperation", marks=6),
        _ch(4, "International Organisations", "Meaning and importance; evolution of the UN; structures and functions; "
            "principal organs of the UN", ["International Organizations"], marks=6),
        _ch(5, "Security in the Contemporary World", "Meaning and types of security; traditional and non-traditional "
            "notions; new sources of threats; cooperative security; India's security strategy", marks=6),
        _ch(6, "Environment and Natural Resources", "Environmental concerns; global commons; common but differentiated "
            "responsibilities; India's stand; environmental movements; resource geopolitics; rights of indigenous "
            "peoples", marks=6),
        _ch(7, "Globalisation", "Concept, causes and consequences of globalisation; India and globalisation; "
            "resistance to globalisation, in India too", marks=4),
    ]},
    {"name": "Politics in India since Independence", "marks": 40, "chapters": [
        _ch(1, "Challenges of Nation-Building", "Challenges for the new nation; partition: displacement and "
            "rehabilitation; integration of princely states: Hyderabad, Manipur; reorganisation of states", marks=6),
        _ch(2, "Era of One-Party Dominance", "Building democracy; Congress dominance in the first three general "
            "elections, nature of the dominance, social and ideological coalition, factions; emergence of opposition "
            "parties", marks=4),
        _ch(3, "Politics of Planned Development", "Ideas of development; planning and the Planning Commission; the "
            "early initiatives: First Five Year Plan, rapid industrialisation", marks=2),
        _ch(4, "India's External Relations", "International context; the policy of non-alignment",
            ["India’s External Relations"], marks=6),
        _ch(5, "Challenges to and Restoration of the Congress System", "Political succession: Nehru to Shastri to "
            "Indira Gandhi; fourth general election 1967: non-Congressism, coalitions, defections; split in the "
            "Congress, presidential election 1969; the 1971 election and restoration", marks=4),
        _ch(6, "The Crisis of Democratic Order", "Background to the Emergency: economic context, Gujarat and Bihar "
            "movements, conflict with judiciary; declaration of Emergency; lessons; politics after Emergency: 1977 "
            "elections, Janata government; legacy", marks=4),
        _ch(7, "Regional Aspirations", "Region and the nation; Jammu and Kashmir: roots, disputes, politics since "
            "1948, insurgency and after; Punjab: political context, violence, road to peace; the Northeast: autonomy, "
            "secessionist movements, movements against outsiders; Assam and national integration", marks=6),
        _ch(8, "Recent Developments in Indian Politics", "Context of the 1990s; era of coalitions; political rise of "
            "the backward classes, Mandal; communalism, secularism and democracy, Ayodhya; new consensus; Lok Sabha "
            "elections 2004-2019", marks=8),
    ]},
])

# ── History (027) ──────────────────────────────────────────────────
_HISTORY_11 = _syl("History", "11", "History", 80, [
    {"kind": "Section", "number": "I", "name": "Early Societies", "chapters": [
        _ch(1, "Writing and City Life", "Iraq, 3rd millennium BCE: growth of towns; nature of early urban societies; "
            "historians' debate on the uses of writing", marks=10),
    ]},
    {"kind": "Section", "number": "II", "name": "Empires", "chapters": [
        _ch(2, "An Empire Across Three Continents", "The Roman Empire: polity, economy, society and culture; contacts "
            "with the subcontinent; slavery; cultural transformation", marks=10),
        _ch(3, "Nomadic Empires", "The Mongols: living patterns of nomadic pastoral societies; Genghis Khan and the "
            "making of the Mongol empire; military and civil administration", marks=10),
    ]},
    {"kind": "Section", "number": "III", "name": "Changing Traditions", "chapters": [
        _ch(4, "The Three Orders", "Feudal society: first, second, third and fourth orders; ancient slavery and "
            "serfdom; the fourteenth-century crisis and the rise of nation states", marks=10),
        _ch(5, "Changing Cultural Traditions", "Renaissance; Reformation; Scientific Revolution; age of exploration",
            marks=10),
    ]},
    {"kind": "Section", "number": "IV", "name": "Towards Modernisation", "chapters": [
        _ch(6, "Displacing Indigenous Peoples", "Displacement of native peoples in America and Australia; European "
            "settlement; lives and roles of indigenous peoples", marks=10),
        _ch(7, "Paths to Modernisation", "Japan: nationalism before and after the Second World War; China: Sun Yat-sen "
            "to Mao Zedong, modernisation under Deng Xiaoping; Korea", marks=15),
    ]},
])

_HISTORY_12 = _syl("History", "12", "History", 80, [
    {"name": "Themes in Indian History Part I", "marks": 25, "chapters": [
        _ch(1, "Bricks, Beads and Bones", "The Harappan civilisation: early urban centres and social institutions; "
            "archaeological sources; views of ASI and historians"),
        _ch(2, "Kings, Farmers and Towns", "Early states and economies (c. 600 BCE-600 CE); political and economic "
            "history; inscriptional evidence"),
        _ch(3, "Kinship, Caste and Class", "Early societies (c. 600 BCE-600 CE); social norms in scriptures; the "
            "Mahabharata and historians' approaches"),
        _ch(4, "Thinkers, Beliefs and Buildings", "Cultural developments (c. 600 BCE-600 CE): Buddhism, Jainism, "
            "Vedic traditions; Sanchi stupa; religious architecture and sculpture"),
    ]},
    {"name": "Themes in Indian History Part II", "marks": 25, "chapters": [
        _ch(5, "Through the Eyes of Travellers", "Perceptions of society (c. tenth to seventeenth centuries): "
            "al-Biruni, Ibn Battuta, Bernier; social, political and economic life in their accounts"),
        _ch(6, "Bhakti-Sufi Traditions", "Changes in religious beliefs and devotional texts (c. eighth to eighteenth "
            "centuries); Bhakti and Sufi saints and their philosophies"),
        _ch(7, "An Imperial Capital: Vijayanagara", "Vijayanagara (c. fourteenth to sixteenth centuries): architecture, "
            "foreign travellers' accounts, political, social and cultural life",
            ["An Imperial Capital Vijayanagara"]),
        _ch(8, "Peasants, Zamindars and the State", "Agrarian society and the Mughal empire (c. sixteenth-seventeenth "
            "centuries); state and agriculture; agrarian changes"),
    ]},
    {"name": "Themes in Indian History Part III", "marks": 25, "chapters": [
        _ch(9, "Colonialism and the Countryside", "Exploring official archives: British revenue systems; colonial "
            "records and reports; peasants and artisans"),
        _ch(10, "Rebels and the Raj", "The 1857 revolt and its representations: events, planning, spread, vision of "
            "unity; visual images"),
        _ch(11, "Mahatma Gandhi and the Nationalist Movement", "Civil disobedience and beyond: the nationalist movement "
            "under Gandhian leadership; ideas, individuals and institutions; Gandhi's mass appeal"),
        _ch(12, "Framing the Constitution", "The beginning of a new era: the Constituent Assembly and its debates on "
            "important issues"),
    ]},
])

# ── English Core (301) ─────────────────────────────────────────────
_ENGLISH_11 = _syl("English", "11", "English_core", 80, [
    {"book": "hornbill", "chapter_type": "prose", "name": "Hornbill — Prose",
     "assessed": "prose extract (comprehension, interpretation, analysis, evaluation, appreciation); short answer in "
                 "40-50 words; long answer in 120-150 words (incident, theme, passage, extract or event as reference "
                 "points; extrapolation beyond and across the text)", "chapters": [
        _ch(1, "The Portrait of a Lady"),
        _ch(2, "We're Not Afraid to Die... if We Can All Be Together", aliases=["We’re Not Afraid to Die"]),
        _ch(3, "Discovering Tut: The Saga Continues"),
        _ch(4, "The Adventure"),
        _ch(5, "Silk Road"),
    ]},
    {"book": "hornbill", "chapter_type": "poem", "name": "Hornbill — Poems",
     "assessed": "poetry extract (comprehension, interpretation, analysis, inference, appreciation); short answer in "
                 "40-50 words; long answer in 120-150 words", "chapters": [
        _ch(1, "A Photograph"),
        _ch(2, "The Laburnum Top"),
        _ch(3, "The Voice of the Rain"),
        _ch(4, "Childhood"),
        _ch(5, "Father to Son"),
    ]},
    {"book": "snapshots", "chapter_type": "prose", "name": "Snapshots",
     "assessed": "prose extract; short answer in 40-50 words; long answer in 120-150 words (global comprehension, "
                 "extrapolation beyond the text, using incidents, events and themes)", "chapters": [
        _ch(1, "The Summer of the Beautiful White Horse"),
        _ch(2, "The Address"),
        _ch(3, "Mother's Day"),
        _ch(4, "Birth"),
        _ch(5, "The Tale of Melon City"),
    ]},
])

_ENGLISH_12 = _syl("English", "12", "English_core", 80, [
    {"book": "flamingo", "chapter_type": "prose", "name": "Flamingo — Prose",
     "assessed": "prose extract (comprehension, interpretation, analysis, inference, evaluation); short answers in "
                 "40-50 words; long answer in 120-150 words (incident, theme, passage, extract or event as reference "
                 "points; extrapolation beyond and across the text)", "chapters": [
        _ch(1, "The Last Lesson"),
        _ch(2, "Lost Spring"),
        _ch(3, "Deep Water"),
        _ch(4, "The Rattrap"),
        _ch(5, "Indigo"),
        _ch(6, "Poets and Pancakes"),
        _ch(7, "The Interview"),
        _ch(8, "Going Places"),
    ]},
    {"book": "flamingo", "chapter_type": "poem", "name": "Flamingo — Poems",
     "assessed": "poetry extract (comprehension, interpretation, analysis, inference, appreciation); short answers in "
                 "40-50 words; long answer in 120-150 words", "chapters": [
        _ch(1, "My Mother at Sixty-Six"),
        _ch(2, "Keeping Quiet"),
        _ch(3, "A Thing of Beauty"),
        _ch(4, "A Roadside Stand"),
        _ch(5, "Aunt Jennifer's Tigers"),
    ]},
    {"book": "vistas", "chapter_type": "prose", "name": "Vistas",
     "assessed": "prose extract; short answers in 40-50 words; long answer in 120-150 words (global comprehension, "
                 "extrapolation beyond the text, using incidents, events and themes)", "chapters": [
        _ch(1, "The Third Level"),
        _ch(2, "The Tiger King"),
        _ch(3, "Journey to the End of the Earth"),
        _ch(4, "The Enemy"),
        _ch(5, "On the Face of It"),
        _ch(6, "Memories of Childhood"),
    ]},
])

SYLLABUS_XI_XII = {
    ("11", "physics"): _PHYSICS_11, ("12", "physics"): _PHYSICS_12,
    ("11", "chemistry"): _CHEMISTRY_11, ("12", "chemistry"): _CHEMISTRY_12,
    ("11", "biology"): _BIOLOGY_11, ("12", "biology"): _BIOLOGY_12,
    ("11", "economics"): _ECONOMICS_11, ("12", "economics"): _ECONOMICS_12,
    ("11", "accountancy"): _ACCOUNTANCY_11, ("12", "accountancy"): _ACCOUNTANCY_12,
    ("11", "political science"): _POLITICAL_SCIENCE_11, ("12", "political science"): _POLITICAL_SCIENCE_12,
    ("11", "history"): _HISTORY_11, ("12", "history"): _HISTORY_12,
    ("11", "english"): _ENGLISH_11, ("12", "english"): _ENGLISH_12,
}
