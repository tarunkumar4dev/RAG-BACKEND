-- Migration 38: CBSE 2026-27 Mathematics Syllabus Registry & Alias Tables (Classes 10, 11, 12)
-- Generated from syllabus/cbse_maths_2026_27.json. Non-destructive & idempotent.
-- NOTE: Per project policy, existing ncert_chunks.chapter, ncert_questions.chapter, and
-- questions.chapter strings are NOT rewritten in place; they resolve cleanly through
-- maths_syllabus_aliases + optional canonical_chapter_id metadata.

BEGIN;

CREATE TABLE IF NOT EXISTS maths_syllabus_chapters (
    id                TEXT PRIMARY KEY,
    session           TEXT NOT NULL,
    class_grade       TEXT NOT NULL,
    unit_id           TEXT,
    unit_name         TEXT,
    unit_marks        INTEGER,
    chapter_number    INTEGER,
    ncert_chapter_no  INTEGER,
    canonical_name    TEXT NOT NULL,
    name_hi           TEXT,
    db_chapter        TEXT,
    assessment_scope  TEXT NOT NULL DEFAULT 'summative',
    has_ncert_chunks  BOOLEAN NOT NULL DEFAULT TRUE,
    in_cbse_syllabus  BOOLEAN NOT NULL DEFAULT TRUE,
    verified          BOOLEAN NOT NULL DEFAULT TRUE,
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_maths_syllabus_chapters_class
    ON maths_syllabus_chapters (class_grade, chapter_number);

CREATE TABLE IF NOT EXISTS maths_syllabus_topics (
    id                TEXT PRIMARY KEY,
    chapter_id        TEXT NOT NULL REFERENCES maths_syllabus_chapters(id) ON DELETE CASCADE,
    class_grade       TEXT NOT NULL,
    topic_name        TEXT NOT NULL,
    subtopics         JSONB NOT NULL DEFAULT '[]'::jsonb,
    assessment_scope  TEXT NOT NULL DEFAULT 'summative',
    in_cbse_syllabus  BOOLEAN NOT NULL DEFAULT TRUE,
    verified          BOOLEAN NOT NULL DEFAULT TRUE,
    note              TEXT
);

CREATE INDEX IF NOT EXISTS idx_maths_syllabus_topics_chapter
    ON maths_syllabus_topics (chapter_id);

CREATE TABLE IF NOT EXISTS maths_syllabus_aliases (
    class_grade           TEXT NOT NULL,
    alias_normalized      TEXT NOT NULL,
    alias_raw             TEXT NOT NULL,
    canonical_chapter_id  TEXT NOT NULL REFERENCES maths_syllabus_chapters(id) ON DELETE CASCADE,
    legacy_db_chapter     TEXT,
    focus_topic_hint      TEXT,
    PRIMARY KEY (class_grade, alias_normalized)
);

CREATE INDEX IF NOT EXISTS idx_maths_syllabus_aliases_canonical
    ON maths_syllabus_aliases (canonical_chapter_id);

INSERT INTO maths_syllabus_chapters (
    id, session, class_grade, unit_id, unit_name, unit_marks,
    chapter_number, ncert_chapter_no, canonical_name, name_hi,
    db_chapter, assessment_scope, has_ncert_chunks, in_cbse_syllabus, verified
) VALUES
    ('10-real-numbers', '2026-27', '10', '10-U1', 'Number Systems', 6, 1, 1, 'Real Numbers', 'वास्तविक संख्याएँ', 'Real Numbers', 'summative', TRUE, TRUE, TRUE),
    ('10-polynomials', '2026-27', '10', '10-U2', 'Algebra', 20, 2, 2, 'Polynomials', 'बहुपद', 'Polynomials', 'summative', TRUE, TRUE, FALSE),
    ('10-pair-linear-equations', '2026-27', '10', '10-U2', 'Algebra', 20, 3, 3, 'Pair of Linear Equations in Two Variables', 'दो चर वाले रैखिक समीकरण युग्म', 'Pair of Linear Equations in Two Variables', 'summative', TRUE, TRUE, FALSE),
    ('10-quadratic-equations', '2026-27', '10', '10-U2', 'Algebra', 20, 4, 4, 'Quadratic Equations', 'द्विघात समीकरण', 'Quadratic Equations', 'summative', TRUE, TRUE, FALSE),
    ('10-arithmetic-progressions', '2026-27', '10', '10-U2', 'Algebra', 20, 5, 5, 'Arithmetic Progressions', 'समांतर श्रेढ़ियाँ', 'Arithmetic Progressions', 'summative', TRUE, TRUE, TRUE),
    ('10-coordinate-geometry', '2026-27', '10', '10-U3', 'Coordinate Geometry', 6, 7, 7, 'Coordinate Geometry', 'निर्देशांक ज्यामिति', 'Coordinate Geometry', 'summative', TRUE, TRUE, FALSE),
    ('10-triangles', '2026-27', '10', '10-U4', 'Geometry', 15, 6, 6, 'Triangles', 'त्रिभुज', 'Triangles', 'summative', TRUE, TRUE, FALSE),
    ('10-circles', '2026-27', '10', '10-U4', 'Geometry', 15, 10, 10, 'Circles', 'वृत्त', 'Circles', 'summative', TRUE, TRUE, TRUE),
    ('10-intro-trigonometry', '2026-27', '10', '10-U5', 'Trigonometry', 12, 8, 8, 'Introduction to Trigonometry', 'त्रिकोणमिति का परिचय', 'Introduction to Trigonometry', 'summative', TRUE, TRUE, FALSE),
    ('10-some-applications-trigonometry', '2026-27', '10', '10-U5', 'Trigonometry', 12, 9, 9, 'Some Applications of Trigonometry', 'त्रिकोणमिति के कुछ अनुप्रयोग', 'Some Applications of Trigonometry', 'summative', TRUE, TRUE, TRUE),
    ('10-areas-related-to-circles', '2026-27', '10', '10-U6', 'Mensuration', 10, 11, 11, 'Areas Related to Circles', 'वृत्तों से संबंधित क्षेत्रफल', 'Areas Related to Circles', 'summative', TRUE, TRUE, TRUE),
    ('10-surface-areas-volumes', '2026-27', '10', '10-U6', 'Mensuration', 10, 12, 12, 'Surface Areas and Volumes', 'पृष्ठीय क्षेत्रफल और आयतन', 'Surface Areas and Volumes', 'summative', TRUE, TRUE, FALSE),
    ('10-statistics', '2026-27', '10', '10-U7', 'Statistics and Probability', 11, 13, 13, 'Statistics', 'सांख्यिकी', 'Statistics', 'summative', TRUE, TRUE, FALSE),
    ('10-probability', '2026-27', '10', '10-U7', 'Statistics and Probability', 11, 14, 14, 'Probability', 'प्रायिकता', 'Probability', 'summative', TRUE, TRUE, TRUE),
    ('11-sets', '2026-27', '11', '11-U1', 'Sets and Functions', 23, 1, 1, 'Sets', 'समुच्चय', 'SETS', 'summative', TRUE, TRUE, TRUE),
    ('11-relations-and-functions', '2026-27', '11', '11-U1', 'Sets and Functions', 23, 2, 2, 'Relations and Functions', 'संबंध एवं फलन', 'RELATIONS AND FUNCTIONS', 'summative', TRUE, TRUE, TRUE),
    ('11-trigonometric-functions', '2026-27', '11', '11-U1', 'Sets and Functions', 23, 3, 3, 'Trigonometric Functions', 'त्रिकोणमितीय फलन', 'TRIGONOMETRIC FUNCTIONS', 'summative', TRUE, TRUE, TRUE),
    ('11-complex-numbers', '2026-27', '11', '11-U2', 'Algebra', 25, 4, 4, 'Complex Numbers and Quadratic Equations', 'सम्मिश्र संख्याएँ और द्विघातीय समीकरण', 'COMPLEX NUMBERS AND QUADRATIC EQUATIONS', 'summative', TRUE, TRUE, TRUE),
    ('11-linear-inequalities', '2026-27', '11', '11-U2', 'Algebra', 25, 5, 5, 'Linear Inequalities', 'रैखिक असमिकाएँ', 'LINEAR INEQUALITIES', 'summative', TRUE, TRUE, TRUE),
    ('11-permutations-combinations', '2026-27', '11', '11-U2', 'Algebra', 25, 6, 6, 'Permutations and Combinations', 'क्रमचय और संचय', 'PERMUTATIONS AND COMBINATIONS', 'summative', TRUE, TRUE, TRUE),
    ('11-binomial-theorem', '2026-27', '11', '11-U2', 'Algebra', 25, 7, 7, 'Binomial Theorem', 'द्विपद प्रमेय', 'BINOMIALTHEOREM', 'summative', TRUE, TRUE, TRUE),
    ('11-sequence-and-series', '2026-27', '11', '11-U2', 'Algebra', 25, 8, 8, 'Sequence and Series', 'अनुक्रम तथा श्रेणी', 'SEQUENCES AND SERIES', 'summative', TRUE, TRUE, TRUE),
    ('11-straight-lines', '2026-27', '11', '11-U3', 'Coordinate Geometry', 12, 9, 9, 'Straight Lines', 'सरल रेखाएँ', 'STRAIGHT LINES', 'summative', TRUE, TRUE, TRUE),
    ('11-conic-sections', '2026-27', '11', '11-U3', 'Coordinate Geometry', 12, 10, 10, 'Conic Sections', 'शंकु परिच्छेद', 'CONIC SECTIONS', 'summative', TRUE, TRUE, TRUE),
    ('11-intro-3d-geometry', '2026-27', '11', '11-U3', 'Coordinate Geometry', 12, 11, 11, 'Introduction to Three-dimensional Geometry', 'त्रिविमीय ज्यामिति का परिचय', 'INTRODUCTION TO THREE DIMENSIONAL GEOMETRY', 'summative', TRUE, TRUE, TRUE),
    ('11-limits-and-derivatives', '2026-27', '11', '11-U4', 'Calculus', 8, 12, 12, 'Limits and Derivatives', 'सीमा और अवकलज', 'LIMITS AND DERIVATIVES', 'summative', TRUE, TRUE, TRUE),
    ('11-statistics', '2026-27', '11', '11-U5', 'Statistics and Probability', 12, 13, 13, 'Statistics', 'सांख्यिकी', 'STATISTICS', 'summative', TRUE, TRUE, TRUE),
    ('11-probability', '2026-27', '11', '11-U5', 'Statistics and Probability', 12, 14, 14, 'Probability', 'प्रायिकता', 'PROBABILITY', 'summative', TRUE, TRUE, TRUE),
    ('11-mathematical-induction', '2026-27', '11', '11-U2', 'Algebra', NULL, 15, NULL, 'Principle of Mathematical Induction', 'गणितीय आगमन का सिद्धांत', NULL, 'formative_only', FALSE, FALSE, TRUE),
    ('12-relations-and-functions', '2026-27', '12', '12-U1', 'Relations and Functions', 8, 1, 1, 'Relations and Functions', 'संबंध एवं फलन', 'RELATIONS AND FUNCTIONS', 'summative', TRUE, TRUE, FALSE),
    ('12-inverse-trigonometric-functions', '2026-27', '12', '12-U1', 'Relations and Functions', 8, 2, 2, 'Inverse Trigonometric Functions', 'प्रतिलोम त्रिकोणमितीय फलन', 'INVERSE TRIGONOMETRIC FUNCTIONS', 'summative', TRUE, TRUE, TRUE),
    ('12-matrices', '2026-27', '12', '12-U2', 'Algebra', 10, 3, 3, 'Matrices', 'आव्यूह', 'MATRICES', 'summative', TRUE, TRUE, TRUE),
    ('12-determinants', '2026-27', '12', '12-U2', 'Algebra', 10, 4, 4, 'Determinants', 'सारणिक', 'DETERMINANTS', 'summative', TRUE, TRUE, FALSE),
    ('12-continuity-and-differentiability', '2026-27', '12', '12-U3', 'Calculus', 35, 5, 5, 'Continuity and Differentiability', 'सांतत्य तथा अवकलनीयता', 'CONTINUITY AND DIFFERENTIBILITY', 'summative', TRUE, TRUE, FALSE),
    ('12-applications-of-derivatives', '2026-27', '12', '12-U3', 'Calculus', 35, 6, 6, 'Applications of Derivatives', 'अवकलज के अनुप्रयोग', 'APPLICATION OF DERIVATIVES', 'summative', TRUE, TRUE, FALSE),
    ('12-integrals', '2026-27', '12', '12-U3', 'Calculus', 35, 7, 7, 'Integrals', 'समाकलन', 'INTEGRALS', 'summative', TRUE, TRUE, FALSE),
    ('12-application-of-integrals', '2026-27', '12', '12-U3', 'Calculus', 35, 8, 8, 'Application of the Integrals', 'समाकलनों के अनुप्रयोग', 'APPLICATION OF INTEGRALS', 'summative', TRUE, TRUE, FALSE),
    ('12-differential-equations', '2026-27', '12', '12-U3', 'Calculus', 35, 9, 9, 'Differential Equations', 'अवकल समीकरण', 'DIFFERENTIAL EQUATIONS', 'summative', TRUE, TRUE, FALSE),
    ('12-vectors', '2026-27', '12', '12-U4', 'Vectors and Three-dimensional Geometry', 14, 10, 10, 'Vectors', 'सदिश बीजगणित', 'VECTOR ALGEBRA', 'summative', TRUE, TRUE, FALSE),
    ('12-3d-geometry', '2026-27', '12', '12-U4', 'Vectors and Three-dimensional Geometry', 14, 11, 11, 'Three-dimensional Geometry', 'त्रि-विमीय ज्यामिति', 'THREE DIMENSIONAL GEOMETRY', 'summative', TRUE, TRUE, FALSE),
    ('12-linear-programming', '2026-27', '12', '12-U5', 'Linear Programming', 5, 12, 12, 'Linear Programming', 'रैखिक प्रोग्रामन', 'LINEAR PROGRAMMING', 'summative', TRUE, TRUE, TRUE),
    ('12-probability', '2026-27', '12', '12-U6', 'Probability', 8, 13, 13, 'Probability', 'प्रायिकता', 'PROBABILITY', 'summative', TRUE, TRUE, FALSE)
ON CONFLICT (id) DO UPDATE SET
    session = EXCLUDED.session,
    class_grade = EXCLUDED.class_grade,
    unit_id = EXCLUDED.unit_id,
    unit_name = EXCLUDED.unit_name,
    unit_marks = EXCLUDED.unit_marks,
    chapter_number = EXCLUDED.chapter_number,
    ncert_chapter_no = EXCLUDED.ncert_chapter_no,
    canonical_name = EXCLUDED.canonical_name,
    name_hi = EXCLUDED.name_hi,
    db_chapter = EXCLUDED.db_chapter,
    assessment_scope = EXCLUDED.assessment_scope,
    has_ncert_chunks = EXCLUDED.has_ncert_chunks,
    in_cbse_syllabus = EXCLUDED.in_cbse_syllabus,
    verified = EXCLUDED.verified,
    updated_at = NOW();

INSERT INTO maths_syllabus_topics (
    id, chapter_id, class_grade, topic_name, subtopics,
    assessment_scope, in_cbse_syllabus, verified, note
) VALUES
    ('10-real-numbers-fta', '10-real-numbers', '10', 'Fundamental Theorem of Arithmetic', '["Fundamental Theorem of Arithmetic — statement and prime factorisation", "HCF and LCM using prime factorisation", "Checking whether a^n ends with the digit 0 and composite number proofs"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('10-real-numbers-irrationality', '10-real-numbers', '10', 'Proofs of irrationality', '["Proofs of irrationality of √2, √3, √5", "Irrationality of combined expressions (e.g., 3 + 2√5, 1/√2)"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('10-real-numbers-euclid-legacy', '10-real-numbers', '10', 'Euclid''s division lemma and algorithm (Removed)', '["Euclid''s division lemma", "Euclid''s division algorithm for HCF"]'::jsonb, 'excluded', FALSE, TRUE, NULL),
    ('10-real-numbers-decimals-legacy', '10-real-numbers', '10', 'Decimal expansions of rational numbers (Removed)', '["Terminating and non-terminating repeating decimal expansions"]'::jsonb, 'excluded', FALSE, TRUE, NULL),
    ('10-polynomials-zeros', '10-polynomials', '10', 'Zeros of a polynomial', '["Geometrical meaning of the zeros of a polynomial", "Finding number of zeros from the graph of y = p(x)", "Finding zeros of a quadratic polynomial algebraically"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('10-polynomials-coefficients', '10-polynomials', '10', 'Relationship between zeros and coefficients of quadratic polynomials', '["Sum and product of zeros (α + β = -b/a, αβ = c/a) of quadratic polynomials", "Forming a quadratic polynomial given sum and product of zeros", "Symmetric expressions of zeros of a quadratic polynomial"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('10-polynomials-division-legacy', '10-polynomials', '10', 'Division algorithm for polynomials and cubic polynomials (Removed)', '["Division algorithm for polynomials", "Relationship between zeros and coefficients of cubic polynomials"]'::jsonb, 'excluded', FALSE, FALSE, NULL),
    ('10-pair-linear-equations-graphical', '10-pair-linear-equations', '10', 'Graphical method and consistency', '["Formulating a pair of linear equations in two variables", "Graphical method of solution of a pair of linear equations", "Consistency/inconsistency and algebraic conditions (a₁/a₂, b₁/b₂, c₁/c₂) for number of solutions"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('10-pair-linear-equations-algebraic', '10-pair-linear-equations', '10', 'Algebraic methods: substitution and elimination', '["Algebraic solution by substitution method", "Algebraic solution by elimination method", "Simple situational word problems"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('10-pair-linear-equations-cross-mult-legacy', '10-pair-linear-equations', '10', 'Cross-multiplication method and reducible equations (Removed)', '["Cross-multiplication method", "Equations reducible to a pair of linear equations"]'::jsonb, 'excluded', FALSE, FALSE, NULL),
    ('10-quadratic-equations-standard', '10-quadratic-equations', '10', 'Standard form and factorisation', '["Standard form ax² + bx + c = 0 (a ≠ 0) and checking quadratic equations", "Solutions of quadratic equations by factorisation (real roots only)"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('10-quadratic-equations-formula-nature', '10-quadratic-equations', '10', 'Quadratic formula, discriminant and nature of roots', '["Solutions by quadratic formula (only real roots)", "Relationship between discriminant (D = b² − 4ac) and nature of roots", "Situational problems based on day-to-day activities"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('10-quadratic-equations-completing-square-legacy', '10-quadratic-equations', '10', 'Method of completing the square (Removed)', '["Solution of a quadratic equation by completing the square"]'::jsonb, 'excluded', FALSE, FALSE, NULL),
    ('10-ap-nth-term', '10-arithmetic-progressions', '10', 'Motivation and nth term of an AP', '["Motivation for studying Arithmetic Progression, first term and common difference", "Derivation and applications of the nth term of an AP"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('10-ap-sum-n-terms', '10-arithmetic-progressions', '10', 'Sum of the first n terms of an AP', '["Derivation and applications of sum of first n terms of an AP", "Daily life situational problems based on AP"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('10-coordinate-distance', '10-coordinate-geometry', '10', 'Distance formula', '["Review of concepts of coordinate geometry", "Distance formula and problems on collinearity, types of triangles/quadrilaterals and equidistant points"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('10-coordinate-section', '10-coordinate-geometry', '10', 'Section formula (internal division)', '["Section formula (internal division)", "Mid-point formula and points of trisection"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('10-coordinate-area-legacy', '10-coordinate-geometry', '10', 'Area of a triangle using coordinates (Removed)', '["Area of a triangle by coordinate formula"]'::jsonb, 'excluded', FALSE, FALSE, NULL),
    ('10-triangles-bpt', '10-triangles', '10', 'Similar triangles and Basic Proportionality Theorem', '["Definitions, examples and counter examples of similar figures and triangles", "Basic Proportionality Theorem (Thales'' Theorem — proof and applications)", "Converse of Basic Proportionality Theorem (statement and applications)"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('10-triangles-criteria', '10-triangles', '10', 'Criteria for similarity of triangles', '["AAA / AA similarity criterion (state without proof and apply)", "SSS similarity criterion (state without proof and apply)", "SAS similarity criterion (state without proof and apply)"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('10-triangles-areas-pythagoras-legacy', '10-triangles', '10', 'Areas of similar triangles and Pythagoras theorem (Removed)', '["Ratio of areas of two similar triangles", "Pythagoras theorem and its converse"]'::jsonb, 'excluded', FALSE, FALSE, NULL),
    ('10-circles-tangent-perpendicular', '10-circles', '10', 'Tangent to a circle at point of contact', '["Tangent at a point of contact and secant vs tangent", "Theorem (Prove): Tangent at any point of a circle is perpendicular to the radius through the point of contact"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('10-circles-external-tangents', '10-circles', '10', 'Tangents from an external point', '["Number of tangents from a point on or outside a circle", "Theorem (Prove): Lengths of tangents drawn from an external point to a circle are equal and applications"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('10-trig-ratios', '10-intro-trigonometry', '10', 'Trigonometric ratios of acute angles', '["Trigonometric ratios of an acute angle of a right-angled triangle (well-defined proof)", "Relationships between trigonometric ratios (reciprocal and quotient relations)"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('10-trig-specific-angles', '10-intro-trigonometry', '10', 'Trigonometric ratios of 0°, 30°, 45°, 60°, 90°', '["Motivate ratios defined at 0° and 90° and values at 30°, 45° and 60°", "Evaluating trigonometric expressions and solving angle equations"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('10-trig-identities', '10-intro-trigonometry', '10', 'Trigonometric Identities', '["Proof and applications of the identity sin²A + cos²A = 1", "Proving simple trigonometric identities (only simple identities)"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('10-trig-complementary-legacy', '10-intro-trigonometry', '10', 'Trigonometric ratios of complementary angles (Removed)', '["Trigonometric ratios of complementary angles (90° − A)"]'::jsonb, 'excluded', FALSE, FALSE, NULL),
    ('10-heights-distances', '10-some-applications-trigonometry', '10', 'Heights and Distances', '["Angle of elevation and angle of depression (line of sight)", "Simple problems using a single right triangle (angles 30°, 45°, 60° only)", "Problems involving not more than two right triangles (angles 30°, 45°, 60° only)"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('10-areas-sectors-segments', '10-areas-related-to-circles', '10', 'Area of sectors and segments of a circle', '["Length of an arc and perimeter/circumference of a sector", "Area of sectors of a circle", "Area of segments of a circle (restricted to central angles 60°, 90°, and 120° only)"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('10-sav-surface-area', '10-surface-areas-volumes', '10', 'Surface area of a combination of solids', '["Surface areas of combinations of any two solids (cubes, cuboids, spheres, hemispheres, right circular cylinders/cones)"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('10-sav-volume', '10-surface-areas-volumes', '10', 'Volume of a combination of solids', '["Volumes of combinations of any two solids (cubes, cuboids, spheres, hemispheres, right circular cylinders/cones)"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('10-sav-conversion-frustum-legacy', '10-surface-areas-volumes', '10', 'Conversion of solid shape and frustum of a cone (Removed)', '["Conversion of solid from one shape to another", "Frustum of a cone"]'::jsonb, 'excluded', FALSE, FALSE, NULL),
    ('10-statistics-grouped', '10-statistics', '10', 'Mean, median and mode of grouped data', '["Mean of grouped data (direct, assumed mean, and step-deviation methods)", "Mode of grouped data (avoiding bimodal situations)", "Median of grouped data and cumulative frequency", "Empirical relationship: 3 Median = Mode + 2 Mean"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('10-statistics-ogive-legacy', '10-statistics', '10', 'Graphical representation of cumulative frequency distribution / Ogive (Removed)', '["Less-than and more-than cumulative frequency ogives"]'::jsonb, 'excluded', FALSE, FALSE, NULL),
    ('10-probability-classical', '10-probability', '10', 'Classical definition of probability and simple problems', '["Classical definition of probability: P(E) = n(E)/n(S)", "Sure event, impossible event, and complementary events: P(E) + P(not E) = 1", "Simple problems on finding probability of an event (coins, dice, playing cards, numbers)"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('11-sets-basics', '11-sets', '11', 'Sets, representations, types and subsets', '["Sets and their representations, Empty set, Finite and Infinite sets, Equal sets", "Subsets, subsets of a set of real numbers especially intervals (with notations), Universal set"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('11-sets-operations', '11-sets', '11', 'Venn diagrams, operations and complement', '["Venn diagrams, Union and Intersection of sets, Difference of sets", "Complement of a set and properties of complement"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('11-sets-practical-union', '11-sets', '11', 'Practical problems on Union and Intersection of two sets', '["Practical problems on Union and Intersection of two sets (n(A∪B) word problems)"]'::jsonb, 'formative_only', TRUE, TRUE, NULL),
    ('11-rel-cartesian-relations', '11-relations-and-functions', '11', 'Cartesian product and relations', '["Ordered pairs, Cartesian product of sets (including R × R × R) and element count", "Relation, pictorial diagrams, domain, co-domain and range of a relation"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('11-rel-functions-graphs', '11-relations-and-functions', '11', 'Functions, real-valued functions and algebra of functions', '["Function as a special type of relation: domain, co-domain and range", "Real valued functions & graphs (constant, identity, polynomial, rational, modulus, signum, exponential, logarithmic, greatest integer)", "Sum, difference, product and quotients of functions"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('11-rel-composition-formative', '11-relations-and-functions', '11', 'Composition of Functions', '["Composition of Functions (formative assessment only)"]'::jsonb, 'formative_only', TRUE, TRUE, NULL),
    ('11-trig-angles-unit-circle', '11-trigonometric-functions', '11', 'Angles (radians/degrees) and unit-circle trigonometric functions', '["Positive and negative angles; measuring angles in radians and degrees and conversion", "Unit-circle definition of trigonometric functions, sin²x + cos²x = 1, signs, domain, range and graphs"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('11-trig-compound-identities', '11-trigonometric-functions', '11', 'Trigonometric identities of sum, difference and multiple angles', '["Compound angle formulae: sin(x±y), cos(x±y), tan(x±y), cot(x±y)", "Transformation identities (sin α ± sin β, cos α ± cos β)", "Identities related to sin 2x, cos 2x, tan 2x, sin 3x, cos 3x and tan 3x"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('11-trig-equations-formative', '11-trigonometric-functions', '11', 'General solution of trigonometric equations', '["General solution of trigonometric equations of type sin y = sin a, cos y = cos a and tan y = tan a"]'::jsonb, 'formative_only', TRUE, TRUE, NULL),
    ('11-complex-algebra', '11-complex-numbers', '11', 'Algebraic properties and Argand plane', '["Need for complex numbers (√−1) and standard form a + ib", "Algebraic properties and identities of complex numbers", "Modulus, conjugate and Argand plane representation"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('11-complex-polar-fta-formative', '11-complex-numbers', '11', 'Polar representation, Fundamental Theorem of Algebra, quadratic equations', '["Polar representation of complex numbers", "Statement of Fundamental Theorem of Algebra and complex solutions of quadratic equations"]'::jsonb, 'formative_only', TRUE, TRUE, NULL),
    ('11-inequalities-one-var', '11-linear-inequalities', '11', 'Algebraic solutions of linear inequalities in one variable', '["Linear inequalities and algebraic solutions in one variable", "Representation of solutions on the number line and word problems"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('11-inequalities-two-var-formative', '11-linear-inequalities', '11', 'Graphical solution of linear inequalities in two variables', '["Graphical solution of linear inequalities and systems of linear inequalities in two variables"]'::jsonb, 'formative_only', TRUE, TRUE, NULL),
    ('11-pnc-all', '11-permutations-combinations', '11', 'Fundamental principle of counting, permutations and combinations', '["Fundamental principle of counting and factorial n (n!)", "Permutations (nPr), derivation and permutations when objects are not all distinct", "Combinations (nCr), connections with nPr and simple applications"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('11-binomial-positive-index', '11-binomial-theorem', '11', 'Binomial theorem for positive integral indices', '["Historical perspective and Pascal''s triangle", "Statement and proof of binomial theorem for positive integral indices and simple applications"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('11-binomial-general-middle-formative', '11-binomial-theorem', '11', 'General and middle term in binomial expansion', '["General term and middle term in binomial expansion"]'::jsonb, 'formative_only', TRUE, TRUE, NULL),
    ('11-seq-gp-am-gm', '11-sequence-and-series', '11', 'Arithmetic Mean, Geometric Progression and A.M.–G.M. relation', '["Sequence and series concepts and Arithmetic Mean (A.M.)", "Geometric Progression (G.P.): general term and sum of n terms", "Infinite G.P. and its sum", "Geometric Mean (G.M.) and relation between A.M. and G.M."]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('11-seq-special-sums-formative', '11-sequence-and-series', '11', 'Formulae for special sums ∑k, ∑k², ∑k³', '["Special sums of first n natural numbers: ∑k, ∑k² and ∑k³"]'::jsonb, 'formative_only', TRUE, TRUE, NULL),
    ('11-lines-slope-forms', '11-straight-lines', '11', 'Slope, angle, forms of equation and distance formulas', '["Slope of a line, conditions for parallelism/perpendicularity and angle between two lines", "Various forms of equations of a line: parallel to axis, point-slope, slope-intercept, two-point, intercept form", "Distance of a point from a line and distance between two parallel lines"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('11-lines-normal-general-formative', '11-straight-lines', '11', 'Normal form and general equation of a line', '["Normal form and general equation of a line"]'::jsonb, 'formative_only', TRUE, TRUE, NULL),
    ('11-conics-standard', '11-conic-sections', '11', 'Sections of a cone: circle, parabola, ellipse, hyperbola', '["Sections of a cone and degenerated conic sections (point, line, intersecting lines)", "Standard equation and properties of a circle", "Standard equations and simple properties of parabola (including latus rectum)", "Standard equations and simple properties of ellipse and hyperbola"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('11-3d-coordinates-distance', '11-intro-3d-geometry', '11', 'Coordinates and distance between two points in 3D', '["Coordinate axes and coordinate planes in three dimensions", "Coordinates of a point in space and octants", "Distance between two points in three dimensions"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('11-3d-section-formative', '11-intro-3d-geometry', '11', 'Section formula', '["Section formula in three-dimensional geometry"]'::jsonb, 'formative_only', TRUE, TRUE, NULL),
    ('11-limits', '11-limits-and-derivatives', '11', 'Intuitive idea and evaluation of limits', '["Intuitive idea of limit", "Limits of polynomials and rational functions", "Limits of trigonometric, exponential and logarithmic functions"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('11-derivatives', '11-limits-and-derivatives', '11', 'Derivatives and rules of differentiation', '["Derivative as rate of change and slope of tangent (first principles)", "Derivative of sum, difference, product and quotient of polynomial and trigonometric functions"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('11-derivatives-chain-rule-formative', '11-limits-and-derivatives', '11', 'Derivatives of composite functions (Chain rule)', '["Derivatives of composite functions (Chain rule)"]'::jsonb, 'formative_only', TRUE, TRUE, NULL),
    ('11-statistics-dispersion', '11-statistics', '11', 'Measures of Dispersion: Range, Mean deviation, variance and standard deviation', '["Measures of dispersion: Range", "Mean deviation about mean and median for ungrouped and grouped data", "Variance and standard deviation of ungrouped, discrete and continuous frequency distributions"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('11-probability-axiomatic', '11-probability', '11', 'Events and Axiomatic (set theoretic) probability', '["Events: occurrence of events, ''not'', ''and'' and ''or'' events, exhaustive and mutually exclusive events", "Axiomatic (set theoretic) probability and addition rule of probability", "Probability of an event and probability of ''not'', ''and'', ''or'' events"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('11-probability-sample-space-formative', '11-probability', '11', 'Random experiments; outcomes, sample space (set representation)', '["Random experiments, outcomes and set representation of sample space"]'::jsonb, 'formative_only', TRUE, TRUE, NULL),
    ('11-pmi-process', '11-mathematical-induction', '11', 'Process of the proof by induction and simple applications', '["Natural numbers as the least inductive subset of real numbers", "Process of the proof by mathematical induction and simple applications"]'::jsonb, 'formative_only', TRUE, TRUE, NULL),
    ('12-rf-relations', '12-relations-and-functions', '12', 'Types of relations and equivalence relations', '["Types of relations: reflexive, symmetric, transitive and equivalence relations", "Equivalence classes"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('12-rf-functions', '12-relations-and-functions', '12', 'One to one and onto functions', '["One-one (injective) functions", "Onto (surjective) functions and bijective functions"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('12-rf-composition-invertible-legacy', '12-relations-and-functions', '12', 'Composition of functions, invertible functions and binary operations (Removed)', '["Composition of functions and invertible functions", "Binary operations"]'::jsonb, 'excluded', FALSE, FALSE, NULL),
    ('12-itf-principal', '12-inverse-trigonometric-functions', '12', 'Definition, domain, range, principal value branch and graphs', '["Definition, domain and range of inverse trigonometric functions", "Principal value branch evaluation", "Graphs of inverse trigonometric functions"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('12-itf-properties-legacy', '12-inverse-trigonometric-functions', '12', 'Properties of inverse trigonometric functions (Removed)', '["Properties and simplification identities of inverse trigonometric functions"]'::jsonb, 'excluded', FALSE, TRUE, NULL),
    ('12-matrices-types-ops', '12-matrices', '12', 'Concept, order, types and operations on matrices', '["Concept, notation, order, equality and types of matrices (zero, identity)", "Addition, scalar multiplication, matrix multiplication and properties (including non-commutativity and non-zero zero divisors of order 2)"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('12-matrices-transpose-invertible', '12-matrices', '12', 'Transpose, symmetric/skew-symmetric and invertible matrices', '["Transpose of a matrix; symmetric and skew-symmetric matrices", "Invertible matrices and proof of uniqueness of inverse (real entries)"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('12-matrices-elementary-ops-legacy', '12-matrices', '12', 'Elementary row and column operations (Removed)', '["Finding inverse of a matrix by elementary row/column operations"]'::jsonb, 'excluded', FALSE, TRUE, NULL),
    ('12-det-basics-area-minors', '12-determinants', '12', 'Determinants (up to 3×3), area of a triangle, minors and co-factors', '["Determinant of a square matrix (up to 3 × 3 matrices)", "Applications of determinants in finding area of a triangle and collinearity", "Minors and co-factors of matrix elements"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('12-det-adjoint-inverse-systems', '12-determinants', '12', 'Adjoint, inverse and solving system of linear equations', '["Adjoint and inverse of a square matrix", "Consistency, inconsistency and number of solutions of linear systems", "Solving system of linear equations in two or three variables (unique solution) using inverse of a matrix"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('12-det-properties-cramer-legacy', '12-determinants', '12', 'Properties of determinants and Cramer''s rule (Removed)', '["Properties of determinants", "Cramer''s rule"]'::jsonb, 'excluded', FALSE, FALSE, NULL),
    ('12-cd-continuity-chain-implicit', '12-continuity-and-differentiability', '12', 'Continuity, differentiability, chain rule and implicit/inverse trig derivatives', '["Continuity at a point and algebra of continuous functions", "Differentiability and chain rule for composite functions", "Derivatives of implicit functions and inverse trigonometric functions (sin⁻¹x, cos⁻¹x, tan⁻¹x)"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('12-cd-exp-log-parametric-higher', '12-continuity-and-differentiability', '12', 'Exponential/logarithmic functions, parametric forms and second-order derivatives', '["Exponential and logarithmic functions and their derivatives", "Logarithmic differentiation", "Derivatives of functions expressed in parametric forms", "Second order derivatives"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('12-cd-mvt-legacy', '12-continuity-and-differentiability', '12', 'Mean Value Theorem (Rolle''s and Lagrange''s) (Removed)', '["Mean Value Theorem (Rolle''s and Lagrange''s)"]'::jsonb, 'excluded', FALSE, FALSE, NULL),
    ('12-aod-rate-inc-dec-maxima', '12-applications-of-derivatives', '12', 'Rate of change, increasing/decreasing functions and maxima/minima', '["Rate of change of quantities", "Increasing and decreasing functions", "Maxima and minima (first derivative test and second derivative test)", "Absolute maximum and minimum in a closed interval and simple real-life optimisation problems"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('12-aod-tangents-approx-legacy', '12-applications-of-derivatives', '12', 'Tangents and normals, and Approximations (Removed)', '["Tangents and normals", "Approximations using differentials"]'::jsonb, 'excluded', FALSE, FALSE, NULL),
    ('12-integrals-indefinite', '12-integrals', '12', 'Indefinite integrals: substitution, partial fractions, by parts and special forms', '["Integration as inverse process of differentiation", "Integration by substitution and using trigonometric identities", "Integrals of special quadratic/irrational forms (dx/(x²±a²), dx/√(ax²+bx+c), √(a²±x²) etc.)", "Integration by partial fractions", "Integration by parts and ∫ e^x[f(x) + f''(x)] dx"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('12-integrals-definite', '12-integrals', '12', 'Fundamental Theorem of Calculus and definite integrals', '["Fundamental Theorem of Calculus (without proof) and evaluation of definite integrals", "Evaluation of definite integrals by substitution", "Basic properties of definite integrals"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('12-integrals-limit-sum-legacy', '12-integrals', '12', 'Definite integral as the limit of a sum (Removed)', '["Definite integral as the limit of a sum"]'::jsonb, 'excluded', FALSE, FALSE, NULL),
    ('12-aoi-simple-curves', '12-application-of-integrals', '12', 'Area under simple curves (lines, circles, parabolas, ellipses)', '["Area under simple curves: lines, circles, parabolas and ellipses in standard form only", "Area bounded by a curve, coordinate axes and bounding ordinates/abscissae"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('12-aoi-two-curves-legacy', '12-application-of-integrals', '12', 'Area between two curves (Removed)', '["Area bounded between two curves"]'::jsonb, 'excluded', FALSE, FALSE, NULL),
    ('12-de-basics-methods', '12-differential-equations', '12', 'Order, degree, solutions and first-order differential equations', '["Definition, order and degree of a differential equation", "General and particular solutions of a differential equation", "Method of separation of variables", "Homogeneous differential equations of first order and first degree", "Linear differential equations: dy/dx + py = q and dx/dy + px = q"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('12-de-formation-legacy', '12-differential-equations', '12', 'Formation of differential equations (Removed)', '["Formation of differential equation whose general solution is given"]'::jsonb, 'excluded', FALSE, FALSE, NULL),
    ('12-vectors-algebra', '12-vectors', '12', 'Types, components, addition, scalar multiplication and section formula', '["Vectors & scalars, magnitude and direction, direction cosines & direction ratios", "Types of vectors, addition, multiplication by a scalar, components and position vector", "Position vector of a point dividing a line segment in a given ratio (section formula)"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('12-vectors-products', '12-vectors', '12', 'Scalar (dot) product and vector (cross) product', '["Scalar (dot) product of vectors, properties and projection of a vector on a line", "Vector (cross) product of vectors and geometrical interpretation/applications"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('12-vectors-stp-legacy', '12-vectors', '12', 'Scalar triple product (Removed)', '["Scalar triple product of vectors"]'::jsonb, 'excluded', FALSE, FALSE, NULL),
    ('12-3d-lines', '12-3d-geometry', '12', 'Direction cosines/ratios and equations, angle & shortest distance of lines', '["Direction cosines and direction ratios of a line joining two points", "Cartesian equation and vector equation of a line in space", "Angle between two lines", "Skew lines and shortest distance between two lines (skew and parallel)"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('12-3d-planes-legacy', '12-3d-geometry', '12', 'Planes and line-plane relations (Removed)', '["Equation of a plane, angle between two planes, distance of a point from a plane, angle between line and plane"]'::jsonb, 'excluded', FALSE, FALSE, NULL),
    ('12-lpp-graphical', '12-linear-programming', '12', 'Graphical method of solving LPP in two variables', '["Introduction and LPP terminology: constraints, objective function and optimization", "Graphical method of solution for problems in two variables (up to three non-trivial constraints)", "Feasible and infeasible regions (bounded or unbounded) and optimal feasible solutions"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('12-prob-conditional-bayes', '12-probability', '12', 'Conditional probability, multiplication theorem, independence, total probability and Bayes'' theorem', '["Conditional probability and properties", "Multiplication theorem on probability", "Independent events", "Theorem of total probability and Bayes'' theorem"]'::jsonb, 'summative', TRUE, TRUE, NULL),
    ('12-prob-random-vars-binomial-legacy', '12-probability', '12', 'Random variables, probability distribution and Bernoulli trials (Removed)', '["Random variables and probability distribution, mean and variance", "Bernoulli trials and binomial distribution"]'::jsonb, 'excluded', FALSE, FALSE, NULL)
ON CONFLICT (id) DO UPDATE SET
    chapter_id = EXCLUDED.chapter_id,
    class_grade = EXCLUDED.class_grade,
    topic_name = EXCLUDED.topic_name,
    subtopics = EXCLUDED.subtopics,
    assessment_scope = EXCLUDED.assessment_scope,
    in_cbse_syllabus = EXCLUDED.in_cbse_syllabus,
    verified = EXCLUDED.verified,
    note = EXCLUDED.note;

INSERT INTO maths_syllabus_aliases (
    class_grade, alias_normalized, alias_raw, canonical_chapter_id, legacy_db_chapter, focus_topic_hint
) VALUES
    ('10', 'real numbers', '10-real-numbers', '10-real-numbers', 'Real Numbers', NULL),
    ('10', 'वास्तविक संख्याएँ', 'वास्तविक संख्याएँ', '10-real-numbers', 'Real Numbers', NULL),
    ('10', 'real number', 'Real Number', '10-real-numbers', 'Real Numbers', NULL),
    ('10', '1', '1', '10-real-numbers', 'Real Numbers', NULL),
    ('10', 'polynomials', '10-polynomials', '10-polynomials', 'Polynomials', NULL),
    ('10', 'बहुपद', 'बहुपद', '10-polynomials', 'Polynomials', NULL),
    ('10', 'polynomial', 'Polynomial', '10-polynomials', 'Polynomials', NULL),
    ('10', '2', '2', '10-polynomials', 'Polynomials', NULL),
    ('10', 'pair linear equations', '10-pair-linear-equations', '10-pair-linear-equations', 'Pair of Linear Equations in Two Variables', NULL),
    ('10', 'pair of linear equations in two variables', 'Pair of Linear Equations in Two Variables', '10-pair-linear-equations', 'Pair of Linear Equations in Two Variables', NULL),
    ('10', 'दो चर वाले रैखिक समीकरण युग्म', 'दो चर वाले रैखिक समीकरण युग्म', '10-pair-linear-equations', 'Pair of Linear Equations in Two Variables', NULL),
    ('10', 'pair of linear equations', 'Pair of Linear Equations', '10-pair-linear-equations', 'Pair of Linear Equations in Two Variables', NULL),
    ('10', 'linear equations in two variables', 'Linear Equations in Two Variables', '10-pair-linear-equations', 'Pair of Linear Equations in Two Variables', NULL),
    ('10', '3', '3', '10-pair-linear-equations', 'Pair of Linear Equations in Two Variables', NULL),
    ('10', 'quadratic equations', '10-quadratic-equations', '10-quadratic-equations', 'Quadratic Equations', NULL),
    ('10', 'द्विघात समीकरण', 'द्विघात समीकरण', '10-quadratic-equations', 'Quadratic Equations', NULL),
    ('10', 'quadratic equation', 'Quadratic Equation', '10-quadratic-equations', 'Quadratic Equations', NULL),
    ('10', '4', '4', '10-quadratic-equations', 'Quadratic Equations', NULL),
    ('10', 'arithmetic progressions', '10-arithmetic-progressions', '10-arithmetic-progressions', 'Arithmetic Progressions', NULL),
    ('10', 'समांतर श्रेढ़ियाँ', 'समांतर श्रेढ़ियाँ', '10-arithmetic-progressions', 'Arithmetic Progressions', NULL),
    ('10', 'arithmetic progression', 'Arithmetic Progression', '10-arithmetic-progressions', 'Arithmetic Progressions', NULL),
    ('10', 'ap', 'AP', '10-arithmetic-progressions', 'Arithmetic Progressions', NULL),
    ('10', '5', '5', '10-arithmetic-progressions', 'Arithmetic Progressions', NULL),
    ('10', 'coordinate geometry', '10-coordinate-geometry', '10-coordinate-geometry', 'Coordinate Geometry', NULL),
    ('10', 'निर्देशांक ज्यामिति', 'निर्देशांक ज्यामिति', '10-coordinate-geometry', 'Coordinate Geometry', NULL),
    ('10', 'co ordinate geometry', 'Co-ordinate Geometry', '10-coordinate-geometry', 'Coordinate Geometry', NULL),
    ('10', '7', '7', '10-coordinate-geometry', 'Coordinate Geometry', NULL),
    ('10', 'triangles', '10-triangles', '10-triangles', 'Triangles', NULL),
    ('10', 'त्रिभुज', 'त्रिभुज', '10-triangles', 'Triangles', NULL),
    ('10', 'triangle', 'Triangle', '10-triangles', 'Triangles', NULL),
    ('10', '6', '6', '10-triangles', 'Triangles', NULL),
    ('10', 'circles', '10-circles', '10-circles', 'Circles', NULL),
    ('10', 'वृत्त', 'वृत्त', '10-circles', 'Circles', NULL),
    ('10', '10', '10', '10-circles', 'Circles', NULL),
    ('10', 'intro trigonometry', '10-intro-trigonometry', '10-intro-trigonometry', 'Introduction to Trigonometry', NULL),
    ('10', 'introduction to trigonometry', 'Introduction to Trigonometry', '10-intro-trigonometry', 'Introduction to Trigonometry', NULL),
    ('10', 'त्रिकोणमिति का परिचय', 'त्रिकोणमिति का परिचय', '10-intro-trigonometry', 'Introduction to Trigonometry', NULL),
    ('10', 'trigonometry', 'Trigonometry', '10-intro-trigonometry', 'Introduction to Trigonometry', NULL),
    ('10', 'trigonometric identities', 'Trigonometric Identities', '10-intro-trigonometry', 'Introduction to Trigonometry', 'Trigonometric Identities'),
    ('10', 'त्रिकोणमितीय सर्वसमिकाएँ', 'त्रिकोणमितीय सर्वसमिकाएँ', '10-intro-trigonometry', 'Introduction to Trigonometry', NULL),
    ('10', '8', '8', '10-intro-trigonometry', 'Introduction to Trigonometry', NULL),
    ('10', 'some applications trigonometry', '10-some-applications-trigonometry', '10-some-applications-trigonometry', 'Some Applications of Trigonometry', NULL),
    ('10', 'some applications of trigonometry', 'Some Applications of Trigonometry', '10-some-applications-trigonometry', 'Some Applications of Trigonometry', NULL),
    ('10', 'त्रिकोणमिति के कुछ अनुप्रयोग', 'त्रिकोणमिति के कुछ अनुप्रयोग', '10-some-applications-trigonometry', 'Some Applications of Trigonometry', NULL),
    ('10', 'heights and distances', 'Heights and Distances', '10-some-applications-trigonometry', 'Some Applications of Trigonometry', NULL),
    ('10', 'heights and distance', 'Heights and Distance', '10-some-applications-trigonometry', 'Some Applications of Trigonometry', NULL),
    ('10', 'applications of trigonometry', 'Applications of Trigonometry', '10-some-applications-trigonometry', 'Some Applications of Trigonometry', NULL),
    ('10', 'ऊँचाई और दूरी', 'ऊँचाई और दूरी', '10-some-applications-trigonometry', 'Some Applications of Trigonometry', NULL),
    ('10', '9', '9', '10-some-applications-trigonometry', 'Some Applications of Trigonometry', NULL),
    ('10', 'areas related to circles', '10-areas-related-to-circles', '10-areas-related-to-circles', 'Areas Related to Circles', NULL),
    ('10', 'वृत्तों से संबंधित क्षेत्रफल', 'वृत्तों से संबंधित क्षेत्रफल', '10-areas-related-to-circles', 'Areas Related to Circles', NULL),
    ('10', 'area related to circles', 'Area Related to Circles', '10-areas-related-to-circles', 'Areas Related to Circles', NULL),
    ('10', '11', '11', '10-areas-related-to-circles', 'Areas Related to Circles', NULL),
    ('10', 'surface areas volumes', '10-surface-areas-volumes', '10-surface-areas-volumes', 'Surface Areas and Volumes', NULL),
    ('10', 'surface areas and volumes', 'Surface Areas and Volumes', '10-surface-areas-volumes', 'Surface Areas and Volumes', NULL),
    ('10', 'पृष्ठीय क्षेत्रफल और आयतन', 'पृष्ठीय क्षेत्रफल और आयतन', '10-surface-areas-volumes', 'Surface Areas and Volumes', NULL),
    ('10', 'surface area and volume', 'Surface Area and Volume', '10-surface-areas-volumes', 'Surface Areas and Volumes', NULL),
    ('10', '12', '12', '10-surface-areas-volumes', 'Surface Areas and Volumes', NULL),
    ('10', 'statistics', '10-statistics', '10-statistics', 'Statistics', NULL),
    ('10', 'सांख्यिकी', 'सांख्यिकी', '10-statistics', 'Statistics', NULL),
    ('10', '13', '13', '10-statistics', 'Statistics', NULL),
    ('10', 'probability', '10-probability', '10-probability', 'Probability', NULL),
    ('10', 'प्रायिकता', 'प्रायिकता', '10-probability', 'Probability', NULL),
    ('10', '14', '14', '10-probability', 'Probability', NULL),
    ('11', 'sets', '11-sets', '11-sets', 'SETS', NULL),
    ('11', 'समुच्चय', 'समुच्चय', '11-sets', 'SETS', NULL),
    ('11', 'set', 'Set', '11-sets', 'SETS', NULL),
    ('11', '1', '1', '11-sets', 'SETS', NULL),
    ('11', 'relations and functions', '11-relations-and-functions', '11-relations-and-functions', 'RELATIONS AND FUNCTIONS', NULL),
    ('11', 'संबंध एवं फलन', 'संबंध एवं फलन', '11-relations-and-functions', 'RELATIONS AND FUNCTIONS', NULL),
    ('11', 'relations and functions class 11', 'RELATIONS AND FUNCTIONS_CLASS_11', '11-relations-and-functions', 'RELATIONS AND FUNCTIONS', NULL),
    ('11', '2', '2', '11-relations-and-functions', 'RELATIONS AND FUNCTIONS', NULL),
    ('11', 'trigonometric functions', '11-trigonometric-functions', '11-trigonometric-functions', 'TRIGONOMETRIC FUNCTIONS', NULL),
    ('11', 'त्रिकोणमितीय फलन', 'त्रिकोणमितीय फलन', '11-trigonometric-functions', 'TRIGONOMETRIC FUNCTIONS', NULL),
    ('11', '3', '3', '11-trigonometric-functions', 'TRIGONOMETRIC FUNCTIONS', NULL),
    ('11', 'complex numbers', '11-complex-numbers', '11-complex-numbers', 'COMPLEX NUMBERS AND QUADRATIC EQUATIONS', NULL),
    ('11', 'complex numbers and quadratic equations', 'Complex Numbers and Quadratic Equations', '11-complex-numbers', 'COMPLEX NUMBERS AND QUADRATIC EQUATIONS', NULL),
    ('11', 'सम्मिश्र संख्याएँ और द्विघातीय समीकरण', 'सम्मिश्र संख्याएँ और द्विघातीय समीकरण', '11-complex-numbers', 'COMPLEX NUMBERS AND QUADRATIC EQUATIONS', NULL),
    ('11', '4', '4', '11-complex-numbers', 'COMPLEX NUMBERS AND QUADRATIC EQUATIONS', NULL),
    ('11', 'linear inequalities', '11-linear-inequalities', '11-linear-inequalities', 'LINEAR INEQUALITIES', NULL),
    ('11', 'रैखिक असमिकाएँ', 'रैखिक असमिकाएँ', '11-linear-inequalities', 'LINEAR INEQUALITIES', NULL),
    ('11', '5', '5', '11-linear-inequalities', 'LINEAR INEQUALITIES', NULL),
    ('11', 'permutations combinations', '11-permutations-combinations', '11-permutations-combinations', 'PERMUTATIONS AND COMBINATIONS', NULL),
    ('11', 'permutations and combinations', 'Permutations and Combinations', '11-permutations-combinations', 'PERMUTATIONS AND COMBINATIONS', NULL),
    ('11', 'क्रमचय और संचय', 'क्रमचय और संचय', '11-permutations-combinations', 'PERMUTATIONS AND COMBINATIONS', NULL),
    ('11', '6', '6', '11-permutations-combinations', 'PERMUTATIONS AND COMBINATIONS', NULL),
    ('11', 'binomial theorem', '11-binomial-theorem', '11-binomial-theorem', 'BINOMIALTHEOREM', NULL),
    ('11', 'द्विपद प्रमेय', 'द्विपद प्रमेय', '11-binomial-theorem', 'BINOMIALTHEOREM', NULL),
    ('11', 'binomialtheorem', 'BINOMIALTHEOREM', '11-binomial-theorem', 'BINOMIALTHEOREM', NULL),
    ('11', '7', '7', '11-binomial-theorem', 'BINOMIALTHEOREM', NULL),
    ('11', 'sequence and series', '11-sequence-and-series', '11-sequence-and-series', 'SEQUENCES AND SERIES', NULL),
    ('11', 'अनुक्रम तथा श्रेणी', 'अनुक्रम तथा श्रेणी', '11-sequence-and-series', 'SEQUENCES AND SERIES', NULL),
    ('11', 'sequences and series', 'SEQUENCES AND SERIES', '11-sequence-and-series', 'SEQUENCES AND SERIES', NULL),
    ('11', '8', '8', '11-sequence-and-series', 'SEQUENCES AND SERIES', NULL),
    ('11', 'straight lines', '11-straight-lines', '11-straight-lines', 'STRAIGHT LINES', NULL),
    ('11', 'सरल रेखाएँ', 'सरल रेखाएँ', '11-straight-lines', 'STRAIGHT LINES', NULL),
    ('11', 'straight line', 'Straight Line', '11-straight-lines', 'STRAIGHT LINES', NULL),
    ('11', '9', '9', '11-straight-lines', 'STRAIGHT LINES', NULL),
    ('11', 'conic sections', '11-conic-sections', '11-conic-sections', 'CONIC SECTIONS', NULL),
    ('11', 'शंकु परिच्छेद', 'शंकु परिच्छेद', '11-conic-sections', 'CONIC SECTIONS', NULL),
    ('11', 'conic section', 'Conic Section', '11-conic-sections', 'CONIC SECTIONS', NULL),
    ('11', '10', '10', '11-conic-sections', 'CONIC SECTIONS', NULL),
    ('11', 'intro 3d geometry', '11-intro-3d-geometry', '11-intro-3d-geometry', 'INTRODUCTION TO THREE DIMENSIONAL GEOMETRY', NULL),
    ('11', 'introduction to three dimensional geometry', 'Introduction to Three-dimensional Geometry', '11-intro-3d-geometry', 'INTRODUCTION TO THREE DIMENSIONAL GEOMETRY', NULL),
    ('11', 'त्रिविमीय ज्यामिति का परिचय', 'त्रिविमीय ज्यामिति का परिचय', '11-intro-3d-geometry', 'INTRODUCTION TO THREE DIMENSIONAL GEOMETRY', NULL),
    ('11', 'introduction to 3d geometry', 'Introduction to 3D Geometry', '11-intro-3d-geometry', 'INTRODUCTION TO THREE DIMENSIONAL GEOMETRY', NULL),
    ('11', '11', '11', '11-intro-3d-geometry', 'INTRODUCTION TO THREE DIMENSIONAL GEOMETRY', NULL),
    ('11', 'limits and derivatives', '11-limits-and-derivatives', '11-limits-and-derivatives', 'LIMITS AND DERIVATIVES', NULL),
    ('11', 'सीमा और अवकलज', 'सीमा और अवकलज', '11-limits-and-derivatives', 'LIMITS AND DERIVATIVES', NULL),
    ('11', '12', '12', '11-limits-and-derivatives', 'LIMITS AND DERIVATIVES', NULL),
    ('11', 'statistics', '11-statistics', '11-statistics', 'STATISTICS', NULL),
    ('11', 'सांख्यिकी', 'सांख्यिकी', '11-statistics', 'STATISTICS', NULL),
    ('11', '13', '13', '11-statistics', 'STATISTICS', NULL),
    ('11', 'probability', '11-probability', '11-probability', 'PROBABILITY', NULL),
    ('11', 'प्रायिकता', 'प्रायिकता', '11-probability', 'PROBABILITY', NULL),
    ('11', 'probability class 11', 'PROBABILITY_CLASS_11', '11-probability', 'PROBABILITY', NULL),
    ('11', '14', '14', '11-probability', 'PROBABILITY', NULL),
    ('11', 'mathematical induction', '11-mathematical-induction', '11-mathematical-induction', NULL, NULL),
    ('11', 'principle of mathematical induction', 'Principle of Mathematical Induction', '11-mathematical-induction', NULL, NULL),
    ('11', 'गणितीय आगमन का सिद्धांत', 'गणितीय आगमन का सिद्धांत', '11-mathematical-induction', NULL, NULL),
    ('11', 'pmi', 'PMI', '11-mathematical-induction', NULL, NULL),
    ('12', 'relations and functions', '12-relations-and-functions', '12-relations-and-functions', 'RELATIONS AND FUNCTIONS', NULL),
    ('12', 'संबंध एवं फलन', 'संबंध एवं फलन', '12-relations-and-functions', 'RELATIONS AND FUNCTIONS', NULL),
    ('12', 'relations and functions class 12', 'RELATIONS AND FUNCTIONS_CLASS_12', '12-relations-and-functions', 'RELATIONS AND FUNCTIONS', NULL),
    ('12', '1', '1', '12-relations-and-functions', 'RELATIONS AND FUNCTIONS', NULL),
    ('12', 'inverse trigonometric functions', '12-inverse-trigonometric-functions', '12-inverse-trigonometric-functions', 'INVERSE TRIGONOMETRIC FUNCTIONS', NULL),
    ('12', 'प्रतिलोम त्रिकोणमितीय फलन', 'प्रतिलोम त्रिकोणमितीय फलन', '12-inverse-trigonometric-functions', 'INVERSE TRIGONOMETRIC FUNCTIONS', NULL),
    ('12', '2', '2', '12-inverse-trigonometric-functions', 'INVERSE TRIGONOMETRIC FUNCTIONS', NULL),
    ('12', 'matrices', '12-matrices', '12-matrices', 'MATRICES', NULL),
    ('12', 'आव्यूह', 'आव्यूह', '12-matrices', 'MATRICES', NULL),
    ('12', 'matrix', 'Matrix', '12-matrices', 'MATRICES', NULL),
    ('12', '3', '3', '12-matrices', 'MATRICES', NULL),
    ('12', 'determinants', '12-determinants', '12-determinants', 'DETERMINANTS', NULL),
    ('12', 'सारणिक', 'सारणिक', '12-determinants', 'DETERMINANTS', NULL),
    ('12', 'determinant', 'Determinant', '12-determinants', 'DETERMINANTS', NULL),
    ('12', '4', '4', '12-determinants', 'DETERMINANTS', NULL),
    ('12', 'continuity and differentiability', '12-continuity-and-differentiability', '12-continuity-and-differentiability', 'CONTINUITY AND DIFFERENTIBILITY', NULL),
    ('12', 'सांतत्य तथा अवकलनीयता', 'सांतत्य तथा अवकलनीयता', '12-continuity-and-differentiability', 'CONTINUITY AND DIFFERENTIBILITY', NULL),
    ('12', 'continuity and differentibility', 'CONTINUITY AND DIFFERENTIBILITY', '12-continuity-and-differentiability', 'CONTINUITY AND DIFFERENTIBILITY', NULL),
    ('12', '5', '5', '12-continuity-and-differentiability', 'CONTINUITY AND DIFFERENTIBILITY', NULL),
    ('12', 'applications of derivatives', '12-applications-of-derivatives', '12-applications-of-derivatives', 'APPLICATION OF DERIVATIVES', NULL),
    ('12', 'अवकलज के अनुप्रयोग', 'अवकलज के अनुप्रयोग', '12-applications-of-derivatives', 'APPLICATION OF DERIVATIVES', NULL),
    ('12', 'application of derivatives', 'APPLICATION OF DERIVATIVES', '12-applications-of-derivatives', 'APPLICATION OF DERIVATIVES', NULL),
    ('12', '6', '6', '12-applications-of-derivatives', 'APPLICATION OF DERIVATIVES', NULL),
    ('12', 'integrals', '12-integrals', '12-integrals', 'INTEGRALS', NULL),
    ('12', 'समाकलन', 'समाकलन', '12-integrals', 'INTEGRALS', NULL),
    ('12', 'integration', 'Integration', '12-integrals', 'INTEGRALS', NULL),
    ('12', '7', '7', '12-integrals', 'INTEGRALS', NULL),
    ('12', 'application of integrals', '12-application-of-integrals', '12-application-of-integrals', 'APPLICATION OF INTEGRALS', NULL),
    ('12', 'application of the integrals', 'Application of the Integrals', '12-application-of-integrals', 'APPLICATION OF INTEGRALS', NULL),
    ('12', 'समाकलनों के अनुप्रयोग', 'समाकलनों के अनुप्रयोग', '12-application-of-integrals', 'APPLICATION OF INTEGRALS', NULL),
    ('12', 'applications of integrals', 'Applications of Integrals', '12-application-of-integrals', 'APPLICATION OF INTEGRALS', NULL),
    ('12', '8', '8', '12-application-of-integrals', 'APPLICATION OF INTEGRALS', NULL),
    ('12', 'differential equations', '12-differential-equations', '12-differential-equations', 'DIFFERENTIAL EQUATIONS', NULL),
    ('12', 'अवकल समीकरण', 'अवकल समीकरण', '12-differential-equations', 'DIFFERENTIAL EQUATIONS', NULL),
    ('12', '9', '9', '12-differential-equations', 'DIFFERENTIAL EQUATIONS', NULL),
    ('12', 'vectors', '12-vectors', '12-vectors', 'VECTOR ALGEBRA', NULL),
    ('12', 'सदिश बीजगणित', 'सदिश बीजगणित', '12-vectors', 'VECTOR ALGEBRA', NULL),
    ('12', 'vector algebra', 'VECTOR ALGEBRA', '12-vectors', 'VECTOR ALGEBRA', NULL),
    ('12', '10', '10', '12-vectors', 'VECTOR ALGEBRA', NULL),
    ('12', '3d geometry', '12-3d-geometry', '12-3d-geometry', 'THREE DIMENSIONAL GEOMETRY', NULL),
    ('12', 'three dimensional geometry', 'Three-dimensional Geometry', '12-3d-geometry', 'THREE DIMENSIONAL GEOMETRY', NULL),
    ('12', 'त्रि विमीय ज्यामिति', 'त्रि-विमीय ज्यामिति', '12-3d-geometry', 'THREE DIMENSIONAL GEOMETRY', NULL),
    ('12', '11', '11', '12-3d-geometry', 'THREE DIMENSIONAL GEOMETRY', NULL),
    ('12', 'linear programming', '12-linear-programming', '12-linear-programming', 'LINEAR PROGRAMMING', NULL),
    ('12', 'रैखिक प्रोग्रामन', 'रैखिक प्रोग्रामन', '12-linear-programming', 'LINEAR PROGRAMMING', NULL),
    ('12', 'linear programming problem', 'Linear Programming Problem', '12-linear-programming', 'LINEAR PROGRAMMING', NULL),
    ('12', 'lpp', 'LPP', '12-linear-programming', 'LINEAR PROGRAMMING', NULL),
    ('12', '12', '12', '12-linear-programming', 'LINEAR PROGRAMMING', NULL),
    ('12', 'probability', '12-probability', '12-probability', 'PROBABILITY', NULL),
    ('12', 'प्रायिकता', 'प्रायिकता', '12-probability', 'PROBABILITY', NULL),
    ('12', 'probability class 12', 'PROBABILITY_CLASS_12', '12-probability', 'PROBABILITY', NULL),
    ('12', '13', '13', '12-probability', 'PROBABILITY', NULL)
ON CONFLICT (class_grade, alias_normalized) DO UPDATE SET
    alias_raw = EXCLUDED.alias_raw,
    canonical_chapter_id = EXCLUDED.canonical_chapter_id,
    legacy_db_chapter = EXCLUDED.legacy_db_chapter,
    focus_topic_hint = EXCLUDED.focus_topic_hint;

ALTER TABLE IF EXISTS questions ADD COLUMN IF NOT EXISTS canonical_chapter_id TEXT;
ALTER TABLE IF EXISTS questions ADD COLUMN IF NOT EXISTS legacy_chapter TEXT;

DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM information_schema.tables
        WHERE table_schema = 'public' AND table_name = 'questions'
    ) AND EXISTS (
        SELECT 1 FROM information_schema.tables
        WHERE table_schema = 'public' AND table_name = 'tests'
    ) THEN
        UPDATE questions q
        SET
            legacy_chapter = COALESCE(q.legacy_chapter, q.chapter),
            canonical_chapter_id = a.canonical_chapter_id
        FROM tests t, maths_syllabus_aliases a
        WHERE q.test_id = t.id
          AND LOWER(COALESCE(t.subject, '')) IN ('mathematics', 'maths', 'math')
          AND regexp_replace(COALESCE(t.class_grade::text, ''), '[^0-9]', '', 'g') = a.class_grade
          AND LOWER(BTRIM(COALESCE(q.chapter, ''))) = LOWER(BTRIM(a.alias_raw))
          AND q.canonical_chapter_id IS NULL;
    END IF;
END $$;

DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM information_schema.tables
        WHERE table_schema = 'public' AND table_name = 'ncert_chunks'
    ) THEN
        CREATE OR REPLACE VIEW maths_ncert_chunks_resolved AS
        SELECT
            c.*,
            m.id AS canonical_chapter_id,
            m.canonical_name AS canonical_chapter_name,
            m.unit_id,
            m.unit_name,
            m.assessment_scope
        FROM ncert_chunks c
        LEFT JOIN maths_syllabus_chapters m
          ON regexp_replace(COALESCE(c.class_grade::text, ''), '[^0-9]', '', 'g') = m.class_grade
         AND (LOWER(BTRIM(c.chapter)) = LOWER(BTRIM(m.db_chapter))
              OR LOWER(BTRIM(c.chapter)) = LOWER(BTRIM(m.canonical_name)))
        WHERE LOWER(COALESCE(c.subject, '')) IN ('mathematics', 'maths', 'math');
    END IF;
END $$;

COMMIT;
