"""Regression tests for live QA bugs uncovered on /api/v1/analyze and Pillar 1:
- Bug #1: FE=0.50 (INSUFFICIENT_EVIDENCE) must not be overwritten to LIKELY_HALLUCINATED.
- Bug #2: /api/v1/analyze evidence[] must preserve NLI probabilities, URLs, and evaluation_source.
- Bug #4: deterministic_quantity_spec_rule & numeric_unit_checker sign/decimal/unit/pairs safety.
- Bug #5: NegationDetector predicate/object alignment & unit_verifier longest-match regex.
"""

from unittest.mock import patch

from fastapi.testclient import TestClient

from app.core.engine.model_registry import ModelRegistry
from app.core.engine.negation_detector import NegationDetector
from app.core.engine.numeric_unit_checker import NumericUnitChecker
from app.core.engine.pillar1_retrieval import Pillar1RetrievalEngine
from app.core.engine.types import EvidenceItem
from app.core.verification.unit_verifier import evaluate_unit_claim
from app.main import app


def test_analyze_does_not_turn_insufficient_evidence_into_hallucinated():
    client = TestClient(app)
    pipeline = ModelRegistry.get_pipeline()
    with patch.object(pipeline.retriever, "retrieve", return_value=[]):
        resp = client.post(
            "/api/v1/analyze",
            json={"query": "Who governs Mars?", "response": "Unicorns currently govern Mars."},
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data["overall_h_score"] == 0.5
    assert data["risk_level"] == "INSUFFICIENT_EVIDENCE"


def test_analyze_preserves_evidence_nli_and_provenance_fields():
    client = TestClient(app)
    pipeline = ModelRegistry.get_pipeline()
    mock_ev = [
        {
            "source_name": "Wikipedia: Tokyo",
            "source_url": "https://en.wikipedia.org/wiki/Tokyo",
            "snippet": "Tokyo is the capital and most populous city of Japan.",
            "similarity_score": 0.95,
            "retrieval_query": "capital of japan",
            "is_supporting": True,
        }
    ]
    with patch.object(pipeline.retriever, "retrieve", return_value=mock_ev):
        resp = client.post(
            "/api/v1/analyze",
            json={"query": "What is the capital of Japan?", "response": "Tokyo is the capital of Japan."},
        )
    assert resp.status_code == 200
    ev = resp.json()["evidence"][0]
    assert ev["source_url"] == "https://en.wikipedia.org/wiki/Tokyo"
    assert ev["url"] == "https://en.wikipedia.org/wiki/Tokyo"
    assert ev["evaluation_source"] == "deterministic_capital_relation_rule"
    assert ev["entailment_prob"] == 0.98
    assert ev["contradiction_prob"] == 0.0
    assert ev["neutral_prob"] == 0.02
    assert ev["relevance_score"] == 0.98


def test_unit_verifier_longest_match_and_centimeters():
    r_ok = evaluate_unit_claim("1 kilometer equals 1000 meters.")
    assert r_ok is not None and r_ok["is_consistent"] is True and r_ok["unit_to"].lower() == "meters"

    r_cm = evaluate_unit_claim("100 centimeters equals 5 meters.")
    assert r_cm is not None and r_cm["is_consistent"] is False

    r_hr = evaluate_unit_claim("1 hour equals 30 minutes.")
    assert r_hr is not None and r_hr["is_consistent"] is False


def test_numeric_checker_parses_leading_minus_word():
    checker = NumericUnitChecker()
    qs = checker.extract_quantities("Absolute zero is minus 273.15 degrees Celsius.")
    assert any(abs(q.value - (-273.15)) < 1e-6 for q in qs)


def test_quantity_spec_rule_skips_decimals_units_and_pairs_of():
    raw_nli = {"entailment": 0.1, "contradiction": 0.05, "neutral": 0.85}

    # Fractional part of -273.15 degrees must not trigger deterministic contradiction
    ev_temp = EvidenceItem(
        claim="Absolute zero is minus 273.15 degrees Celsius.",
        snippet="Absolute zero is −273.15 degrees Celsius on the Celsius scale.",
        source_name="Wikipedia: Absolute zero",
        similarity_score=0.9,
    )
    _, _, _, src_temp = Pillar1RetrievalEngine._score_result(ev_temp.claim, ev_temp, raw_nli, 0)
    assert src_temp == "neural_deberta_nli"

    # Unit noun "meters" must not trigger discrete count rule against "1 meter"
    ev_unit = EvidenceItem(
        claim="One kilometer equals 1000 meters.",
        snippet="A milliradian is about 1 meter at a range of 1000 meters.",
        source_name="Wikipedia: Milliradian",
        similarity_score=0.8,
    )
    _, _, _, src_unit = Pillar1RetrievalEngine._score_result(ev_unit.claim, ev_unit, raw_nli, 0)
    assert src_unit == "neural_deberta_nli"

    # "23 pairs of chromosomes" must not contradict "46 chromosomes"
    ev_pairs = EvidenceItem(
        claim="Humans have 46 chromosomes in most somatic cells.",
        snippet="Humans normally have 23 pairs of chromosomes in somatic cells.",
        source_name="Wikipedia: Karyotype",
        similarity_score=0.85,
    )
    _, _, _, src_pairs = Pillar1RetrievalEngine._score_result(ev_pairs.claim, ev_pairs, raw_nli, 0)
    assert src_pairs == "neural_deberta_nli"

    # Partitive / conjunctive spans must not be treated as total counts of 1
    ev_karyo = EvidenceItem(
        claim="Humans have 46 chromosomes in most somatic cells.",
        snippet="In schematic karyograms, just one of the sister chromatids of each chromosome is generally shown.",
        source_name="Wikipedia: Karyotype",
        similarity_score=0.85,
    )
    _, _, _, src_karyo = Pillar1RetrievalEngine._score_result(ev_karyo.claim, ev_karyo, raw_nli, 0)
    assert src_karyo == "neural_deberta_nli"

    ev_homolog = EvidenceItem(
        claim="Humans have 46 chromosomes in most somatic cells.",
        snippet="Homologous chromosomes are a set of one maternal and one paternal chromosome that pair up during meiosis.",
        source_name="Wikipedia: Homologous chromosome",
        similarity_score=0.85,
    )
    _, _, _, src_homolog = Pillar1RetrievalEngine._score_result(ev_homolog.claim, ev_homolog, raw_nli, 0)
    assert src_homolog == "neural_deberta_nli"

    # Genuine discrete count specs must still fire
    ev_aircraft = EvidenceItem(
        claim="The Boeing 737 has 4 engines.",
        snippet="The Boeing 737 is powered by two turbofan engines under the wings.",
        source_name="Wikipedia: Boeing 737",
        similarity_score=0.9,
    )
    _, con_air, _, src_air = Pillar1RetrievalEngine._score_result(ev_aircraft.claim, ev_aircraft, raw_nli, 0)
    assert src_air == "deterministic_aircraft_spec_rule"
    assert con_air == 0.98

    ev_qty = EvidenceItem(
        claim="Spiders have 6 legs.",
        snippet="Spiders are air-breathing arthropods that have eight jointed legs.",
        source_name="Wikipedia: Spider",
        similarity_score=0.9,
    )
    _, con_qty, _, src_qty = Pillar1RetrievalEngine._score_result(ev_qty.claim, ev_qty, raw_nli, 0)
    assert src_qty == "deterministic_quantity_spec_rule"
    assert con_qty == 0.98


def test_unit_verifier_cardinal_number_words():
    r_ok = evaluate_unit_claim("One kilometer equals 1000 meters.")
    assert r_ok is not None and r_ok["is_consistent"] is True

    r_bad = evaluate_unit_claim("Two hours equals 90 minutes.")
    assert r_bad is not None and r_bad["is_consistent"] is False


def test_numeric_checker_unit_word_boundary_and_decades():
    checker = NumericUnitChecker()
    qs = checker.extract_quantities("Usually 3 miles in the 1940s, and 1 was delivered at 500 meters.")
    units_by_val = {q.value: q.canonical_unit for q in qs}
    assert units_by_val[3.0] is None
    assert units_by_val[1940.0] is None
    assert units_by_val[1.0] is None
    assert units_by_val[500.0] == "meter"


def test_numeric_checker_uses_span_dedup_not_substring():
    checker = NumericUnitChecker()
    ev = "Up to 6% difference and 8.3 billion people. Somatic cells contain 46 chromosomes organized into 23 pairs."
    vals = {q.value for q in checker.extract_quantities(ev)}
    assert 6.0 in vals
    assert 46.0 in vals
    assert 23.0 in vals
    status, penalty, _ = checker.check_consistency("Humans have 46 chromosomes in most somatic cells.", ev)
    assert status.value == "NUMERIC_MATCH"
    assert penalty == 0.0


def test_negation_detector_requires_object_alignment_in_same_snippet():
    det = NegationDetector()
    # True negation vs unrelated country's capital statement -> NO reversal penalty
    res_berlin = det.analyze(
        "Berlin is not the capital of France.",
        "Berlin is the capital and largest city of Germany.",
    )
    assert res_berlin.negation_inversion_detected is False
    assert res_berlin.confidence_penalty == 0.0

    # Genuine polarity reversal -> STILL caught
    res_mito = det.analyze(
        "Mitochondria do not contain DNA.",
        "Mitochondria contain their own circular DNA.",
    )
    assert res_mito.negation_inversion_detected is True
    assert res_mito.confidence_penalty >= 0.80
