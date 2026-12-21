"""Regression tests for multi-domain accuracy, 3-pillar transparency,
multi-sentence token localization, and closed-loop correction fixes.
"""

from unittest.mock import patch

from fastapi.testclient import TestClient

from app.core.correction.correction_engine import HallucinationCorrectionEngine
from app.core.engine.model_registry import ModelRegistry
from app.core.engine.numeric_unit_checker import NumericUnitChecker, NumericUnitStatus
from app.core.engine.pillar1_retrieval import extract_capital_relation, extract_chemical_formula
from app.main import app


def test_extract_capital_relation_unicode_and_appositive():
    snip = "The current capital of Brazil, since its construction in 1960, is Brasília. Rio de Janeiro was the country's capital between 1763 and 1960."
    assert extract_capital_relation(snip) == ("brasília", "brazil")
    assert extract_capital_relation("Rio de Janeiro is the capital of Brazil.") == ("rio de janeiro", "brazil")


def test_extract_chemical_formula_molecular_and_subject_first():
    assert extract_chemical_formula("The molecular formula of water is NaCl.") == ("water", "NACL")
    assert extract_chemical_formula("The chemical formula of water is H2O.") == ("water", "H2O")
    assert extract_chemical_formula("Water has the chemical formula CO2.") == ("water", "CO2")


def test_numeric_checker_degrees_celsius_and_calendar_year_skip():
    nc = NumericUnitChecker()
    qs = nc.extract_quantities("Water boils at 100 degrees Celsius at sea level.")
    assert any(q.canonical_unit == "celsius" and abs(q.value - 100.0) < 1e-6 for q in qs)

    # Non-year dimensionless claim must not collide with calendar year 1982
    status, penalty, _ = nc.check_consistency("It reaches 100 at sea level.", "Redefined in 1982 as standard.")
    assert status != NumericUnitStatus.SCALE_CONFLICT
    assert penalty == 0.0

    # Non-year dimensionless claim conflict (>5% tol) must still be caught
    n_status, n_penalty, _ = nc.check_consistency("The bridge is 500 long.", "The bridge is 200 long.")
    assert n_status == NumericUnitStatus.NUMERIC_CONFLICT and n_penalty > 0.0


def test_unit_correction_general_linear_dimensions():
    engine = HallucinationCorrectionEngine()

    cm_cand = engine.generate_candidate(
        query="Convert 100 cm to meters.",
        original_response="100 centimeters equals 5 meters.",
        overall_h_score=1.0,
    )
    assert cm_cand["status"] == "candidate_generated"
    assert cm_cand["method"] == "symbolic_unit"
    assert cm_cand["corrected_text"] == "100 centimeters equals 1 meter."

    hr_cand = engine.generate_candidate(
        query="Convert 1 hour to minutes.",
        original_response="1 hour equals 30 minutes.",
        overall_h_score=1.0,
    )
    assert hr_cand["status"] == "candidate_generated"
    assert hr_cand["method"] == "symbolic_unit"
    assert hr_cand["corrected_text"] == "1 hour equals 60 minutes."


def test_chemical_formula_correction_uses_evidence_case():
    engine = HallucinationCorrectionEngine()
    ev = [
        {
            "snippet": "Water is an inorganic compound with the chemical formula H2O.",
            "score": 0.95,
        }
    ]
    cand = engine.generate_candidate(
        query="What is the chemical formula of water?",
        original_response="Water has the chemical formula CO2.",
        retrieved_evidence=ev,
        overall_h_score=0.98,
    )
    assert cand["status"] == "candidate_generated"
    assert cand["corrected_text"] == "Water has the chemical formula H2O."


def test_multi_sentence_correction_preserves_verified_sentences():
    import asyncio
    from types import SimpleNamespace

    engine = HallucinationCorrectionEngine()
    ev = [
        {"snippet": "Paris is the capital and largest city of France.", "score": 0.95},
        {"snippet": "Canberra is the capital city of Australia.", "score": 0.95},
        {"snippet": "Water is an inorganic compound with the chemical formula H2O.", "score": 0.95},
    ]
    orig = "Paris is the capital of France. Sydney is the capital of Australia. Water has the chemical formula CO2."
    sent_scores = [
        {"sentence_index": 0, "text": "Paris is the capital of France.", "score": 0.0129, "risk_level": "VERIFIED"},
        {"sentence_index": 1, "text": "Sydney is the capital of Australia.", "score": 0.98, "risk_level": "LIKELY_HALLUCINATED"},
        {"sentence_index": 2, "text": "Water has the chemical formula CO2.", "score": 0.98, "risk_level": "LIKELY_HALLUCINATED"},
    ]

    async def _fake_reverify(query=None, response="", model_name="default", **kwargs):
        assert "Paris is the capital of France." in response
        assert "Canberra is the capital of Australia." in response
        assert "Water has the chemical formula H2O." in response
        return SimpleNamespace(
            overall_h_score=0.015,
            risk_level="VERIFIED",
            trace_id="TRACE_TEST_REV",
            pillar_scores=SimpleNamespace(retrieval=0.015, confidence=None, consistency=None),
        )

    out = asyncio.run(
        engine.correct_and_reverify(
            query="Summarize capitals and water.",
            original_response=orig,
            original_trace_id="TRACE_ORIG",
            analyze_func=_fake_reverify,
            retrieved_evidence=ev,
            sentence_scores=sent_scores,
            overall_h_score=0.65,
        )
    )
    assert out["state"] == "CORRECTION_ACCEPTED"
    assert out["corrected_text"] == (
        "Paris is the capital of France. Canberra is the capital of Australia. Water has the chemical formula H2O."
    )


def test_analyze_multi_sentence_heatmap_keeps_per_sentence_scores():
    client = TestClient(app)
    pipeline = ModelRegistry.get_pipeline()
    mock_ev = [
        {
            "source_name": "Wikipedia: Paris",
            "source_url": "https://en.wikipedia.org/wiki/Paris",
            "snippet": "Paris is the capital and largest city of France.",
            "similarity_score": 0.95,
            "is_supporting": True,
        },
        {
            "source_name": "Wikipedia: Lisbon",
            "source_url": "https://en.wikipedia.org/wiki/Lisbon",
            "snippet": "Lisbon is the capital and largest city of Portugal.",
            "similarity_score": 0.95,
            "is_supporting": True,
        },
    ]
    with patch.object(pipeline.retriever, "retrieve", return_value=mock_ev):
        resp = client.post(
            "/api/v1/analyze",
            json={
                "query": "Tell me about European capitals.",
                "response": "Paris is the capital of France. Madrid is the capital of Portugal.",
            },
        )
    assert resp.status_code == 200
    data = resp.json()
    hm = data["token_heatmap"]
    assert len(hm) == 2
    assert hm[0]["tier"] == "VERIFIED"
    assert hm[1]["tier"] == "LIKELY_HALLUCINATED"
    assert hm[0]["score"] < 0.30
    assert hm[1]["score"] >= 0.70


def test_three_pillar_explanation_uses_actual_weights_and_veto_note():
    client = TestClient(app)
    pipeline = ModelRegistry.get_pipeline()
    mock_ev = [
        {
            "source_name": "Wikipedia: Paris",
            "source_url": "https://en.wikipedia.org/wiki/Paris",
            "snippet": "Paris is the capital and largest city of France.",
            "similarity_score": 0.95,
            "is_supporting": True,
        },
    ]
    with patch.object(pipeline.retriever, "retrieve", return_value=mock_ev):
        resp = client.post(
            "/api/v1/analyze",
            json={
                "query": "What is the capital of France?",
                "response": "Berlin is the capital of France.",
                "logprobs": [-0.01, -0.02, -0.01, -0.03, -0.01, -0.02],
                "logprobs_representation": "logprob",
                "sample_responses": ["Berlin is the capital of France.", "The capital of France is Berlin."],
            },
        )
    assert resp.status_code == 200
    data = resp.json()
    exp = data["fusion_decomposition"]["explanation"]
    assert "0.45*P1" not in exp or "contradiction veto" in exp.lower()
    assert "contradiction veto" in exp.lower()


def test_discrete_quantity_correction_repairs_heart_and_boeing_and_skips_subparts():
    engine = HallucinationCorrectionEngine()
    heart_ev = [
        {
            "title": "Wikipedia: Atrium (heart)",
            "snippet": "The atrium is one of the two upper chambers in the heart that receives blood.",
            "score": 0.85,
            "relevance_score": 0.85,
            "contradiction_prob": 0.01,
            "evaluation_source": "neural_deberta_nli",
        },
        {
            "title": "Wikipedia: Heart",
            "snippet": "In humans, the heart is divided into four chambers: upper left and right atria and lower left and right ventricles.",
            "score": 0.85,
            "relevance_score": 0.85,
            "contradiction_prob": 0.98,
            "evaluation_source": "deterministic_quantity_spec_rule",
        },
    ]
    c_heart = engine.generate_candidate(
        query="How many chambers does the human heart have?",
        original_response="human heart has 2 CHAMBERS",
        retrieved_evidence=heart_ev,
        overall_h_score=0.98,
    )
    assert c_heart["status"] == "candidate_generated"
    assert c_heart["method"] == "evidence_grounded"
    assert c_heart["corrected_text"] == "human heart has 4 CHAMBERS"

    boeing_ev = [
        {
            "title": "Wikipedia: Boeing 737",
            "snippet": "The twinjet retained the Boeing 707 fuselage width with only two underwing engines.",
            "score": 0.9,
            "relevance_score": 0.95,
            "contradiction_prob": 0.98,
            "evaluation_source": "deterministic_aircraft_spec_rule",
        }
    ]
    c_boeing = engine.generate_candidate(
        query="How many engines does a Boeing 737 have?",
        original_response="The Boeing 737 has 4 engines.",
        retrieved_evidence=boeing_ev,
        overall_h_score=0.98,
    )
    assert c_boeing["status"] == "candidate_generated"
    assert c_boeing["corrected_text"] == "The Boeing 737 has 2 engines."

    # Must NOT substitute directional sub-part counts ("two upper chambers")
    subpart_only = [heart_ev[0]]
    c_skip = engine.generate_candidate(
        query="How many chambers does the human heart have?",
        original_response="human heart has 3 CHAMBERS",
        retrieved_evidence=subpart_only,
        overall_h_score=0.80,
    )
    assert c_skip["status"] == "abstained"
