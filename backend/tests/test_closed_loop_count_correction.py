"""Regression tests for Explainable Closed-Loop evidence-grounded count & LLM correction."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.correction.correction_engine import CorrectionState, HallucinationCorrectionEngine

# Representative excerpt shaped like Wikipedia: Ploidy (where "46 chromosomes"
# appears well past character 350 alongside sub-type/disorder mentions).
PLOIDY_SNIPPET = (
    "Ploidy is the number of complete sets of chromosomes in a cell, and hence the number of "
    "possible alleles for autosomal and pseudoautosomal genes. "
    + ("Somatic cells, tissues, and organisms vary in ploidy level across taxa. " * 10)
    + "Humans are diploid organisms, normally carrying two complete sets of chromosomes in their "
    "somatic cells: one copy of paternal and maternal chromosomes, respectively, in each of the "
    "23 homologous pairs of chromosomes that humans normally have. "
    "This results in two homologous chromosomes within each of the 23 homologous pairs, "
    "providing a full complement of 46 chromosomes. "
    "When a germ cell undergoes meiosis, the diploid 46 chromosome complement is split in half "
    "to form haploid gametes. "
    "After fusion of a male and a female gamete (each containing 1 set of 23 chromosomes) during "
    "fertilization, the resulting zygote again has the full complement of 46 chromosomes: 2 sets "
    "of 23 chromosomes. "
    "For example, a person with Turner syndrome may be missing one sex chromosome (X or Y), "
    "resulting in 45 chromosomes instead of the usual karyotype."
)

CHROMOSOME_9_SNIPPET = (
    "Chromosome 9 is one of the 23 pairs of chromosomes in humans. "
    "Humans normally have two copies of this chromosome, as they normally do with all chromosomes. "
    "Chromosome 9 spans about 138 million base pairs of nucleic acids in cells."
)

INCISOR_SNIPPET = (
    "Incisors are the front teeth present in most mammals. "
    "Adult humans normally have eight incisors, two of each type."
)


def test_chromosome_count_correction_ignores_subpart_and_disorder_counts():
    engine = HallucinationCorrectionEngine()
    res = engine.generate_candidate(
        query="",
        original_response="Humans normally have 64 chromosomes in somatic cells.",
        retrieved_evidence=[
            {"title": "Wikipedia: Chromosome 9", "snippet": CHROMOSOME_9_SNIPPET, "score": 0.95},
            {"title": "Wikipedia: Incisor", "snippet": INCISOR_SNIPPET, "score": 0.95},
            {"title": "Wikipedia: Ploidy", "snippet": PLOIDY_SNIPPET, "score": 0.84},
        ],
        overall_h_score=0.9895,
    )
    assert res["status"] == "candidate_generated", res
    assert res["corrected_text"] == "Humans normally have 46 chromosomes in somatic cells."
    assert res["method"] == "evidence_grounded"
    assert res["supporting_evidence"][0]["source"] == "Wikipedia: Ploidy"


def test_heart_chambers_correction_prefers_direct_whole_count():
    engine = HallucinationCorrectionEngine()
    snippet = (
        "The human heart is a muscular organ with four chambers: two upper chambers called atria "
        "and two lower chambers called ventricles."
    )
    res = engine.generate_candidate(
        query="How many chambers does the human heart have?",
        original_response="The human heart has 2 chambers.",
        retrieved_evidence=[{"title": "Wikipedia: Heart", "snippet": snippet, "score": 0.92}],
        overall_h_score=0.92,
    )
    assert res["status"] == "candidate_generated", res
    assert res["corrected_text"] == "The human heart has 4 chambers."


def test_ambiguous_competing_direct_counts_still_abstain():
    engine = HallucinationCorrectionEngine()
    snippet = (
        "Among obscure fictional fauna, specimen A carries 12 crystals and specimen B carries "
        "18 crystals inside the outer shell."
    )
    res = engine.generate_candidate(
        query="",
        original_response="Specimen Z carries 64 crystals inside the outer shell.",
        retrieved_evidence=[{"title": "Wikipedia: Specimens", "snippet": snippet, "score": 0.85}],
        overall_h_score=0.88,
    )
    assert res["status"] == "abstained", res
    assert res["corrected_text"] is None


def test_tier2a_llm_context_includes_relevant_sentences_past_350_chars():
    engine = HallucinationCorrectionEngine()
    long_snippet = (
        ("General introductory overview sentence about historical context and definitions. " * 12)
        + "The Treaty of Exampleton was signed in 1998 by three coastal nations."
    )
    captured_prompt = {}

    fake_resp = SimpleNamespace(text="The Treaty of Exampleton was signed in 1998.")
    fake_model = MagicMock()

    def _gen(prompt, **kwargs):
        captured_prompt["prompt"] = prompt
        captured_prompt["kwargs"] = kwargs
        return fake_resp

    fake_model.generate_content.side_effect = _gen

    with patch("app.core.config.settings.GEMINI_API_KEY", "dummy-key"), patch(
        "google.generativeai.configure"
    ), patch("google.generativeai.GenerativeModel", return_value=fake_model):
        res = engine.generate_candidate(
            query="When was the Treaty of Exampleton signed?",
            original_response="The Treaty of Exampleton was signed in 1972.",
            retrieved_evidence=[{"title": "Wikipedia: Treaty of Exampleton", "snippet": long_snippet, "score": 0.90}],
            overall_h_score=0.85,
        )

    assert "1998" in captured_prompt["prompt"], "Relevant sentence past char 350 must reach LLM prompt"
    assert res["status"] == "candidate_generated"
    assert res["corrected_text"] == "The Treaty of Exampleton was signed in 1998."
    assert res["supporting_evidence"][0]["source"] == "Wikipedia: Treaty of Exampleton"


def test_correct_and_reverify_accepts_repaired_chromosome_claim():
    engine = HallucinationCorrectionEngine()

    async def _fake_reverify(query=None, response="", model_name="default", **kwargs):
        assert response == "Humans normally have 46 chromosomes in somatic cells."
        return SimpleNamespace(
            trace_id="TRACE_REV_46",
            overall_h_score=0.05,
            risk_level="VERIFIED",
            pillar_scores=SimpleNamespace(retrieval=0.05, confidence=None, consistency=None),
        )

    out = asyncio.run(
        engine.correct_and_reverify(
            query="",
            original_response="Humans normally have 64 chromosomes in somatic cells.",
            original_trace_id="TRACE_ORIG_64",
            analyze_func=_fake_reverify,
            retrieved_evidence=[
                {"title": "Wikipedia: Chromosome 9", "snippet": CHROMOSOME_9_SNIPPET, "score": 0.95},
                {"title": "Wikipedia: Ploidy", "snippet": PLOIDY_SNIPPET, "score": 0.84},
            ],
            sentence_scores=[
                {
                    "sentence_index": 0,
                    "text": "Humans normally have 64 chromosomes in somatic cells.",
                    "score": 0.9895,
                    "risk_level": "LIKELY_HALLUCINATED",
                }
            ],
            overall_h_score=0.9895,
            p1_score=0.9895,
        )
    )
    assert out["status"] == "verified"
    assert out["state"] == CorrectionState.CORRECTION_ACCEPTED.value
    assert out["corrected_text"] == "Humans normally have 46 chromosomes in somatic cells."
    assert out["reverification"]["status"] == "VERIFIED"
    assert out["reverification"]["overall_h_score"] == 0.05


def test_execute_closed_loop_repair_forwards_source_metadata():
    engine = HallucinationCorrectionEngine()
    res = engine.execute_closed_loop_repair(
        user_query="",
        initial_text="Humans normally have 64 chromosomes in somatic cells.",
        initial_verification={
            "overall_h_score": 0.9895,
            "evidence": [
                {"source_name": "Wikipedia: Ploidy", "snippet": PLOIDY_SNIPPET, "similarity_score": 0.84},
            ],
        },
    )
    # Without a pipeline attached, reverification cannot pass, so state must be REJECTED (not ABSTAINED!)
    assert res.state == CorrectionState.CORRECTION_REJECTED.value
    assert res.performed is True


def test_humans_48_chromosomes_uses_contrastive_typical_and_ignores_fused_clause():
    engine = HallucinationCorrectionEngine()
    fused_snippet = (
        "Relatives to modern humans have 48 chromosomes as do the other great apes: "
        "in humans two chromosomes fused to form chromosome 2."
    )
    syndrome_snippet = (
        "Males with XXYY syndrome have 48 chromosomes instead of the typical 46."
    )
    # Narrative fused clause alone must abstain rather than returning "2 chromosomes".
    res_fused = engine.generate_candidate(
        query="",
        original_response="Humans have 48 chromosomes.",
        retrieved_evidence=[{"title": "Wikipedia: Chromosome", "snippet": fused_snippet, "score": 0.95}],
        overall_h_score=0.95,
    )
    assert res_fused["status"] == "abstained", res_fused

    # Contrastive "instead of the typical 46" repairs cleanly to 46.
    res_typ = engine.generate_candidate(
        query="",
        original_response="Humans have 48 chromosomes.",
        retrieved_evidence=[
            {"title": "Wikipedia: Chromosome", "snippet": fused_snippet, "score": 0.95},
            {"title": "Wikipedia: XXYY syndrome", "snippet": syndrome_snippet, "score": 0.95},
        ],
        overall_h_score=0.95,
    )
    assert res_typ["status"] == "candidate_generated", res_typ
    assert res_typ["corrected_text"] == "Humans have 46 chromosomes."
    assert res_typ["supporting_evidence"][0]["source"] == "Wikipedia: XXYY syndrome"
