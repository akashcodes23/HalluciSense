"""Regression tests for deep re-verification accuracy fixes (single-instance entity guard,
dimensionless noun alignment, topical adverb stopword filtering, and disorder exclusion).
"""

from __future__ import annotations

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.engine.numeric_unit_checker import NumericUnitChecker, NumericUnitStatus
from app.core.engine.pillar1_retrieval import Pillar1RetrievalEngine, has_conflicting_designated_entity
from app.core.engine.scientific_claim_reasoner import ScientificClaimReasoner
from app.core.engine.types import EvidenceItem


def test_single_instance_page_rejected_for_plural_general_class_claim():
    # General plural claim vs single numbered instance page -> MUST reject
    assert (
        has_conflicting_designated_entity(
            "Humans normally have 46 chromosomes in somatic cells.",
            "Chromosome 9 is one of the 23 pairs of chromosomes in humans.",
            "Wikipedia: Chromosome 9",
        )
        is True
    )
    assert (
        has_conflicting_designated_entity(
            "Humans normally have 64 chromosomes in somatic cells.",
            "Chromosome 9 is one of the 23 pairs of chromosomes in humans.",
            "Wikipedia: Chromosome 9",
        )
        is True
    )
    # Claim naming the specific instance -> MUST NOT reject
    assert (
        has_conflicting_designated_entity(
            "Chromosome 9 spans about 138 million base pairs.",
            "Chromosome 9 is one of the 23 pairs of chromosomes in humans.",
            "Wikipedia: Chromosome 9",
        )
        is False
    )
    # Singular proper entity -> MUST NOT trigger plural class guard
    assert (
        has_conflicting_designated_entity(
            "World War II ended in 1962.",
            "World War II lasted from 1939 to 1945.",
            "Wikipedia: World War II",
        )
        is False
    )


def test_numeric_checker_does_not_collide_unrelated_nouns_or_percentages():
    checker = NumericUnitChecker()
    # 46 chromosomes vs Chromosome 9 / 4.0 and 4.5% / 23 pairs / 18 incisors -> NO conflict
    chrom9 = (
        "Chromosome 9 is one of the 23 pairs of chromosomes in humans. "
        "It represents between 4.0 and 4.5% of the total DNA in cells."
    )
    incisor = "Opossums have 18 incisors, whereas humans have 8."
    for snip in (chrom9, incisor):
        st, pen, _ = checker.check_consistency(
            "Humans normally have 46 chromosomes in somatic cells.", snip
        )
        assert st == NumericUnitStatus.NO_NUMBERS, f"Unexpected {st} ({pen}) on {snip}"
        assert pen == 0.0

    # Same noun conflict above existing 1.5x ratio threshold -> STILL caught
    st_bad, pen_bad, _ = checker.check_consistency(
        "Humans normally have 80 chromosomes in somatic cells.",
        "Somatic cells normally contain 46 chromosomes.",
    )
    assert st_bad == NumericUnitStatus.NUMERIC_CONFLICT
    assert pen_bad >= 0.75

    # Same noun match -> NUMERIC_MATCH
    st_ok, pen_ok, _ = checker.check_consistency(
        "Humans normally have 46 chromosomes in somatic cells.",
        "Somatic cells normally contain 46 chromosomes.",
    )
    assert st_ok == NumericUnitStatus.NUMERIC_MATCH
    assert pen_ok == 0.0


def test_evaluate_relevance_rejects_generic_adverb_only_matches():
    sro = ScientificClaimReasoner.extract_sro(
        "Humans normally have 46 chromosomes in somatic cells."
    )
    rel_incisor, _ = ScientificClaimReasoner.evaluate_relevance(
        sro,
        "Adult humans normally have eight incisors, two of each type.",
        "Wikipedia: Incisor",
    )
    rel_karyotype, _ = ScientificClaimReasoner.evaluate_relevance(
        sro,
        "Somatic cells in humans normally contain 46 chromosomes arranged in a karyotype.",
        "Wikipedia: Karyotype",
    )
    assert rel_incisor < rel_karyotype, f"Incisor ({rel_incisor}) should rank below Karyotype ({rel_karyotype})"
    assert rel_karyotype >= 0.80, f"Karyotype should remain high relevance, got {rel_karyotype}"


def test_deterministic_quantity_rule_contrastive_typical_pattern():
    item = EvidenceItem(
        claim="Humans have 48 chromosomes.",
        snippet="Males with XXYY syndrome have 48 chromosomes instead of the typical 46.",
        source_name="Wikipedia: XXYY syndrome",
        similarity_score=0.90,
    )
    ent_bad, cont_bad, _, src_bad = Pillar1RetrievalEngine._score_result(
        "Humans have 48 chromosomes.",
        item,
        {"entailment": 0.05, "contradiction": 0.02, "neutral": 0.93},
        0,
    )
    assert src_bad == "deterministic_quantity_spec_rule"
    assert cont_bad >= 0.95 and ent_bad == 0.0

    ent_ok, cont_ok, _, src_ok = Pillar1RetrievalEngine._score_result(
        "Humans have 46 chromosomes.",
        item,
        {"entailment": 0.05, "contradiction": 0.02, "neutral": 0.93},
        0,
    )
    assert src_ok == "deterministic_quantity_spec_rule"
    assert ent_ok >= 0.95 and cont_ok == 0.0


def test_deterministic_quantity_rule_ignores_disorder_and_subpart_mentions():
    item = EvidenceItem(
        claim="Humans have 46 chromosomes.",
        snippet="A Robertsonian translocation involves two acrocentric chromosomes, leaving 45 chromosomes.",
        source_name="Wikipedia: Robertsonian translocation",
        similarity_score=0.85,
    )
    ent, cont, neut, src = Pillar1RetrievalEngine._score_result(
        "Humans have 46 chromosomes.",
        item,
        {"entailment": 0.1, "contradiction": 0.05, "neutral": 0.85},
        0,
    )
    assert src == "neural_deberta_nli"
    assert cont < 0.50
