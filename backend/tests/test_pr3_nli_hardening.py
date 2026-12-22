"""Unit and integrity tests for PR 3 (default-OFF NLI hardening flags and P3 dispersion)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import settings
from app.core.engine.pillar1_retrieval import (
    Pillar1RetrievalEngine,
    compute_sentence_relevance,
    select_relevant_premise_sentences,
)
from app.core.engine.pillar3_consistency import Pillar3ConsistencyEngine
from app.core.engine.types import EvidenceItem

EXPECTED_HELDOUT_SHA256 = "8237410dcd786d789165da4ee006d20200ddd4b37e1eb49f0f1fe4a853e73f13"


def test_pr3_feature_flags_default_off():
    assert settings.NLI_SENTENCE_PREMISE_SELECTION is False
    assert settings.NLI_RELEVANCE_GATE is False
    assert settings.NLI_REQUIRE_MULTI_SOURCE_CONTRADICTION is False
    assert settings.P3_CHECK_SAMPLE_DISPERSION is False


def test_heldout_fixture_is_frozen_and_balanced():
    path = BACKEND_DIR / "tests" / "fixtures" / "pr3_heldout_claims.json"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == EXPECTED_HELDOUT_SHA256, f"Frozen held-out fixture modified: {digest}"
    rows = json.loads(path.read_text(encoding="utf-8"))
    assert len(rows) == 120
    assert sum(1 for r in rows if r["label"] == "TRUE") == 40
    assert sum(1 for r in rows if r["label"] == "FALSE") == 40
    assert sum(1 for r in rows if r["label"] == "UNVERIFIABLE") == 40


def test_select_relevant_premise_sentences_picks_matching_sentence_in_order():
    claim = "Johannes Gutenberg invented movable-type printing around 1440."
    passage = (
        "Mainz is a historic city on the Rhine River in western Germany. "
        "It is famous for wine festivals and Roman ruins. "
        "Around 1440, Johannes Gutenberg introduced movable-type printing in Mainz. "
        "Today the city hosts a major university."
    )
    selected = select_relevant_premise_sentences(claim, passage, top_k=2)
    assert "Johannes Gutenberg introduced movable-type printing" in selected
    assert "Mainz is a historic city" not in selected


def test_compute_sentence_relevance_rejects_tangential_title_match():
    claim = "India is a parliamentary democratic republic."
    off_topic = "India Is is a 2012 documentary film directed by an independent filmmaker."
    on_topic = "India is a federal parliamentary democratic republic governed under a constitution."
    assert compute_sentence_relevance(claim, off_topic, "Wikipedia: India Is") < 0.50
    assert compute_sentence_relevance(claim, on_topic, "Wikipedia: India") >= 0.70


def test_relevance_gate_abstains_without_running_nli(monkeypatch):
    monkeypatch.setattr(settings, "NLI_RELEVANCE_GATE", True)
    monkeypatch.setattr(settings, "NLI_MIN_SENTENCE_RELEVANCE", 0.50)

    engine = Pillar1RetrievalEngine()
    ev = [
        EvidenceItem(
            claim="India is a parliamentary democratic republic.",
            snippet="India Is is a 2012 documentary film about travel photography.",
            source_name="Wikipedia: India Is",
            source_url="https://en.wikipedia.org/wiki/India_Is",
            similarity_score=0.75,
            is_supporting=True,
        )
    ]
    with patch.object(engine.entailment_engine, "classify_batch") as mock_nli:
        fe, _ = engine.evaluate_claims_against_evidence(
            ["India is a parliamentary democratic republic."], ev
        )
    mock_nli.assert_not_called()
    assert fe == 0.50
    assert engine.last_claim_statuses == ["INSUFFICIENT_EVIDENCE"]


def test_single_source_neural_contradiction_abstains_while_multi_and_deterministic_pass(monkeypatch):
    monkeypatch.setattr(settings, "NLI_REQUIRE_MULTI_SOURCE_CONTRADICTION", True)
    monkeypatch.setattr(settings, "NLI_RELEVANCE_GATE", False)

    engine = Pillar1RetrievalEngine()
    claim = "Mercury orbits outside Neptune."

    # Duplicate chunks from ONE URL must count as 1 source -> abstain.
    one_src = [
        EvidenceItem(
            claim=claim,
            snippet="Mercury orbits close to the Sun, inside the orbit of Neptune.",
            source_name="Wikipedia: Mercury",
            source_url="https://en.wikipedia.org/wiki/Mercury_(planet)",
            similarity_score=0.90,
            is_supporting=True,
        ),
        EvidenceItem(
            claim=claim,
            snippet="Mercury orbits as the closest planet to the Sun, much closer than Neptune.",
            source_name="Wikipedia: Mercury",
            source_url="https://en.wikipedia.org/wiki/Mercury_(planet)",
            similarity_score=0.90,
            is_supporting=True,
        ),
    ]
    with patch(
        "app.core.engine.scientific_claim_reasoner.ScientificClaimReasoner.evaluate_relevance",
        return_value=(0.85, "mock_relevant"),
    ), patch.object(
        engine.entailment_engine,
        "classify_batch",
        return_value=[
            {"entailment": 0.01, "contradiction": 0.94, "neutral": 0.05},
            {"entailment": 0.01, "contradiction": 0.92, "neutral": 0.07},
        ],
    ) as mock_single:
        fe_single, _ = engine.evaluate_claims_against_evidence([claim], one_src)
    assert len(mock_single.call_args[0][0]) == 2
    assert fe_single == 0.50
    assert engine.last_claim_statuses == ["INSUFFICIENT_EVIDENCE"]

    # Two distinct sources -> CONTRADICTED.
    two_src = [
        one_src[0],
        EvidenceItem(
            claim=claim,
            snippet="Mercury orbits closest to the Sun and lies well inside the orbit of Neptune.",
            source_name="Wikipedia: Solar System",
            source_url="https://en.wikipedia.org/wiki/Solar_System",
            similarity_score=0.90,
            is_supporting=True,
        ),
    ]
    with patch(
        "app.core.engine.scientific_claim_reasoner.ScientificClaimReasoner.evaluate_relevance",
        return_value=(0.85, "mock_relevant"),
    ), patch.object(
        engine.entailment_engine,
        "classify_batch",
        return_value=[
            {"entailment": 0.01, "contradiction": 0.94, "neutral": 0.05},
            {"entailment": 0.01, "contradiction": 0.92, "neutral": 0.07},
        ],
    ) as mock_multi:
        fe_multi, _ = engine.evaluate_claims_against_evidence([claim], two_src)
    assert len(mock_multi.call_args[0][0]) == 2
    assert fe_multi >= 0.92
    assert engine.last_claim_statuses == ["CONTRADICTED"]

    # Single authoritative deterministic contradiction (capital relation rule) still passes.
    cap_claim = "Osaka is the capital of Japan."
    cap_src = [
        EvidenceItem(
            claim=cap_claim,
            snippet="Tokyo is the capital and largest city of Japan.",
            source_name="Wikipedia: Tokyo",
            source_url="https://en.wikipedia.org/wiki/Tokyo",
            similarity_score=0.95,
            is_supporting=True,
        )
    ]
    with patch.object(
        engine.entailment_engine,
        "classify_batch",
        return_value=[{"entailment": 0.0, "contradiction": 0.1, "neutral": 0.9}],
    ):
        fe_det, _ = engine.evaluate_claims_against_evidence([cap_claim], cap_src)
    assert fe_det == 0.98
    assert engine.last_claim_statuses == ["CONTRADICTED"]


def test_p3_dispersion_check_marks_near_identical_samples_low_evidence(monkeypatch):
    p3 = Pillar3ConsistencyEngine()
    # Two distinct near-identical strings (>50 identical content words, 1 minor difference -> Jaccard >= 0.98)
    base = " ".join(f"word{i}" for i in range(60))
    primary = f"Paris is the capital city of France {base}."
    near_identical = [
        f"Paris is the capital city of France {base} today.",
        f"Paris is the capital city of France {base} indeed.",
    ]

    # Default OFF preserves existing EXECUTED behavior.
    monkeypatch.setattr(settings, "P3_CHECK_SAMPLE_DISPERSION", False)
    res_off = p3.analyze(primary, near_identical)
    assert res_off.available is True
    assert res_off.status == "EXECUTED"

    # When enabled, near-identical samples report LOW_EVIDENCE instead of "consistent".
    monkeypatch.setattr(settings, "P3_CHECK_SAMPLE_DISPERSION", True)
    res_on = p3.analyze(primary, near_identical)
    assert res_on.available is False
    assert res_on.status == "LOW_EVIDENCE"
    assert res_on.consistency_failure_score is None
    assert res_on.mode == "LOW_DISPERSION_SAMPLES"
