"""Regression tests for PREDICTION (and OPINION if detected) status reset.

Uses HU_FUT_03, HU_FUT_06, and HU_FUT_08 from pr3_heldout_claims.json strictly
as test inputs (without modifying the fixture or tuning any threshold on it).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.engine.epistemic import EpistemicModality
from app.core.engine.pillar1_retrieval import Pillar1RetrievalEngine
from app.core.engine.pipeline import HallucinationDetectionPipeline
from app.core.engine.types import EvidenceItem, RiskLevel

HELDOUT_FIXTURE = BACKEND_DIR / "tests" / "fixtures" / "pr3_heldout_claims.json"
EXPECTED_HELDOUT_SHA256 = "8237410dcd786d789165da4ee006d20200ddd4b37e1eb49f0f1fe4a853e73f13"
TARGET_IDS = ("HU_FUT_03", "HU_FUT_06", "HU_FUT_08")


def _load_future_claim_inputs() -> list[tuple[str, str]]:
    raw = HELDOUT_FIXTURE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == EXPECTED_HELDOUT_SHA256
    rows = json.loads(raw.decode("utf-8"))
    by_id = {row["id"]: row["claim"] for row in rows}
    return [(cid, by_id[cid]) for cid in TARGET_IDS]


class _TangentialContradictingNLI:
    """Deterministic stub mimicking a tangential DeBERTa contradiction hit."""

    last_batch_metrics: dict = {}

    def classify_batch(self, premises_or_claims, hypotheses_or_snippets, batch_size=1):
        return [
            {
                "entailment": 0.0005,
                "contradiction": 0.9985,
                "neutral": 0.0010,
                "evaluation_source": "neural_deberta_nli",
            }
            for _ in premises_or_claims
        ]


def _make_tangential_evidence(claim_id: str, claim_text: str) -> list[EvidenceItem]:
    # Share enough content tokens to pass the 0.40 relevance gate while not being
    # an exact match, forcing evaluation through the stubbed neural NLI hit.
    tokens = claim_text.rstrip(".").split()
    snippet = "Background context notes: " + " ".join(tokens) + " in historical archive records."
    return [
        EvidenceItem(
            claim=claim_text,
            snippet=snippet,
            source_name=f"Wikipedia: Tangential ({claim_id})",
            source_url="https://en.wikipedia.org/wiki/Tangential",
            similarity_score=0.75,
        )
    ]


@pytest.mark.parametrize("claim_id,claim_text", _load_future_claim_inputs())
def test_pillar1_prediction_resets_claim_statuses_on_tangential_nli(claim_id, claim_text):
    with patch(
        "app.core.engine.pillar1_retrieval.EvidenceEntailmentEngine",
        _TangentialContradictingNLI,
    ):
        engine = Pillar1RetrievalEngine()

    temp_res = engine.temporal_engine.analyze_claim(claim_text)
    assert temp_res.modality == EpistemicModality.PREDICTION

    ev = _make_tangential_evidence(claim_id, claim_text)
    res = engine.analyze(claim_text, provided_evidence=ev)

    assert res.factual_error_score == 0.0
    assert engine.last_claim_statuses, "claim_statuses must be populated"
    assert "CONTRADICTED" not in engine.last_claim_statuses, (
        f"{claim_id}: tangential NLI contradiction leaked into last_claim_statuses={engine.last_claim_statuses}"
    )
    assert all(s == "INSUFFICIENT_EVIDENCE" for s in engine.last_claim_statuses)
    for ca in getattr(engine, "last_claim_analyses", []):
        assert ca["status"] == "INSUFFICIENT_EVIDENCE"


@pytest.mark.parametrize("claim_id,claim_text", _load_future_claim_inputs())
def test_pipeline_prediction_cannot_be_likely_hallucinated(claim_id, claim_text):
    with patch(
        "app.core.engine.pillar1_retrieval.EvidenceEntailmentEngine",
        _TangentialContradictingNLI,
    ):
        pipeline = HallucinationDetectionPipeline()

    ev = _make_tangential_evidence(claim_id, claim_text)
    with patch.object(pipeline, "_retrieve_evidence", return_value=ev):
        report = pipeline.analyze(claim_text, query=None)

    assert report.overall_risk_level != RiskLevel.LIKELY_HALLUCINATED, (
        f"{claim_id}: expected non-hallucinated abstention, got {report.overall_risk_level}"
    )
    assert report.overall_risk_level == RiskLevel.INSUFFICIENT_EVIDENCE
    assert "CONTRADICTED" not in report.claim_statuses


def test_pipeline_resets_stale_contradicted_statuses_for_prediction_even_if_p1_leaks():
    with patch(
        "app.core.engine.pillar1_retrieval.EvidenceEntailmentEngine",
        _TangentialContradictingNLI,
    ):
        pipeline = HallucinationDetectionPipeline()

    claim_id, claim_text = _load_future_claim_inputs()[0]
    ev = _make_tangential_evidence(claim_id, claim_text)

    # Simulate a stale/leaked CONTRADICTED status from p1_engine.last_claim_statuses
    def _leaking_analyze(text, provided_evidence=None, query=None):
        pipeline.p1_engine.last_claim_statuses = ["CONTRADICTED"]
        from app.core.engine.types import Pillar1Result

        return Pillar1Result(
            claims=[text],
            evidence=provided_evidence or [],
            factual_error_score=0.0,
            reasoning="mock leaked status",
        )

    with patch.object(pipeline, "_retrieve_evidence", return_value=ev), patch.object(
        pipeline.p1_engine, "analyze", side_effect=_leaking_analyze
    ):
        report = pipeline.analyze(claim_text, query=None)

    assert report.overall_risk_level != RiskLevel.LIKELY_HALLUCINATED
    assert report.overall_risk_level == RiskLevel.INSUFFICIENT_EVIDENCE
    assert "CONTRADICTED" not in report.claim_statuses
