"""Unit tests for claim-level evidence verification and abstention-aware evaluation."""

from unittest.mock import MagicMock, patch
import pytest

from app.core.engine.pillar1_retrieval import Pillar1RetrievalEngine
from app.core.engine.types import EvidenceItem
from evaluation.dataset import BenchmarkSample
from evaluation.metrics import compute_selective_metrics
from evaluation.runner import EvaluationRunner


def _make_mock_p1_engine(nli_fn=None) -> Pillar1RetrievalEngine:
    """Create a Pillar1RetrievalEngine with a mocked NLI engine to avoid model weight loading."""
    mock_nli = MagicMock()
    mock_nli.last_batch_metrics = {"pairs": 0, "batches": 0, "batch_size": 1, "inference_ms": 0.0}
    if nli_fn is None:
        mock_nli.classify_batch.side_effect = lambda claims, evs, batch_size=1: [
            {"entailment": 0.1, "neutral": 0.8, "contradiction": 0.1} for _ in claims
        ]
    else:
        mock_nli.classify_batch.side_effect = nli_fn

    with patch("app.core.engine.pillar1_retrieval.EvidenceEntailmentEngine", return_value=mock_nli):
        engine = Pillar1RetrievalEngine()
    return engine


def test_extract_claims_preserves_dates_and_decomposes_clauses():
    engine = _make_mock_p1_engine()

    # Date with commas must not be shattered into fragments
    date_claims = engine.extract_claims("On July 20, 1969, Neil Armstrong walked on the Moon.")
    assert len(date_claims) == 1
    assert "July 20, 1969" in date_claims[0]

    # Coordinate clauses should still be decomposed
    multi_claims = engine.extract_claims(
        "Paris is the capital of France; Berlin is the capital of Germany."
    )
    assert len(multi_claims) == 2


def test_multi_claim_does_not_clobber_shared_evidence():
    engine = _make_mock_p1_engine()
    claims = [
        "Paris is the capital of France.",
        "Water has the chemical formula H2O.",
    ]
    evidence = [
        EvidenceItem(
            claim="",
            snippet="Paris is the capital and most populous city of France.",
            source_name="Wikipedia",
            similarity_score=0.95,
        ),
        EvidenceItem(
            claim="",
            snippet="Water is an inorganic compound with the chemical formula H2O.",
            source_name="Wikipedia",
            similarity_score=0.95,
        ),
    ]

    fe_score, updated_evidence = engine.evaluate_claims_against_evidence(claims, evidence)
    assert fe_score < 0.10
    assert engine.last_claim_statuses == ["VERIFIED", "VERIFIED"]

    # Claim 1's evidence must retain its high entailment & relevance (not clobbered by Claim 2)
    paris_ev = updated_evidence[0]
    assert paris_ev.claim == "Paris is the capital of France."
    assert paris_ev.relevance_score is not None and paris_ev.relevance_score >= 0.90
    assert paris_ev.entailment_prob is not None and paris_ev.entailment_prob >= 0.90


def test_multi_claim_per_claim_negation_and_numeric_check():
    # Even when neural NLI returns neutral, per-claim symbolic checks catch negation/numeric conflicts
    # in multi-claim responses (previously skipped when len(claims) > 1).
    engine = _make_mock_p1_engine()
    text = "Paris is the capital of France. Water does not freeze at 0°C."
    evidence = [
        EvidenceItem(
            claim="",
            snippet="Paris is the capital of France.",
            source_name="Wikipedia",
            similarity_score=0.95,
        ),
        EvidenceItem(
            claim="",
            snippet="Water freezes at 0°C at standard atmospheric pressure.",
            source_name="Wikipedia",
            similarity_score=0.95,
        ),
    ]

    result = engine.analyze(text, provided_evidence=evidence)
    assert len(result.claims) == 2
    assert engine.last_claim_statuses[0] == "VERIFIED"
    assert engine.last_claim_statuses[1] == "CONTRADICTED"
    assert result.factual_error_score is not None and result.factual_error_score >= 0.40


def test_selective_metrics_separate_abstention_from_errors():
    y_true = [0, 0, 1, 1, 0]
    predicted_risks = [
        "VERIFIED",               # TN
        "INSUFFICIENT_EVIDENCE",  # Abstained (factual)
        "LIKELY_HALLUCINATED",    # TP
        "INSUFFICIENT_EVIDENCE",  # Abstained (hallucinated)
        "VERIFIED",               # TN
    ]
    sel = compute_selective_metrics(y_true, predicted_risks)
    assert sel["total_samples"] == 5
    assert sel["covered_samples"] == 3
    assert sel["abstained_samples"] == 2
    assert sel["coverage"] == pytest.approx(0.6, abs=1e-4)
    assert sel["abstention_rate"] == pytest.approx(0.4, abs=1e-4)
    assert sel["selective_accuracy"] == pytest.approx(1.0, abs=1e-4)
    assert sel["selective_f1"] == pytest.approx(1.0, abs=1e-4)
    assert sel["selective_risk"] == pytest.approx(0.0, abs=1e-4)


def test_evaluation_runner_lazy_pipeline_and_selective_metrics():
    # Threshold sweep works without loading NLI weights
    runner = EvaluationRunner()
    sweep = runner.run_threshold_sweep([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], step=0.1)
    assert sweep["optimal_f1_score"] == 1.0

    # evaluate_dataset reports selective_metrics and abstention_count
    mock_pipeline = MagicMock()
    report_verified = MagicMock()
    report_verified.overall_risk_level.value = "VERIFIED"
    report_verified.overall_h_score = 0.05
    report_verified.pillar1_summary.factual_error_score = 0.05
    report_verified.pillar2_summary = None
    report_verified.pillar3_summary = None
    report_verified.weights_used = {"alpha": 1.0, "beta": 0.0, "gamma": 0.0}

    report_abstain = MagicMock()
    report_abstain.overall_risk_level.value = "INSUFFICIENT_EVIDENCE"
    report_abstain.overall_h_score = 0.50
    report_abstain.pillar1_summary.factual_error_score = 0.50
    report_abstain.pillar2_summary = None
    report_abstain.pillar3_summary = None
    report_abstain.weights_used = {"alpha": 1.0, "beta": 0.0, "gamma": 0.0}

    mock_pipeline.analyze_response.side_effect = [report_verified, report_abstain]
    runner_with_pipe = EvaluationRunner(pipeline=mock_pipeline)
    samples = [
        BenchmarkSample(
            id="s1",
            prompt="Capital of France?",
            response="Paris is the capital of France.",
            ground_truth_label=0,
            category="factual",
        ),
        BenchmarkSample(
            id="s2",
            prompt="Unknown claim?",
            response="Zandor is the capital of Valoria.",
            ground_truth_label=0,
            category="unverifiable",
        ),
    ]
    res = runner_with_pipe.evaluate_dataset(samples)
    assert "selective_metrics" in res
    assert res["selective_metrics"]["coverage"] == pytest.approx(0.5, abs=1e-4)
    assert res["selective_metrics"]["selective_accuracy"] == pytest.approx(1.0, abs=1e-4)
    assert res["error_analysis"]["abstention_count"] == 1
