"""Regression tests for PR 2 Commit 2: D4 (415/400), D5 sample count, D6 /correct P2/P3 forwarding, and /analyze API docs."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import settings
from app.core.engine.pipeline import HallucinationDetectionPipeline
from app.main import create_application


# ── D4: Wrong Content-Type, allowed variants & non-UTF8 payloads ─────────────


@pytest.mark.parametrize(
    "path",
    [
        "/api/v1/analyze",
        "/api/v1/correct",
        "/api/v1/verification/verify-text",
        "/api/v1/auth/register",
        "/api/v1/auth/login",
        "/api/v1/chat",
    ],
)
@pytest.mark.parametrize(
    "content_type,body",
    [
        ("text/plain", b"hello"),
        ("text/plain", b"\xff\xfe\x00\x01"),
        ("application/x-www-form-urlencoded", b"response=hello"),
        ("application/octet-stream", b"\x80\x81"),
    ],
)
def test_wrong_content_type_returns_415_not_500(path, content_type, body):
    client = TestClient(create_application(), raise_server_exceptions=False)
    resp = client.post(path, content=body, headers={"Content-Type": content_type})
    assert resp.status_code == 415, f"{path} ({content_type}) -> {resp.status_code}: {resp.text}"
    assert resp.json()["error_code"] == "UNSUPPORTED_MEDIA_TYPE"


def test_bodyless_post_without_content_type_not_blocked_by_415():
    client = TestClient(create_application(), raise_server_exceptions=False)
    resp = client.post("/api/v1/auth/logout")
    assert resp.status_code == 401, f"Expected 401 (auth), got {resp.status_code}: {resp.text}"


def test_json_with_charset_utf8_is_accepted():
    client = TestClient(create_application(), raise_server_exceptions=False)
    with patch(
        "app.core.engine.pipeline.HallucinationDetectionPipeline._retrieve_evidence",
        return_value=[],
    ):
        resp = client.post(
            "/api/v1/analyze",
            content=b'{"response": "Paris is the capital of France."}',
            headers={"Content-Type": "application/json; charset=utf-8"},
        )
    assert resp.status_code == 200, resp.text


def test_vendor_plus_json_media_type_not_blocked_by_415():
    client = TestClient(create_application(), raise_server_exceptions=False)
    with patch(
        "app.core.engine.pipeline.HallucinationDetectionPipeline._retrieve_evidence",
        return_value=[],
    ):
        resp = client.post(
            "/api/v1/analyze",
            content=b'{"response": "Paris is the capital of France."}',
            headers={"Content-Type": "application/vnd.github+json"},
        )
    assert resp.status_code == 200, resp.text


def test_invalid_utf8_json_body_never_returns_500():
    client = TestClient(create_application(), raise_server_exceptions=False)
    resp = client.post(
        "/api/v1/analyze",
        content=b"\xff\xfe\x00\x01",
        headers={"Content-Type": "application/json"},
    )
    assert resp.status_code in (400, 422), f"got {resp.status_code}: {resp.text}"


# ── D5: pipeline.py respects MAX_SELF_CONSISTENCY_SAMPLES ────────────────────


def test_pipeline_self_consistency_respects_max_samples(monkeypatch):
    pipeline = HallucinationDetectionPipeline()
    monkeypatch.setattr(settings, "ENABLE_SELF_CONSISTENCY", True)
    monkeypatch.setattr(settings, "MAX_SELF_CONSISTENCY_SAMPLES", 3)
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "dummy-test-key")

    captured = {}

    def _fake_generate(text, query=None, count=0):
        captured["count"] = count
        return ["Paris is the capital of France."] * count

    with patch.object(pipeline, "_generate_p3_samples", side_effect=_fake_generate), patch.object(
        pipeline, "_retrieve_evidence", return_value=[]
    ):
        pipeline.analyze_response(
            full_text="Paris is the capital of France.",
            query="What is the capital of France?",
        )

    assert captured.get("count") == 3, f"Expected count=3, got {captured}"


# ── D6: /api/v1/correct forwards optional logprobs & sample_responses ────────


def test_correct_forwards_logprobs_and_sample_responses_matching_analyze():
    app = create_application()
    client = TestClient(app)

    payload = {
        "query": "What is the capital of France?",
        "response": "Paris is the capital of France.",
        "model_name": "default",
        "logprobs": [-0.02, -0.01, -0.03, -0.01],
        "sample_responses": [
            "Paris is the capital of France.",
            "The capital of France is Paris.",
        ],
    }

    with patch(
        "app.core.engine.pipeline.HallucinationDetectionPipeline._retrieve_evidence",
        return_value=[],
    ):
        a_resp = client.post("/api/v1/analyze", json=payload)
        c_resp = client.post("/api/v1/correct", json=payload)
        legacy_resp = client.post(
            "/api/v1/correct",
            json={"query": payload["query"], "response": payload["response"]},
        )

    assert a_resp.status_code == 200, a_resp.text
    assert c_resp.status_code == 200, c_resp.text
    assert legacy_resp.status_code == 200, legacy_resp.text

    a_data = a_resp.json()
    c_diag = c_resp.json()["original_diagnosis"]

    assert a_data["pillar_scores"]["confidence"] is not None
    assert a_data["pillar_scores"]["consistency"] is not None
    assert c_diag["p2_score_and_provenance"] == a_data["confidence_analysis"]
    assert c_diag["p3_score_and_generation_comparisons"] == a_data["pillar3_details"]

    legacy_diag = legacy_resp.json()["original_diagnosis"]
    assert legacy_diag["p2_score_and_provenance"]["methodology"] == "UNAVAILABLE"
    assert legacy_diag["p2_score_and_provenance"]["confidence_gap_score"] is None
    assert legacy_diag["p2_score_and_provenance"]["is_genuine"] is False


# ── /analyze OpenAPI docs reference /api/v1/correct (no corrected_response) ──


def test_analyze_openapi_documents_correct_endpoint_without_adding_corrected_response():
    schema = create_application().openapi()
    analyze_op = schema["paths"]["/api/v1/analyze"]["post"]
    assert "/api/v1/correct" in analyze_op.get("description", "")
    resp_props = schema["components"]["schemas"]["AnalysisResponse"]["properties"]
    assert "corrected_response" not in resp_props
