"""Regression tests for abstained/insufficient-evidence heatmap tier and color display."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import create_application


def test_insufficient_evidence_heatmap_uses_neutral_gray_not_red():
    client = TestClient(create_application())
    with patch(
        "app.core.engine.pipeline.HallucinationDetectionPipeline._retrieve_evidence",
        return_value=[],
    ):
        resp = client.post(
            "/api/v1/analyze",
            json={"response": "The 1994 Accord of Veranthia established tariffs."},
        )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["risk_level"] == "INSUFFICIENT_EVIDENCE"
    assert data["token_heatmap"]
    assert data["token_heatmap"][0]["tier"] == "INSUFFICIENT_EVIDENCE"
    assert data["token_heatmap"][0]["color_hex"] == "#6B7280"
