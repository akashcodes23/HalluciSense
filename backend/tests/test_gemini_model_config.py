"""Regression tests for PR 2 Commit 3: DEFAULT_LLM_MODEL, deprecation warning, and Gemini 3.x config."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import DEPRECATED_LLM_MODELS, Settings, settings
from app.main import create_application
from app.modules.providers.gemini import GeminiProvider


def test_default_llm_model_is_not_deprecated_and_supported_by_gemini_provider():
    default_settings = Settings(_env_file=None)
    assert default_settings.DEFAULT_LLM_MODEL != "gemini-3.6-flash"
    assert default_settings.DEFAULT_LLM_MODEL not in DEPRECATED_LLM_MODELS
    provider = GeminiProvider(model_slug=default_settings.DEFAULT_LLM_MODEL)
    assert provider.model_slug == default_settings.DEFAULT_LLM_MODEL


def test_startup_warns_when_deprecated_llm_model_is_configured(monkeypatch):
    monkeypatch.setattr(settings, "DEFAULT_LLM_MODEL", "gemini-3.6-flash")
    monkeypatch.setattr(settings, "ENABLE_STARTUP_WARMUP", False)
    warnings_seen = []

    def _capture_warning(event, **kwargs):
        warnings_seen.append((event, kwargs))

    with patch("app.main.logger.warning", side_effect=_capture_warning):
        with TestClient(create_application()):
            pass

    assert any(
        ev == "deprecated_llm_model_configured" and kw.get("model") == "gemini-3.6-flash"
        for ev, kw in warnings_seen
    ), f"Expected deprecated_llm_model_configured warning, got {warnings_seen}"


@pytest.mark.parametrize("model_slug", ["gemini-3.8-flash", "gemini-3.6-flash"])
def test_gemini_3x_omits_legacy_sampling_parameters(model_slug):
    provider = GeminiProvider(model_slug=model_slug)
    cfg = provider._get_generation_config(temperature=0.7, request_logprobs=True, model_name=model_slug)
    assert "temperature" not in cfg
    assert "top_p" not in cfg
    assert "top_k" not in cfg
    assert "candidate_count" not in cfg
    assert "max_output_tokens" in cfg
    assert cfg.get("response_logprobs") is True


def test_gemini_2x_keeps_sampling_parameters():
    provider = GeminiProvider(model_slug="gemini-2.5-flash")
    cfg = provider._get_generation_config(temperature=0.7, request_logprobs=False, model_name="gemini-2.5-flash")
    assert cfg["temperature"] == 0.7
    assert "top_p" in cfg
    assert "top_k" in cfg
    assert "candidate_count" not in cfg
