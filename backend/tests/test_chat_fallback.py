"""Tests for chat provider model resolution and open-ended Wikipedia RAG fallback."""

from types import SimpleNamespace
from unittest.mock import patch

from app.core.engine.model_registry import ModelRegistry
from app.modules.chat.router import _generate_wikipedia_grounded_answer, _resolve_chat_model
from app.modules.providers.factory import get_provider


def test_resolve_chat_model_never_passes_default_placeholder():
    s_gemini = SimpleNamespace(GEMINI_API_KEY="fake", OPENAI_API_KEY="", DEFAULT_LLM_MODEL="gemini-2.5-flash")
    assert _resolve_chat_model("default", s_gemini) == "gemini-2.5-flash"
    assert _resolve_chat_model(None, s_gemini) == "gemini-2.5-flash"
    assert _resolve_chat_model("gpt-4o", s_gemini) == "gemini-2.5-flash"

    s_openai = SimpleNamespace(GEMINI_API_KEY="", OPENAI_API_KEY="fake", DEFAULT_LLM_MODEL="gemini-2.5-flash")
    assert _resolve_chat_model("default", s_openai) == "gpt-4o-mini"


def test_provider_factory_avoids_deprecated_gemini_15():
    p_default = get_provider("default")
    assert p_default.model_slug != "gemini-1.5-flash"
    p_20 = get_provider("gemini-2.0-flash")
    assert p_20.model_slug == "gemini-2.0-flash"


def test_wikipedia_rag_fallback_answers_heart_chambers_and_skips_films():
    pipeline = ModelRegistry.get_pipeline()
    fake_batch = {
        "heart chambers humans": [
            {
                "title": "Map of the Human Heart",
                "snippet": "Map of the Human Heart is a 1992 film directed by Vincent Ward about love in wartime.",
            },
            {
                "title": "Heart",
                "snippet": (
                    "The heart is a muscular organ found in humans and other animals. "
                    "In humans, the heart is divided into four chambers: upper left and right atria "
                    "and lower left and right ventricles."
                ),
            },
        ],
    }
    with patch.object(pipeline.retriever.wiki, "retrieve_batch", return_value=fake_batch):
        ans = _generate_wikipedia_grounded_answer("HOW MANY HEART CHAMBERS DOES HUMANS HAVE?")
    assert ans is not None
    assert "four chambers" in ans.lower()
    assert "film" not in ans.lower()


def test_wikipedia_rag_fallback_returns_none_when_no_matches():
    pipeline = ModelRegistry.get_pipeline()
    with patch.object(pipeline.retriever.wiki, "retrieve_batch", return_value={}):
        ans = _generate_wikipedia_grounded_answer("Zylorians floating gardens Kepler-999b?")
    assert ans is None
