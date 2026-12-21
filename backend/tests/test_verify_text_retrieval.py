"""Unit tests for POST /api/v1/verification/verify-text retrieval routing and
ScientificClaimReasoner query/relevance fixes (mocked retrieval — no network).
"""

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.core.engine.model_registry import ModelRegistry
from app.core.engine.scientific_claim_reasoner import ScientificClaimReasoner
from app.main import app


@pytest.fixture
def client():
    return TestClient(app)


def _mock_wiki_retrieve(query_map):
    """Return a fake HybridRetriever.retrieve that records received queries."""
    seen_queries = []

    def _fake_retrieve(claims):
        seen_queries.extend(claims)
        out = []
        seen_snips = set()
        for q in claims:
            for item in query_map.get(q.lower(), []):
                snip = item["snippet"]
                if snip not in seen_snips:
                    seen_snips.add(snip)
                    copy = dict(item)
                    copy.setdefault("claim", q)
                    copy.setdefault("retrieval_query", q)
                    copy.setdefault("similarity_score", 0.90)
                    copy.setdefault("is_supporting", True)
                    out.append(copy)
        return out

    return _fake_retrieve, seen_queries


def test_generate_targeted_queries_general_includes_raw_and_subject_relation():
    sro = ScientificClaimReasoner.extract_sro("Gold is a metal.")
    queries = ScientificClaimReasoner.generate_targeted_queries(sro)
    assert "Gold is a metal." in queries
    assert f"{sro.subject} {sro.relation}" in queries


@pytest.mark.parametrize(
    "title,snippet",
    [
        ("Wikipedia: Capital punishment in France", "Capital punishment in France was abolished in 1981."),
        ("Wikipedia: Venture capital", "Venture capital funding in France grew rapidly."),
        ("Wikipedia: Capital gain", "A capital gain tax applies in France."),
        ("Wikipedia: Capital expenditure", "Capital expenditure by the government of France increased."),
    ],
)
def test_evaluate_relevance_rejects_non_political_capital_senses(title, snippet):
    sro = ScientificClaimReasoner.extract_sro("Madrid is the capital of France.")
    rel, _reason = ScientificClaimReasoner.evaluate_relevance(sro, snippet, title)
    assert rel < 0.40


def test_verify_text_true_capital_uses_targeted_queries(client):
    pipeline = ModelRegistry.get_pipeline()
    tokyo_item = {
        "source_name": "Wikipedia: Tokyo",
        "source_url": "https://en.wikipedia.org/wiki/Tokyo",
        "snippet": "Tokyo is the capital and most populous city of Japan.",
    }
    fake_retrieve, seen_queries = _mock_wiki_retrieve(
        {"capital of japan": [tokyo_item], "japan": [tokyo_item]}
    )

    with patch.object(pipeline.retriever, "retrieve", side_effect=fake_retrieve):
        resp = client.post(
            "/api/v1/verification/verify-text",
            json={"text": "Tokyo is the capital of Japan."},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert any(q.lower() == "capital of japan" for q in seen_queries)
    assert data["risk_level"] == "VERIFIED"
    assert data["overall_h_score"] <= 0.30
    assert data["verified_claims"] == 1
    assert data["hallucinated_claims"] == 0
    ev = data["sentence_analysis"][0]["evidence"]
    assert ev and ev[0]["evaluation_source"] == "deterministic_capital_relation_rule"
    for key in ("claim", "snippet", "source_name", "source_url", "evaluation_source"):
        assert key in ev[0]


def test_verify_text_swapped_capital_false_claim(client):
    pipeline = ModelRegistry.get_pipeline()
    lisbon_item = {
        "source_name": "Wikipedia: Lisbon",
        "source_url": "https://en.wikipedia.org/wiki/Lisbon",
        "snippet": "Lisbon is the capital and the largest city of Portugal.",
    }
    fake_retrieve, seen_queries = _mock_wiki_retrieve(
        {"capital of portugal": [lisbon_item], "portugal": [lisbon_item]}
    )

    with patch.object(pipeline.retriever, "retrieve", side_effect=fake_retrieve):
        resp = client.post(
            "/api/v1/verification/verify-text",
            json={"text": "Madrid is the capital of Portugal."},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert any(q.lower() == "capital of portugal" for q in seen_queries)
    assert data["risk_level"] == "LIKELY_HALLUCINATED"
    assert data["overall_h_score"] >= 0.70
    assert data["hallucinated_claims"] == 1
    ev = data["sentence_analysis"][0]["evidence"]
    assert ev and ev[0]["evaluation_source"] == "deterministic_capital_relation_rule"


def test_verify_text_no_relevant_evidence_stays_insufficient(client):
    pipeline = ModelRegistry.get_pipeline()
    fake_retrieve, _ = _mock_wiki_retrieve({})

    with patch.object(pipeline.retriever, "retrieve", side_effect=fake_retrieve):
        resp = client.post(
            "/api/v1/verification/verify-text",
            json={"text": "Zylorians currently operate floating gardens on Kepler-999b."},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["risk_level"] == "INSUFFICIENT_EVIDENCE"
    assert data["overall_h_score"] == 0.5


def test_verify_text_partially_related_evidence_stays_insufficient(client):
    pipeline = ModelRegistry.get_pipeline()
    fake_retrieve, _ = _mock_wiki_retrieve(
        {
            "capital of portugal": [
                {
                    "source_name": "Wikipedia: Capital punishment in Portugal",
                    "source_url": "https://en.wikipedia.org/wiki/Capital_punishment_in_Portugal",
                    "snippet": "Capital punishment in Portugal was abolished for civil crimes in 1867.",
                }
            ]
        }
    )

    with patch.object(pipeline.retriever, "retrieve", side_effect=fake_retrieve):
        resp = client.post(
            "/api/v1/verification/verify-text",
            json={"text": "Madrid is the capital of Portugal."},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["risk_level"] == "INSUFFICIENT_EVIDENCE"
    assert data["overall_h_score"] == 0.5


def test_verify_text_multi_sentence_gets_per_sentence_evidence(client):
    pipeline = ModelRegistry.get_pipeline()
    tokyo_item = {
        "source_name": "Wikipedia: Tokyo",
        "source_url": "https://en.wikipedia.org/wiki/Tokyo",
        "snippet": "Tokyo is the capital and most populous city of Japan.",
    }
    lisbon_item = {
        "source_name": "Wikipedia: Lisbon",
        "source_url": "https://en.wikipedia.org/wiki/Lisbon",
        "snippet": "Lisbon is the capital and the largest city of Portugal.",
    }
    fake_retrieve, seen_queries = _mock_wiki_retrieve(
        {
            "capital of japan": [tokyo_item],
            "capital of portugal": [lisbon_item],
        }
    )

    with patch.object(pipeline.retriever, "retrieve", side_effect=fake_retrieve):
        resp = client.post(
            "/api/v1/verification/verify-text",
            json={"text": "Tokyo is the capital of Japan. Madrid is the capital of Portugal."},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert any(q.lower() == "capital of japan" for q in seen_queries)
    assert any(q.lower() == "capital of portugal" for q in seen_queries)
    sas = data["sentence_analysis"]
    assert len(sas) == 2
    assert sas[0]["risk_level"] == "VERIFIED"
    assert sas[1]["risk_level"] == "LIKELY_HALLUCINATED"
    assert sas[0]["evidence"][0]["claim"] != sas[1]["evidence"][0]["claim"]
    assert "japan" in sas[0]["evidence"][0]["claim"].lower()
    assert "portugal" in sas[1]["evidence"][0]["claim"].lower()


def test_verify_text_general_claims_gold_metal_and_gas(client):
    pipeline = ModelRegistry.get_pipeline()
    gold_item = {
        "source_name": "Wikipedia: Gold",
        "source_url": "https://en.wikipedia.org/wiki/Gold",
        "snippet": "Gold is a chemical element with the symbol Au. It is a dense, soft, malleable, and ductile metal in pure form at standard temperature and pressure.",
    }
    fake_retrieve, seen_queries = _mock_wiki_retrieve({"gold is": [gold_item]})

    with patch.object(pipeline.retriever, "retrieve", side_effect=fake_retrieve):
        r_true = client.post("/api/v1/verification/verify-text", json={"text": "Gold is a metal."})
        r_false = client.post("/api/v1/verification/verify-text", json={"text": "Gold is a gas."})

    assert "gold is" in [q.lower() for q in seen_queries]
    assert r_true.status_code == 200 and r_true.json()["risk_level"] == "VERIFIED"
    assert r_false.status_code == 200 and r_false.json()["risk_level"] == "LIKELY_HALLUCINATED"
