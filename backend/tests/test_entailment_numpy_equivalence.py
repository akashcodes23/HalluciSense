"""Verify that the NumPy softmax path in EvidenceEntailmentEngine matches the
previous PyTorch softmax path within atol=1e-5 across 12 claim/evidence pairs.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import numpy as np
import pytest
import torch

from app.core.engine.entailment import EvidenceEntailmentEngine


CLAIM_EVIDENCE_PAIRS = [
    ("Paris is the capital of France.", "Paris is the capital and most populous city of France.", [2.8, -1.2, -1.1]),
    ("The capital of France is Berlin.", "Paris is the capital of France.", [-2.4, 3.1, -0.8]),
    ("Water freezes at 0 degrees Celsius.", "Water freezes at 0°C at standard atmospheric pressure.", [3.4, -2.0, -1.5]),
    ("Water boils at 50 degrees Celsius.", "Water boils at 100°C at standard pressure.", [-3.0, 4.2, -1.0]),
    ("Mount Everest is in Nepal.", "Mount Everest lies in the Himalayas.", [0.2, -0.3, 1.8]),
    ("Einstein developed relativity.", "Albert Einstein published the theory of general relativity in 1915.", [4.0, -2.5, -1.3]),
    ("Mars is the closest planet to the Sun.", "Mercury is the closest planet to the Sun.", [-2.1, 3.6, -1.4]),
    ("Python was created by Guido van Rossum.", "Python is a high-level programming language created by Guido van Rossum.", [3.9, -2.1, -1.8]),
    ("Sharks are mammals.", "Sharks are a group of elasmobranch fish.", [-2.9, 3.8, -0.7]),
    ("The Pacific Ocean is the largest ocean.", "The Pacific Ocean is the largest and deepest ocean on Earth.", [4.5, -3.0, -1.4]),
    ("Extreme positive logits stress test.", "Very strong entailment signal.", [88.0, -50.0, -40.0]),
    ("Extreme negative logits stress test.", "Very strong contradiction signal.", [-120.0, -110.0, -109.5]),
]


def _old_torch_probs(raw_logits):
    with torch.inference_mode():
        logits = torch.as_tensor(raw_logits, dtype=torch.float32)
        return torch.softmax(logits, dim=-1).cpu().numpy()


def test_numpy_entailment_matches_torch_path():
    # Build engine with mocked tokenizer + ORT model returning deterministic logits
    logits_iter = iter([np.array([p[2]], dtype=np.float32) for p in CLAIM_EVIDENCE_PAIRS])

    mock_tokenizer = MagicMock()
    mock_tokenizer.side_effect = lambda premises, hypotheses, **kwargs: {
        "input_ids": np.array([[101, 102]], dtype=np.int64),
        "attention_mask": np.array([[1, 1]], dtype=np.int64),
    }

    mock_model = MagicMock()
    mock_model.config = SimpleNamespace(
        id2label={0: "entailment", 1: "contradiction", 2: "neutral"}
    )
    mock_model.side_effect = lambda **kwargs: SimpleNamespace(logits=next(logits_iter))

    with patch(
        "app.core.engine.entailment.ModelRegistry.get_nli_model",
        return_value=(mock_tokenizer, mock_model),
    ):
        engine = EvidenceEntailmentEngine()

    claims = [p[0] for p in CLAIM_EVIDENCE_PAIRS]
    evidences = [p[1] for p in CLAIM_EVIDENCE_PAIRS]
    new_results = engine.classify_batch(claims, evidences, batch_size=1)

    assert len(new_results) == len(CLAIM_EVIDENCE_PAIRS)
    for idx, (claim, ev, raw_logits) in enumerate(CLAIM_EVIDENCE_PAIRS):
        expected = _old_torch_probs([raw_logits])[0]
        got = np.array([
            new_results[idx]["entailment"],
            new_results[idx]["contradiction"],
            new_results[idx]["neutral"],
        ], dtype=np.float32)
        np.testing.assert_allclose(got, expected, atol=1e-5, rtol=0.0)
        assert abs(float(np.sum(got)) - 1.0) < 1e-5
