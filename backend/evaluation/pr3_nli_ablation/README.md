# PR 3 NLI Hardening Ablation Artifacts

Frozen evaluation harness, dev-split tuning results, held-out ablation results, and cached Wikipedia retrieval snapshots for PR 3 (`exp/nli-premise-relevance`).

> All PR 3 feature flags remain **OFF** by default in `backend/app/core/config.py`.
> No thresholds were tuned on `backend/tests/fixtures/pr3_heldout_claims.json`.
> No pytest test executes `pr3_eval.py` or writes into this directory.

## Artifacts & SHA-256 Checksums

| File | Size | SHA-256 | Role |
|---|---:|---|---|
| `backend/tests/fixtures/pr3_heldout_claims.json` | 120 claims (40 T / 40 F / 40 U) | `8237410dcd786d789165da4ee006d20200ddd4b37e1eb49f0f1fe4a853e73f13` | Frozen held-out fixture (hash-checked by pytest) |
| `pr3_wiki_cache.json` | 2.3 MB | `bd75d620fc0b97b3d6a02c34075ff128677f52fc24c47a5e8dfc6d76523c1d83` | Frozen Wikipedia retrieval snapshot (dev + held-out) |
| `pr3_baseline.json` | 86 KB | `b138a64de5d1306b7f018c0b2582284f8b198f9751248f2ee5e87fd2fef50ca0` | Baseline metrics & rows (`dev` + `held-out`) |
| `pr3_dev_tuning.json` | 3.5 KB | `e38a95c20f9fcac7fa5cebe50de2e0d4367e202e59e5e88020c0bcecc024ee30` | Dev-split threshold sweep (`n=28`) |
| `pr3_ablation_heldout.json` | 586 KB | `aba1792a0bc355309b1fe2bbd1b64df2e3937fa9debff8a30eb5c2132b5c9a23` | Held-out ablation (`n=120`, 8 configs) |

## Reproducing / Rebuilding the Wikipedia Cache

To reproduce without overwriting committed files, set `PR3_EVAL_OUT_DIR` to a temporary directory:

```bash
# Re-run baseline using the committed pr3_wiki_cache.json
PR3_EVAL_OUT_DIR=/tmp/pr3_repro \
  python backend/evaluation/pr3_nli_ablation/pr3_eval.py baseline

# Re-run held-out ablation matrix
PR3_EVAL_OUT_DIR=/tmp/pr3_repro \
  python backend/evaluation/pr3_nli_ablation/pr3_eval.py ablate_heldout '{
    "baseline": {},
    "a_premise_top3": {"NLI_SENTENCE_PREMISE_SELECTION": true, "NLI_PREMISE_TOP_K": 3},
    "b_relgate_0.50": {"NLI_RELEVANCE_GATE": true, "NLI_MIN_SENTENCE_RELEVANCE": 0.50},
    "c_multi_source": {"NLI_REQUIRE_MULTI_SOURCE_CONTRADICTION": true},
    "a+b": {"NLI_SENTENCE_PREMISE_SELECTION": true, "NLI_PREMISE_TOP_K": 3, "NLI_RELEVANCE_GATE": true, "NLI_MIN_SENTENCE_RELEVANCE": 0.50},
    "a+c": {"NLI_SENTENCE_PREMISE_SELECTION": true, "NLI_PREMISE_TOP_K": 3, "NLI_REQUIRE_MULTI_SOURCE_CONTRADICTION": true},
    "b+c": {"NLI_RELEVANCE_GATE": true, "NLI_MIN_SENTENCE_RELEVANCE": 0.50, "NLI_REQUIRE_MULTI_SOURCE_CONTRADICTION": true},
    "a+b+c": {"NLI_SENTENCE_PREMISE_SELECTION": true, "NLI_PREMISE_TOP_K": 3, "NLI_RELEVANCE_GATE": true, "NLI_MIN_SENTENCE_RELEVANCE": 0.50, "NLI_REQUIRE_MULTI_SOURCE_CONTRADICTION": true}
  }'
```

To rebuild `pr3_wiki_cache.json` from live Wikipedia, delete or move the cache file first and run `baseline` (live Wikipedia content may drift over time, so the SHA-256 will differ from `bd75d620...`).
