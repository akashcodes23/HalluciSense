# Phase 6 Closed-Loop Correction Regression Cache

Frozen Wikipedia retrieval cache for all 60 Phase 6 closed-loop correction cases (`40` errorful, `12` true, `8` uncorrectable) from the HalluciSense QA audit (`run_live_qa.py`).

- **Cache file**: `phase6_wiki_cache.json`
- **Entries**: `297` query keys (covering original claims and generated candidate claims across `1d595b8` and `b26ba83`, first-fetch recorded once with zero overwrites)
- **SHA-256**: `65efde9e78e0139964a62c219af0e19c57e8eab8a88aaf451194f2f2ce93a43f`
- **Fetched**: `2026-12-22` (live English Wikipedia API via `WikipediaKnowledgeSource`, no LLM keys, `ENABLE_SELF_CONSISTENCY=false`, `ENABLE_AUTOMATIC_CORRECTION=false`)
- **Offline baseline vs `b26ba83` (local `onnx/model_qint8_arm64.onnx`, zero cache misses)**:
  - `1d595b8`: `29/40` accepted (`29/29` hit, `0` false accepts), `11/12` true unchanged, `7/8` uncorrectable safe (`6/8` abstained)
  - `b26ba83`: `29/40` accepted (`29/29` hit, `0` false accepts), `11/12` true unchanged, `7/8` uncorrectable safe (`7/8` abstained)
  - Single offline diff across all 60 cases: `U04` changed from `CORRECTION_REJECTED` to `ABSTAINED`.
