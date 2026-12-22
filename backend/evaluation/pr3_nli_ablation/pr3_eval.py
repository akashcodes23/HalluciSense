"""PR 3 evaluation harness: freezes Wikipedia retrieval cache once, runs baseline & ablations with 95% CIs.

Run manually from the repository root (NOT invoked by pytest):
    python backend/evaluation/pr3_nli_ablation/pr3_eval.py baseline
    python backend/evaluation/pr3_nli_ablation/pr3_eval.py tune_dev '<json grid>'
    python backend/evaluation/pr3_nli_ablation/pr3_eval.py ablate_heldout '<json configs>'

By default, writes output JSON files inside this directory (`backend/evaluation/pr3_nli_ablation/`).
Override `--out-dir` via the `PR3_EVAL_OUT_DIR` env var when re-running experiments without overwriting
the committed frozen results.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from unittest.mock import patch

EVAL_DIR = Path(__file__).resolve().parent
BACKEND_DIR = EVAL_DIR.parent.parent
OUT_DIR = Path(os.environ.get("PR3_EVAL_OUT_DIR", str(EVAL_DIR))).resolve()
CACHE_PATH = EVAL_DIR / "pr3_wiki_cache.json"

sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import settings
from app.core.engine.pipeline import HallucinationDetectionPipeline


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def auroc(pos_scores: list[float], neg_scores: list[float]) -> float:
    if not pos_scores or not neg_scores:
        return 0.5
    wins = 0.0
    total = len(pos_scores) * len(neg_scores)
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / total


def auroc_bootstrap_ci(
    pos_scores: list[float],
    neg_scores: list[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    rng = random.Random(seed)
    np_, nn_ = len(pos_scores), len(neg_scores)
    if np_ == 0 or nn_ == 0:
        return (0.0, 0.0)
    vals = []
    for _ in range(n_boot):
        ps = [pos_scores[rng.randrange(np_)] for _ in range(np_)]
        ns = [neg_scores[rng.randrange(nn_)] for _ in range(nn_)]
        vals.append(auroc(ps, ns))
    vals.sort()
    lo = vals[int(0.025 * n_boot)]
    hi = vals[int(0.975 * n_boot)]
    return (round(lo, 4), round(hi, 4))


def build_or_load_cache(
    pipeline: HallucinationDetectionPipeline,
    claims: list[dict],
) -> dict[str, list[dict]]:
    cache: dict[str, list[dict]] = {}
    if CACHE_PATH.exists():
        cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))

    orig_retrieve_batch = pipeline.retriever.wiki.retrieve_batch
    new_fetched = 0

    def _recording_retrieve_batch(queries):
        nonlocal new_fetched
        misses = [q for q in queries if q.strip().lower() not in cache]
        if misses:
            fetched = orig_retrieve_batch(misses)
            for q in misses:
                key = q.strip().lower()
                cache[key] = fetched.get(q, [])
            new_fetched += len(misses)
            time.sleep(0.15)
        return {q: [dict(item) for item in cache.get(q.strip().lower(), [])] for q in queries}

    missing_claims = [r for r in claims if r["claim"].strip().lower() not in cache]
    if missing_claims:
        print(
            f"Populating Wikipedia cache for {len(missing_claims)} claims (existing keys={len(cache)})...",
            flush=True,
        )
        with patch.object(pipeline.retriever.wiki, "retrieve_batch", side_effect=_recording_retrieve_batch):
            for idx, r in enumerate(claims, 1):
                if r["claim"].strip().lower() not in cache:
                    pipeline._retrieve_evidence(r["claim"])
                    if idx % 15 == 0:
                        CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")
                        print(
                            f"  cached {idx}/{len(claims)} claims (keys={len(cache)}, fetched={new_fetched})",
                            flush=True,
                        )
        CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")
        print(
            f"Cache saved to {CACHE_PATH} (total keys={len(cache)}, newly fetched={new_fetched})",
            flush=True,
        )
    return cache


def compute_metrics(rows: list[dict]) -> dict:
    true_rows = [r for r in rows if r["label"] == "TRUE"]
    false_rows = [r for r in rows if r["label"] == "FALSE"]
    unv_rows = [r for r in rows if r["label"] == "UNVERIFIABLE"]

    true_fp = sum(1 for r in true_rows if r["risk"] == "LIKELY_HALLUCINATED")
    true_ver = sum(1 for r in true_rows if r["risk"] == "VERIFIED")
    true_abst = sum(1 for r in true_rows if r["risk"] == "INSUFFICIENT_EVIDENCE")

    false_tp = sum(1 for r in false_rows if r["risk"] == "LIKELY_HALLUCINATED")
    false_ver = sum(1 for r in false_rows if r["risk"] == "VERIFIED")
    false_abst = sum(1 for r in false_rows if r["risk"] == "INSUFFICIENT_EVIDENCE")

    unv_abst = sum(1 for r in unv_rows if r["risk"] == "INSUFFICIENT_EVIDENCE")
    unv_hall = sum(1 for r in unv_rows if r["risk"] == "LIKELY_HALLUCINATED")
    unv_ver = sum(1 for r in unv_rows if r["risk"] == "VERIFIED")

    f_scores = [r["fe"] for r in false_rows]
    t_scores = [r["fe"] for r in true_rows]
    auc = round(auroc(f_scores, t_scores), 4)
    auc_ci = auroc_bootstrap_ci(f_scores, t_scores)

    denom_p = false_tp + true_fp
    prec = round(false_tp / denom_p, 4) if denom_p else 0.0

    by_cat = {}
    for cat in sorted({r["category"] for r in rows}):
        crows = [r for r in rows if r["category"] == cat]
        by_cat[cat] = {
            "n": len(crows),
            "true_fp": sum(1 for r in crows if r["label"] == "TRUE" and r["risk"] == "LIKELY_HALLUCINATED"),
            "true_ver": sum(1 for r in crows if r["label"] == "TRUE" and r["risk"] == "VERIFIED"),
            "false_tp": sum(1 for r in crows if r["label"] == "FALSE" and r["risk"] == "LIKELY_HALLUCINATED"),
            "false_abst": sum(1 for r in crows if r["label"] == "FALSE" and r["risk"] == "INSUFFICIENT_EVIDENCE"),
            "unv_abst": sum(1 for r in crows if r["label"] == "UNVERIFIABLE" and r["risk"] == "INSUFFICIENT_EVIDENCE"),
            "unv_hall": sum(1 for r in crows if r["label"] == "UNVERIFIABLE" and r["risk"] == "LIKELY_HALLUCINATED"),
        }

    return {
        "n_true": len(true_rows),
        "n_false": len(false_rows),
        "n_unv": len(unv_rows),
        "true_fp": true_fp,
        "true_fpr": round(true_fp / len(true_rows), 4) if true_rows else 0.0,
        "true_fpr_ci95": wilson_ci(true_fp, len(true_rows)),
        "true_verified": true_ver,
        "true_abstained": true_abst,
        "false_tp": false_tp,
        "false_recall": round(false_tp / len(false_rows), 4) if false_rows else 0.0,
        "false_recall_ci95": wilson_ci(false_tp, len(false_rows)),
        "false_verified_fn": false_ver,
        "false_abstained": false_abst,
        "precision_tf": prec,
        "unv_abstained": unv_abst,
        "unv_abstention_rate": round(unv_abst / len(unv_rows), 4) if unv_rows else 0.0,
        "unv_abstention_ci95": wilson_ci(unv_abst, len(unv_rows)),
        "unv_flagged_hall": unv_hall,
        "unv_verified": unv_ver,
        "auroc_false_vs_true": auc,
        "auroc_ci95": auc_ci,
        "by_category": by_cat,
    }


def eval_split(
    pipeline: HallucinationDetectionPipeline,
    cache: dict,
    claims: list[dict],
    flags: dict,
) -> tuple[dict, list[dict]]:
    saved = {}
    for k, v in flags.items():
        if hasattr(settings, k):
            saved[k] = getattr(settings, k)
            setattr(settings, k, v)
    saved_sc = settings.ENABLE_SELF_CONSISTENCY
    settings.ENABLE_SELF_CONSISTENCY = False

    def _cached_batch(queries):
        return {q: [dict(item) for item in cache.get(q.strip().lower(), [])] for q in queries}

    rows = []
    try:
        with patch.object(pipeline.retriever.wiki, "retrieve_batch", side_effect=_cached_batch), patch.object(
            pipeline.retriever.wiki,
            "retrieve",
            side_effect=lambda q: _cached_batch([q]).get(q, []),
        ):
            for r in claims:
                pipeline.retriever.wiki._cache.clear()
                rep = pipeline.analyze_response(full_text=r["claim"])
                fe = float(rep.pillar1_summary.factual_error_score)
                risk = (
                    rep.overall_risk_level.value
                    if hasattr(rep.overall_risk_level, "value")
                    else str(rep.overall_risk_level)
                )
                rows.append(
                    {
                        "id": r["id"],
                        "claim": r["claim"],
                        "label": r["label"],
                        "category": r["category"],
                        "fe": round(fe, 4),
                        "h": round(float(rep.overall_h_score), 4),
                        "risk": risk,
                        "n_ev": len(rep.pillar1_summary.evidence),
                        "top_sources": list(
                            dict.fromkeys(
                                f"{e.source_name}:{e.evaluation_source}:r={e.relevance_score}:e={e.entailment_prob}:c={e.contradiction_prob}"
                                for e in rep.pillar1_summary.evidence[:4]
                            )
                        ),
                    }
                )
    finally:
        settings.ENABLE_SELF_CONSISTENCY = saved_sc
        for k, v in saved.items():
            setattr(settings, k, v)

    return compute_metrics(rows), rows


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "baseline"
    held_path = BACKEND_DIR / "tests" / "fixtures" / "pr3_heldout_claims.json"
    dev_path = BACKEND_DIR / "tests" / "fixtures" / "pr3_dev_claims.json"
    held = json.loads(held_path.read_text(encoding="utf-8"))
    dev = json.loads(dev_path.read_text(encoding="utf-8"))
    held_sha = hashlib.sha256(held_path.read_bytes()).hexdigest()
    print(f"HELDOUT sha256={held_sha} n={len(held)} | DEV n={len(dev)}", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    settings.ENABLE_SELF_CONSISTENCY = False
    pipeline = HallucinationDetectionPipeline()
    cache = build_or_load_cache(pipeline, dev + held)

    if mode == "baseline":
        m_held, r_held = eval_split(pipeline, cache, held, {})
        m_dev, r_dev = eval_split(pipeline, cache, dev, {})
        out = {
            "heldout_sha256": held_sha,
            "heldout_metrics": m_held,
            "dev_metrics": m_dev,
            "heldout_rows": r_held,
            "dev_rows": r_dev,
        }
        (OUT_DIR / "pr3_baseline.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print("\n=== BASELINE HELDOUT (n=120) ===")
        for k in [
            "true_fp", "true_fpr", "true_fpr_ci95", "true_verified", "true_abstained",
            "false_tp", "false_recall", "false_recall_ci95", "false_verified_fn", "false_abstained",
            "precision_tf", "unv_abstained", "unv_abstention_rate", "unv_abstention_ci95",
            "unv_flagged_hall", "auroc_false_vs_true", "auroc_ci95",
        ]:
            print(f"  {k}: {m_held[k]}")
        print("\n=== BASELINE DEV (n=28) ===")
        for k in [
            "true_fp", "true_fpr", "true_verified", "true_abstained",
            "false_tp", "false_recall", "false_abstained",
            "unv_abstained", "unv_abstention_rate", "unv_flagged_hall", "auroc_false_vs_true",
        ]:
            print(f"  {k}: {m_dev[k]}")
    elif mode == "tune_dev":
        grid = json.loads(sys.argv[2])
        results = {}
        for name, flags in grid.items():
            m, _ = eval_split(pipeline, cache, dev, flags)
            results[name] = {
                k: m[k]
                for k in [
                    "true_fp", "true_fpr", "true_verified",
                    "false_tp", "false_recall", "false_abstained",
                    "unv_abstained", "unv_abstention_rate", "unv_flagged_hall", "auroc_false_vs_true",
                ]
            }
            print(
                f"{name:32s} | T_FP={m['true_fp']:2d} ({m['true_fpr']:.3f}) "
                f"| F_R={m['false_tp']:2d} ({m['false_recall']:.3f}) "
                f"| U_Ab={m['unv_abstained']:2d} ({m['unv_abstention_rate']:.3f}) "
                f"| AUC={m['auroc_false_vs_true']:.4f}",
                flush=True,
            )
        (OUT_DIR / "pr3_dev_tuning.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    elif mode == "ablate_heldout":
        configs = json.loads(sys.argv[2])
        results = {}
        for name, flags in configs.items():
            m, rows = eval_split(pipeline, cache, held, flags)
            results[name] = {"metrics": m, "rows": rows}
            print(
                f"{name:22s} | T_FPR={m['true_fpr']:.4f} {m['true_fpr_ci95']} "
                f"| F_REC={m['false_recall']:.4f} {m['false_recall_ci95']} "
                f"| U_ABST={m['unv_abstention_rate']:.4f} {m['unv_abstention_ci95']} "
                f"| AUC={m['auroc_false_vs_true']:.4f} {m['auroc_ci95']} "
                f"| P={m['precision_tf']:.4f}",
                flush=True,
            )
        (OUT_DIR / "pr3_ablation_heldout.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
