"""HalluciSense v1.0 Canonical Production Router.

Implements production REST API endpoints:
- POST /api/v1/analyze
- POST /api/v1/explain
- GET  /api/v1/debug/latest
- GET  /api/v1/debug/{trace_id}
- GET  /api/v1/metrics
"""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Dict, List, Any, Optional
from fastapi import APIRouter, HTTPException, Request, Response, status
from app.schemas.production_schemas import (
    AnalysisRequest,
    AnalysisResponse,
    ExplainRequest,
    ExplainResponse,
    MetricsResponse,
    CorrectionRequest,
    CorrectionResponse,
    CorrectionResult,
    ReverificationResult,
    ReverificationPillars,
    SupportingEvidenceItem,
    PillarScores,
    SentenceScore,
    TokenHeatmapItem,
    EvidenceItem,
    ConfidenceAnalysis,
    MeasuredTimingBreakdown,
    PillarExecutionStatus,
    MathematicalFusionDecomposition,
)
from app.core.engine.pipeline import HallucinationDetectionPipeline
from app.core.engine.token_localization import TokenLevelLocalizationEngine
from app.core.engine.tracer import PipelineTracer, get_latest_trace, get_trace_by_id
from app.core.engine.root_cause_classifier import RootCauseClassifier
from app.core.engine.metrics_tracker import get_metrics_tracker
from app.core.correction.correction_engine import HallucinationCorrectionEngine
from app.core.config import settings

router = APIRouter(tags=["Analysis"])

# Lazy singletons for production engines via ModelRegistry
from app.core.engine.model_registry import ModelRegistry
_localization_engine = TokenLevelLocalizationEngine()
_metrics_tracker = get_metrics_tracker()

def get_pipeline():
    return ModelRegistry.get_pipeline()

MAX_PAYLOAD_BYTES = 100 * 1024  # 100 KB limit

VALID_MODELS = {
    "gpt-4", "gpt-4.1", "gemini", "claude", "llama-3", "qwen", "mistral", "deepseek", "phi",
    "gpt-4o", "gpt-3.5-turbo", "claude-3-5-sonnet", "llama-3-70b", "default"
}


from app.core.engine.pipeline_timer import PipelineTimer, StageMeasurement

_semaphores_by_loop: Dict[int, asyncio.Semaphore] = {}
_semaphore_lock = threading.Lock()


def get_concurrency_semaphore() -> asyncio.Semaphore:
    try:
        loop = asyncio.get_running_loop()
        loop_id = id(loop)
    except RuntimeError:
        loop_id = 0
    with _semaphore_lock:
        if loop_id not in _semaphores_by_loop:
            _semaphores_by_loop[loop_id] = asyncio.Semaphore(int(getattr(settings, "MAX_CONCURRENT_ANALYSES", 4)))
        return _semaphores_by_loop[loop_id]


@router.post(
    "/analyze",
    response_model=AnalysisResponse,
    status_code=status.HTTP_200_OK,
    summary="Canonical production hallucination analysis",
    description=(
        "Executes Pillar 1 Retrieval, Pillar 2 Confidence, Pillar 3 Consistency, "
        "Adaptive Fusion, Token Localization, and single-label failure classification. "
        "This endpoint does not return corrected_response; closed-loop correction and "
        "re-verification are served by POST /api/v1/correct."
    ),
)
async def analyze_response(payload: AnalysisRequest, request: Request, response: Response) -> AnalysisResponse:
    """Execute end-to-end HalluciSense verification pipeline with full tracing."""
    tracer = PipelineTracer()
    timer = PipelineTimer(trace_id=tracer.trace_id)

    # 0. Readiness Gate Check
    readiness = getattr(request.app.state, "readiness_status", "READY")
    if readiness != "READY":
        _metrics_tracker.record_request(0.0, 0.0, is_success=False)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "SYSTEM_NOT_READY",
                "message": f"Verification service state is '{readiness}'. Background warm-up or recovery is in progress.",
            },
        )

    # 0.1 Check System Degradation / Emergency Memory Shedding & OOM Watchdog
    try:
        import os
        from app.core.engine.memory_utils import get_memory_telemetry, trim_process_memory
        telemetry = get_memory_telemetry()
        current_rss = float(telemetry.get("rss_mb", 0.0))
        if current_rss > 800.0:
            logger.error("OOM_RISK", rss_mb=current_rss, pid=os.getpid(), payload_len=len(payload.response or ""))
        elif current_rss > 700.0:
            logger.warning("CRITICAL_MEMORY_PRESSURE", rss_mb=current_rss, pid=os.getpid(), payload_len=len(payload.response or ""))
        elif current_rss > 600.0:
            logger.info("WARNING_MEMORY_PRESSURE", rss_mb=current_rss, pid=os.getpid(), payload_len=len(payload.response or ""))

        if current_rss > 950.0:
            trim_process_memory()
            telemetry = get_memory_telemetry()
            if telemetry.get("rss_mb", 0.0) > 980.0:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail={
                        "code": "MEMORY_PRESSURE_LOAD_SHEDDING",
                        "message": "Server is under extreme memory pressure; shed request to prevent container restart.",
                    },
                )
    except HTTPException:
        raise
    except Exception:
        pass

    # 0.2 Concurrency Slot Allocation (Async-safe bound to current event loop)
    sem = get_concurrency_semaphore()
    try:
        await asyncio.wait_for(sem.acquire(), timeout=30.0)
    except asyncio.TimeoutError:
        _metrics_tracker.record_request(0.0, 0.0, is_success=False)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "RESOURCE_PRESSURE",
                "message": "Verification capacity is temporarily saturated due to high concurrency. Please retry shortly.",
            },
        )

    try:
        return await _execute_analysis(payload, request, response, tracer, timer)
    finally:
        sem.release()
        try:
            from app.core.engine.memory_utils import trim_process_memory
            trim_process_memory()
        except Exception:
            pass


import concurrent.futures
_pipeline_executor = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="hs_pipeline_worker")


async def _execute_analysis(payload: AnalysisRequest, request: Request, response: Response, tracer: PipelineTracer, timer: PipelineTimer) -> AnalysisResponse:

    # 1. Request Initialization
    with timer.stage("request_initialization"):
        body_bytes = await request.body()

    # Payload size check
    if len(body_bytes) > MAX_PAYLOAD_BYTES:
        _metrics_tracker.record_request(0.0, 0.0, is_success=False)
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Request payload size ({len(body_bytes)} bytes) exceeds maximum limit of {MAX_PAYLOAD_BYTES} bytes.",
        )

    # 2. Input Validation
    with timer.stage("input_validation"):
        query = payload.query.strip() if (payload.query and payload.query.strip()) else None
        response_text = payload.response.strip() if payload.response else ""
        model_name = (payload.model_name or "gpt-4").strip().lower()

        if not response_text:
            _metrics_tracker.record_request(0.0, 0.0, is_success=False)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Field 'response' must contain non-empty, non-whitespace string values.",
            )

        if model_name not in VALID_MODELS and not any(m in model_name for m in ["gpt", "gemini", "claude", "llama", "qwen", "mistral"]):
            _metrics_tracker.record_request(0.0, 0.0, is_success=False)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported model_name '{payload.model_name}'. Supported options include: {sorted(list(VALID_MODELS))}.",
            )

    try:
        # 3. Master Pipeline Execution (Executed in bounded worker threadpool)
        ev_items = None
        if payload.provided_evidence:
            from app.core.engine.types import EvidenceItem as CoreEvidenceItem
            ev_items = []
            for ev in payload.provided_evidence:
                if isinstance(ev, str) and ev.strip():
                    ev_items.append(
                        CoreEvidenceItem(
                            claim=query or response_text[:100],
                            snippet=ev.strip(),
                            source_name="Provided Evidence Context",
                            similarity_score=1.0,
                        )
                    )
                elif isinstance(ev, dict) and ev.get("snippet"):
                    ev_items.append(
                        CoreEvidenceItem(
                            claim=ev.get("claim", query or response_text[:100]),
                            snippet=ev["snippet"].strip(),
                            source_name=ev.get("source_name", "Provided Evidence"),
                            source_url=ev.get("source_url"),
                            similarity_score=float(ev.get("similarity_score", ev.get("score", 1.0))),
                        )
                    )

        t0 = time.perf_counter()
        loop = asyncio.get_running_loop()
        r_text = response_text
        q_text = query
        l_probs = payload.logprobs
        t_meas = getattr(payload, "token_measurements", None)
        g_prov = getattr(payload, "generation_provenance", None)
        s_resps = payload.sample_responses
        l_probs_rep = getattr(payload, "logprobs_representation", "auto")
        if l_probs_rep == "logprob":
            is_lp = True
        elif l_probs_rep == "probability":
            is_lp = False
        else:
            is_lp = None

        report = await loop.run_in_executor(
            _pipeline_executor,
            lambda: get_pipeline().analyze(
                text=r_text,
                query=q_text,
                token_probabilities=l_probs,
                sample_responses=s_resps,
                evidence_items=ev_items,
                is_logprobs=is_lp,
                token_measurements=t_meas,
                provider=g_prov.get("provider") if g_prov else None,
                model_name=payload.model_name,
            ),
        )
        p_dur = (time.perf_counter() - t0) * 1000.0

        overall_h = float(report.overall_h_score)
        risk_level_str = str(report.overall_risk_level.value) if hasattr(report.overall_risk_level, "value") else str(report.overall_risk_level)

        # Extract Pillar Scores & Measured Timings from Report
        p1 = report.pillar1_summary
        p2 = report.pillar2_summary
        p3 = report.pillar3_summary
        p_timings = getattr(report, "performance_timings", {}) or {}

        # Measured sub-operation durations from perf_counter
        ret_perf = p_timings.get("retrieval", {})
        conf_perf = p_timings.get("confidence", {})
        cons_perf = p_timings.get("consistency", {})
        fus_perf = p_timings.get("fusion", {})

        p1_dur_ms = float(ret_perf.get("duration_ms", 0.0))
        p2_dur_ms = float(conf_perf.get("duration_ms", 0.0))
        p3_dur_ms = float(cons_perf.get("duration_ms", 0.0))
        fusion_dur_ms = float(fus_perf.get("duration_ms", 0.0))

        timer.record("query_preprocessing", ret_perf.get("claim_extraction_ms", 0.0))
        timer.record("sentence_segmentation", 0.0)
        timer.record("retrieval", p1_dur_ms)
        timer.record("retrieval_bm25", ret_perf.get("bm25_ms", 0.0))
        timer.record("retrieval_dense", ret_perf.get("wikipedia_ms", 0.0) + ret_perf.get("faiss_ms", 0.0))
        timer.record("retrieval_hybrid_fusion", ret_perf.get("reranker_ms", 0.0))
        timer.record("nli_verification", ret_perf.get("nli_ms", 0.0) + cons_perf.get("nli_ms", 0.0))
        timer.record("confidence_estimation", p2_dur_ms)
        timer.record("consistency_reasoning", p3_dur_ms)
        timer.record("consistency_paraphrase", cons_perf.get("sanitization_ms", 0.0))
        timer.record("consistency_multi_run", 0.0)
        timer.record("consistency_comparison", cons_perf.get("semantic_ms", 0.0) + cons_perf.get("nli_ms", 0.0))
        timer.record("adaptive_fusion", fusion_dur_ms)
        timer.record("calibration", 0.0)

        p1_available = bool(p1 and getattr(p1, "available", True) and getattr(p1, "factual_error_score", None) is not None)
        p2_available = bool(p2 and getattr(p2, "available", False) and getattr(p2, "confidence_gap_score", None) is not None)
        p3_available = bool(p3 and getattr(p3, "available", False) and getattr(p3, "consistency_failure_score", None) is not None)

        # Distinguish genuine logprob P2 from evidence-similarity proxy P2.
        # is_full_genuine_analysis requires all three pillars with non-proxy P2.
        p2_is_proxy = bool(p2_available and getattr(p2, "is_proxy", False))
        p2_is_genuine = bool(p2_available and not p2_is_proxy)
        is_full_analysis = bool(p1_available and p2_available and p3_available)
        is_full_genuine_analysis = bool(p1_available and p2_is_genuine and p3_available)

        fe_val = float(getattr(p1, "factual_error_score", 0.0))
        cg_val = float(p2.confidence_gap_score) if p2_available else 0.0
        cf_val = float(p3.consistency_failure_score) if p3_available else 0.0

        pillar_scores = PillarScores(
            retrieval=round(fe_val, 4),
            confidence=round(cg_val, 4) if p2_available else None,
            consistency=round(cf_val, 4) if p3_available else None,
        )

        # Determine p2_status string for the audit record.
        # EXECUTED = genuine logprob path; PROXY = evidence-similarity fallback;
        # UNAVAILABLE = no tokens or all-zero input.
        if p2_is_genuine:
            p2_status_str = "EXECUTED"
        elif p2_is_proxy:
            p2_status_str = "PROXY"
        else:
            p2_status_str = getattr(p2, "status", "UNAVAILABLE") if p2 else "UNAVAILABLE"

        p3_status_str = "EXECUTED" if p3_available else (getattr(p3, "status", "UNAVAILABLE") if p3 else "UNAVAILABLE")

        p_status_obj = PillarExecutionStatus(
            p1_status="EXECUTED" if p1 else "FAILED",
            p2_status=p2_status_str,
            p3_status=p3_status_str,
            fusion_status="FULL_THREE_PILLAR" if is_full_genuine_analysis else ("PARTIAL_GENUINE" if (p2_is_genuine or p3_available) else ("PARTIAL_PROXY" if p2_is_proxy else "PARTIAL_ONE_PILLAR")),
            p1_available=p1_available,
            p2_available=p2_available,
            p3_available=p3_available,
            is_full_analysis=is_full_genuine_analysis,
            p3_generation_count=int(getattr(p3, "generation_count", len(payload.sample_responses) if payload.sample_responses else 0)),
            p3_semantic_agreement=float(getattr(p3, "semantic_agreement", 0.0)) if getattr(p3, "semantic_agreement", None) is not None else None,
            p3_contradiction_count=int(getattr(p3, "contradiction_count", 0)),
        )

        # Mathematical fusion breakdown
        weights_used = getattr(report, "weights_used", {}) or {"alpha": 1.0, "beta": 0.0, "gamma": 0.0}
        w_alpha = float(weights_used.get("alpha", weights_used.get("alpha_factual_error", 0.45)))
        w_beta = float(weights_used.get("beta", weights_used.get("beta_confidence_gap", 0.30)))
        w_gamma = float(weights_used.get("gamma", weights_used.get("gamma_consistency_failure", 0.25)))

        c_p1 = round(w_alpha * fe_val, 4)
        c_p2 = round(w_beta * cg_val, 4) if p2_available else None
        c_p3 = round(w_gamma * cf_val, 4) if p3_available else None

        calibrated_h = float(getattr(report, "calibrated_probability", overall_h) or overall_h)

        avail_pillars = []
        p2_mode = getattr(p2, "mode", "STATIC_VERIFICATION_CONFIDENCE") if p2 else "STATIC_VERIFICATION_CONFIDENCE"
        p3_mode = getattr(p3, "mode", "INTRA_RESPONSE_CONSISTENCY") if p3 else "INTRA_RESPONSE_CONSISTENCY"

        if p1_available:
            avail_pillars.append("Pillar 1: Evidence Grounding")
        if p2_available:
            avail_pillars.append(f"Pillar 2: Confidence Gap (CG) ({p2_mode})")
        if p3_available:
            avail_pillars.append(f"Pillar 3: Consistency Failure (CF) ({p3_mode})")

        missing_pillars = []
        if not p2_available:
            missing_pillars.append("Pillar 2: Confidence Gap (CG) (Unavailable)")
        if not p3_available:
            missing_pillars.append("Pillar 3: Consistency Failure (CF) (Unavailable)")

        fusion_mode_str = "FULL_THREE_PILLAR" if is_full_analysis else "PARTIAL_RENORMALIZED"

        if is_full_analysis:
            raw_weighted_sum = w_alpha * fe_val + w_beta * cg_val + w_gamma * cf_val
            if abs(raw_weighted_sum - overall_h) > 0.02 and fe_val >= 0.70:
                decomp_explanation = (
                    f"Full 3-Pillar fusion with Pillar 1 contradiction veto ({p2_mode}, {p3_mode}): "
                    f"weighted sum ({w_alpha:.2f}*P1 + {w_beta:.2f}*P2 + {w_gamma:.2f}*P3 = {raw_weighted_sum:.4f}) "
                    f"overridden by high factual contradiction FE={fe_val:.4f}, yielding H = {overall_h:.4f} ({overall_h * 100:.2f}%)."
                )
            elif abs(raw_weighted_sum - overall_h) > 0.02:
                decomp_explanation = (
                    f"Full 3-Pillar adaptive fusion ({p2_mode}, {p3_mode}): "
                    f"weighted sum ({w_alpha:.2f}*P1 + {w_beta:.2f}*P2 + {w_gamma:.2f}*P3 = {raw_weighted_sum:.4f}) "
                    f"adjusted by fusion safety/uncertainty rule to H = {overall_h:.4f} ({overall_h * 100:.2f}%)."
                )
            else:
                decomp_explanation = (
                    f"Full 3-Pillar adaptive weighted fusion ({p2_mode}, {p3_mode}): "
                    f"H = {w_alpha:.2f}*P1 + {w_beta:.2f}*P2 + {w_gamma:.2f}*P3 = "
                    f"{c_p1:.4f} + {c_p2 or 0.0:.4f} + {c_p3 or 0.0:.4f} = {overall_h:.4f} ({overall_h * 100:.2f}%)."
                )
        else:
            missing_desc = "; ".join(missing_pillars)
            decomp_explanation = (
                f"Partial renormalized fusion: {missing_desc}. Score computed from available pillars with effective weights "
                f"(α={w_alpha:.2f}, β={w_beta:.2f}, γ={w_gamma:.2f}) yielding H = {overall_h:.4f} ({overall_h * 100:.2f}%)."
            )

        fusion_decomp = MathematicalFusionDecomposition(
            equation="H = alpha*P1 + beta*P2 + gamma*P3",
            fusion_mode=fusion_mode_str,
            configured_weights={"alpha": 0.45, "beta": 0.30, "gamma": 0.25},
            effective_weights={"alpha": w_alpha, "beta": w_beta, "gamma": w_gamma},
            pillar_scores={
                "p1_factual_error": fe_val,
                "p2_confidence_gap": cg_val if p2_available else None,
                "p3_consistency_failure": cf_val if p3_available else None,
            },
            weighted_contributions={
                "p1_contribution": c_p1,
                "p2_contribution": c_p2,
                "p3_contribution": c_p3,
            },
            available_pillars=avail_pillars,
            missing_pillars=missing_pillars,
            uncalibrated_h_score=round(overall_h, 4),
            calibrated_h_score=round(calibrated_h, 4),
            is_full_analysis=is_full_analysis,
            explanation=decomp_explanation,
        )

        # 4. Token Localization Heatmap (preserve per-sentence scores on multi-sentence inputs)
        per_sent_scores = [float(s.hallucination_score) for s in report.sentence_analyses] if report.sentence_analyses else [overall_h]
        with timer.stage("token_localization"):
            annotations, _ = _localization_engine.localize_tokens(
                response_text=response_text,
                overall_h_score=overall_h,
                sentence_scores=per_sent_scores,
            )
        loc_m = timer.measurements.get("token_localization")
        localization_ms = loc_m.duration_ms if loc_m else 0.0

        # Check if factual contradiction is present from P1 (FE >= 0.70; 0.50 is uninformative prior / INSUFFICIENT_EVIDENCE)
        if fe_val >= 0.70:
            risk_level_str = "LIKELY_HALLUCINATED"
            root_cause = "FACTUAL_CONTRADICTION"

        # If all verifier modalities are unavailable, abstain from declaring verified
        if not p1_available and not p2_available and not p3_available:
            risk_level_str = "INSUFFICIENT_EVIDENCE"
            root_cause = "ALL_SIGNALS_UNAVAILABLE"

        # ── Verdict Integrity Check ──────────────────────────────────────────────
        # A VERIFIED verdict must not be displayed if any sentence-level claim has
        # INSUFFICIENT_EVIDENCE, CONTRADICTED, or NEEDS_VERIFICATION status, OR if
        # the factual error score exceeds the empirical verified boundary (FE > 0.20
        # per phase15_threshold_audit.csv empirical calibration).
        # This prevents an aggregate numeric H-score from masking genuine claim-level issues.
        if risk_level_str == "VERIFIED":
            flagged_sentences = [
                s for s in report.sentence_analyses
                if (str(s.risk_level.value) if hasattr(s.risk_level, "value") else str(s.risk_level))
                not in ("VERIFIED", "LOW_RISK")
            ]
            if flagged_sentences or fe_val > 0.20:
                has_contradicted = any(
                    (str(s.risk_level.value) if hasattr(s.risk_level, "value") else str(s.risk_level))
                    in ("CONTRADICTED", "LIKELY_HALLUCINATED")
                    for s in flagged_sentences
                )
                has_insufficient = any(
                    (str(s.risk_level.value) if hasattr(s.risk_level, "value") else str(s.risk_level))
                    == "INSUFFICIENT_EVIDENCE"
                    for s in flagged_sentences
                )
                if has_contradicted:
                    risk_level_str = "LIKELY_HALLUCINATED"
                    root_cause = "FACTUAL_CONTRADICTION"
                elif has_insufficient:
                    risk_level_str = "INSUFFICIENT_EVIDENCE"
                    root_cause = "RETRIEVAL_FAILURE"
                else:
                    risk_level_str = "NEEDS_VERIFICATION"

        heatmap_items = []
        apply_overall_floor = len(annotations) == 1
        sent_risks_list = [
            (str(s.risk_level.value) if hasattr(s.risk_level, "value") else str(s.risk_level))
            for s in report.sentence_analyses
        ]
        for ann_idx, ann in enumerate(annotations):
            raw_s = float(ann["risk_score"])
            eff_s = max(raw_s, overall_h) if (apply_overall_floor and (fe_val >= 0.70 or overall_h > 0.50)) else raw_s
            s_risk_hint = sent_risks_list[ann_idx] if ann_idx < len(sent_risks_list) else risk_level_str
            if s_risk_hint in ("INSUFFICIENT_EVIDENCE", "UNVERIFIABLE"):
                tier = s_risk_hint
                color = "#6B7280"
            else:
                tier = "LIKELY_HALLUCINATED" if eff_s > 0.50 else ("NEEDS_VERIFICATION" if eff_s >= 0.30 else "VERIFIED")
                color = "#EF4444" if tier == "LIKELY_HALLUCINATED" else ("#F59E0B" if tier == "NEEDS_VERIFICATION" else "#10B981")
            heatmap_items.append(
                TokenHeatmapItem(
                    token=ann["text"],
                    score=round(eff_s, 4),
                    tier=tier,
                    color_hex=color,
                )
            )

        # 5. Sentence Scores
        sentences = []
        for s in report.sentence_analyses:
            s_risk = str(s.risk_level.value) if hasattr(s.risk_level, "value") else str(s.risk_level)
            sentences.append(
                SentenceScore(
                    sentence_index=s.sentence_id,
                    text=s.text,
                    score=round(float(s.hallucination_score), 4),
                    risk_level=s_risk,
                )
            )

        if not sentences:
            sentences.append(
                SentenceScore(
                    sentence_index=0,
                    text=response_text,
                    score=round(overall_h, 4),
                    risk_level=risk_level_str,
                )
            )

        # 6. Real Evidence Citations (Zero Placeholders)
        evidence_items = []
        for idx, item in enumerate(p1.evidence):
            p_dict = item if isinstance(item, dict) else (item.model_dump() if hasattr(item, "model_dump") else (item.dict() if hasattr(item, "dict") else {}))
            snippet_str = str(p_dict.get("snippet", p_dict.get("text", ""))).strip()
            if not snippet_str:
                continue
            ev_url = p_dict.get("source_url") or p_dict.get("url")
            evidence_items.append(
                EvidenceItem(
                    id=str(p_dict.get("id", f"ev_{idx+1}")),
                    title=str(p_dict.get("title", p_dict.get("source_name", "Retrieved Evidence"))),
                    snippet=snippet_str,
                    score=float(p_dict.get("similarity_score", p_dict.get("score", 0.5))),
                    source=str(p_dict.get("source_name", "Wikipedia / BM25+Dense Index")),
                    url=ev_url,
                    source_url=ev_url,
                    retrieval_query=p_dict.get("retrieval_query"),
                    claim_subject=p_dict.get("claim_subject"),
                    claim_relation=p_dict.get("claim_relation"),
                    claim_object=p_dict.get("claim_object"),
                    relevance_score=p_dict.get("relevance_score"),
                    entailment_prob=p_dict.get("entailment_prob"),
                    contradiction_prob=p_dict.get("contradiction_prob"),
                    neutral_prob=p_dict.get("neutral_prob"),
                    evaluation_source=p_dict.get("evaluation_source") or "neural_deberta_nli",
                )
            )

        # 7. Single-Label Root Cause Classifier
        with timer.stage("risk_assessment"):
            root_cause = RootCauseClassifier.classify(
                h_score=overall_h,
                p1_res=p1,
                p2_res=p2,
                p3_res=p3,
                evidence_items=p1.evidence,
                query=query,
                response_text=response_text,
            ).value
        risk_m = timer.measurements.get("risk_assessment")
        risk_ms = risk_m.duration_ms if risk_m else 0.0

        # 8. Response Serialization Timing
        with timer.stage("response_serialization"):
            unc = getattr(report, "uncertainty_analysis", {})
            # Signal type hierarchy:
            # MEASURED = genuine token log-probabilities from provider
            # PROXY    = evidence-similarity fallback (no logprobs)
            # UNAVAILABLE = P2 not executed (empty text or hard failure)
            if p2_is_genuine:
                sig_type = "MEASURED"
                method_str = "TOKEN_LOGPROBS"
                uncertainty_measure_str = "Binary Shannon Entropy H(p)"
            elif p2_is_proxy:
                sig_type = "PROXY"
                method_str = "EVIDENCE_SIMILARITY_PROXY"
                uncertainty_measure_str = "Evidence Retrieval Similarity Proxy (NOT token entropy)"
            else:
                sig_type = "UNAVAILABLE"
                method_str = "UNAVAILABLE"
                uncertainty_measure_str = "None"

            gen_count = len(payload.sample_responses) if payload.sample_responses else 1

            # Build explanation that clearly flags proxy vs genuine measurement
            if p2 and p2.reasoning:
                p2_explanation = p2.reasoning
            elif p2_is_proxy:
                p2_explanation = (
                    "Token log-probabilities were not provided. "
                    "A proxy uncertainty estimate derived from evidence-retrieval similarity is used instead. "
                    "This is NOT a measurement of model generation confidence."
                )
            else:
                p2_explanation = (
                    "Token-level logprobs not provided by active LLM provider. "
                    "Pillar 2 confidence gap could not be measured."
                )

            p2_meas_count = getattr(p2, "token_count", None)
            if p2_meas_count is None and p2 and p2.token_logprobs:
                p2_meas_count = len(p2.token_logprobs)

            source_mode_str = "GENUINE_LOGPROBS" if p2_is_genuine else (
                "PASTED_TEXT" if (g_prov and g_prov.get("source") == "PASTED_TEXT") else (
                    "PROVIDER_UNSUPPORTED" if not p2_available else "UNAVAILABLE"
                )
            )

            confidence_info = ConfidenceAnalysis(
                whitebox_entropy=float(p2.avg_entropy) if (p2_is_genuine and p2 and p2.avg_entropy is not None) else None,
                blackbox_variation_score=float(p3.consistency_failure_score) if (p3_available and p3.consistency_failure_score is not None) else None,
                epistemic_uncertainty=float(unc.get("epistemic_uncertainty", 0.0)) if (p2_is_genuine or p3_available) else None,
                aleatoric_uncertainty=float(unc.get("aleatoric_uncertainty", 0.0)) if p2_is_genuine else None,
                methodology=method_str,
                signal_type=sig_type,
                uncertainty_measure=uncertainty_measure_str,
                generations_used=gen_count,
                token_count=int(p2_meas_count) if p2_meas_count is not None else None,
                avg_token_probability=float(p2.avg_probability) if (p2 and p2.avg_probability is not None) else None,
                confidence_gap_score=float(p2.confidence_gap_score) if (p2 and p2.confidence_gap_score is not None) else None,
                mean_negative_log_likelihood=float(getattr(p2, "nll", 0.0)) if (p2 and getattr(p2, "nll", None) is not None) else None,
                low_probability_token_fraction=float(getattr(p2, "lpf", 0.0)) if (p2 and getattr(p2, "lpf", None) is not None) else None,
                probability_threshold=0.45,
                is_genuine=p2_is_genuine,
                source_mode=source_mode_str,
                provider=getattr(p2, "provider", None) or (g_prov.get("provider") if g_prov else payload.model_name),
                model=getattr(p2, "model", None) or (g_prov.get("model") if g_prov else payload.model_name),
                raw_signal_metadata={
                    "logprobs_provided": bool(payload.logprobs or payload.token_measurements),
                    "generations_count": gen_count,
                    "model_name": model_name,
                    "p2_is_proxy": p2_is_proxy,
                    "p2_is_genuine": p2_is_genuine,
                    "p2_mode": getattr(p2, "mode", "UNKNOWN") if p2 else "UNKNOWN",
                },
                explanation=p2_explanation,
            )

            confidence_val = round(1.0 - abs(overall_h - 0.5), 4)
        ser_m = timer.measurements.get("response_serialization")
        serialization_ms = ser_m.duration_ms if ser_m else 0.0

        # Finalize timer and emit structured JSON logs
        total_req_ms = timer.finish()
        timer.record("total_request", total_req_ms)

        measured_timings_obj = MeasuredTimingBreakdown(
            retrieval_ms=round(p1_dur_ms, 2) if p1_dur_ms > 0 else None,
            bm25_ms=round(float(ret_perf.get("bm25_ms", 0.0)), 2) if ret_perf.get("bm25_ms") else None,
            dense_ms=round(float(ret_perf.get("wikipedia_ms", 0.0)) + float(ret_perf.get("faiss_ms", 0.0)), 2) if (ret_perf.get("wikipedia_ms") or ret_perf.get("faiss_ms")) else None,
            nli_ms=round(float(ret_perf.get("nli_ms", 0.0)) + float(cons_perf.get("nli_ms", 0.0)), 2) if (ret_perf.get("nli_ms") or cons_perf.get("nli_ms")) else None,
            gemini_generation_ms=None,
            p1_latency_ms=round(p1_dur_ms, 2),
            p2_latency_ms=round(p2_dur_ms, 2),
            p3_latency_ms=round(p3_dur_ms, 2),
            fusion_latency_ms=round(fusion_dur_ms, 2),
            total_latency_ms=round(total_req_ms, 2),
        )

        full_perf_dict = timer.get_summary()

        # Record Real Pipeline Trace (No fake derivations)
        tracer.record_stage("pillar1_evidence_grounding", p1_dur_ms, {"factual_error": fe_val, "evidence_count": len(evidence_items)}, confidence=1.0 - fe_val)
        tracer.record_stage("pillar2_confidence_gap", p2_dur_ms, {"available": p2_available, "confidence_gap": cg_val if p2_available else None}, confidence=1.0 - cg_val if p2_available else None)
        tracer.record_stage("pillar3_consistency_failure", p3_dur_ms, {"available": p3_available, "consistency_failure": cf_val if p3_available else None}, confidence=1.0 - cf_val if p3_available else None)
        tracer.record_stage("adaptive_fusion_engine", fusion_dur_ms, {"weights": weights_used, "is_full_analysis": is_full_analysis}, confidence=1.0 - overall_h)
        tracer.finalize(
            final_h_score=overall_h,
            risk_level=risk_level_str,
            root_cause=root_cause,
            metadata={
                "performance_timings": full_perf_dict,
                "measured_timings": measured_timings_obj.model_dump(),
                "pillar_status": p_status_obj.model_dump(),
                "fusion_decomposition": fusion_decomp.model_dump(),
            },
        )

        stage_timings_record = {
            "retrieval_ms": p1_dur_ms,
            "nli_ms": float(ret_perf.get("nli_ms", 0.0)) + float(cons_perf.get("nli_ms", 0.0)),
            "confidence_ms": p2_dur_ms,
            "consistency_ms": p3_dur_ms,
            "fusion_ms": fusion_dur_ms,
            "risk_ms": risk_ms,
            "localization_ms": localization_ms,
            "serialization_ms": serialization_ms,
        }
        _metrics_tracker.record_request(total_req_ms, overall_h, is_success=True, stage_timings=stage_timings_record)

        # Add HTTP Latency Header
        response.headers["X-HalluciSense-Latency-Ms"] = f"{total_req_ms:.2f}"

        p3_details_dict = {
            "generation_count": getattr(p3, "generation_count", len(payload.sample_responses) if payload.sample_responses else 0),
            "semantic_agreement": getattr(p3, "semantic_agreement", None),
            "contradiction_count": getattr(p3, "contradiction_count", 0),
            "conflicting_claims": getattr(p3, "conflicting_claims", []),
            "generation_comparisons": getattr(p3, "generation_comparisons", []),
        } if p3_available else None

        res_body = AnalysisResponse(
            trace_id=tracer.trace_id,
            overall_h_score=round(overall_h, 4),
            risk_level=risk_level_str,
            confidence=confidence_val,
            pillar_scores=pillar_scores,
            failure_taxonomy=root_cause if overall_h >= 0.30 else "NONE",
            processing_time_ms=round(total_req_ms, 2),
            version="1.0.0",
            hallucination=bool(overall_h >= 0.50 or risk_level_str == "LIKELY_HALLUCINATED"),
            sentence_scores=sentences,
            token_heatmap=heatmap_items,
            evidence=evidence_items,
            confidence_analysis=confidence_info,
            root_cause_classification=root_cause,
            measured_timings=measured_timings_obj,
            pillar_status=p_status_obj,
            fusion_decomposition=fusion_decomp,
            pillar3_details=p3_details_dict,
        )
        from app.core.engine.memory_utils import trim_process_memory
        trim_process_memory()
        return res_body

    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        _metrics_tracker.record_request(0.0, 0.0, is_success=False)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"HalluciSense Pipeline Processing Error: {str(e)}",
        )


@router.post(
    "/explain",
    response_model=ExplainResponse,
    status_code=status.HTTP_200_OK,
    summary="Detailed hallucination explainability analysis",
    description="Returns supporting passages, contradiction evidence, token heatmap, sentence scores, reasoning chain, fusion contribution, adaptive weights, and confidence explanation.",
)
async def explain_analysis(payload: ExplainRequest, request: Request, response: Response) -> ExplainResponse:
    """Execute detailed explainability analysis."""
    analysis = await analyze_response(
        AnalysisRequest(
            query=payload.query,
            response=payload.response,
            model_name=payload.model_name,
            provided_evidence=payload.provided_evidence,
            sample_responses=payload.sample_responses,
            logprobs=payload.logprobs,
            logprobs_representation=payload.logprobs_representation,
            token_measurements=payload.token_measurements,
            generation_provenance=payload.generation_provenance,
        ),
        request,
        response,
    )

    supporting = [ev.snippet for ev in analysis.evidence if ev.score >= 0.70] or ["No explicit supporting passage retrieved."]
    contradiction = [ev.snippet for ev in analysis.evidence if ev.score < 0.50] or ["No explicit contradiction passage detected."]

    p2_str = f"{analysis.pillar_scores.confidence:.4f}" if analysis.pillar_scores.confidence is not None else "UNAVAILABLE (no logprobs)"
    p3_str = f"{analysis.pillar_scores.consistency:.4f}" if analysis.pillar_scores.consistency is not None else "UNAVAILABLE (single generation)"

    reasoning_chain = [
        f"Step 1: Decomposed response into {len(analysis.sentence_scores)} constituent sentences.",
        f"Step 2: Retrieved {len(analysis.evidence)} grounding passages from reference indices.",
        f"Step 3: Computed Pillar 1 factual error score (FE = {analysis.pillar_scores.retrieval:.4f}).",
        f"Step 4: Evaluated Pillar 2 logit entropy (CG = {p2_str}).",
        f"Step 5: Evaluated Pillar 3 paraphrase consistency (CF = {p3_str}).",
        f"Step 6: Applied Platt recalibrated adaptive fusion resulting in overall H-score = {analysis.overall_h_score:.4f}.",
    ]

    decomp = analysis.fusion_decomposition
    eff_w = decomp.effective_weights if decomp else {"alpha": 0.45, "beta": 0.30, "gamma": 0.25}
    w_contrib = decomp.weighted_contributions if decomp else {}

    fusion_contrib = {
        "pillar1_retrieval_contribution": float(w_contrib.get("p1_contribution") or 0.0),
        "pillar2_confidence_contribution": float(w_contrib.get("p2_contribution") or 0.0),
        "pillar3_consistency_contribution": float(w_contrib.get("p3_contribution") or 0.0),
    }

    adaptive_weights = {
        "alpha_factual_error": float(eff_w.get("alpha", 0.45)),
        "beta_confidence_gap": float(eff_w.get("beta", 0.30)),
        "gamma_consistency_failure": float(eff_w.get("gamma", 0.25)),
    }

    conf_exp = f"Calculated system confidence = {analysis.confidence:.4f}. The output is classified as '{analysis.risk_level}' with root cause '{analysis.root_cause_classification}' ({'Full 3-Pillar Analysis' if (decomp and decomp.is_full_analysis) else 'Partial Analysis'})."

    return ExplainResponse(
        trace_id=analysis.trace_id,
        overall_h_score=analysis.overall_h_score,
        risk_level=analysis.risk_level,
        retrieved_evidence=analysis.evidence,
        supporting_passages=supporting,
        contradiction_evidence=contradiction,
        token_heatmap=analysis.token_heatmap,
        sentence_scores=analysis.sentence_scores,
        reasoning_chain=reasoning_chain,
        fusion_contribution=fusion_contrib,
        adaptive_weights=adaptive_weights,
        confidence_explanation=conf_exp,
        fusion_decomposition=decomp,
        measured_timings=analysis.measured_timings,
    )


_correction_engine = HallucinationCorrectionEngine()


@router.post(
    "/correct",
    response_model=CorrectionResponse,
    status_code=status.HTTP_200_OK,
    summary="Evidence-grounded hallucination correction and independent re-verification",
    description="Generates an evidence-grounded or symbolic correction candidate and runs it back through the verification pipeline to validate whether the corrected claim is supported.",
)
async def correct_and_reverify_response(
    payload: CorrectionRequest,
    request: Request,
    response: Response,
) -> CorrectionResponse:
    """Execute complete DETECT → EXPLAIN → CORRECT → RE-VERIFY explainable AI loop."""
    start_t = time.perf_counter()

    # Step 1: Run detection & diagnosis on original response (or fetch existing trace)
    original_analysis = await analyze_response(
        AnalysisRequest(
            query=payload.query,
            response=payload.response,
            model_name=payload.model_name or "default",
            sample_responses=payload.sample_responses,
            logprobs=payload.logprobs,
            logprobs_representation=payload.logprobs_representation,
            token_measurements=payload.token_measurements,
            generation_provenance=payload.generation_provenance,
        ),
        request,
        response,
    )

    orig_trace_id = payload.trace_id or original_analysis.trace_id
    orig_h_score = original_analysis.overall_h_score
    orig_risk = original_analysis.risk_level
    evidence_dicts = [
        {
            "id": ev.id,
            "title": ev.title,
            "snippet": ev.snippet,
            "score": ev.score,
            "source": ev.source,
            "source_url": ev.source_url,
            "relevance_score": ev.relevance_score,
            "entailment_prob": ev.entailment_prob,
            "contradiction_prob": ev.contradiction_prob,
            "neutral_prob": ev.neutral_prob,
            "evaluation_source": ev.evaluation_source,
        }
        for ev in original_analysis.evidence
    ]
    sentence_dicts = [
        {"sentence_index": s.sentence_index, "text": s.text, "score": s.score, "risk_level": s.risk_level}
        for s in original_analysis.sentence_scores
    ]

    fastapi_resp = response

    # Helper callback for executing verification on the candidate correction
    async def _reverify_runner(query: Optional[str] = None, response: str = "", model_name: str = "default", **kwargs):
        resp_text = response or kwargs.get("response_text", "")
        return await analyze_response(
            AnalysisRequest(query=query, response=resp_text, model_name=model_name),
            request,
            fastapi_resp,
        )

    # Step 2: Execute correction generation and independent re-verification
    corr_outcome = await _correction_engine.correct_and_reverify(
        query=payload.query or "",
        original_response=payload.response,
        original_trace_id=orig_trace_id,
        analyze_func=_reverify_runner,
        retrieved_evidence=evidence_dicts,
        sentence_scores=sentence_dicts,
        overall_h_score=orig_h_score,
        model_name=payload.model_name or "default",
        p1_score=original_analysis.pillar_scores.retrieval,
        p2_score=original_analysis.pillar_scores.confidence,
        p3_score=original_analysis.pillar_scores.consistency,
        p2_details=original_analysis.confidence_analysis.model_dump() if original_analysis.confidence_analysis else None,
        p3_details=original_analysis.pillar3_details,
    )

    exec_dur_ms = round((time.perf_counter() - start_t) * 1000.0, 2)

    # Format strongly typed response
    rev_data = corr_outcome.get("reverification")
    rev_obj = None
    if rev_data:
        p_scores = rev_data.get("pillar_scores", {})
        rev_obj = ReverificationResult(
            trace_id=rev_data.get("trace_id", ""),
            status=rev_data.get("status", "VERIFIED"),
            overall_h_score=rev_data.get("overall_h_score", 0.0),
            risk_level=rev_data.get("risk_level", "VERIFIED"),
            pillar_scores=ReverificationPillars(
                evidence_grounding=p_scores.get("evidence_grounding", 0.0),
                confidence_gap=p_scores.get("confidence_gap", 0.0),
                consistency_failure=p_scores.get("consistency_failure", 0.0),
            ),
        )

    supporting_items = [
        SupportingEvidenceItem(source=item.get("source", "Reference Corpus"), snippet=item.get("snippet", ""), score=item.get("score", 1.0))
        for item in corr_outcome.get("supporting_evidence", [])
    ]

    corr_res = CorrectionResult(
        correction_id=corr_outcome.get("correction_id", ""),
        original_trace_id=corr_outcome.get("original_trace_id"),
        reverification_trace_id=corr_outcome.get("reverification_trace_id"),
        status=corr_outcome.get("status", "abstained"),
        state=corr_outcome.get("state", "ABSTAINED"),
        method=corr_outcome.get("method", "abstained"),
        original_text=corr_outcome.get("original_text", payload.response),
        corrected_text=corr_outcome.get("corrected_text"),
        reason=corr_outcome.get("reason", ""),
        missing_evidence_explanation=corr_outcome.get("missing_evidence_explanation"),
        supporting_evidence=supporting_items,
        confidence=corr_outcome.get("confidence", 0.0),
        reverification=rev_obj,
    )

    orig_diag = corr_outcome.get("explanation") or {
        "trace_id": orig_trace_id,
        "risk_level": orig_risk,
        "overall_h_score": orig_h_score,
        "root_cause": original_analysis.root_cause_classification,
        "pillar_scores": {
            "evidence_grounding": original_analysis.pillar_scores.retrieval,
            "confidence_gap": original_analysis.pillar_scores.confidence,
            "consistency_failure": original_analysis.pillar_scores.consistency,
        },
    }

    return CorrectionResponse(
        correction=corr_res,
        original_diagnosis=orig_diag,
        execution_time_ms=exec_dur_ms,
    )


@router.get("/debug/latest", summary="Retrieve latest pipeline trace")
async def get_latest_debug_trace() -> Dict[str, Any]:
    """Retrieve the most recent pipeline trace payload."""
    trace = get_latest_trace()
    if not trace:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No trace files found.")
    return trace


@router.get("/debug/trace/{trace_id}", summary="Retrieve pipeline trace by ID")
@router.get("/debug/{trace_id}", summary="Retrieve pipeline trace by ID (alias)")
async def get_debug_trace_by_id(trace_id: str) -> Dict[str, Any]:
    """Retrieve pipeline trace payload by trace_id."""
    trace = get_trace_by_id(trace_id)
    if not trace:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Trace ID {trace_id} not found.")
    return trace


@router.get(
    "/metrics",
    response_model=MetricsResponse,
    summary="Production runtime metrics",
    description="Returns total request counts, average latency, average H-score, success rate, error rate, and process RAM memory.",
)
async def get_production_metrics() -> MetricsResponse:
    """Return runtime metrics computed from real system telemetry."""
    m_dict = _metrics_tracker.get_metrics()
    return MetricsResponse(
        requests=m_dict["requests"],
        average_latency_ms=m_dict["average_latency_ms"],
        average_h_score=m_dict["average_h_score"],
        success_rate=m_dict["success_rate"],
        error_rate=m_dict["error_rate"],
        memory_mb=m_dict["memory_mb"],
    )


from fastapi.responses import PlainTextResponse

@router.get(
    "/metrics/prometheus",
    response_class=PlainTextResponse,
    summary="Prometheus metrics exporter",
    description="Exposes system telemetry metrics formatted for Prometheus scraper compatibility.",
)
async def get_prometheus_metrics() -> PlainTextResponse:
    """Return Prometheus text exposition format metrics."""
    m_dict = _metrics_tracker.get_metrics()
    total_reqs = m_dict["requests"]
    avg_lat_sec = m_dict["average_latency_ms"] / 1000.0
    h_avg = m_dict["average_h_score"]
    succ_pct = m_dict["success_rate"]
    mem_bytes = int(m_dict["memory_mb"] * 1024 * 1024)

    lines = [
        "# HELP hallucisense_requests_total Total number of processed verification requests.",
        "# TYPE hallucisense_requests_total counter",
        f"hallucisense_requests_total {total_reqs}",
        "",
        "# HELP hallucisense_request_latency_seconds Average request processing latency in seconds.",
        "# TYPE hallucisense_request_latency_seconds gauge",
        f"hallucisense_request_latency_seconds {avg_lat_sec:.6f}",
        "",
        "# HELP hallucisense_average_h_score Average hallucination score across requests.",
        "# TYPE hallucisense_average_h_score gauge",
        f"hallucisense_average_h_score {h_avg:.4f}",
        "",
        "# HELP hallucisense_success_rate_percent Request success rate percentage.",
        "# TYPE hallucisense_success_rate_percent gauge",
        f"hallucisense_success_rate_percent {succ_pct:.2f}",
        "",
        "# HELP hallucisense_process_memory_bytes Process resident memory usage in bytes.",
        "# TYPE hallucisense_process_memory_bytes gauge",
        f"hallucisense_process_memory_bytes {mem_bytes}",
    ]
    return PlainTextResponse("\n".join(lines), media_type="text/plain; version=0.0.4; charset=utf-8")
