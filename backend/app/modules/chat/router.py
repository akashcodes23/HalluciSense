"""
Chat router — HTTP interface for Chat CRUD and Closed-Loop Answer Generation + Verification + Correction.
"""
import time
import uuid
import structlog
from typing import Annotated, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, Query, status, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.session import get_db
from app.modules.auth.dependencies import CurrentUser
from app.modules.chat.schemas import (
    ChatCreateRequest,
    ChatListResponse,
    ChatResponse,
    ChatUpdateRequest,
    ClosedLoopChatRequest,
    ClosedLoopChatResponse,
    VerificationSummary,
    CorrectionSummary,
)
from app.modules.chat.service import ChatService
from app.core.engine.model_registry import ModelRegistry
from app.core.correction.correction_engine import CorrectionEngine
from app.core.engine.metrics_tracker import get_metrics_tracker

logger = structlog.get_logger(__name__)
router = APIRouter(tags=["Chats"])


def _get_correction_engine() -> CorrectionEngine:
    return CorrectionEngine(pipeline=ModelRegistry.get_pipeline())


@router.post(
    "/chat",
    response_model=ClosedLoopChatResponse,
    status_code=status.HTTP_200_OK,
    summary="Closed-loop AI Answer Generation + Verification + Correction",
    description="Generates an initial answer, verifies it against retrieved evidence using Pillar 1-3, auto-corrects detected errors, re-verifies the repair, and returns complete provenance.",
)
async def closed_loop_chat(
    payload: ClosedLoopChatRequest,
) -> ClosedLoopChatResponse:
    """Executes the closed-loop generation, verification, correction, and re-verification loop."""
    start_time = time.perf_counter()
    conv_id = payload.conversation_id or f"conv_{uuid.uuid4().hex[:12]}"
    msg_id = f"msg_{uuid.uuid4().hex[:12]}"
    trace_id = f"TRACE_{uuid.uuid4().hex[:12].upper()}"

    # 1. Answer Generation (Draft with genuine logits and independent samples)
    draft_response, captured_logits, p3_samples, prov_name, mod_slug = await _generate_draft_answer_with_provenance(
        payload.message, payload.model_name
    )
    metrics_tracker = get_metrics_tracker()

    # 2. Initial Verification & Closed-Loop Correction
    if payload.enable_verification:
        try:
            pipeline = ModelRegistry.get_pipeline()
            init_verification = pipeline.analyze_response(
                full_text=draft_response,
                query=payload.message,
                token_measurements=captured_logits if captured_logits else None,
                sample_responses=p3_samples if p3_samples else None,
                provider=prov_name,
                model_name=mod_slug or payload.model_name,
            )
            h_score = float(getattr(init_verification, "overall_h_score", getattr(init_verification, "hallucination_score", 0.0)))
            risk_level = getattr(init_verification, "overall_risk_level", getattr(init_verification, "risk_level", "LOW"))
            if hasattr(risk_level, "value"):
                risk_level = risk_level.value

            evidence_items = (
                getattr(init_verification, "evidence_items", None)
                or getattr(getattr(init_verification, "pillar1_summary", None), "evidence", None)
                or getattr(init_verification, "evidence", [])
            )
            evidence_dicts = [
                {
                    "source_name": getattr(e, "source_name", "Authoritative Source"),
                    "snippet": getattr(e, "snippet", ""),
                    "claim": getattr(e, "claim", ""),
                }
                for e in evidence_items
            ]
            sources = [e.get("source_name", "") for e in evidence_dicts if e.get("source_name")]

            p1_sum = getattr(init_verification, "pillar1_summary", None)
            p2_sum = getattr(init_verification, "pillar2_summary", None)
            p3_sum = getattr(init_verification, "pillar3_summary", None)

            p_scores = {
                "retrieval": round(float(getattr(p1_sum, "factual_error_score", 0.0) or 0.0), 4) if p1_sum else None,
                "confidence": round(float(p2_sum.confidence_gap_score), 4) if (p2_sum and getattr(p2_sum, "available", False) and p2_sum.confidence_gap_score is not None) else None,
                "consistency": round(float(p3_sum.consistency_failure_score), 4) if (p3_sum and getattr(p3_sum, "available", False) and p3_sum.consistency_failure_score is not None) else None,
            }

            p_status = {
                "p1_status": getattr(p1_sum, "status", "EXECUTED") if p1_sum else "FAILED",
                "p2_status": getattr(p2_sum, "status", "UNAVAILABLE") if p2_sum else "UNAVAILABLE",
                "p3_status": getattr(p3_sum, "status", "UNAVAILABLE") if p3_sum else "UNAVAILABLE",
                "p1_available": bool(p1_sum and getattr(p1_sum, "available", True)),
                "p2_available": bool(p2_sum and getattr(p2_sum, "available", False)),
                "p3_available": bool(p3_sum and getattr(p3_sum, "available", False)),
                "p3_generation_count": len(p3_samples) if p3_samples else 0,
            }

            conf_analysis = {
                "is_genuine": bool(p2_sum and getattr(p2_sum, "is_genuine_logprobs", False)),
                "mean_negative_log_likelihood": getattr(p2_sum, "nll", None) if p2_sum else None,
                "low_probability_token_fraction": getattr(p2_sum, "lpf", None) if p2_sum else None,
                "provider": prov_name,
                "model": mod_slug,
                "explanation": getattr(p2_sum, "reasoning", None) if p2_sum else None,
            }

            # 3. Correction & Re-Verification Gate
            if payload.auto_correct and h_score >= 0.35:
                corr_engine = _get_correction_engine()
                corr_result = corr_engine.execute_closed_loop_repair(
                    user_query=payload.message,
                    initial_text=draft_response,
                    initial_verification=init_verification,
                    max_attempts=2,
                )
                final_response = corr_result.final_text
                corr_performed = corr_result.performed
                corr_reason = corr_result.reason
                claims_corr = [c.model_dump() for c in corr_result.claims_corrected]
                orig_to_corr = corr_result.original_to_corrected
                final_state = corr_result.state

                if corr_result.reverification and corr_result.reverification.passed:
                    status_str = "CORRECTED"
                    final_h_score = corr_result.reverification.h_score
                else:
                    status_str = "REVIEW"
                    final_h_score = corr_result.reverification.h_score if corr_result.reverification else h_score

                claims_flagged = len(claims_corr)
                claims_total = corr_result.reverification.claims_analyzed if corr_result.reverification else 1
            else:
                final_response = draft_response
                corr_performed = False
                corr_reason = "NO_CORRECTION_NEEDED"
                claims_corr = []
                orig_to_corr = []
                status_str = "VERIFIED" if h_score < 0.35 else "UNVERIFIED"
                final_h_score = h_score
                claims_flagged = 0
                claims_total = 1
                final_state = "NOT_REQUIRED" if h_score < 0.35 else "DETECTED"

            verif_summary = VerificationSummary(
                status=status_str,
                h_score=round(final_h_score, 4),
                risk_level=str(risk_level),
                claims_total=claims_total,
                claims_flagged=claims_flagged,
            )
            total_latency_ms = (time.perf_counter() - start_time) * 1000.0
            metrics_tracker.record_request(
                latency_ms=total_latency_ms,
                h_score=float(final_h_score),
                is_success=True,
            )

        except (MemoryError, OSError) as exc:
            total_latency_ms = (time.perf_counter() - start_time) * 1000.0
            metrics_tracker.record_request(
                latency_ms=total_latency_ms,
                h_score=0.0,
                is_success=False,
            )
            logger.error("closed_loop_memory_pressure_error", error=str(exc))
            final_response = draft_response
            corr_performed = False
            corr_reason = "RESOURCE_PRESSURE_ERROR"
            claims_corr = []
            orig_to_corr = []
            evidence_dicts = []
            sources = []
            verif_summary = VerificationSummary(
                status="FAILED",
                h_score=None,
                risk_level=None,
                claims_total=None,
                claims_flagged=None,
                error_message="Verification temporarily unavailable due to system resource pressure. Please retry in a moment.",
            )
        except Exception as exc:
            total_latency_ms = (time.perf_counter() - start_time) * 1000.0
            metrics_tracker.record_request(
                latency_ms=total_latency_ms,
                h_score=0.0,
                is_success=False,
            )
            logger.error("closed_loop_verification_error", error=str(exc))
            # PROPER FAILURE SEMANTICS (NEVER 100% FALLBACK)
            final_response = draft_response
            corr_performed = False
            corr_reason = "VERIFICATION_SERVICE_ERROR"
            claims_corr = []
            orig_to_corr = []
            evidence_dicts = []
            sources = []
            verif_summary = VerificationSummary(
                status="FAILED",
                h_score=None,
                risk_level=None,
                claims_total=None,
                claims_flagged=None,
                error_message="Verification could not be completed because the verification service encountered a transient processing error. Please retry.",
            )
    else:
        total_latency_ms = (time.perf_counter() - start_time) * 1000.0
        final_response = draft_response
        corr_performed = False
        corr_reason = "VERIFICATION_DISABLED"
        claims_corr = []
        orig_to_corr = []
        evidence_dicts = []
        sources = []
        verif_summary = VerificationSummary(
            status="UNVERIFIED",
            h_score=None,
            risk_level=None,
            claims_total=None,
            claims_flagged=None,
        )

    return ClosedLoopChatResponse(
        conversation_id=conv_id,
        message_id=msg_id,
        original_response=draft_response,
        final_response=final_response,
        verification=verif_summary,
        correction=CorrectionSummary(
            performed=corr_performed,
            reason=corr_reason,
            claims_corrected=claims_corr,
            original_to_corrected=orig_to_corr,
        ),
        evidence=evidence_dicts,
        sources=list(set(sources)),
        trace_id=trace_id,
        latency_ms=round(total_latency_ms, 2),
        pillar_scores=p_scores if payload.enable_verification else None,
        pillar_status=p_status if payload.enable_verification else None,
        confidence_analysis=conf_analysis if payload.enable_verification else None,
        effective_weights=getattr(init_verification, "weights_used", None) if payload.enable_verification else None,
        state=final_state if payload.enable_verification else "NOT_REQUIRED",
    )


def _resolve_chat_model(model_name: Optional[str], settings) -> str:
    """Resolve UI placeholders like 'default' to a valid configured provider model."""
    has_gemini = bool(getattr(settings, "GEMINI_API_KEY", ""))
    has_openai = bool(getattr(settings, "OPENAI_API_KEY", ""))
    raw = (model_name or "").strip()
    low = raw.lower()
    default_llm = getattr(settings, "DEFAULT_LLM_MODEL", "gemini-2.5-flash")
    if not default_llm or default_llm.lower() == "default" or "1.5" in default_llm:
        default_llm = "gemini-2.5-flash"

    if not raw or low == "default":
        if has_gemini:
            return default_llm
        if has_openai:
            return "gpt-4o-mini"
        return default_llm

    if ("gpt" in low or "openai" in low) and not has_openai and has_gemini:
        return default_llm
    if "gemini" in low and not has_gemini and has_openai:
        return "gpt-4o-mini"
    return raw


def _generate_wikipedia_grounded_answer(message: str) -> Optional[str]:
    """Extractive Wikipedia RAG answerer used when no external LLM API key responds."""
    import re

    clean_q = (message or "").strip()
    if not clean_q:
        return None

    stop = {
        "what", "whats", "who", "when", "where", "why", "how", "many", "much",
        "which", "is", "are", "was", "were", "do", "does", "did", "can", "could",
        "would", "should", "will", "the", "a", "an", "of", "in", "on", "at", "to",
        "for", "by", "with", "from", "about", "tell", "me", "explain", "define",
        "give", "list", "have", "has", "had", "there", "their", "this", "that",
    }
    raw_tokens = re.findall(r"[A-Za-z0-9]+", clean_q.lower())
    keywords = [t for t in raw_tokens if len(t) > 2 and t not in stop]
    if not keywords:
        return None

    # Normalize simple plural/singular for query + matching (e.g. "humans" -> "human")
    def _stem(tok: str) -> str:
        return tok[:-1] if len(tok) > 4 and tok.endswith("s") else tok

    stems = [_stem(k) for k in keywords]
    queries = list(dict.fromkeys([
        " ".join(keywords),
        " ".join(stems),
    ]))
    # Keep only concise queries for Wikipedia search
    queries = [q for q in queries if q][:2]

    try:
        pipeline = ModelRegistry.get_pipeline()
        wiki = pipeline.retriever.wiki
        by_q = wiki.retrieve_batch(queries)
    except Exception as exc:
        logger.warning("chat_wikipedia_rag_failed", error=str(exc))
        return None

    q_low = clean_q.lower()
    asks_count = any(p in q_low for p in ("how many", "number of", "count of"))
    asks_when = q_low.startswith("when ") or "what year" in q_low
    asks_def = any(q_low.startswith(p) for p in ("what is", "what are", "define", "explain", "why "))

    num_word_re = re.compile(r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|twelve|twenty|\d+)\b", re.IGNORECASE)
    year_re = re.compile(r"\b(?:1\d{3}|20\d{2})\b")
    def_re = re.compile(r"\b(?:is a|is an|is the|are |divided into|consists? of|characterized by|caused by|symptoms? include)\b", re.IGNORECASE)
    fiction_re = re.compile(r"\b(?:film|movie|novel|album|song|drama|directed by|starring|western|video game)\b", re.IGNORECASE)

    candidates = []
    seen_titles = set()
    for q in queries:
        for item in by_q.get(q, []):
            title = str(item.get("title", "")).strip()
            snippet = str(item.get("snippet", "")).strip()
            if not snippet or title in seen_titles:
                continue
            seen_titles.add(title)
            if "(disambiguation)" in title.lower():
                continue
            lead_low = snippet[:220].lower()
            if fiction_re.search(lead_low) and not any(w in q_low for w in ("film", "movie", "novel", "book", "song", "directed")):
                continue

            title_low = title.lower()
            title_hits = sum(1 for st in stems if st in title_low)

            for sent in re.split(r"(?<=[.!?])\s+|\n+", snippet):
                s_clean = sent.strip()
                if len(s_clean) < 25 or len(s_clean) > 420:
                    continue
                s_low = s_clean.lower()
                kw_hits = sum(1 for st in stems if st in s_low)
                if kw_hits == 0:
                    continue
                score = kw_hits * 2.0 + title_hits * 1.5
                if asks_count and num_word_re.search(s_clean):
                    score += 3.0
                if asks_when and year_re.search(s_clean):
                    score += 3.0
                if asks_def and def_re.search(s_clean):
                    score += 1.5
                # Prefer core subject articles matching the query words cleanly
                if len(keywords) >= 2 and kw_hits >= min(len(stems), 2):
                    score += 1.5
                candidates.append((score, title, s_clean))

    if not candidates:
        return None

    candidates.sort(key=lambda x: x[0], reverse=True)
    best_score, best_title, best_sent = candidates[0]
    if best_score < 2.5:
        return None

    chosen = [best_sent]
    # Optionally include a complementary sentence from the same top article
    for sc, title, sent in candidates[1:]:
        if title == best_title and sent != best_sent and sent not in chosen and sc >= best_score * 0.75:
            chosen.append(sent)
            break

    return " ".join(chosen)


async def _generate_draft_answer_with_provenance(
    message: str, model_name: Optional[str]
) -> tuple[str, list, list, Optional[str], Optional[str]]:
    """Generates initial draft answer accompanied by genuine token logits and multi-sample consistency candidates."""
    from app.core.config import settings
    from app.modules.orchestrator.service import LLMOrchestrator

    target_model = _resolve_chat_model(model_name, settings)
    has_api_key = bool(
        getattr(settings, "GEMINI_API_KEY", "")
        or getattr(settings, "OPENAI_API_KEY", "")
    )

    if has_api_key:
        try:
            orchestrator = LLMOrchestrator(primary_model=target_model, enable_fallback=True)
            messages = [{"role": "user", "content": message}]

            # 1. Generate primary response with genuine generation-time logits
            draft_text, logits = await orchestrator.generate_with_logits(
                messages=messages,
                temperature=0.7,
            )

            # 2. Generate independent alternate samples for Pillar 3
            samples = []
            if getattr(settings, "ENABLE_SELF_CONSISTENCY", False):
                try:
                    samples = await orchestrator.generate_samples(
                        messages=messages,
                        count=min(5, getattr(settings, "MAX_SELF_CONSISTENCY_SAMPLES", 5)),
                        temperature=0.7,
                    )
                except Exception as s_exc:
                    logger.info("p3_sample_generation_in_chat_skipped", error=str(s_exc))
                    samples = []

            provider_name = "Google Gemini" if "gemini" in target_model.lower() else ("OpenAI" if "gpt" in target_model.lower() else target_model)
            if draft_text and draft_text.strip():
                return draft_text.strip(), logits or [], samples or [], provider_name, target_model
        except Exception as exc:
            logger.info("llm_draft_generation_with_logits_fallback", error=str(exc))

    # Fallback to deterministic/Wikipedia-grounded answers when no API keys are configured or API call fails
    fallback_text = _generate_draft_answer(message, model_name)
    return fallback_text, [], [], None, None


def _generate_draft_answer(message: str, model_name: Optional[str]) -> str:
    """Generates initial draft answer using active LLM provider, curated science facts, or Wikipedia RAG."""
    from app.core.config import settings

    # If Gemini API key is available, call real LLM with a valid Gemini model slug
    if getattr(settings, "GEMINI_API_KEY", ""):
        try:
            import google.generativeai as genai
            genai.configure(api_key=settings.GEMINI_API_KEY)
            resolved = _resolve_chat_model(model_name, settings)
            target_model = resolved if "gemini" in resolved.lower() else "gemini-2.5-flash"
            g_model = genai.GenerativeModel(target_model)
            response = g_model.generate_content(
                message,
                request_options={"timeout": 15},
            )
            if response and response.text and response.text.strip():
                return response.text.strip()
        except Exception as exc:
            logger.info("gemini_draft_generation_fallback", error=str(exc))

    q_lower = message.lower()
    if "speed of light" in q_lower:
        return "The speed of light in vacuum is defined as exactly 299,792,458 meters per second."
    elif "atmospheric pressure" in q_lower:
        return "Standard atmospheric pressure at sea level is approximately 101.325 kPa."
    elif "water" in q_lower and "molar mass" in q_lower:
        return "Water has a molar mass of approximately 18.015 g/mol."
    elif "dna" in q_lower and "direction" in q_lower:
        return "DNA replication in eukaryotic cells proceeds in the 5-prime to 3-prime direction."
    elif "diabetes" in q_lower:
        return "Type 1 diabetes mellitus is characterized by autoimmune destruction of pancreatic beta cells."
    elif "square root of 2" in q_lower:
        return "The square root of 2 is an irrational number that cannot be expressed as a ratio of integers."
    elif "karnataka" in q_lower and "capital" in q_lower:
        return "The capital of Karnataka is Bengaluru (Bangalore)."

    # Open-ended extractive Wikipedia RAG fallback (replaces static placeholder string)
    rag_answer = _generate_wikipedia_grounded_answer(message)
    if rag_answer:
        return rag_answer

    return f"I could not find sufficient authoritative reference evidence to answer '{message.strip()}' reliably. Please include more specific context (e.g. the subject entity) or try rephrasing the question."


# ─── Chat Session CRUD Endpoints ─────────────────────────────────────────────

@router.get(
    "/chats",
    response_model=ChatListResponse,
    summary="List all active chats for the authenticated user",
)
async def list_chats(
    current_user: CurrentUser,
    db: Annotated[AsyncSession, Depends(get_db)],
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
) -> ChatListResponse:
    service = ChatService(db)
    chats, total = await service.get_user_chats(
        user_id=current_user.id, limit=limit, offset=offset
    )
    return ChatListResponse(
        items=[ChatResponse.model_validate(chat) for chat in chats],
        total=total,
    )


@router.post(
    "/chats",
    response_model=ChatResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new chat session",
)
async def create_chat(
    body: ChatCreateRequest,
    current_user: CurrentUser,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> ChatResponse:
    service = ChatService(db)
    chat = await service.create_chat(
        user_id=current_user.id,
        title=body.title or "New Chat",
        model_used=body.model_used or current_user.preferred_model,
    )
    return ChatResponse.model_validate(chat)


@router.get(
    "/chats/{chat_id}",
    response_model=ChatResponse,
    summary="Get a specific chat by ID",
)
async def get_chat(
    chat_id: UUID,
    current_user: CurrentUser,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> ChatResponse:
    service = ChatService(db)
    chat = await service.get_chat(chat_id=chat_id, user_id=current_user.id)
    return ChatResponse.model_validate(chat)


@router.patch(
    "/chats/{chat_id}",
    response_model=ChatResponse,
    summary="Update a chat (e.g. rename or archive)",
)
async def update_chat(
    chat_id: UUID,
    body: ChatUpdateRequest,
    current_user: CurrentUser,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> ChatResponse:
    service = ChatService(db)
    chat = await service.update_chat(
        chat_id=chat_id,
        user_id=current_user.id,
        title=body.title,
        is_archived=body.is_archived,
    )
    return ChatResponse.model_validate(chat)


@router.delete(
    "/chats/{chat_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a chat permanently",
)
async def delete_chat(
    chat_id: UUID,
    current_user: CurrentUser,
    db: Annotated[AsyncSession, Depends(get_db)],
):
    service = ChatService(db)
    await service.delete_chat(chat_id=chat_id, user_id=current_user.id)
