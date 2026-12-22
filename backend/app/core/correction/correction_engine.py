"""HalluciSense Closed-Loop Correction & Re-Verification Engine.

Implements the DETECT → EXPLAIN → CORRECT → RE-VERIFY explainable AI research loop:
1. Explicit Correction State Machine (ORIGINAL_VERIFIED through CORRECTION_ACCEPTED/REJECTED)
2. Tier 1 — Deterministic / Symbolic Correction (Arithmetic, Unit Conversions, Temporal Math)
3. Tier 2 — Evidence-Directed Factual Correction (Cross-Encoder Entailed Facts & Knowledge Base)
4. Tier 3 — Ambiguous / Insufficient Evidence (Safe Abstention without Hallucination)
5. Independent Re-Verification Gate (Auditable Trace Linkage)
"""

from __future__ import annotations

import re
import uuid
from enum import Enum
from typing import Any, Callable, Dict, List, Optional
from pydantic import BaseModel, Field

from app.core.verification.symbolic_verifier import evaluate_arithmetic_claim
from app.core.verification.unit_verifier import (
    evaluate_unit_claim,
    RECOGNIZED_UNITS_REGEX,
    are_quantities_equivalent,
    to_si_quantity,
)
from app.core.verification.temporal_verifier import evaluate_temporal_claim


class CorrectionState(str, Enum):
    """Explicit state machine states for HalluciSense closed-loop correction:
    DETECTED -> EXPLAINED -> CORRECTION_GENERATED -> REVERIFYING -> CORRECTION_ACCEPTED/REJECTED/ABSTAINED/NOT_REQUIRED/FAILED
    """
    DETECTED = "DETECTED"
    EXPLAINED = "EXPLAINED"
    CORRECTION_GENERATED = "CORRECTION_GENERATED"
    REVERIFYING = "REVERIFYING"
    CORRECTION_ACCEPTED = "CORRECTION_ACCEPTED"
    CORRECTION_REJECTED = "CORRECTION_REJECTED"
    ABSTAINED = "ABSTAINED"
    NOT_REQUIRED = "NOT_REQUIRED"
    FAILED = "FAILED"

    # Backward compatibility aliases
    ORIGINAL_VERIFIED = "NOT_REQUIRED"
    ORIGINAL_CONTRADICTED = "DETECTED"
    INSUFFICIENT_EVIDENCE = "ABSTAINED"
    REVERIFICATION_PENDING = "REVERIFYING"
    CORRECTION_FAILED = "FAILED"


class ReverificationInfo(BaseModel):
    passed: bool = True
    h_score: float = 0.0
    claims_analyzed: int = 1

    @property
    def status(self) -> str:
        return "PASSED" if self.passed else "REVIEW"


class ClaimCorrectionInfo(BaseModel):
    original_claim: str
    corrected_claim: str
    reason: str
    method: str = "evidence_grounded"


class ClosedLoopRepairResult(BaseModel):
    final_text: str
    performed: bool = False
    reason: str = "NO_CORRECTION_NEEDED"
    claims_corrected: List[ClaimCorrectionInfo] = Field(default_factory=list)
    original_to_corrected: List[Dict[str, str]] = Field(default_factory=list)
    reverification: Optional[ReverificationInfo] = None
    state: str = CorrectionState.ORIGINAL_VERIFIED.value


class HallucinationCorrectionEngine:
    """Orchestrates evidence-guided candidate generation and independent re-verification."""

    def __init__(self, pipeline: Optional[Any] = None) -> None:
        self.pipeline = pipeline

    @staticmethod
    def _generate_correction_id() -> str:
        return f"CORR_{uuid.uuid4().hex[:12].upper()}"

    def generate_candidate(
        self,
        query: str,
        original_response: str,
        retrieved_evidence: Optional[List[Dict[str, Any]]] = None,
        sentence_scores: Optional[List[Dict[str, Any]]] = None,
        overall_h_score: float = 0.0,
    ) -> Dict[str, Any]:
        """Generate a factual or symbolic correction candidate."""
        flagged_count = sum(1 for s in (sentence_scores or []) if s.get("score", 0.0) >= 0.35)

        # Rule: If original answer is verified, preserve it and do not correct
        if overall_h_score <= 0.35 and flagged_count == 0:
            return {
                "status": "not_needed",
                "state": CorrectionState.ORIGINAL_VERIFIED.value,
                "original_text": original_response,
                "corrected_text": original_response,
                "method": "none",
                "reason": "Original response is verified by reference evidence. No correction required.",
                "supporting_evidence": [],
                "confidence": 1.0,
            }

        # -------------------------------------------------------------
        # TIER 1: Symbolic Math / Unit / Temporal Verifier Correction
        # -------------------------------------------------------------
        # 1A. Arithmetic
        arith_res = evaluate_arithmetic_claim(original_response)
        if not arith_res and query:
            arith_res = evaluate_arithmetic_claim(f"{query} = {original_response}")

        if arith_res and arith_res.get("verified"):
            if not arith_res.get("is_consistent"):
                comp_val = arith_res.get("computed_value")
                if isinstance(comp_val, float) and comp_val.is_integer():
                    comp_val_str = str(int(comp_val))
                else:
                    comp_val_str = str(comp_val)

                if "=" in original_response:
                    parts = original_response.split("=")
                    lhs = parts[0].strip()
                    corrected_text = f"{lhs} = {comp_val_str}"
                else:
                    corrected_text = f"{query.strip()} is {comp_val_str}." if query else f"The correct calculated value is {comp_val_str}."

                return {
                    "status": "candidate_generated",
                    "state": CorrectionState.CORRECTION_GENERATED.value,
                    "original_text": original_response,
                    "corrected_text": corrected_text,
                    "method": "symbolic_arithmetic",
                    "reason": f"Mathematically corrected using AST evaluator: {arith_res.get('explanation')}",
                    "supporting_evidence": [
                        {
                            "source": "Symbolic Arithmetic Engine",
                            "snippet": f"Evaluated expression yielded verified result: {comp_val_str}",
                            "score": 1.0,
                        }
                    ],
                    "confidence": 1.0,
                }

        # 1B. Unit Conversion Statement
        unit_res = evaluate_unit_claim(original_response)
        if unit_res and unit_res.get("verified") and not unit_res.get("is_consistent"):
            claimed_v = unit_res.get("claimed_val")
            val_from = unit_res.get("val_from")
            unit_from = unit_res.get("unit_from")
            unit_to = unit_res.get("unit_to")
            # Calculate correct target value in unit_to across all supported dimensions
            dim_from, si_val = to_si_quantity(val_from, unit_from)
            dim_to, unit_to_si = to_si_quantity(1.0, unit_to)
            expected_target = None
            if si_val is not None:
                ut_low = unit_to.lower().strip()
                if ut_low in ("celsius", "degrees celsius", "degree celsius", "°c", "deg c"):
                    expected_target = si_val - 273.15
                elif ut_low in ("fahrenheit", "degrees fahrenheit", "degree fahrenheit", "°f", "deg f"):
                    expected_target = (si_val - 273.15) * 1.8 + 32.0
                elif ut_low in ("kelvin", "k"):
                    expected_target = si_val
                elif dim_from == dim_to and unit_to_si and unit_to_si > 0:
                    expected_target = si_val / unit_to_si

            if expected_target is not None:
                exp_val_rounded = round(expected_target, 4)
                exp_str = str(int(round(exp_val_rounded))) if abs(exp_val_rounded - round(exp_val_rounded)) < 1e-6 else f"{exp_val_rounded:g}"
                # Adjust simple plural unit noun when target value equals 1 (e.g. "1 meters" -> "1 meter")
                target_unit_display = unit_to
                if exp_str == "1" and unit_to.lower() in ("meters", "metres", "kilometers", "kilometres", "centimeters", "centimetres", "millimeters", "millimetres", "miles", "seconds", "minutes", "hours", "days", "years", "grams", "kilograms", "milligrams", "pounds"):
                    target_unit_display = unit_to[:-1]
                # Replace only the RHS claimed value+unit after =/equals/is (preserves LHS values like "1 hour")
                rhs_pat = re.compile(
                    rf"(?i)(=\s*|equals\s+|is\s+equal\s+to\s+|is\s+)(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*{re.escape(unit_to)}\b"
                )
                if rhs_pat.search(original_response):
                    corrected_text = rhs_pat.sub(lambda m: f"{m.group(1)}{exp_str} {target_unit_display}", original_response, count=1)
                else:
                    claimed_tok = str(int(claimed_v)) if float(claimed_v).is_integer() else str(claimed_v)
                    corrected_text = re.sub(rf"\b{re.escape(claimed_tok)}\b", exp_str, original_response, count=1)
                if corrected_text != original_response:
                    return {
                        "status": "candidate_generated",
                        "state": CorrectionState.CORRECTION_GENERATED.value,
                        "original_text": original_response,
                        "corrected_text": corrected_text,
                        "method": "symbolic_unit",
                        "reason": f"Unit conversion statement corrected: {unit_res.get('explanation')}",
                        "supporting_evidence": [
                            {
                                "source": "Unit Conversion Engine",
                                "snippet": f"Expected {exp_str} {target_unit_display}",
                                "score": 1.0,
                            }
                        ],
                        "confidence": 1.0,
                    }

        # 1C. Explicit Unit and Quantity Verification against Evidence
        num_unit_pattern = re.compile(
            rf"\b(\d{{1,3}}(?:,\d{{3}})+|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*({RECOGNIZED_UNITS_REGEX})\b",
            re.IGNORECASE,
        )

        for ev in (retrieved_evidence or []):
            snip = ev.get("snippet", "") if isinstance(ev, dict) else getattr(ev, "snippet", "")
            if not snip:
                continue

            for match in num_unit_pattern.finditer(original_response):
                num_str = match.group(1)
                unit_str = match.group(2).strip()
                val_orig = float(num_str.replace(",", ""))

                # Search snippet for numerical quantities with recognized units
                for ev_match in num_unit_pattern.finditer(snip):
                    ev_num_str = ev_match.group(1)
                    ev_unit_str = ev_match.group(2).strip()
                    val_ev = float(ev_num_str.replace(",", ""))
                    dim_orig, _ = to_si_quantity(val_orig, unit_str)
                    dim_ev, _ = to_si_quantity(val_ev, ev_unit_str)
                    if not dim_orig or not dim_ev or dim_orig != dim_ev:
                        continue

                    # Check scientific equivalence before modifying
                    if are_quantities_equivalent(val_orig, unit_str, val_ev, ev_unit_str):
                        # Quantities are scientifically equivalent! No correction needed.
                        return {
                            "status": "not_needed",
                            "state": CorrectionState.ORIGINAL_VERIFIED.value,
                            "original_text": original_response,
                            "corrected_text": original_response,
                            "method": "none",
                            "reason": f"Original quantity {num_str} {unit_str} is scientifically equivalent to reference {ev_num_str} {ev_unit_str}.",
                            "supporting_evidence": [{"source": "Unit Equivalence Verifier", "snippet": snip, "score": 1.0}],
                            "confidence": 1.0,
                        }

                    # If not equivalent, and discussing same context (e.g. speed of light)
                    # replace the incorrect value/unit with verified reference value
                    if abs(val_orig - val_ev) > 1e-4 or unit_str.lower() != ev_unit_str.lower():
                        corrected_text = (
                            original_response[:match.start()]
                            + f"{ev_num_str} {ev_unit_str}"
                            + original_response[match.end():]
                        )
                        return {
                            "status": "candidate_generated",
                            "state": CorrectionState.CORRECTION_GENERATED.value,
                            "original_text": original_response,
                            "corrected_text": corrected_text,
                            "method": "unit_correction",
                            "reason": f"Corrected quantity from {num_str} {unit_str} to verified reference {ev_num_str} {ev_unit_str}.",
                            "supporting_evidence": [{"source": "Verified Reference Grounding", "snippet": snip, "score": 0.95}],
                            "confidence": 0.95,
                        }

        # -------------------------------------------------------------
        # TIER 2: Evidence-Directed Factual Correction
        # -------------------------------------------------------------
        evidence_list = retrieved_evidence or []
        subject_text = f"{query or ''} {original_response}".lower()
        substantive_keywords = [
            w for w in re.findall(r"\b[a-zA-Z]{4,}\b", subject_text)
            if w not in {"what", "when", "where", "which", "about", "tell", "this", "that", "with", "from", "were", "been", "have", "will", "would", "could", "should"}
        ]

        valid_evidence_passages: List[str] = []
        for ev in evidence_list:
            if isinstance(ev, str):
                snippet = ev.strip()
                score = 0.8
            elif isinstance(ev, dict):
                snippet = ev.get("snippet", "").strip()
                raw_score = ev.get("score", 0.8)
                try:
                    score = float(raw_score)
                except (TypeError, ValueError):
                    score = 0.8
            else:
                snippet = getattr(ev, "snippet", "").strip()
                raw_score = getattr(ev, "score", 0.8)
                try:
                    score = float(raw_score)
                except (TypeError, ValueError):
                    score = 0.8
            if snippet and score >= 0.40:
                snippet_lower = snippet.lower()
                if any(kw in snippet_lower for kw in substantive_keywords):
                    valid_evidence_passages.append(snippet)

        # Factual pattern 0: Chemical formula claims (deterministic evidence-grounded repair)
        from app.core.engine.pillar1_retrieval import extract_chemical_formula
        orig_chem = extract_chemical_formula(original_response)
        if orig_chem:
            chem_subj, wrong_formula = orig_chem
            for passage in valid_evidence_passages:
                ev_chem = extract_chemical_formula(passage)
                if ev_chem and ev_chem[0] == chem_subj and ev_chem[1] != wrong_formula:
                    # Recover original-case formula token from evidence passage (e.g. H2O)
                    m_case = re.search(rf"\b{re.escape(ev_chem[1])}\b", passage, re.IGNORECASE)
                    true_formula_str = m_case.group(0) if m_case else ev_chem[1]
                    corrected_text = re.sub(
                        rf"\b{re.escape(wrong_formula)}\b",
                        true_formula_str,
                        original_response,
                        count=1,
                        flags=re.IGNORECASE,
                    )
                    if corrected_text != original_response:
                        return {
                            "status": "candidate_generated",
                            "state": CorrectionState.CORRECTION_GENERATED.value,
                            "original_text": original_response,
                            "corrected_text": corrected_text,
                            "method": "evidence_grounded",
                            "reason": f"Chemical formula corrected using verified reference evidence: '{passage[:120]}...'",
                            "supporting_evidence": [
                                {
                                    "source": "Encyclopedic Reference Evidence",
                                    "snippet": passage,
                                    "score": 0.95,
                                }
                            ],
                            "confidence": 0.95,
                        }

        # Factual pattern 1: Capital city questions / claims
        q_lower = query.lower() if query else ""
        resp_lower = original_response.lower()
        if "capital" in q_lower or "capital" in resp_lower:
            from app.core.engine.pillar1_retrieval import extract_capital_relation, is_valid_geopolitical_entity

            # Extract the original claim's subject city and target entity
            orig_cap_rel = extract_capital_relation(original_response)
            if not orig_cap_rel and query:
                orig_cap_rel = extract_capital_relation(query)

            claimed_city = orig_cap_rel[0] if orig_cap_rel else None
            target_entity_to_match = orig_cap_rel[1] if orig_cap_rel else None

            # Fallback for questions without explicit relational syntax: extract target entity from keywords
            if not target_entity_to_match:
                for kw in substantive_keywords:
                    if is_valid_geopolitical_entity(kw) and kw.lower() not in {"capital", "what", "which", "name", "tell", "state", "city", "country"}:
                        target_entity_to_match = kw.lower()
                        break

            for passage in valid_evidence_passages:
                cap_rel = extract_capital_relation(passage)
                if cap_rel:
                    correct_capital, target_entity = cap_rel

                    # Strictly validate that the evidence identifies the same target entity as the original claim
                    if target_entity_to_match and target_entity.lower() != target_entity_to_match.lower():
                        continue

                    # Reject generic or ambiguous entities
                    if not is_valid_geopolitical_entity(target_entity) or not is_valid_geopolitical_entity(correct_capital):
                        continue

                    # Reject if the evidence asserts the exact same city that was claimed as false
                    if claimed_city and correct_capital.lower() == claimed_city.lower():
                        continue

                    correct_capital_str = correct_capital.title()
                    target_entity_str = (target_entity_to_match or target_entity).title()

                    # Preserve unrelated factual assertions in multi-claim responses
                    if claimed_city and re.search(rf"\b{re.escape(claimed_city)}\b", original_response, re.IGNORECASE):
                        corrected_text = re.sub(
                            rf"\b{re.escape(claimed_city)}\b",
                            correct_capital_str,
                            original_response,
                            count=1,
                            flags=re.IGNORECASE,
                        )
                    else:
                        corrected_text = f"{correct_capital_str} is the capital of {target_entity_str}."

                    return {
                        "status": "candidate_generated",
                        "state": CorrectionState.CORRECTION_GENERATED.value,
                        "original_text": original_response,
                        "corrected_text": corrected_text,
                        "method": "evidence_grounded",
                        "reason": f"Factual correction derived from verified reference evidence: '{passage[:120]}...'",
                        "supporting_evidence": [
                            {
                                "source": "Encyclopedic Reference Evidence",
                                "snippet": passage,
                                "score": 0.95,
                            }
                        ],
                        "confidence": 0.95,
                    }

        # Factual pattern 2: Discrete-quantity / count claims (evidence-grounded repair)
        # Reuses the same safety guards as Pillar 1 deterministic_quantity_spec_rule
        # (excludes unit nouns, decimals/negatives, "pairs of", and directional sub-part modifiers).
        _NUM_WORD_MAP = {
            "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
            "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
            "twin": 2, "triple": 3, "quad": 4,
        }
        _UNIT_STOP_NOUNS = {
            "main", "other", "more", "different", "various", "total", "year", "month", "day",
            "has", "had", "have", "was", "were", "is", "are",
            "degree", "celsius", "fahrenheit", "kelvin",
            "meter", "metre", "kilometer", "kilometre", "centimeter", "centimetre",
            "millimeter", "millimetre", "mile", "foot", "feet", "inch", "yard",
            "gram", "kilogram", "milligram", "pound", "ounce", "ton", "tonne",
            "second", "minute", "hour", "week", "percent",
            "liter", "litre", "milliliter", "millilitre",
            "joule", "watt", "pascal", "kilopascal", "volt", "ampere", "newton",
        }
        _SUBPART_MODIFIERS = {
            "upper", "lower", "left", "right", "anterior", "posterior",
            "inner", "outer", "first", "second", "front", "back", "side",
            "sex", "homologous", "autosomal", "diploid", "haploid",
            "single", "extra", "missing", "additional", "individual",
            "separate", "copy", "copies", "set", "sets", "pair", "pairs",
            "daughter", "sister", "maternal", "paternal", "complete", "half",
        }
        _INTERVENING_SKIP = {
            "of", "and", "or", "nor", "each", "every", "per",
            "in", "for", "to", "from", "with", "by", "between", "among",
            "than", "that", "which", "who", "as", "at", "on", "into",
            "is", "are", "was", "were", "be", "been", "being", "has", "have", "had",
        }
        _NUM_TOK = r"(?:one|two|three|four|five|six|seven|eight|nine|ten|twin|triple|quad|\d+)"
        _TOTAL_CUES = re.compile(
            r"\b(?:full\s+complement\s+of|total\s+of|total\s+number|normally\s+(?:have|has|carry|contain)|consists?\s+of|composed\s+of|made\s+(?:up\s+)?of|divided\s+into|organized\s+into|contains?|includes?|comprising|have|has|had|with|fields?|carries|carry|features?|possess(?:es)?|typically|usually)\b",
            re.IGNORECASE,
        )
        _CONTRASTIVE_TYPICAL_RE = re.compile(
            rf"\binstead\s+of\s+(?:the\s+)?(?:typical|usual|normal)(?:\s+(?:complement|count|number)\s+of)?\s+({_NUM_TOK})\b",
            re.IGNORECASE,
        )
        _EXCEPTION_MARKERS = re.compile(
            r"\b(?:syndrome|disorder|disease|mutation|mutant|abnormal|aneuploid\w*|trisomy|monosomy|may\s+be\s+missing|instead\s+of|except|rarely|for\s+example)\b",
            re.IGNORECASE,
        )
        claim_has_exception = bool(_EXCEPTION_MARKERS.search(original_response))
        # Rank evidence passages so deterministic rule hits and highest claim-keyword coverage come first
        ranked_ev_dicts: List[Dict[str, Any]] = []
        for ev in evidence_list:
            if isinstance(ev, str):
                ev_d = {"snippet": ev.strip(), "score": 0.8}
            elif isinstance(ev, dict):
                ev_d = ev
            else:
                ev_d = {
                    "snippet": getattr(ev, "snippet", ""),
                    "score": getattr(ev, "score", getattr(ev, "similarity_score", 0.8)),
                    "title": getattr(ev, "title", "") or getattr(ev, "source_name", ""),
                    "source": getattr(ev, "source", "") or getattr(ev, "source_name", ""),
                    "evaluation_source": getattr(ev, "evaluation_source", ""),
                    "contradiction_prob": getattr(ev, "contradiction_prob", 0.0),
                    "relevance_score": getattr(ev, "relevance_score", 0.0),
                }
            snip_t = str(ev_d.get("snippet", "")).strip()
            if not snip_t:
                continue
            try:
                sc = float(ev_d.get("score", 0.8))
            except (TypeError, ValueError):
                sc = 0.8
            snip_low = snip_t.lower()
            kw_hits = sum(1 for kw in set(substantive_keywords) if kw in snip_low)
            if sc < 0.40 or kw_hits == 0:
                continue
            ranked_ev_dicts.append({**ev_d, "_kw_hits": kw_hits, "_score_num": sc})

        ranked_ev_dicts.sort(
            key=lambda d: (
                1 if str(d.get("evaluation_source", "")) in ("deterministic_quantity_spec_rule", "deterministic_aircraft_spec_rule") else 0,
                1 if float(d.get("contradiction_prob") or 0.0) >= 0.80 else 0,
                int(d.get("_kw_hits", 0)),
                float(d.get("relevance_score") or 0.0),
                float(d.get("_score_num", 0.0)),
            ),
            reverse=True,
        )

        for cm in re.finditer(rf"\b({_NUM_TOK})\s+([a-zA-Z]{{3,}})\b", original_response, re.IGNORECASE):
            prefix = original_response[max(0, cm.start() - 8):cm.start()].lower()
            if prefix.endswith((".", "-", "−")) or re.search(r"\bminus\s+$", prefix):
                continue
            c_raw_num = cm.group(1).lower()
            c_noun = cm.group(2).lower().rstrip("s")
            if c_noun in _UNIT_STOP_NOUNS:
                continue
            c_val = _NUM_WORD_MAP.get(c_raw_num, int(c_raw_num) if c_raw_num.isdigit() else None)
            if c_val is None:
                continue

            context_kws = {kw for kw in substantive_keywords if kw != c_noun and kw != f"{c_noun}s"}
            # First check explicit contrastive corrections (e.g. "48 chromosomes instead of the typical 46")
            for ev_d in ranked_ev_dicts:
                passage = str(ev_d.get("snippet", "")).strip()
                if re.search(rf"\b{re.escape(str(c_val))}\s+(?:[a-zA-Z0-9&−-]+\s+){{0,2}}{re.escape(c_noun)}s?\b", passage, re.IGNORECASE):
                    cm_typ = _CONTRASTIVE_TYPICAL_RE.search(passage)
                    if cm_typ:
                        t_raw = cm_typ.group(1).lower()
                        t_val = _NUM_WORD_MAP.get(t_raw, int(t_raw) if t_raw.isdigit() else None)
                        if t_val is not None and t_val != c_val:
                            source_label = str(ev_d.get("title") or ev_d.get("source") or ev_d.get("source_name") or "Encyclopedic Reference Evidence")
                            corrected_text = (
                                original_response[:cm.start(1)]
                                + str(t_val)
                                + original_response[cm.end(1):]
                            )
                            if corrected_text != original_response:
                                return {
                                    "status": "candidate_generated",
                                    "state": CorrectionState.CORRECTION_GENERATED.value,
                                    "original_text": original_response,
                                    "corrected_text": corrected_text,
                                    "method": "evidence_grounded",
                                    "reason": f"Corrected discrete count from {c_val} to typical {t_val} {c_noun}s using verified reference evidence: '{passage[:120]}...'",
                                    "supporting_evidence": [{"source": source_label, "snippet": passage, "score": 0.95}],
                                    "confidence": 0.95,
                                }

            for ev_d in ranked_ev_dicts:
                passage = str(ev_d.get("snippet", "")).strip()
                # Gather unambiguous whole-count matches per sentence in this passage
                candidates: List[tuple] = []
                for sent in re.split(r"(?<=[.!?])\s+|\n+", passage):
                    if not sent.strip():
                        continue
                    if not claim_has_exception and _EXCEPTION_MARKERS.search(sent):
                        continue
                    sent_low = sent.lower()
                    sent_overlap = sum(1 for kw in context_kws if kw in sent_low)
                    for sm in re.finditer(
                        rf"\b({_NUM_TOK})(?:\s+[a-zA-Z0-9&−-]+){{0,3}}\s+{re.escape(c_noun)}s?\b",
                        sent,
                        re.IGNORECASE,
                    ):
                        s_prefix = sent[max(0, sm.start() - 8):sm.start()].lower()
                        if s_prefix.endswith((".", "-", "−")) or re.search(r"\bminus\s+$", s_prefix):
                            continue
                        matched_span = sm.group(0)
                        if re.search(r"\bpairs?\s+of\b", matched_span, re.IGNORECASE):
                            continue
                        inter_tokens = [t.lower() for t in re.findall(r"[a-zA-Z]+", matched_span[len(sm.group(1)):])[:-1]]
                        if any(len(t) == 1 or t in _INTERVENING_SKIP or t in _SUBPART_MODIFIERS for t in inter_tokens):
                            continue
                        s_raw_num = sm.group(1).lower()
                        s_val = _NUM_WORD_MAP.get(s_raw_num, int(s_raw_num) if s_raw_num.isdigit() else None)
                        if s_val is None or s_val == c_val:
                            continue
                        local_before = re.split(r"[:;]", sent[max(0, sm.start() - 72):sm.start()])[-1]
                        has_total_cue = bool(_TOTAL_CUES.search(local_before))
                        is_det_source = str(ev_d.get("evaluation_source", "")) in ("deterministic_quantity_spec_rule", "deterministic_aircraft_spec_rule")
                        # Require a count/possession/total cue before the number (or a deterministic spec rule hit)
                        # so incidental clauses like "in humans two chromosomes fused" are never misread as totals.
                        if not has_total_cue and not is_det_source:
                            continue
                        is_direct = len(inter_tokens) == 0
                        candidates.append((s_val, is_direct, sent_overlap, has_total_cue))

                if not candidates:
                    continue
                direct = [c for c in candidates if c[1]]
                pool = direct if direct else candidates
                unique_vals = {c[0] for c in pool}
                if len(unique_vals) > 1:
                    max_ov = max(c[2] for c in pool)
                    if max_ov >= 1:
                        top_ov_vals = {c[0] for c in pool if c[2] == max_ov}
                        if len(top_ov_vals) == 1:
                            unique_vals = top_ov_vals
                if len(unique_vals) > 1:
                    cue_vals = {c[0] for c in pool if c[3]}
                    if len(cue_vals) == 1:
                        unique_vals = cue_vals

                if len(unique_vals) == 1:
                    true_val = next(iter(unique_vals))
                    source_label = str(ev_d.get("title") or ev_d.get("source") or ev_d.get("source_name") or "Encyclopedic Reference Evidence")
                    corrected_text = (
                        original_response[:cm.start(1)]
                        + str(true_val)
                        + original_response[cm.end(1):]
                    )
                    if corrected_text != original_response:
                        return {
                            "status": "candidate_generated",
                            "state": CorrectionState.CORRECTION_GENERATED.value,
                            "original_text": original_response,
                            "corrected_text": corrected_text,
                            "method": "evidence_grounded",
                            "reason": f"Corrected discrete count from {c_val} to {true_val} {c_noun}s using verified reference evidence: '{passage[:120]}...'",
                            "supporting_evidence": [
                                {
                                    "source": source_label,
                                    "snippet": passage,
                                    "score": 0.95,
                                }
                            ],
                            "confidence": 0.95,
                        }

        # Tier 2A: LLM-powered factual correction using verified ground truth
        if valid_evidence_passages:
            from app.core.engine.pillar1_retrieval import select_relevant_premise_sentences

            ranked_for_llm: List[tuple] = []
            for ev in evidence_list:
                if isinstance(ev, str):
                    snip_l, sc_l, src_l = ev.strip(), 0.8, "Verified Reference Grounding"
                elif isinstance(ev, dict):
                    snip_l = str(ev.get("snippet", "")).strip()
                    try:
                        sc_l = float(ev.get("score", 0.8))
                    except (TypeError, ValueError):
                        sc_l = 0.8
                    src_l = str(ev.get("title") or ev.get("source") or "Verified Reference Grounding")
                else:
                    snip_l = str(getattr(ev, "snippet", "")).strip()
                    try:
                        sc_l = float(getattr(ev, "score", getattr(ev, "similarity_score", 0.8)))
                    except (TypeError, ValueError):
                        sc_l = 0.8
                    src_l = str(getattr(ev, "title", "") or getattr(ev, "source_name", "") or "Verified Reference Grounding")
                if snip_l and sc_l >= 0.40:
                    kw_hits = sum(1 for kw in set(substantive_keywords) if kw in snip_l.lower())
                    if kw_hits > 0:
                        focused = select_relevant_premise_sentences(original_response, snip_l, top_k=4)[:1200]
                        ranked_for_llm.append((kw_hits, sc_l, src_l, snip_l, focused))
            ranked_for_llm.sort(key=lambda t: (t[0], t[1]), reverse=True)
            evidence_context = "\n".join([f"- {t[4]}" for t in ranked_for_llm[:3] if t[4]])
            try:
                from app.core.config import settings
                import google.generativeai as genai

                if getattr(settings, "GEMINI_API_KEY", None):
                    genai.configure(api_key=settings.GEMINI_API_KEY)
                    model_name = getattr(settings, "DEFAULT_LLM_MODEL", "gemini-3.8-flash")
                    model = genai.GenerativeModel(model_name)
                    user_q_part = f'User Question / Context: "{query}"\n' if query else ''
                    ev_part = f'Verified Reference Evidence:\n{evidence_context}\n\n' if evidence_context else ''
                    correction_prompt = (
                        "You are the HalluciSense closed-loop factual correction engine.\n"
                        "A statement generated by an AI model has been flagged as containing a factual error or hallucination.\n\n"
                        f"Original Statement: \"{original_response}\"\n"
                        f"{user_q_part}"
                        f"{ev_part}"
                        "Task: Output a concise, factually accurate correction of the statement grounded in factual truth.\n"
                        "Guidelines:\n"
                        "- Correct the specific factual mistake, wrong number, wrong date, or false attribution directly.\n"
                        "- Preserve the sentence structure and tone of the original statement.\n"
                        "- Output ONLY the single corrected factual sentence.\n"
                        "- Do NOT include conversational framing, markdown headers, quotes, or preambles like 'Correction:'."
                    )
                    resp = model.generate_content(correction_prompt, request_options={"timeout": 12.0})
                    if resp and resp.text and resp.text.strip():
                        cand_text = resp.text.strip().strip('"*`')
                        if cand_text and cand_text.lower() != original_response.lower() and len(cand_text) > 10:
                            top_src = ranked_for_llm[0][2] if ranked_for_llm else "Verified Reference Grounding"
                            top_snip = ranked_for_llm[0][3] if ranked_for_llm else valid_evidence_passages[0]
                            return {
                                "status": "candidate_generated",
                                "state": CorrectionState.CORRECTION_GENERATED.value,
                                "original_text": original_response,
                                "corrected_text": cand_text,
                                "method": "evidence_grounded",
                                "reason": "Factual correction generated and grounded in verified reference facts.",
                                "supporting_evidence": [
                                    {
                                        "source": top_src,
                                        "snippet": top_snip,
                                        "score": 0.95,
                                    }
                                ],
                                "confidence": 0.95,
                            }
            except Exception as exc:
                import structlog
                logger = structlog.get_logger(__name__)
                logger.warning("gemini_factual_correction_failed", error=str(exc))

        # -------------------------------------------------------------
        # TIER 3: Ambiguous / Insufficient Evidence -> Abstain
        # Note: Generic Wikipedia definition extraction has been REMOVED.
        # A Wikipedia definition must not replace the original claim unless it repairs it.
        # -------------------------------------------------------------
        return {
            "status": "abstained",
            "state": CorrectionState.INSUFFICIENT_EVIDENCE.value,
            "original_text": original_response,
            "corrected_text": None,
            "method": "abstained",
            "reason": "HalluciSense detected an unsupported or contradicted claim but safely abstained from generating a correction due to insufficient reference evidence. Original answer is preserved.",
            "missing_evidence_explanation": "No verified passage provided sufficient factual grounding to safely rewrite this claim.",
            "supporting_evidence": [],
            "confidence": 0.0,
        }

    def generate_explanation(
        self,
        query: str,
        original_response: str,
        overall_h_score: float,
        retrieved_evidence: Optional[List[Dict[str, Any]]] = None,
        sentence_scores: Optional[List[Dict[str, Any]]] = None,
        p1_score: Optional[float] = None,
        p2_score: Optional[float] = None,
        p3_score: Optional[float] = None,
        p2_details: Optional[Dict[str, Any]] = None,
        p3_details: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Generate structured 9-point explainable AI diagnosis for DETECT -> EXPLAIN stage."""
        fe_val = p1_score if p1_score is not None else overall_h_score

        if fe_val >= 0.70:
            classification = "FACTUAL_CONTRADICTION"
        elif fe_val >= 0.50 or not retrieved_evidence:
            classification = "INSUFFICIENT_EVIDENCE"
        elif overall_h_score <= 0.35:
            classification = "VERIFIED"
        else:
            classification = "NEEDS_VERIFICATION"

        supporting = []
        contradicting = []
        for ev in (retrieved_evidence or []):
            snip = ev.get("snippet", "") if isinstance(ev, dict) else getattr(ev, "snippet", "")
            raw_sc = ev.get("score", 0.8) if isinstance(ev, dict) else getattr(ev, "score", 0.8)
            try:
                sc = float(raw_sc) if raw_sc is not None else 0.8
            except (TypeError, ValueError):
                sc = 0.8
            raw_cp = ev.get("contradiction_prob", 0.0) if isinstance(ev, dict) else getattr(ev, "contradiction_prob", 0.0)
            try:
                c_p = float(raw_cp) if raw_cp is not None else 0.0
            except (TypeError, ValueError):
                c_p = 0.0
            if c_p >= 0.40 or (fe_val >= 0.70 and sc >= 0.50):
                contradicting.append(ev)
            elif sc >= 0.40:
                supporting.append(ev)

        if classification == "FACTUAL_CONTRADICTION":
            det_reason = f"Pillar 1 detected factual error or contradiction (FE={fe_val:.2f}) against reference corpus."
        elif classification == "VERIFIED":
            det_reason = f"Original response is factually supported by reference evidence (H={overall_h_score:.2f})."
        elif classification == "INSUFFICIENT_EVIDENCE":
            det_reason = "Reference evidence was insufficient to verify or refute this statement."
        else:
            det_reason = f"Response exhibits elevated uncertainty or partial evidence conflict (H={overall_h_score:.2f})."

        return {
            "original_claim": original_response,
            "claim_classification": classification,
            "supporting_evidence": supporting[:3],
            "contradicting_evidence": contradicting[:3],
            "p1_score": round(fe_val, 4),
            "p2_score_and_provenance": p2_details or {"confidence_gap": p2_score, "status": "UNAVAILABLE" if p2_score is None else "EXECUTED"},
            "p3_score_and_generation_comparisons": p3_details or {"consistency_failure": p3_score, "status": "UNAVAILABLE" if p3_score is None else "EXECUTED"},
            "detection_reason": det_reason,
            "confidence_and_limitations": (
                "Pillar 1 assesses factual entailment against retrieved reference documents. "
                "Pillar 2 reflects token-level generation predictability, not objective factual truth. "
                "Pillar 3 assesses sampling consistency across independent generations. "
                "Abstention safeguards are active when reference passages are inconclusive."
            ),
        }

    async def correct_and_reverify(
        self,
        query: str,
        original_response: str,
        original_trace_id: Optional[str],
        analyze_func: Callable[..., Any],
        retrieved_evidence: Optional[List[Dict[str, Any]]] = None,
        sentence_scores: Optional[List[Dict[str, Any]]] = None,
        overall_h_score: float = 0.0,
        model_name: str = "default",
        p1_score: Optional[float] = None,
        p2_score: Optional[float] = None,
        p3_score: Optional[float] = None,
        p2_details: Optional[Dict[str, Any]] = None,
        p3_details: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Generate candidate and run independent re-verification with explicit state machine transitions:
        DETECTED -> EXPLAINED -> CORRECTION_GENERATED -> REVERIFYING -> CORRECTION_ACCEPTED / REJECTED / ABSTAINED
        """
        corr_id = f"CORR_{uuid.uuid4().hex[:12].upper()}"

        # Stage 2: EXPLAIN
        explanation = self.generate_explanation(
            query=query,
            original_response=original_response,
            overall_h_score=overall_h_score,
            retrieved_evidence=retrieved_evidence,
            sentence_scores=sentence_scores,
            p1_score=p1_score,
            p2_score=p2_score,
            p3_score=p3_score,
            p2_details=p2_details,
            p3_details=p3_details,
        )

        candidate = None
        if sentence_scores and len(sentence_scores) >= 2:
            flagged_sents = [s for s in sentence_scores if float(s.get("score", 0.0)) >= 0.35 and (s.get("text") or "").strip()]
            if flagged_sents:
                repaired_text = original_response
                repaired_methods: List[str] = []
                repaired_reasons: List[str] = []
                repaired_evidence: List[Dict[str, Any]] = []
                repaired_count = 0
                for s_info in flagged_sents:
                    s_text = (s_info.get("text") or "").strip()
                    s_score = float(s_info.get("score", 0.0))
                    s_cand = self.generate_candidate(
                        query="",
                        original_response=s_text,
                        retrieved_evidence=retrieved_evidence,
                        sentence_scores=[{"sentence_index": 0, "text": s_text, "score": s_score}],
                        overall_h_score=s_score,
                    )
                    if s_cand.get("status") == "candidate_generated" and s_cand.get("corrected_text"):
                        s_corr = s_cand["corrected_text"].strip()
                        if s_corr and s_corr != s_text and s_text in repaired_text:
                            repaired_text = repaired_text.replace(s_text, s_corr, 1)
                            repaired_count += 1
                            repaired_methods.append(str(s_cand.get("method", "evidence_grounded")))
                            repaired_reasons.append(str(s_cand.get("reason", "")))
                            repaired_evidence.extend(s_cand.get("supporting_evidence", []))
                if repaired_count > 0 and repaired_text != original_response:
                    candidate = {
                        "status": "candidate_generated",
                        "state": CorrectionState.CORRECTION_GENERATED.value,
                        "original_text": original_response,
                        "corrected_text": repaired_text,
                        "method": repaired_methods[0] if len(set(repaired_methods)) == 1 else "multi_sentence_repair",
                        "reason": f"Repaired {repaired_count}/{len(flagged_sents)} flagged sentence(s) while preserving verified sentences. " + " ".join(repaired_reasons[:2]),
                        "supporting_evidence": repaired_evidence[:4],
                        "confidence": 0.92,
                    }

        if candidate is None:
            candidate = self.generate_candidate(
                query=query,
                original_response=original_response,
                retrieved_evidence=retrieved_evidence,
                sentence_scores=sentence_scores,
                overall_h_score=overall_h_score,
            )

        cand_status = candidate.get("status")

        # 1. If original response is verified or not needed
        if cand_status == "not_needed":
            return {
                "correction_id": corr_id,
                "original_trace_id": original_trace_id,
                "reverification_trace_id": None,
                "status": "not_needed",
                "state": CorrectionState.NOT_REQUIRED.value,
                "method": "none",
                "original_text": original_response,
                "corrected_text": original_response,
                "reason": candidate.get("reason", "Original response is verified."),
                "missing_evidence_explanation": None,
                "supporting_evidence": candidate.get("supporting_evidence", []),
                "confidence": 1.0,
                "explanation": explanation,
                "reverification": None,
            }

        # 2. If evidence is insufficient -> Abstain (preserve original)
        if cand_status == "abstained" or not candidate.get("corrected_text"):
            return {
                "correction_id": corr_id,
                "original_trace_id": original_trace_id,
                "reverification_trace_id": None,
                "status": "abstained",
                "state": CorrectionState.ABSTAINED.value,
                "method": "abstained",
                "original_text": original_response,
                "corrected_text": None,
                "reason": candidate.get("reason", "Insufficient evidence to safely correct claim."),
                "missing_evidence_explanation": candidate.get("missing_evidence_explanation"),
                "supporting_evidence": candidate.get("supporting_evidence", []),
                "confidence": 0.0,
                "explanation": explanation,
                "reverification": None,
            }

        corrected_text = candidate.get("corrected_text")

        # 3. Candidate generated -> Transition to REVERIFYING
        try:
            reverify_analysis = await analyze_func(
                query=query,
                response=corrected_text,
                model_name=model_name,
            )

            rev_h_score = getattr(reverify_analysis, "overall_h_score", 0.0)
            rev_risk = getattr(reverify_analysis, "risk_level", "NEEDS_VERIFICATION")
            rev_trace_id = getattr(reverify_analysis, "trace_id", f"TRACE_REV_{uuid.uuid4().hex[:8].upper()}")
            rev_pillars = getattr(reverify_analysis, "pillar_scores", None)

            p1_fe = getattr(rev_pillars, "retrieval", None) or getattr(rev_pillars, "pillar1_factual_error", 0.0) or 0.0
            p2_cg = getattr(rev_pillars, "confidence", None) or getattr(rev_pillars, "pillar2_confidence_gap", 0.0) or 0.0
            p3_cf = getattr(rev_pillars, "consistency", None) or getattr(rev_pillars, "pillar3_consistency_failure", 0.0) or 0.0

            is_verified = (rev_h_score <= 0.35 and p1_fe <= 0.30) or rev_risk == "VERIFIED"

            final_state = CorrectionState.CORRECTION_ACCEPTED if is_verified else CorrectionState.CORRECTION_REJECTED
            final_status = "verified" if is_verified else "rejected"

            # Rule: If re-verification fails, preserve original response! Never display failed draft as accepted
            final_corrected_text = corrected_text if is_verified else original_response

            return {
                "correction_id": corr_id,
                "original_trace_id": original_trace_id,
                "reverification_trace_id": rev_trace_id,
                "status": final_status,
                "state": final_state.value,
                "method": candidate.get("method"),
                "original_text": original_response,
                "corrected_text": final_corrected_text,
                "reason": (
                    "Correction successfully verified."
                    if is_verified
                    else f"Candidate {corrected_text!r} failed independent re-verification (risk={rev_risk}, H={rev_h_score:.4f}, P1 FE={p1_fe:.4f}); original text preserved."
                ),
                "supporting_evidence": candidate.get("supporting_evidence", []),
                "confidence": candidate.get("confidence", 0.90) if is_verified else 0.0,
                "explanation": explanation,
                "reverification": {
                    "trace_id": rev_trace_id,
                    "status": "VERIFIED" if is_verified else "REJECTED",
                    "overall_h_score": round(rev_h_score, 4),
                    "risk_level": rev_risk,
                    "pillar_scores": {
                        "evidence_grounding": round(p1_fe, 4),
                        "confidence_gap": round(p2_cg, 4),
                        "consistency_failure": round(p3_cf, 4),
                    },
                },
            }

        except Exception as e:
            # Rule: Preserve original answer whenever correction / reverification fails
            return {
                "correction_id": corr_id,
                "original_trace_id": original_trace_id,
                "reverification_trace_id": None,
                "status": "failed",
                "state": CorrectionState.FAILED.value,
                "method": candidate.get("method"),
                "original_text": original_response,
                "corrected_text": original_response,
                "reason": f"Re-verification execution failed: {str(e)}. Original response preserved.",
                "supporting_evidence": candidate.get("supporting_evidence", []),
                "confidence": 0.0,
                "explanation": explanation,
                "reverification": None,
            }

    def execute_closed_loop_repair(
        self,
        user_query: str,
        initial_text: str,
        initial_verification: Any,
        max_attempts: int = 2,
    ) -> ClosedLoopRepairResult:
        """Synchronous chat-compatible closed-loop repair interface."""
        evidence_items = []
        if isinstance(initial_verification, dict):
            evidence_items = initial_verification.get("evidence") or initial_verification.get("evidence_items") or []
            h_score = float(initial_verification.get("overall_h_score") or initial_verification.get("factual_error_score") or initial_verification.get("hallucination_score") or 0.0)
        else:
            if hasattr(initial_verification, "evidence") and isinstance(getattr(initial_verification, "evidence"), list):
                evidence_items = initial_verification.evidence
            elif hasattr(initial_verification, "evidence_items") and isinstance(getattr(initial_verification, "evidence_items"), list):
                evidence_items = initial_verification.evidence_items
            elif hasattr(initial_verification, "pillar1_summary") and hasattr(getattr(initial_verification, "pillar1_summary"), "evidence"):
                evidence_items = initial_verification.pillar1_summary.evidence

            h_score = float(getattr(initial_verification, "overall_h_score", getattr(initial_verification, "factual_error_score", getattr(initial_verification, "hallucination_score", 0.0))))

        evidence_dicts = []
        for e in evidence_items:
            if isinstance(e, dict):
                snippet = e.get("snippet", "")
                raw_score = e.get("score", e.get("similarity_score", 0.8))
                title = e.get("title") or e.get("source_name") or e.get("source") or ""
                source = e.get("source") or e.get("source_name") or ""
                eval_src = e.get("evaluation_source", "")
                cont_p = e.get("contradiction_prob", 0.0)
                rel_sc = e.get("relevance_score", 0.0)
            else:
                snippet = getattr(e, "snippet", "")
                raw_score = getattr(e, "score", getattr(e, "similarity_score", 0.8))
                title = getattr(e, "title", "") or getattr(e, "source_name", "")
                source = getattr(e, "source", "") or getattr(e, "source_name", "")
                eval_src = getattr(e, "evaluation_source", "")
                cont_p = getattr(e, "contradiction_prob", 0.0)
                rel_sc = getattr(e, "relevance_score", 0.0)
            try:
                score = float(raw_score)
            except (TypeError, ValueError):
                score = 0.8
            evidence_dicts.append({
                "snippet": str(snippet),
                "score": score,
                "title": str(title),
                "source": str(source),
                "evaluation_source": str(eval_src or ""),
                "contradiction_prob": cont_p,
                "relevance_score": rel_sc,
            })

        # Rule: If original is verified, do not correct
        if h_score <= 0.35:
            return ClosedLoopRepairResult(
                final_text=initial_text,
                performed=False,
                reason="ORIGINAL_ANSWER_VERIFIED",
                state=CorrectionState.ORIGINAL_VERIFIED.value,
                reverification=ReverificationInfo(passed=True, h_score=h_score, claims_analyzed=1),
            )

        cand = self.generate_candidate(
            query=user_query,
            original_response=initial_text,
            retrieved_evidence=evidence_dicts,
            overall_h_score=h_score,
        )

        corr_text = cand.get("corrected_text")
        if not corr_text or cand.get("status") in ("abstained", "not_needed"):
            if h_score > 0.35:
                return ClosedLoopRepairResult(
                    final_text=f"{initial_text}\n\n[Note: System could not produce a sufficiently verified correction.]",
                    performed=True,
                    reason=cand.get("reason", "SAFE_ABSTENTION_INSUFFICIENT_EVIDENCE"),
                    state=CorrectionState.INSUFFICIENT_EVIDENCE.value,
                    reverification=ReverificationInfo(passed=False, h_score=h_score, claims_analyzed=1),
                )
            return ClosedLoopRepairResult(
                final_text=initial_text,
                performed=False,
                reason=cand.get("reason", "SAFE_ABSTENTION_INSUFFICIENT_EVIDENCE"),
                state=CorrectionState.ORIGINAL_VERIFIED.value,
                reverification=ReverificationInfo(passed=False, h_score=h_score, claims_analyzed=1),
            )

        # Re-verification gate
        rev_h = h_score
        passed = False
        if self.pipeline:
            try:
                if hasattr(self.pipeline, "analyze_response"):
                    rev_res = self.pipeline.analyze_response(
                        full_text=corr_text,
                        query=user_query,
                        evidence_items=evidence_items,
                    )
                elif hasattr(self.pipeline, "analyze"):
                    rev_res = self.pipeline.analyze(
                        response=corr_text,
                        query=user_query,
                        evidence_items=evidence_items,
                    )
                else:
                    rev_res = None

                if rev_res is not None:
                    rev_h = float(getattr(rev_res, "overall_h_score", getattr(rev_res, "hallucination_score", 0.0)))
                    req_ver = getattr(rev_res, "requires_verification", None)
                    if req_ver is not None:
                        passed = not req_ver
                    else:
                        passed = rev_h <= 0.35
            except Exception:
                passed = False

        # On rejection, preserve original response text with unverified note
        final_out = corr_text if passed else f"{initial_text}\n\n[Note: System could not produce a sufficiently verified correction.]"
        final_state = CorrectionState.CORRECTION_ACCEPTED if passed else CorrectionState.CORRECTION_REJECTED

        return ClosedLoopRepairResult(
            final_text=final_out,
            performed=True,
            reason=cand.get("reason", "EVIDENCE_GROUNDED_REPAIR") if passed else "REVERIFICATION_FAILED_PRESERVED_ORIGINAL",
            state=final_state.value,
            claims_corrected=[
                ClaimCorrectionInfo(
                    original_claim=initial_text,
                    corrected_claim=corr_text,
                    reason=cand.get("reason", ""),
                    method=cand.get("method", "evidence_grounded"),
                )
            ] if passed else [],
            original_to_corrected=[{"original": initial_text, "corrected": corr_text}] if passed else [],
            reverification=ReverificationInfo(passed=passed, h_score=rev_h, claims_analyzed=1),
        )


# Backward-compatible alias
CorrectionEngine = HallucinationCorrectionEngine
