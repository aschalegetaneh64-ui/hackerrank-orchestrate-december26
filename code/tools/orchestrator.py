"""Phase 4 Evidence-Grounded Decision Orchestrator.

Combines in a strict 10-step auditable pipeline:
1. Request parsing and objective resolution
2. Phase 1 / 1.1 temporal evidence retrieval (`EvidenceRetriever`)
3. Campaign brief passage extraction
4. Structured interpretation (deterministic parsers + optional verified `GeminiStructuredInterpreter`)
5. Phase 3 creative evidence lookup and compliance gate (`CreativeEvidenceGate`)
6. Secondary safety checks (dual safety metrics & worst-case pending cohort bounds)
7. Allocator input preparation (exclusions, per-ad outcome values, fixed bundle options)
8. Frozen Phase 2 deterministic allocation (`BudgetAllocator.allocate_case`)
9. Post-allocation testing allowance & validation verification (never bypassed)
10. Output assembly (`output_json.md` contract) and append-only trace recording

Strict Phase 4 architectural invariants:
- Phase 2 (`code/tools/allocator.py` and its dependencies) is FROZEN and never modified.
- LLM interpretations are NEVER trusted without deterministic verification and NEVER mutate
  allocator outputs after validation.
- If a constraint cannot be represented using the frozen Phase 2 interface (specifically, a
  mathematically proven worst-case bound passing on a SQLite `status="pending"` secondary
  cohort such as `case_642`), the orchestrator NEVER mutates `"pending"` to `"confirmed"` or
  bypasses Phase 2 validation; instead it explicitly reports `required_phase2_extension` and
  marks `decision_status = "unresolved_phase2_interface_extension_required"`.
- Peer ads and ineligible scopes can never receive funding.
- Creative evidence under `local_media_probe` is never misrepresented as semantic vision/OCR.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from code.config import AppConfig
from code.tools.allocator import (
    AllocationDecision,
    BudgetAllocator,
    _clean_usd,
    evaluate_test_budget_allowance,
)
from code.tools.creative_gate import CreativeEvidenceGate
from code.tools.db_tools import MarketingRequest, ReadOnlyDatabasePool, parse_media_paths
from code.tools.evidence_retriever import CaseEvidenceBundle, EvidenceRetriever
from code.tools.interpretation_schema import (
    SCHEMA_VERSION,
    build_deterministic_interpretation,
    extract_relevant_brief_passages,
    to_fixed_bundle_options,
    validate_interpretation_payload,
)
from code.tools.llm_interpreter import GeminiStructuredInterpreter, ModelInterpretationResult
from code.tools.metrics_engine import ComputedCaseMetrics, MetricsEngine
from code.tools.trace_logger import EvidenceTraceLogger


ORCHESTRATOR_VERSION = "phase4_decision_orchestrator_v1"

VALID_DECISION_STATUSES = {
    "resolved",
    "unresolved_creative_evidence",
    "unresolved_model_unavailable",
    "unresolved_invalid_model_output",
    "unresolved_phase2_interface_extension_required",
    "unresolved_testing_feasibility",
    "unresolved_multiple_blockers",
    "failed_validation",
}

_ECON_VALUE_WORDING_RE = re.compile(
    r"\b(contribution|contributes|per\s+qualifying|per\s+order|per\s+unit|per\s+outcome|"
    r"valued\s+at|worth|earns|pays|outcome\s+value|revenue|margin)\b",
    re.IGNORECASE,
)
_NON_OUTCOME_DOLLAR_RE = re.compile(
    r"(?:\$(\d+(?:\.\d{1,2})?)\s*(?:setup\s+fee|one[- ]time|per[- ]arm|of\s+media|"
    r"spend\s+cap|spend\s+limit|budget|cap|fee)|"
    r"\b(?:setup\s+fee|one[- ]time(?:\s+fee)?|spend\s+cap|spend\s+limit|budget|cap|fee|cost)\s+"
    r"(?:is|of|at|=|:)?\s*\$(\d+(?:\.\d{1,2})?))",
    re.IGNORECASE,
)
_FIXED_BUNDLE_AUTH_RE = re.compile(
    r"\b(fixed\s+booking|cannot\s+be\s+prorated|two[- ]market\s+bundle)\b",
    re.IGNORECASE,
)
_BUNDLE_CONFLICT_AUTH_RE = re.compile(
    r"\b(overlaps?\s+(?:both|with)|mutually\s+exclusive|cannot\s+be\s+combined|"
    r"buy\s+each\s+option\s+at\s+most\s+once)\b",
    re.IGNORECASE,
)
_PER_SCOPE_PCT_WORDING_RE = re.compile(
    r"\b(every\s+funded\s+market|per\s+funded\s+market|per\s+market|each\s+market|"
    r"each\s+funded\s+market|per\s+scope|each\s+scope)\b",
    re.IGNORECASE,
)
_CAP_CEILING_WORDING_RE = re.compile(
    r"\b(cap|limit|ceiling|max(?:imum)?|at\s+or\s+below|no\s+more\s+than)\b",
    re.IGNORECASE,
)
_ADJACENT_AD_DOLLAR_RE = re.compile(
    r"(?:(ad_\d+)\s*(?:is|at|=|:|earns|contributes|pays|worth)\s*\$([0-9]+(?:\.[0-9]+)?)|"
    r"\$([0-9]+(?:\.[0-9]+)?)\s*(?:per\s+[^.,;]{1,35})?\s+for\s+(ad_\d+))",
    re.IGNORECASE,
)


def _round2(val: float) -> float:
    r = round(float(val), 2)
    return 0.0 if abs(r) < 1e-9 else r


def _clause_mentions_outcome_dollar(clause: str, fval: float) -> bool:
    """Verify dollar figure appears in clause and is NOT attached to a non-outcome cost."""
    blocked_spans = [m.span() for m in _NON_OUTCOME_DOLLAR_RE.finditer(clause)]
    for m in re.finditer(r"\$(\d+(?:\.\d{1,2})?)\b", clause):
        try:
            parsed = float(m.group(1))
        except ValueError:
            continue
        if abs(parsed - fval) > 1e-6:
            continue
        if any(bs <= m.start() < be for bs, be in blocked_spans):
            continue
        return True
    return False


def _text_mentions_number(text: str, val: float) -> bool:
    if float(val).is_integer():
        iv = int(round(val))
        return bool(re.search(rf"(?<!\d){iv}(?:\.0+)?(?!\d)", text))
    return bool(re.search(rf"(?<!\d){re.escape(str(val))}(?!\d)", text))


def _format_ms_range(start_ms: int, end_ms: int) -> str:
    def _fmt_sec(ms: int) -> str:
        total_sec = ms / 1000.0
        mins = int(total_sec // 60)
        rem = total_sec - mins * 60
        if abs(rem - round(rem)) < 1e-6:
            return f"{mins:02d}:{int(round(rem)):02d}"
        return f"{mins:02d}:{rem:04.1f}"

    return f"{_fmt_sec(start_ms)}\u2013{_fmt_sec(end_ms)}"


def _select_best_followup_video_segment(
    bundle: CaseEvidenceBundle,
    *,
    preferred_ad_ids: Optional[Sequence[str]] = None,
) -> Optional[Dict[str, Any]]:
    """Select the highest-CTA-rate post-opening video segment from SQLite `video_segment_metrics`."""
    eligible_sids = {s["scope_id"] for s in bundle.scopes if s.get("eligible") == 1}
    deliv_by_id = {str(d["delivery_id"]): d for d in bundle.deliveries}
    pref_set = set(preferred_ad_ids or [])

    candidates: List[Tuple[int, float, int, str, str, Dict[str, Any]]] = []
    for did, segs in bundle.video_segments_by_delivery.items():
        drow = deliv_by_id.get(str(did))
        if not drow:
            continue
        aid = str(drow.get("ad_id") or "")
        sid = str(drow.get("scope_id") or "")
        if bundle.ads_by_id.get(aid, {}).get("ad_source") != "campaign":
            continue
        # Prefer eligible scopes or explicitly funded ads, but also support post-assignment single-scope reviews (case_34)
        is_pref = 1 if (aid in pref_set or sid in eligible_sids) else 0
        for seg in segs:
            start_ms = int(seg.get("segment_start_ms") or 0)
            end_ms = int(seg.get("segment_end_ms") or 0)
            starts = int(seg.get("playbacks_at_start") or 0)
            clicks = int(seg.get("cta_clicks") or 0)
            if start_ms <= 0 or starts <= 0 or clicks <= 0:
                continue
            rate = clicks / float(starts)
            candidates.append((is_pref, rate, clicks, aid, str(seg.get("segment_report_id") or ""), seg))

    if not candidates:
        return None
    candidates.sort(key=lambda x: (-x[0], -x[1], -x[2], x[4]))
    _, rate, clicks, aid, seg_id, seg = candidates[0]
    start_ms = int(seg["segment_start_ms"])
    end_ms = int(seg["segment_end_ms"])
    starts = int(seg["playbacks_at_start"])
    return {
        "segment_report_id": seg_id,
        "ad_variant_id": aid,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "timestamp": _format_ms_range(start_ms, end_ms),
        "cta_clicks": clicks,
        "playbacks_at_start": starts,
        "cta_rate_pct": round(100.0 * rate, 2),
    }


@dataclass
class OrchestratedDecision:
    """Complete auditable decision output for one marketing request."""

    case_id: str
    campaign_id: str
    as_of: str
    objective: str
    budget_usd: float
    decision_status: str
    # Exact `output_json.md` fields
    allocations_json: List[Dict[str, Any]]
    unallocated_budget_usd: Any
    decision_metrics_json: List[Dict[str, Any]]
    comparisons_json: List[Dict[str, Any]]
    creative_recommendations_json: List[Dict[str, Any]]
    evidence_refs_json: List[Dict[str, str]]
    rationale: str
    # Phase 4 audit payloads
    allocation_decision: AllocationDecision
    interpretation: Dict[str, Any]
    brief_passages: List[Dict[str, Any]]
    model_audit: Dict[str, Any]
    llm_verification_audit: Dict[str, Any]
    creative_gate_audit: Dict[str, Any]
    safety_audit: Dict[str, Any]
    testing_allowance_evaluation: Optional[Dict[str, Any]] = None
    required_phase2_extension: Optional[Dict[str, Any]] = None
    unresolved_assumptions: List[str] = field(default_factory=list)
    unresolved_status_flags: List[str] = field(default_factory=list)

    def to_output_row(self) -> Dict[str, Any]:
        """Serialize in exact `output.csv` / `output_json.md` column order and JSON schema."""
        return {
            "case_id": self.case_id,
            "allocations_json": json.dumps(self.allocations_json, ensure_ascii=False),
            "unallocated_budget_usd": self.unallocated_budget_usd,
            "decision_metrics_json": json.dumps(self.decision_metrics_json, ensure_ascii=False),
            "creative_recommendations_json": json.dumps(self.creative_recommendations_json, ensure_ascii=False),
            "comparisons_json": json.dumps(self.comparisons_json, ensure_ascii=False),
            "evidence_refs_json": json.dumps(self.evidence_refs_json, ensure_ascii=False),
            "rationale": self.rationale,
        }


class DecisionOrchestrator:
    """10-step evidence-grounded orchestrator over frozen Phase 1, Phase 2, and Phase 3 tools."""

    def __init__(
        self,
        *,
        config: Optional[AppConfig] = None,
        db_pool: Optional[ReadOnlyDatabasePool] = None,
        retriever: Optional[EvidenceRetriever] = None,
        metrics_engine: Optional[MetricsEngine] = None,
        allocator: Optional[BudgetAllocator] = None,
        creative_gate: Optional[CreativeEvidenceGate] = None,
        llm_interpreter: Optional[GeminiStructuredInterpreter] = None,
        creative_index_dir: Optional[Path] = None,
    ) -> None:
        self._config = config or AppConfig.from_env()
        self._owns_pool = db_pool is None and retriever is None
        self._db_pool = db_pool or (ReadOnlyDatabasePool(self._config) if retriever is None else None)
        self._retriever = retriever or EvidenceRetriever(self._db_pool)  # type: ignore[arg-type]
        self._metrics_engine = metrics_engine or MetricsEngine()
        self._allocator = allocator or BudgetAllocator(self._metrics_engine)
        self._creative_gate = creative_gate or CreativeEvidenceGate(index_dir=creative_index_dir)
        self._llm_interpreter = llm_interpreter or GeminiStructuredInterpreter(config=self._config)

    def close(self) -> None:
        if self._owns_pool and self._db_pool is not None:
            self._db_pool.close()

    def __enter__(self) -> "DecisionOrchestrator":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Step 1: Request parsing & objective verification
    # ------------------------------------------------------------------
    def _parse_request_and_objective(self, request: MarketingRequest) -> Dict[str, Any]:
        if request.objective not in ("cost_per_outcome", "net_value", "max_confirmed_outcomes"):
            raise ValueError(f"Unsupported objective {request.objective!r} for case {request.case_id}")
        if request.budget_usd < -1e-9:
            raise ValueError(f"Negative budget_usd {request.budget_usd} for case {request.case_id}")
        return {
            "case_id": request.case_id,
            "campaign_id": request.campaign_id,
            "as_of": request.as_of,
            "decision_deadline": request.decision_deadline,
            "objective": request.objective,
            "optimization_direction": "minimize" if request.objective == "cost_per_outcome" else "maximize",
            "budget_usd": _round2(request.budget_usd),
            "secondary_metric": request.secondary_metric,
            "secondary_operator": request.secondary_operator,
            "secondary_limit_pct": request.secondary_limit_pct,
        }

    # ------------------------------------------------------------------
    # Step 2: Phase 1 temporal evidence retrieval
    # ------------------------------------------------------------------
    def _retrieve_temporal_evidence(self, request: MarketingRequest) -> CaseEvidenceBundle:
        return self._retriever.retrieve_case_evidence(request)

    # ------------------------------------------------------------------
    # Step 3: Campaign brief passage extraction
    # ------------------------------------------------------------------
    def _extract_brief_passages(self, bundle: CaseEvidenceBundle) -> List[Dict[str, Any]]:
        return extract_relevant_brief_passages(bundle)

    # ------------------------------------------------------------------
    # Step 4: Structured interpretation + deterministic verification of LLM output
    # ------------------------------------------------------------------
    def _needs_semantic_interpretation(
        self,
        bundle: CaseEvidenceBundle,
        det_interp: Dict[str, Any],
        *,
        force_model: bool = False,
    ) -> Tuple[bool, List[str]]:
        reasons: List[str] = []
        if force_model:
            reasons.append("caller_requested_model_interpretation")
        if det_interp.get("unresolved_ambiguities"):
            reasons.append("deterministic_parser_reported_unresolved_ambiguities")

        req = bundle.request
        econ = det_interp["outcome_economics"]
        # If net_value case has neither CSV value nor parsed per-ad/reservation contribution AND wasn't post-cutoff rejected
        if (
            req.objective == "net_value"
            and req.outcome_value_usd is None
            and not econ.get("per_ad_outcome_values_usd")
            and not econ.get("per_scope_ad_contribution_usd")
            and not econ.get("post_cutoff_dates_rejected")
            and bool((req.question or "").strip())
        ):
            reasons.append("net_value_missing_deterministic_outcome_economics")

        return len(reasons) > 0, reasons

    def _verify_and_merge_llm_interpretation(
        self,
        bundle: CaseEvidenceBundle,
        det_interp: Dict[str, Any],
        llm_payload: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Deterministically verify every LLM-proposed constraint before merging.

        Strict safety rules:
        - Reject any effective_on > as_of (temporal cutoff violation).
        - Reject any reference to peer ads or ineligible/non-existent scopes.
        - Reject any objective mismatch vs CSV request.
        - Never let LLM fabricate missing outcome_value_usd without matching dollar text in question/limits.
        """
        req = bundle.request
        merged = json.loads(json.dumps(det_interp))
        accepted: List[str] = []
        rejected: List[Dict[str, Any]] = []

        valid_scope_ids = {s["scope_id"] for s in bundle.scopes}
        eligible_scope_ids = {s["scope_id"] for s in bundle.scopes if s.get("eligible") == 1}
        campaign_ad_ids = {
            aid
            for aid, ad in bundle.ads_by_id.items()
            if ad.get("ad_source") == "campaign"
            and (ad.get("campaign_id") is None or str(ad.get("campaign_id")) == str(req.campaign_id))
        }
        known_placements = {
            (str(d["scope_id"]), str(d["ad_id"])) for d in bundle.deliveries
        } | {
            (str(lim["scope_id"]), str(lim["ad_id"]))
            for lim in bundle.active_ad_limits.values()
            if lim.get("scope_id") and lim.get("ad_id")
        }
        question_text = req.question or ""
        source_corpus = question_text + "\n" + "\n".join(
            str(lim.get("reason") or "") for lim in bundle.active_ad_limits.values()
        )
        question_sentences = [
            s.strip()
            for s in re.split(r"(?:\.(?!\d)|[;\n]+)", question_text)
            if s.strip()
        ]
        source_sentences = [
            s.strip()
            for s in re.split(r"(?:\.(?!\d)|[;\n]+)", source_corpus)
            if s.strip()
        ]
        scope_region_by_id = {
            str(s["scope_id"]): str(s.get("region") or "").strip().lower()
            for s in bundle.scopes
        }

        # 1. Verify objective matches CSV verbatim
        if llm_payload.get("objective") != req.objective:
            rejected.append(
                {
                    "field": "objective",
                    "reason": f"llm_objective_mismatch:{llm_payload.get('objective')}!={req.objective}",
                }
            )

        # 2. Verify effective dates (reject any LLM attempt to mark effective_on > as_of as active)
        post_cutoff_rejected_by_llm_check: List[str] = []
        for ed in llm_payload.get("effective_dates", []):
            eff_on = str(ed.get("effective_on") or "")
            if eff_on > req.as_of:
                post_cutoff_rejected_by_llm_check.append(eff_on)
                if ed.get("is_active") is True:
                    rejected.append(
                        {
                            "field": "effective_dates",
                            "reason": f"post_cutoff_date_claimed_active:{eff_on}>{req.as_of}",
                        }
                    )

        # 3. Verify LLM-proposed per_ad_outcome_values_usd (strict sub-clause pairing + pre/post non-outcome block)
        llm_econ = llm_payload.get("outcome_economics") or {}
        llm_per_ad = llm_econ.get("per_ad_outcome_values_usd") or {}
        if isinstance(llm_per_ad, dict) and llm_per_ad:
            if post_cutoff_rejected_by_llm_check or det_interp["outcome_economics"]["post_cutoff_dates_rejected"]:
                rejected.append(
                    {
                        "field": "outcome_economics.per_ad_outcome_values_usd",
                        "reason": "rejected_due_to_post_cutoff_effective_date",
                    }
                )
            else:
                for aid, val in llm_per_ad.items():
                    if aid not in campaign_ad_ids:
                        rejected.append(
                            {
                                "field": f"per_ad_outcome_values_usd.{aid}",
                                "reason": f"non_campaign_or_unknown_ad:{aid}",
                            }
                        )
                        continue
                    try:
                        fval = float(val)
                    except (TypeError, ValueError):
                        rejected.append({"field": f"per_ad_outcome_values_usd.{aid}", "reason": "non_numeric"})
                        continue
                    if fval <= 0:
                        rejected.append({"field": f"per_ad_outcome_values_usd.{aid}", "reason": "non_positive"})
                        continue

                    ad_word_re = re.compile(rf"\b{re.escape(aid)}\b")
                    grounded = False
                    # 3a. Verify sentence carries economic value wording, and strictly bind (ad_id, $val) in same sub-clause
                    for sent in question_sentences:
                        if not _ECON_VALUE_WORDING_RE.search(sent):
                            continue
                        subclauses = [
                            sc.strip()
                            for sc in re.split(r"(?:[,;]|\b(?:while|whereas|but|and)\b)", sent)
                            if sc.strip()
                        ]
                        for sc in subclauses:
                            if not ad_word_re.search(sc):
                                continue
                            if not _clause_mentions_outcome_dollar(sc, fval):
                                continue
                            distinct_ads_in_sc = set(re.findall(r"\bad_\d+\b", sc))
                            distinct_dollars_in_sc = {
                                round(float(d), 2) for d in re.findall(r"\$(\d+(?:\.\d{1,2})?)\b", sc)
                            }
                            if len(distinct_ads_in_sc) == 1 and len(distinct_dollars_in_sc) == 1:
                                grounded = True
                                break
                            # Multi-ad/dollar subclause: require strict adjacent pairing and no non-outcome span
                            for pm in _ADJACENT_AD_DOLLAR_RE.finditer(sc):
                                p_ad = pm.group(1) or pm.group(4)
                                p_val = float(pm.group(2) or pm.group(3))
                                if p_ad == aid and abs(p_val - fval) <= 1e-6 and _clause_mentions_outcome_dollar(pm.group(0), fval):
                                    grounded = True
                                    break
                            if grounded:
                                break
                        if grounded:
                            break
                    # 3b. Also check active ad_limits explicitly scoped to this ad_id
                    if not grounded:
                        for lim in bundle.active_ad_limits.values():
                            if str(lim.get("ad_id") or "") == str(aid):
                                lreason = str(lim.get("reason") or "")
                                if _ECON_VALUE_WORDING_RE.search(lreason) and _clause_mentions_outcome_dollar(lreason, fval):
                                    grounded = True
                                    break

                    if grounded:
                        if aid not in merged["outcome_economics"]["per_ad_outcome_values_usd"]:
                            merged["outcome_economics"]["per_ad_outcome_values_usd"][aid] = fval
                            accepted.append(f"per_ad_outcome_values_usd.{aid}={fval}")
                    else:
                        rejected.append(
                            {
                                "field": f"per_ad_outcome_values_usd.{aid}",
                                "reason": "ungrounded_value_not_in_same_economic_clause",
                            }
                        )

        # 4. Verify LLM-proposed fixed_bundle_options (3A: clause-bound leg pairing & symmetric conflicts)
        if not merged["fixed_bundle_options"] and llm_payload.get("fixed_bundle_options"):
            if not _FIXED_BUNDLE_AUTH_RE.search(question_text):
                rejected.append(
                    {
                        "field": "fixed_bundle_options",
                        "reason": "fixed_bundle_not_supported_by_source_request",
                    }
                )
            else:
                raw_opts = llm_payload["fixed_bundle_options"]
                opt_by_id = {str(o.get("option_id") or ""): o for o in raw_opts if o.get("option_id")}
                proposed_opt_ids = set(opt_by_id.keys())
                has_conflict_auth = bool(_BUNDLE_CONFLICT_AUTH_RE.search(question_text))

                def _clause_matches_region_and_ad(clause: str, region_hint: str, ad_id: Optional[str] = None) -> bool:
                    c_low = clause.lower()
                    if region_hint and not re.search(rf"\b{re.escape(region_hint)}\b", c_low):
                        return False
                    if ad_id and not re.search(rf"\b{re.escape(ad_id)}\b", clause):
                        return False
                    return True

                verified_opts: List[Dict[str, Any]] = []
                for opt in raw_opts:
                    opt_id = str(opt.get("option_id") or "")
                    legs = opt.get("legs")
                    opt_ok = bool(opt_id) and isinstance(legs, list) and len(legs) > 0
                    if not opt_ok:
                        rejected.append(
                            {"field": f"fixed_bundle.{opt_id}", "reason": "empty_or_invalid_bundle_option"}
                        )
                        continue

                    # 4a. Conflict target existence + exact conflict symmetry + text authorization
                    for conf_id in opt.get("conflicts_with") or []:
                        cid_s = str(conf_id)
                        if cid_s not in proposed_opt_ids or cid_s == opt_id:
                            opt_ok = False
                            rejected.append(
                                {
                                    "field": f"fixed_bundle.{opt_id}",
                                    "reason": f"invalid_conflict_target:{conf_id}",
                                }
                            )
                        else:
                            peer_conflicts = [str(x) for x in (opt_by_id[cid_s].get("conflicts_with") or [])]
                            if opt_id not in peer_conflicts:
                                opt_ok = False
                                rejected.append(
                                    {
                                        "field": f"fixed_bundle.{opt_id}",
                                        "reason": f"asymmetric_bundle_conflict:{opt_id}->{cid_s}",
                                    }
                                )
                            elif not has_conflict_auth:
                                opt_ok = False
                                rejected.append(
                                    {
                                        "field": f"fixed_bundle.{opt_id}",
                                        "reason": "bundle_conflict_not_supported_by_source_request",
                                    }
                                )

                    # 4b. Identify candidate option sentence group (single-leg or multi-leg bundle sentence + projection)
                    num_legs = len(legs)
                    matched_spend_texts: List[str] = []
                    matched_proj_texts: List[str] = []
                    if num_legs == 1:
                        matched_spend_texts = list(question_sentences)
                        matched_proj_texts = list(question_sentences)
                    else:
                        # For multi-leg bundle options, require a single bundle sentence containing >=2 distinct legs
                        for s_idx, sent in enumerate(question_sentences):
                            leg_hits = 0
                            for lg in legs:
                                lsid = str(lg.get("scope_id") or "")
                                laid = str(lg.get("ad_variant_id") or "")
                                reg = scope_region_by_id.get(lsid, "")
                                if _clause_matches_region_and_ad(sent, reg, laid):
                                    leg_hits += 1
                            if leg_hits == num_legs:
                                matched_spend_texts.append(sent)
                                if s_idx + 1 < len(question_sentences):
                                    matched_proj_texts.append(question_sentences[s_idx + 1])
                                else:
                                    matched_proj_texts.append(sent)

                    if num_legs >= 2 and not matched_spend_texts:
                        opt_ok = False
                        rejected.append(
                            {"field": f"fixed_bundle.{opt_id}", "reason": "multi_leg_bundle_sentence_not_found"}
                        )

                    for leg in legs:
                        lsid = str(leg.get("scope_id") or "")
                        laid = str(leg.get("ad_variant_id") or "")
                        reg = scope_region_by_id.get(lsid, "")
                        if lsid not in eligible_scope_ids:
                            opt_ok = False
                            rejected.append(
                                {"field": f"fixed_bundle.{opt_id}", "reason": f"ineligible_or_unknown_scope:{lsid}"}
                            )
                        if laid not in campaign_ad_ids:
                            opt_ok = False
                            rejected.append(
                                {"field": f"fixed_bundle.{opt_id}", "reason": f"non_campaign_or_cross_campaign_ad:{laid}"}
                            )
                        if (lsid, laid) not in known_placements:
                            opt_ok = False
                            rejected.append(
                                {"field": f"fixed_bundle.{opt_id}", "reason": f"unknown_placement:{lsid}|{laid}"}
                            )
                        try:
                            alloc_v = float(leg.get("allocation_usd", 0.0))
                            proj_out = float(leg.get("projected_outcomes", -1.0))
                            proj_num = float(leg.get("projected_secondary_numerator", -1.0))
                            proj_den = float(leg.get("projected_secondary_denominator", 0.0))
                        except (TypeError, ValueError):
                            opt_ok = False
                            rejected.append({"field": f"fixed_bundle.{opt_id}", "reason": "non_numeric_leg_values"})
                            continue
                        if alloc_v <= 0 or proj_out < 0 or proj_num < 0 or proj_den <= 0:
                            opt_ok = False
                            rejected.append(
                                {"field": f"fixed_bundle.{opt_id}", "reason": "invalid_leg_numeric_bounds"}
                            )
                        elif opt_ok:
                            # Clause-bound spend+outcomes check: same leg clause must contain scope region, ad_id, $alloc_v, proj_out
                            spend_subclauses: List[str] = []
                            for stxt in matched_spend_texts:
                                spend_subclauses.extend(
                                    c.strip() for c in re.split(r"(?:[;\n]+|\band\b)", stxt) if c.strip()
                                )
                            spend_ok = any(
                                _clause_matches_region_and_ad(sc, reg, laid)
                                and _clause_mentions_outcome_dollar(sc, alloc_v)
                                and _text_mentions_number(sc, proj_out)
                                for sc in spend_subclauses
                            )
                            # Clause-bound secondary projection check: same subclause must contain scope region + proj_num + proj_den
                            proj_subclauses: List[str] = []
                            for ptxt in matched_proj_texts:
                                proj_subclauses.extend(
                                    c.strip() for c in re.split(r"(?:[;\n]+|\band\b)", ptxt) if c.strip()
                                )
                            proj_ok = any(
                                _clause_matches_region_and_ad(pc, reg, laid if num_legs == 1 else None)
                                and _text_mentions_number(pc, proj_num)
                                and _text_mentions_number(pc, proj_den)
                                for pc in proj_subclauses
                            )
                            if not (spend_ok and proj_ok):
                                opt_ok = False
                                rejected.append(
                                    {
                                        "field": f"fixed_bundle.{opt_id}",
                                        "reason": f"ungrounded_or_recombined_bundle_leg:{lsid}|{laid}",
                                    }
                                )
                    if opt_ok:
                        verified_opts.append(opt)
                        accepted.append(f"fixed_bundle_option:{opt_id}")
                if verified_opts:
                    merged["fixed_bundle_options"] = verified_opts
                    merged["outcome_economics"]["allocation_mode"] = "fixed_bundles"

        # 5. Verify LLM-proposed per_scope_limit_pct (3C: must share sub-clause with per-market + cap/limit wording)
        llm_ps = (llm_payload.get("secondary_constraints") or {}).get("per_scope_limit_pct")
        if merged["secondary_constraints"].get("per_scope_limit_pct") is None and llm_ps is not None:
            try:
                f_ps = float(llm_ps)
                grounded_ps = False
                for sent in source_sentences:
                    subclauses = [
                        sc.strip()
                        for sc in re.split(r"(?:[,;]|\b(?:while|whereas|but)\b)", sent)
                        if sc.strip()
                    ]
                    for sc in subclauses:
                        if not _PER_SCOPE_PCT_WORDING_RE.search(sc):
                            continue
                        if not _CAP_CEILING_WORDING_RE.search(sc):
                            continue
                        for pm in re.finditer(r"(\d+(?:\.\d+)?)\s*%", sc):
                            if abs(float(pm.group(1)) - f_ps) <= 1e-6:
                                grounded_ps = True
                                break
                        if grounded_ps:
                            break
                    if grounded_ps:
                        break
                if grounded_ps:
                    merged["secondary_constraints"]["per_scope_limit_pct"] = f_ps
                    accepted.append(f"per_scope_limit_pct={f_ps}")
                else:
                    rejected.append(
                        {"field": "per_scope_limit_pct", "reason": "per_scope_percentage_not_grounded_in_same_clause"}
                    )
            except (TypeError, ValueError):
                rejected.append({"field": "per_scope_limit_pct", "reason": "non_numeric"})

        # 6. Verify LLM-proposed constraints list (never accept constraints targeting peer ads or unknown scopes)
        for c in llm_payload.get("extracted_constraints", []):
            val = c.get("value")
            if isinstance(val, dict):
                c_aid = val.get("ad_id") or val.get("ad_variant_id")
                c_sid = val.get("scope_id")
                if c_aid and c_aid not in campaign_ad_ids:
                    rejected.append({"field": f"constraint:{c.get('name')}", "reason": f"non_campaign_ad:{c_aid}"})
                    continue
                if c_sid and c_sid not in valid_scope_ids:
                    rejected.append({"field": f"constraint:{c.get('name')}", "reason": f"unknown_scope:{c_sid}"})
                    continue

        return merged, {
            "llm_output_verified": True,
            "accepted_llm_additions": accepted,
            "rejected_llm_claims": rejected,
        }

    # ------------------------------------------------------------------
    # Step 6: Secondary safety checks & worst-case pending cohort evaluation
    # ------------------------------------------------------------------
    def _evaluate_secondary_and_safety_constraints(
        self,
        bundle: CaseEvidenceBundle,
        metrics: ComputedCaseMetrics,
        interpretation: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Evaluate dual safety checks and worst-case pending secondary bounds deterministically.

        CRITICAL PHASE 2 BOUNDARY:
        - Dual safety checks that fail (or are pending/missing) are cleanly represented as
          `excluded_candidates[(scope_id, ad_id)]` for the frozen Phase 2 allocator.
        - Worst-case pending bounds that FAIL (e.g., `case_643`: worst-case 3.0% > 2.0%) are
          cleanly represented as `excluded_candidates[(scope_id, ad_id)]`.
        - Worst-case pending bounds that mathematically PASS on a SQLite `status="pending"`
          secondary cohort (e.g., `case_642`: worst-case 2.0% <= 2.0% on pending `ad_191`)
          CANNOT be represented through frozen `BudgetAllocator.allocate_case()` without either
          mutating `"pending"` to `"confirmed"` or bypassing `_validate_allocation_decision()`.
          We NEVER bypass frozen Phase 2 validation; instead we emit `required_phase2_extension`.
        """
        eligible_scope_ids = {s["scope_id"] for s in bundle.scopes if s.get("eligible") == 1}
        excluded: Dict[Tuple[str, str], str] = {}
        dual_safety_results: List[Dict[str, Any]] = []
        worst_case_results: List[Dict[str, Any]] = []
        required_phase2_extension: Optional[Dict[str, Any]] = None
        unresolved_notes: List[str] = []

        # A. Dual safety checks (e.g., case_382, case_429: separate zero live_mode_misrouting_rate)
        if interpretation.get("dual_safety_checks"):
            # Group deliveries by (scope_id, ad_id) across eligible scopes for campaign ads
            deliveries_by_placement: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
            for d in bundle.deliveries:
                sid = d["scope_id"]
                aid = d["ad_id"]
                if sid not in eligible_scope_ids:
                    continue
                if bundle.ads_by_id.get(aid, {}).get("ad_source") != "campaign":
                    continue
                deliveries_by_placement.setdefault((sid, aid), []).append(d)

            for check in interpretation["dual_safety_checks"]:
                target_metric = str(check["metric"])
                max_num = check.get("max_numerator")
                limit_pct = float(check["limit_pct"])
                op = str(check.get("operator") or "<=")

                for (sid, aid), delivs in sorted(deliveries_by_placement.items()):
                    total_num = 0
                    total_den = 0
                    any_pending = False
                    any_missing = False
                    source_rep_ids: List[str] = []

                    for d in delivs:
                        other_reps = [
                            r
                            for r in bundle.other_secondary_reports_by_delivery.get(d["delivery_id"], [])
                            if r.get("metric") == target_metric
                        ]
                        if not other_reps:
                            any_missing = True
                            continue
                        for r in other_reps:
                            source_rep_ids.append(str(r["report_id"]))
                            if r.get("numerator") is None or r.get("denominator") is None:
                                any_pending = True
                            else:
                                total_num += int(r["numerator"])
                                total_den += int(r["denominator"])

                    rate_pct = round((100.0 * total_num) / total_den, 4) if total_den > 0 else None
                    passes = False
                    fail_reason: Optional[str] = None
                    if any_pending:
                        fail_reason = f"dual_safety_pending:{target_metric}"
                    elif any_missing or total_den <= 0:
                        fail_reason = f"dual_safety_missing_evidence:{target_metric}"
                    elif max_num is not None and total_num > int(max_num):
                        fail_reason = f"dual_safety_exceeded:{target_metric}:{total_num}>{max_num}"
                    elif op == "<=" and rate_pct is not None and rate_pct > limit_pct + 1e-9:
                        fail_reason = f"dual_safety_exceeded:{target_metric}:{rate_pct}%>{limit_pct}%"
                    elif op == ">=" and rate_pct is not None and rate_pct < limit_pct - 1e-9:
                        fail_reason = f"dual_safety_failed:{target_metric}:{rate_pct}%<{limit_pct}%"
                    else:
                        passes = True

                    if not passes and fail_reason is not None:
                        excluded[(sid, aid)] = fail_reason

                    dual_safety_results.append(
                        {
                            "scope_id": sid,
                            "ad_variant_id": aid,
                            "metric": target_metric,
                            "numerator": total_num,
                            "denominator": total_den,
                            "rate_pct": rate_pct,
                            "operator": op,
                            "limit_pct": limit_pct,
                            "max_numerator": max_num,
                            "passes": passes,
                            "fail_reason": fail_reason,
                            "report_ids": source_rep_ids,
                        }
                    )

        # B. Worst-case secondary bounds on pending cohorts (e.g., case_642, case_643)
        dm_by_key = {(d["scope"]["scope_id"], d["ad_variant_id"]): d for d in metrics.decision_metrics}
        for wb in interpretation.get("worst_case_bounds", []):
            sid = wb.get("scope_id")
            aid = wb.get("ad_variant_id")
            key = (sid, aid) if sid and aid else None
            dm = dm_by_key.get(key) if key else None
            sqlite_sec_status = dm["secondary"].get("status") if dm else "unknown"

            entry = dict(wb)
            entry["sqlite_secondary_status"] = sqlite_sec_status

            if not wb.get("worst_case_meets_limit"):
                entry["orchestrator_action"] = "exclude_candidate_worst_case_fails_limit"
                if key is not None:
                    excluded[key] = (
                        f"worst_case_secondary_exceeds_limit:"
                        f"{wb['worst_case_pct']}%>{wb['limit_pct']}%"
                    )
            else:
                # Mathematical worst-case bound PASSES
                if sqlite_sec_status == "pending":
                    entry["orchestrator_action"] = "blocked_by_frozen_phase2_pending_secondary_interface"
                    unresolved_notes.append(
                        f"Mathematically proven worst-case bound on ({sid},{aid}) passes "
                        f"({wb['worst_case_pct']}% <= {wb['limit_pct']}%, max additional tolerated="
                        f"{wb['max_additional_events_tolerated']}), but SQLite secondary status is "
                        "'pending' and frozen Phase 2 BudgetAllocator has no parameter to accept a "
                        "proven worst-case secondary bound override without bypassing validation."
                    )
                    required_phase2_extension = {
                        "case_id": bundle.request.case_id,
                        "affected_placement": {"scope_id": sid, "ad_variant_id": aid},
                        "constraint_type": "proven_worst_case_secondary_bound_on_pending_cohort",
                        "mathematical_proof": {
                            "denominator": wb["denominator"],
                            "adjudicated_count": wb["adjudicated_count"],
                            "unresolved_count": wb["unresolved_count"],
                            "observed_numerator": wb["observed_numerator"],
                            "max_per_unresolved": wb["max_per_unresolved"],
                            "best_case_pct": wb["best_case_pct"],
                            "worst_case_pct": wb["worst_case_pct"],
                            "limit_pct": wb["limit_pct"],
                            "max_additional_events_tolerated": wb["max_additional_events_tolerated"],
                            "worst_case_meets_limit": True,
                        },
                        "frozen_phase2_blocker": (
                            "code/tools/allocator.py:_evaluate_candidate() and _validate_allocation_decision() "
                            "strictly require sec['status'] == 'confirmed' and sec['meets_limit'] is True, "
                            "with no additive parameter for mathematically proven worst-case bounds on pending cohorts."
                        ),
                        "proposed_minimal_interface_extension": (
                            "Add optional parameter `proven_worst_case_secondary_bounds: Optional[Dict[Tuple[str, str], "
                            "Dict[str, Any]]] = None` to `BudgetAllocator.allocate_case()` and "
                            "`_validate_allocation_decision()` so a verified mathematical worst-case bound with "
                            "`worst_case_meets_limit is True` can satisfy the secondary check while preserving "
                            "the raw SQLite `status='pending'` record intact."
                        ),
                    }
                else:
                    entry["orchestrator_action"] = "confirmed_passes_limit"

            worst_case_results.append(entry)

        return {
            "excluded_candidates": excluded,
            "dual_safety_results": dual_safety_results,
            "worst_case_results": worst_case_results,
            "required_phase2_extension": required_phase2_extension,
            "unresolved_notes": unresolved_notes,
        }

    # ------------------------------------------------------------------
    # Step 10 helpers: official `output_json.md` serializers
    # ------------------------------------------------------------------
    def _build_official_decision_metrics_json(
        self,
        bundle: CaseEvidenceBundle,
        allocation_decision: AllocationDecision,
        interpretation: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """Serialize decision_metrics_json strictly matching `dataset/output_json.md` (zero internal keys)."""
        out: List[Dict[str, Any]] = []
        for dm in allocation_decision.recomputed_metrics.decision_metrics:
            prim = dm["primary"]
            sec = dm["secondary"]
            out.append(
                {
                    "ad_variant_id": dm["ad_variant_id"],
                    "scope": {"scope_id": dm["scope"]["scope_id"]},
                    "spend_usd": _clean_usd(dm["spend_usd"]),
                    "qualifying_outcomes": dm["qualifying_outcomes"],
                    "primary": {
                        "name": prim["name"],
                        "value": prim["value"],
                        "unit": prim["unit"],
                        "status": prim["status"],
                    },
                    "secondary": {
                        "name": sec["name"],
                        "value": sec["value"],
                        "unit": sec["unit"],
                        "status": sec["status"],
                        "operator": sec["operator"],
                        "limit": sec["limit"],
                        "meets_limit": sec["meets_limit"],
                    },
                }
            )

        # For fixed-bundle combinatorial cases, include official projected leg metrics
        if allocation_decision.allocation_mode == "fixed_bundles" and interpretation.get("fixed_bundle_options"):
            req = bundle.request
            per_scope_lim = interpretation.get("secondary_constraints", {}).get("per_scope_limit_pct")
            eff_limit = float(per_scope_lim) if per_scope_lim is not None else float(req.secondary_limit_pct)
            seen_proj: set[Tuple[str, str, float, float]] = set()
            for opt in interpretation["fixed_bundle_options"]:
                for leg in opt.get("legs", []):
                    sid = str(leg["scope_id"])
                    aid = str(leg["ad_variant_id"])
                    spend_v = float(leg["allocation_usd"])
                    proj_out = int(leg["projected_outcomes"]) if float(leg["projected_outcomes"]).is_integer() else float(leg["projected_outcomes"])
                    key = (sid, aid, round(spend_v, 2), round(float(proj_out), 2))
                    if key in seen_proj:
                        continue
                    seen_proj.add(key)
                    p_num = float(leg["projected_secondary_numerator"])
                    p_den = float(leg["projected_secondary_denominator"])
                    sec_val = round((100.0 * p_num) / p_den, 2) if p_den > 0 else None
                    if sec_val is None:
                        meets = None
                    elif req.secondary_operator == "<=":
                        meets = sec_val <= eff_limit + 1e-9
                    else:
                        meets = sec_val >= eff_limit - 1e-9
                    out.append(
                        {
                            "ad_variant_id": aid,
                            "scope": {"scope_id": sid},
                            "spend_usd": _clean_usd(spend_v),
                            "qualifying_outcomes": proj_out,
                            "primary": {
                                "name": req.objective,
                                "value": proj_out,
                                "unit": "outcomes",
                                "status": "projected",
                            },
                            "secondary": {
                                "name": req.secondary_metric,
                                "value": sec_val,
                                "unit": "percent",
                                "status": "projected",
                                "operator": req.secondary_operator,
                                "limit": eff_limit,
                                "meets_limit": meets,
                            },
                        }
                    )
        return out

    def _build_comparisons_json(
        self,
        bundle: CaseEvidenceBundle,
        metrics: ComputedCaseMetrics,
        testing_eval: Optional[Dict[str, Any]],
        interpretation: Dict[str, Any],
        allocation_decision: Optional[AllocationDecision] = None,
    ) -> List[Dict[str, Any]]:
        """Build official `comparisons_json` with `analyzed` and `proposed` records per `output_json.md`."""
        comps: List[Dict[str, Any]] = []
        for comp in metrics.ab_test_metrics:
            cid = str(comp["comparison_id"])
            raw_ab = bundle.ab_tests.get(cid, {})
            raw_arms = raw_ab.get("arms", {})

            arm_ids: List[str] = []
            varied_list: List[str] = []
            held_fixed_list: List[str] = []
            arm_summaries: List[str] = []

            for arm in comp.get("arms", []):
                arm_id = str(arm["arm_id"])
                arm_ids.append(arm_id)
                raw_arm_info = raw_arms.get(arm_id, {})
                for ce in raw_arm_info.get("changed_elements", []):
                    ce_s = str(ce).strip()
                    if ce_s and ce_s not in varied_list:
                        varied_list.append(ce_s)
                for hf in raw_arm_info.get("held_fixed_descriptions", []):
                    hf_s = str(hf).strip()
                    if hf_s and hf_s not in held_fixed_list:
                        held_fixed_list.append(hf_s)

                pooled = arm.get("pooled_metrics")
                ad_lbl = ",".join(str(x) for x in arm.get("ad_variant_ids", [])) or arm_id
                if pooled and pooled.get("primary"):
                    p = pooled["primary"]
                    s = pooled.get("secondary") or {}
                    p_str = f"{p.get('name')}={p.get('value')} {p.get('unit')}" if p.get("value") is not None else f"{p.get('name')}={p.get('status')}"
                    s_str = f"{s.get('name')}={s.get('value')}%" if s.get("value") is not None else f"{s.get('name')}={s.get('status')}"
                    arm_summaries.append(f"{arm_id} ({ad_lbl}): {p_str}, {s_str}")
                else:
                    arm_summaries.append(f"{arm_id} ({ad_lbl}): non-poolable")

            if not varied_list:
                varied_list = ["creative_variant"]
            finding = "; ".join(arm_summaries) if arm_summaries else f"Analyzed comparison {cid}."

            comps.append(
                {
                    "status": "analyzed",
                    "comparison_id": cid,
                    "arms": arm_ids,
                    "varied": varied_list,
                    "held_fixed": held_fixed_list,
                    "finding": finding,
                }
            )

        if testing_eval is not None:
            req = bundle.request
            test_cfg = interpretation.get("testing_allowance") or {}
            prop_req = interpretation.get("proposed_test_request") or {}
            raw_num_arms = (
                testing_eval.get("num_arms")
                if testing_eval.get("num_arms") is not None
                else test_cfg.get("num_arms")
            )
            eligible_sids = {s["scope_id"] for s in bundle.scopes if s.get("eligible") == 1}
            target_scope_id = test_cfg.get("target_scope_id") or prop_req.get("target_scope_id")
            target_region = test_cfg.get("target_region") or prop_req.get("target_region")
            is_single_market = bool(target_scope_id or target_region)
            camp_ads = sorted(
                {
                    str(d["ad_id"])
                    for d in bundle.deliveries
                    if d["scope_id"] in eligible_sids
                    and bundle.ads_by_id.get(d["ad_id"], {}).get("ad_source") == "campaign"
                }
            )
            funded_ads = [
                str(a["ad_variant_id"])
                for a in (allocation_decision.allocations if allocation_decision else [])
            ]
            funded_in_target = [
                str(a["ad_variant_id"])
                for a in (allocation_decision.allocations if allocation_decision else [])
                if target_scope_id and a["scope"]["scope_id"] == target_scope_id
            ]
            compliant_target_ads = sorted(
                {
                    str(dm["ad_variant_id"])
                    for dm in getattr(metrics, "decision_metrics", [])
                    if target_scope_id
                    and dm["scope"]["scope_id"] == target_scope_id
                    and dm["scope"]["scope_id"] in eligible_sids
                    and dm.get("secondary", {}).get("meets_limit") is True
                    and bundle.ads_by_id.get(dm["ad_variant_id"], {}).get("ad_source") == "campaign"
                }
            )
            target_scope_camp_ads = sorted(
                {
                    str(d["ad_id"])
                    for d in bundle.deliveries
                    if target_scope_id
                    and d["scope_id"] == target_scope_id
                    and d["scope_id"] in eligible_sids
                    and bundle.ads_by_id.get(d["ad_id"], {}).get("ad_source") == "campaign"
                }
            )
            grounded_target_ads = list(
                dict.fromkeys(funded_in_target + [a for a in compliant_target_ads if a not in funded_in_target])
            )
            focus_phrase = prop_req.get("test_focus_phrase")
            region_label = target_region or target_scope_id

            if raw_num_arms is None:
                prop_arms = (
                    []
                    if (is_single_market and not grounded_target_ads)
                    else ["unresolved_arm_count"]
                )
                varied = [str(focus_phrase)] if focus_phrase else ["creative_variant"]
                held_fixed = (
                    [f"{region_label} audience", "scope", "channel", "budget_per_arm"]
                    if region_label
                    else ["scope", "channel", "audience", "budget_per_arm"]
                )
            else:
                num_arms = int(raw_num_arms)
                if is_single_market:
                    target_ad = grounded_target_ads[0] if grounded_target_ads else None
                    if num_arms == 1:
                        prop_arms = [target_ad] if target_ad else []
                        varied = [str(focus_phrase)] if focus_phrase else (["creative_variant"] if target_ad else [])
                        held_fixed = [f"{region_label} audience", "placement", "CTA", "offer"]
                    elif num_arms == 2 and focus_phrase and target_ad:
                        prop_arms = [f"Current {target_ad}", f"{target_ad} with {focus_phrase}"]
                        varied = [str(focus_phrase)]
                        held_fixed = [f"{region_label} audience", "placement", "CTA", "offer", "budget_per_arm"]
                    elif len(grounded_target_ads) >= num_arms:
                        prop_arms = grounded_target_ads[:num_arms]
                        varied = [str(focus_phrase)] if focus_phrase else ["creative_variant"]
                        held_fixed = [f"{region_label} audience", "scope", "channel", "budget_per_arm"]
                    else:
                        # Single-market target lacks >= num_arms grounded arms in target scope: never pull other markets
                        prop_arms = []
                        varied = [str(focus_phrase)] if focus_phrase else []
                        held_fixed = [f"{region_label or 'target'} scope"]
                else:
                    target_ad = funded_ads[0] if funded_ads else (camp_ads[0] if camp_ads else None)
                    if num_arms == 1:
                        prop_arms = [target_ad or "arm_1"]
                        varied = [str(focus_phrase)] if focus_phrase else ["creative_variant"]
                        held_fixed = ["scope", "channel", "audience", "budget_per_arm"]
                    elif num_arms == 2 and focus_phrase and target_ad:
                        prop_arms = [f"Current {target_ad}", f"{target_ad} with {focus_phrase}"]
                        varied = [str(focus_phrase)]
                        held_fixed = ["scope", "channel", "audience", "placement", "CTA", "offer", "budget_per_arm"]
                    else:
                        prop_arms = (
                            camp_ads[:num_arms]
                            if len(camp_ads) >= num_arms
                            else [f"arm_{i+1}" for i in range(num_arms)]
                        )
                        varied = [str(focus_phrase)] if focus_phrase else ["creative_variant"]
                        held_fixed = ["scope", "channel", "audience", "budget_per_arm"]

            direction_verb = "lower" if req.objective == "cost_per_outcome" else "higher"
            if testing_eval.get("unresolved"):
                decision_rule = (
                    f"Hold test execution until unresolved feasibility terms ({testing_eval.get('unresolved_reason')}) "
                    f"are resolved; select the arm with {direction_verb} confirmed {req.objective} while satisfying "
                    f"{req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}%."
                )
            elif raw_num_arms == 1:
                decision_rule = (
                    f"Adopt the single test arm if confirmed {req.objective} meets target expectations "
                    f"while satisfying {req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}%."
                )
            else:
                decision_rule = (
                    f"Select the arm with {direction_verb} confirmed {req.objective} while satisfying "
                    f"{req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}%."
                )
            fits_budget_val = testing_eval.get("fits_budget")
            prop_entry: Dict[str, Any] = {
                "status": "proposed",
                "comparison_id": None,
                "arms": prop_arms,
                "varied": varied,
                "held_fixed": held_fixed,
                "decision_rule": decision_rule,
                "estimated_cost_usd": testing_eval.get("estimated_cost_usd"),
                "available_for_test_usd": testing_eval.get("available_for_test_usd"),
                "fits_budget": None if fits_budget_val is None else bool(fits_budget_val),
            }
            if testing_eval.get("unresolved"):
                prop_entry["feasible"] = None
            elif testing_eval.get("multi_slot"):
                prop_entry["selected_slot"] = testing_eval.get("selected_slot")
                prop_entry["feasible"] = bool(testing_eval.get("feasible", False))
            for opt_k in (
                "target_per_arm",
                "available_per_arm",
                "earliest_result_date",
                "result_deadline",
                "fits_capacity",
                "fits_deadline",
            ):
                if testing_eval.get(opt_k) is not None:
                    prop_entry[opt_k] = testing_eval[opt_k]
            comps.append(prop_entry)
        elif isinstance(interpretation.get("proposed_test_request"), dict):
            req = bundle.request
            prop_req = interpretation["proposed_test_request"]
            eligible_sids = {s["scope_id"] for s in bundle.scopes if s.get("eligible") == 1}
            target_scope_id = prop_req.get("target_scope_id")
            target_region = prop_req.get("target_region")
            is_single_market = bool(target_scope_id or target_region)
            camp_ads = sorted(
                {
                    str(d["ad_id"])
                    for d in bundle.deliveries
                    if d["scope_id"] in eligible_sids
                    and bundle.ads_by_id.get(d["ad_id"], {}).get("ad_source") == "campaign"
                }
            )
            scoped_camp_ads = sorted(
                {
                    str(d["ad_id"])
                    for d in bundle.deliveries
                    if target_scope_id
                    and d["scope_id"] == target_scope_id
                    and d["scope_id"] in eligible_sids
                    and bundle.ads_by_id.get(d["ad_id"], {}).get("ad_source") == "campaign"
                }
            )
            scoped_funded_ads = [
                str(a["ad_variant_id"])
                for a in (allocation_decision.allocations if allocation_decision else [])
                if target_scope_id and a["scope"]["scope_id"] == target_scope_id
            ]
            scoped_compliant_ads = sorted(
                {
                    str(dm["ad_variant_id"])
                    for dm in getattr(metrics, "decision_metrics", [])
                    if target_scope_id
                    and dm["scope"]["scope_id"] == target_scope_id
                    and dm["scope"]["scope_id"] in eligible_sids
                    and dm.get("secondary", {}).get("meets_limit") is True
                    and bundle.ads_by_id.get(dm["ad_variant_id"], {}).get("ad_source") == "campaign"
                }
            )
            scoped_grounded_ads = list(
                dict.fromkeys(scoped_funded_ads + [a for a in scoped_compliant_ads if a not in scoped_funded_ads])
            )
            preferred_ads = scoped_grounded_ads if is_single_market else camp_ads
            best_seg = _select_best_followup_video_segment(bundle, preferred_ad_ids=preferred_ads)
            funded_ads = [str(a["ad_variant_id"]) for a in (allocation_decision.allocations if allocation_decision else [])]
            if is_single_market:
                primary_ad = (
                    best_seg["ad_variant_id"]
                    if (prop_req.get("wants_video_timestamp") and best_seg and best_seg["ad_variant_id"] in preferred_ads)
                    else (scoped_grounded_ads[0] if scoped_grounded_ads else None)
                )
            else:
                primary_ad = (
                    best_seg["ad_variant_id"]
                    if (prop_req.get("wants_video_timestamp") and best_seg)
                    else (funded_ads[0] if funded_ads else (camp_ads[0] if camp_ads else "current_variant"))
                )
            direction_verb = "lower" if req.objective == "cost_per_outcome" else "higher"
            if primary_ad is None:
                arms = []
                varied = [str(prop_req["test_focus_phrase"])] if prop_req.get("test_focus_phrase") else []
                held_fixed = [f"{target_region or target_scope_id or 'target'} scope"]
            elif prop_req.get("wants_video_timestamp") and best_seg:
                arms = ["current opening", f"opening at {best_seg['timestamp']} ({best_seg['segment_report_id']})"]
                varied = ["opening shot"]
                held_fixed = ["audience", "copy", "CTA", "offer", "placement"]
            elif prop_req.get("wants_framing_isolation"):
                arms = [f"Current {primary_ad} framing", f"Matched alternate cup-count variant of {primary_ad}"]
                varied = ["framing / cup count"]
                held_fixed = ["flavor", "caption", "offer", "audience", "placement"]
            elif prop_req.get("test_focus_phrase"):
                focus_p = str(prop_req["test_focus_phrase"])
                arms = [f"Current {primary_ad}", f"{primary_ad} with {focus_p}"]
                varied = [focus_p]
                held_fixed = ["creative_asset", "audience", "placement"]
            else:
                arms = [f"Current {primary_ad} copy", f"{primary_ad} with revised instruction"]
                varied = ["copy_variant"]
                held_fixed = ["creative_asset", "audience", "placement"]
            decision_rule = (
                f"Switch if the proposed variant achieves {direction_verb} confirmed {req.objective} "
                f"while keeping {req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}%."
            )
            comps.append(
                {
                    "status": "proposed",
                    "comparison_id": None,
                    "arms": arms,
                    "varied": varied,
                    "held_fixed": held_fixed,
                    "decision_rule": decision_rule,
                }
            )

        return comps

    def _build_creative_recommendations_json(
        self,
        bundle: CaseEvidenceBundle,
        creative_gate_result: Dict[str, Any],
        allocation_decision: AllocationDecision,
        interpretation: Dict[str, Any],
        testing_eval: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Build official `creative_recommendations_json` matching `dataset/output_json.md`."""
        recs: List[Dict[str, Any]] = []
        for ev in creative_gate_result.get("evaluations", []):
            if ev.get("verdict") != "non_compliant_confirmed":
                continue
            excl = str(ev.get("exclusion_reason") or "")
            if "caption_only" in excl or "carousel" in excl or "single_image" in excl or "missing_required_media" in excl:
                elem = "format"
            elif "audio" in excl:
                elem = "audio"
            elif "cta" in excl:
                elem = "cta"
            elif "prohibited_text" in excl or "copy" in excl:
                elem = "on_screen_text"
            else:
                elem = "visual_compliance"
            recs.append(
                {
                    "ad_variant_id": ev["ad_variant_id"],
                    "element": elem,
                    "proposed_change": (
                        f"Update creative {ev['ad_variant_id']} for scope {ev['scope_id']} to satisfy slot requirement: "
                        f"{ev.get('original_source_text') or excl}"
                    ),
                    "reference": None,
                    "reason": excl,
                    "source_id": str(ev["limit_id"]),
                }
            )

        prop_req = interpretation.get("proposed_test_request") or {}
        test_cfg = interpretation.get("testing_allowance") or {}
        test_feasibility_unresolved = isinstance(testing_eval, dict) and bool(testing_eval.get("unresolved"))
        funded_ads = [str(a["ad_variant_id"]) for a in allocation_decision.allocations]
        eligible_sids = {s["scope_id"] for s in bundle.scopes if s.get("eligible") == 1}
        elig_camp_ads = sorted(
            {
                str(d["ad_id"])
                for d in bundle.deliveries
                if d["scope_id"] in eligible_sids
                and bundle.ads_by_id.get(d["ad_id"], {}).get("ad_source") == "campaign"
            }
        )
        pref_ads = funded_ads or elig_camp_ads
        target_scope_id = test_cfg.get("target_scope_id") or prop_req.get("target_scope_id")
        target_region = test_cfg.get("target_region") or prop_req.get("target_region")
        is_single_market = bool(target_scope_id or target_region)
        scoped_funded_ads = [
            str(a["ad_variant_id"])
            for a in allocation_decision.allocations
            if target_scope_id and a["scope"]["scope_id"] == target_scope_id
        ]
        scoped_compliant_ads = sorted(
            {
                str(dm["ad_variant_id"])
                for dm in getattr(allocation_decision.recomputed_metrics, "decision_metrics", [])
                if target_scope_id
                and dm["scope"]["scope_id"] == target_scope_id
                and dm["scope"]["scope_id"] in eligible_sids
                and dm.get("secondary", {}).get("meets_limit") is True
                and bundle.ads_by_id.get(dm["ad_variant_id"], {}).get("ad_source") == "campaign"
            }
        )
        scoped_grounded_ads = list(
            dict.fromkeys(scoped_funded_ads + [a for a in scoped_compliant_ads if a not in scoped_funded_ads])
        )
        target_ads_for_test = scoped_grounded_ads if is_single_market else pref_ads

        # Unresolved testing feasibility MUST gate concrete executable creative-test recommendations (Fix C)
        if not test_feasibility_unresolved:
            # Grounded video-segment timestamp recommendation from SQLite video_segment_metrics (case_01, case_34)
            if prop_req.get("wants_video_timestamp") and bundle.video_segments_by_delivery:
                best_seg = _select_best_followup_video_segment(bundle, preferred_ad_ids=target_ads_for_test)
                if best_seg is not None:
                    recs.append(
                        {
                            "ad_variant_id": best_seg["ad_variant_id"],
                            "element": "opening shot",
                            "proposed_change": (
                                f"Test opening with the {best_seg['timestamp']} video segment "
                                f"({best_seg['cta_clicks']}/{best_seg['playbacks_at_start']} CTA clicks)."
                            ),
                            "reference": best_seg["timestamp"],
                            "reason": (
                                f"Segment {best_seg['segment_report_id']} drew {best_seg['cta_clicks']} CTA clicks "
                                f"across {best_seg['playbacks_at_start']} playbacks at start ({best_seg['cta_rate_pct']}%)."
                            ),
                            "source_id": best_seg["segment_report_id"],
                        }
                    )
            elif prop_req.get("wants_visual_crop_test") and target_ads_for_test:
                target_ad = target_ads_for_test[0]
                ad_meta = bundle.ads_by_id.get(target_ad, {})
                media_paths = parse_media_paths(ad_meta.get("media_path"))
                if media_paths:
                    region_label = target_region or target_scope_id or "target market"
                    focus_phrase = prop_req.get("test_focus_phrase") or "larger product crop"
                    recs.append(
                        {
                            "ad_variant_id": target_ad,
                            "element": "visual framing",
                            "proposed_change": (
                                f"Test a {focus_phrase} variant of {target_ad} in {region_label} "
                                "while keeping caption, CTA, offer, placement, and audience fixed."
                            ),
                            "reference": media_paths[0],
                            "reason": f"Requested follow-up visual test ({focus_phrase}) on {target_ad} in {region_label}.",
                            "source_id": target_ad,
                        }
                    )
            elif prop_req.get("wants_prompt_or_copy_test") and target_ads_for_test:
                target_ad = target_ads_for_test[0]
                ad_meta = bundle.ads_by_id.get(target_ad, {})
                ad_copy = str(ad_meta.get("ad_copy") or "").strip()
                if ad_copy:
                    region_label = target_region or target_scope_id or "target market"
                    focus_phrase = prop_req.get("test_focus_phrase") or "copy cue"
                    elem_type = prop_req.get("focus_element_type") or "primary copy"
                    recs.append(
                        {
                            "ad_variant_id": target_ad,
                            "element": elem_type,
                            "proposed_change": (
                                f"Test a revised {target_ad} variant in {region_label} focused on '{focus_phrase}' "
                                "while keeping media asset, placement, CTA, offer, and audience fixed."
                            ),
                            "reference": ad_copy,
                            "reason": f"Requested follow-up test ({focus_phrase}) on {target_ad} in {region_label}.",
                            "source_id": target_ad,
                        }
                    )
            elif prop_req.get("wants_framing_isolation") and target_ads_for_test:
                target_ad = target_ads_for_test[0]
                recs.append(
                    {
                        "ad_variant_id": target_ad,
                        "element": "framing",
                        "proposed_change": (
                            f"Create a matched framing-only test variant of {target_ad} holding drink flavor, "
                            "caption, offer, and placement constant to isolate the framing claim."
                        ),
                        "reference": target_ad,
                        "reason": "Isolates framing without confounding changes.",
                        "source_id": target_ad,
                    }
                )
            elif prop_req.get("wants_copy_edit") and target_ads_for_test:
                target_ad = target_ads_for_test[0]
                recs.append(
                    {
                        "ad_variant_id": target_ad,
                        "element": "primary copy",
                        "proposed_change": (
                            f"Draft a single controlled copy edit on {target_ad} addressing the requested instruction "
                            "while keeping media asset, audience, placement, and CTA fixed."
                        ),
                        "reference": target_ad,
                        "reason": "Controlled single-variable copy test requested.",
                        "source_id": target_ad,
                    }
                )

        # Peer evidence strictly as creative reference inspiration when requested (never funded)
        if prop_req.get("wants_peer_reference"):
            for peer in bundle.peer_evidence:
                pad = peer.get("ad", {})
                pid = pad.get("ad_id")
                if pid:
                    brand = pad.get("brand") or "peer"
                    cta = pad.get("cta")
                    change_desc = (
                        f"Consider peer creative pattern from {brand} ({pid})"
                        + (f" using CTA '{cta}'" if cta else "")
                        + " for future creative testing; peer ad is not eligible for funding."
                    )
                    recs.append(
                        {
                            "ad_variant_id": None,
                            "element": "creative_reference",
                            "proposed_change": change_desc,
                            "reference": str(pid),
                            "reason": "Peer creative evidence is inspiration-only and excluded from client funding.",
                            "source_id": str(pid),
                        }
                    )
        return recs

    def _collect_evidence_refs(
        self,
        bundle: CaseEvidenceBundle,
        creative_gate_result: Dict[str, Any],
    ) -> List[Dict[str, str]]:
        """Build official `evidence_refs_json` as `[{"source_id": ..., "detail": ...}]`."""
        req = bundle.request
        detail_map: Dict[str, str] = {
            f"request:{req.case_id}": (
                f"Marketing request {req.case_id} for {req.campaign_id} "
                f"(as_of={req.as_of}, objective={req.objective}, budget=${_clean_usd(req.budget_usd)})."
            ),
        }
        brief_info = bundle.campaign_brief or {}
        for bkey in ("source_id", "path", "brief_path", "filename"):
            bval = brief_info.get(bkey)
            if bval:
                detail_map[str(bval)] = f"Campaign brief document for {req.campaign_id}."
                detail_map[f"brief:{bval}"] = f"Campaign brief document for {req.campaign_id}."
        for s in bundle.scopes:
            sid = str(s["scope_id"])
            detail_map[sid] = (
                f"Scope {sid} ({s.get('market')}/{s.get('channel')}/{s.get('audience')}, "
                f"eligible={s.get('eligible')})."
            )
        for d in bundle.deliveries:
            did = str(d["delivery_id"])
            detail_map[did] = (
                f"Delivery {did} for {d.get('ad_id')} in {d.get('scope_id')} (spend=${d.get('spend_usd')})."
            )
        for r in bundle.outcome_reports_by_delivery.values():
            rid = str(r["report_id"])
            detail_map[rid] = (
                f"Authoritative outcome report {rid} (reported_on={r.get('reported_on')}, "
                f"qualifying_outcomes={r.get('qualifying_outcomes')})."
            )
        for r in bundle.secondary_reports_by_delivery.values():
            rid = str(r["report_id"])
            detail_map[rid] = (
                f"Authoritative secondary report {rid} for {r.get('metric')} (reported_on={r.get('reported_on')})."
            )
        for rlist in bundle.other_secondary_reports_by_delivery.values():
            for r in rlist:
                rid = str(r["report_id"])
                detail_map[rid] = (
                    f"Additional secondary report {rid} for {r.get('metric')} (reported_on={r.get('reported_on')})."
                )
        for lim in bundle.active_ad_limits.values():
            lid = str(lim["limit_id"])
            detail_map[lid] = (
                f"Active ad limit {lid} on ({lim.get('scope_id')},{lim.get('ad_id')}) "
                f"effective {lim.get('effective_on')}."
            )
        for lim in bundle.future_scheduled_ad_limits:
            lid = str(lim["limit_id"])
            detail_map[lid] = (
                f"Future ad limit {lid} effective {lim.get('effective_on')} (> as_of {req.as_of}, not active)."
            )
        for cid, ab in bundle.ab_tests.items():
            detail_map[str(cid)] = f"A/B comparison {cid} (reported_on={ab.get('reported_on')})."
        for aid, ad in bundle.ads_by_id.items():
            detail_map[str(aid)] = (
                f"Ad record {aid} (source={ad.get('ad_source')}, campaign={ad.get('campaign_id')})."
            )

        refs_out: List[Dict[str, str]] = []
        seen: set[str] = set()
        for raw_id in bundle.retrieved_source_ids:
            sid = str(raw_id)
            if sid in seen:
                continue
            seen.add(sid)
            refs_out.append(
                {
                    "source_id": sid,
                    "detail": detail_map.get(sid, f"Retrieved evidence record {sid} as of {req.as_of}."),
                }
            )
        for ev in creative_gate_result.get("evaluations", []):
            for asset_id in ev.get("asset_ids", []):
                cid = f"creative_asset:{asset_id}"
                if cid in seen:
                    continue
                seen.add(cid)
                refs_out.append(
                    {
                        "source_id": cid,
                        "detail": (
                            f"Creative index asset {asset_id} evaluated for {ev['ad_variant_id']} "
                            f"under mode '{creative_gate_result['index_inspection_mode']}'."
                        ),
                    }
                )
        return refs_out

    def _build_rationale(
        self,
        *,
        req: MarketingRequest,
        decision_status: str,
        allocation_decision: AllocationDecision,
        creative_gate_result: Dict[str, Any],
        safety_audit: Dict[str, Any],
        testing_eval: Optional[Dict[str, Any]],
        required_phase2_extension: Optional[Dict[str, Any]],
    ) -> str:
        parts: List[str] = [
            f"Case {req.case_id} (as_of={req.as_of}, objective={req.objective}, "
            f"budget=${_clean_usd(req.budget_usd)}, mode={allocation_decision.allocation_mode}, "
            f"status={decision_status})."
        ]
        if allocation_decision.allocations:
            alloc_str = ", ".join(
                f"{a['ad_variant_id']} in {a['scope']['scope_id']}=${_clean_usd(a['allocation_usd'])}"
                for a in allocation_decision.allocations
            )
            parts.append(
                f"Allocated: {alloc_str}; unallocated=${_clean_usd(allocation_decision.unallocated_budget_usd)}."
            )
        else:
            parts.append(
                f"No compliant campaign candidates funded; unallocated=${_clean_usd(allocation_decision.unallocated_budget_usd)}."
            )
        if safety_audit.get("dual_safety_results"):
            failed_ds = [r for r in safety_audit["dual_safety_results"] if not r["passes"]]
            parts.append(
                f"Dual safety check evaluated across {len(safety_audit['dual_safety_results'])} placement(s) "
                f"({len(failed_ds)} excluded)."
            )
        if safety_audit.get("worst_case_results"):
            for wb in safety_audit["worst_case_results"]:
                parts.append(
                    f"Worst-case bound on {wb.get('ad_variant_id')}: "
                    f"best={wb['best_case_pct']}%, worst={wb['worst_case_pct']}% vs limit {wb['limit_pct']}% "
                    f"(action={wb['orchestrator_action']})."
                )
        if creative_gate_result.get("active_restriction_count", 0) > 0:
            parts.append(
                f"Creative gate evaluated {creative_gate_result['active_restriction_count']} active slot rule(s) "
                f"under index mode '{creative_gate_result['index_inspection_mode']}' "
                f"({len(creative_gate_result['excluded_candidates'])} excluded)."
            )
        if testing_eval is not None:
            if testing_eval.get("unresolved"):
                parts.append(
                    f"Post-rollout test budget check: unresolved ({testing_eval.get('unresolved_reason')}), "
                    f"available=${testing_eval['available_for_test_usd']}, fits_budget=None, feasible=None."
                )
            else:
                parts.append(
                    f"Post-rollout test budget check: estimated=${testing_eval['estimated_cost_usd']}, "
                    f"available=${testing_eval['available_for_test_usd']}, fits_budget={testing_eval['fits_budget']}."
                )
        if required_phase2_extension is not None:
            parts.append(
                "Frozen Phase 2 interface extension required to authorize proven worst-case bound on pending secondary cohort."
            )
        return " ".join(parts)

    # ------------------------------------------------------------------
    # Full 10-step execution entry point
    # ------------------------------------------------------------------
    def orchestrate_case(
        self,
        request: MarketingRequest,
        *,
        trace_logger: Optional[EvidenceTraceLogger] = None,
        force_model_interpretation: bool = False,
        allow_deterministic_fallback: bool = True,
    ) -> OrchestratedDecision:
        """Execute the full 10-step auditable orchestration pipeline for one case."""
        # Step 1: Parse request and objective
        parsed_req = self._parse_request_and_objective(request)

        # Step 2: Phase 1 temporal evidence retrieval
        bundle = self._retrieve_temporal_evidence(request)

        # Step 3: Extract relevant brief passages
        brief_passages = self._extract_brief_passages(bundle)

        # Step 4: Structured interpretation (deterministic + optional verified LLM)
        det_interp = build_deterministic_interpretation(bundle)
        det_valid, det_errors = validate_interpretation_payload(det_interp)
        if not det_valid:
            raise RuntimeError(f"Deterministic interpretation schema self-check failed: {det_errors}")

        needs_sem, sem_reasons = self._needs_semantic_interpretation(
            bundle, det_interp, force_model=force_model_interpretation
        )
        model_res: ModelInterpretationResult = self._llm_interpreter.interpret(
            bundle,
            det_interp,
            requires_semantic_interpretation=needs_sem,
            allow_deterministic_fallback=allow_deterministic_fallback,
        )

        llm_verification_audit: Dict[str, Any] = {
            "semantic_interpretation_required": needs_sem,
            "semantic_trigger_reasons": sem_reasons,
            "llm_output_verified": False,
            "accepted_llm_additions": [],
            "rejected_llm_claims": [],
        }
        final_interp = det_interp
        if model_res.status == "parsed_and_valid" and model_res.interpretation is not None:
            final_interp, ver_audit = self._verify_and_merge_llm_interpretation(
                bundle, det_interp, model_res.interpretation
            )
            llm_verification_audit.update(ver_audit)

        # Step 5: Phase 3 creative evidence lookup & compliance gates
        creative_gate_result = self._creative_gate.evaluate_case_creative_gates(
            bundle,
            final_interp.get("creative_and_placement_restrictions", []),
        )

        # Compute base Phase 1 metrics (incorporated with verified per-ad outcome values if net_value)
        verified_per_ad_vals: Dict[str, float] = {
            k: float(v)
            for k, v in (final_interp["outcome_economics"].get("per_ad_outcome_values_usd") or {}).items()
            if v is not None
        }
        base_metrics = self._metrics_engine.compute_case_metrics(
            bundle,
            per_ad_outcome_values_usd=verified_per_ad_vals or None,
        )

        # Step 6: Secondary safety checks & worst-case pending bounds
        safety_audit = self._evaluate_secondary_and_safety_constraints(
            bundle, base_metrics, final_interp
        )

        # Step 7: Build frozen Phase 2 allocator inputs
        combined_exclusions: Dict[Tuple[str, str], str] = {}
        combined_exclusions.update(creative_gate_result["excluded_candidates"])
        combined_exclusions.update(safety_audit["excluded_candidates"])

        fixed_bundle_opts_raw = final_interp.get("fixed_bundle_options") or []
        fixed_bundle_opts = to_fixed_bundle_options(fixed_bundle_opts_raw) if fixed_bundle_opts_raw else None
        per_scope_sec_limit = final_interp["secondary_constraints"].get("per_scope_limit_pct")

        # Step 8: Execute frozen Phase 2 deterministic allocator (LLM NEVER mutates output after this!)
        allocation_decision = self._allocator.allocate_case(
            bundle=bundle,
            metrics=base_metrics,
            per_ad_outcome_values_usd=verified_per_ad_vals or None,
            excluded_candidates=combined_exclusions or None,
            fixed_bundle_options=fixed_bundle_opts,
            per_scope_secondary_limit_pct=per_scope_sec_limit,
        )

        # Step 9: Post-allocation testing allowance (2G: multi-slot + single-slot) & strict validation status
        testing_eval: Optional[Dict[str, Any]] = None
        test_cfg = final_interp.get("testing_allowance")
        if isinstance(test_cfg, dict) and test_cfg.get("multi_slot") and test_cfg.get("slot_alternatives"):
            slot_evaluations: List[Dict[str, Any]] = []
            for slot in test_cfg["slot_alternatives"]:
                s_budget = evaluate_test_budget_allowance(
                    unallocated_budget_usd=allocation_decision.unallocated_budget_usd,
                    arm_cost_usd=float(slot["arm_cost_usd"]),
                    num_arms=int(slot.get("num_arms", 2)),
                    one_time_fee_usd=float(slot.get("one_time_fee_usd", 0.0)),
                )
                s_cap_ok = slot.get("fits_capacity") is not False
                s_dead_ok = slot.get("fits_deadline") is not False
                s_feasible = bool(s_budget["fits_budget"]) and s_cap_ok and s_dead_ok
                slot_evaluations.append(
                    {
                        **s_budget,
                        "slot_name": slot["slot_name"],
                        "target_per_arm": slot.get("target_per_arm"),
                        "available_per_arm": slot.get("available_per_arm"),
                        "daily_cap_per_arm": slot.get("daily_cap_per_arm"),
                        "delivery_days": slot.get("delivery_days"),
                        "review_days": slot.get("review_days"),
                        "start_date": slot.get("start_date"),
                        "result_deadline": slot.get("result_deadline"),
                        "earliest_result_date": slot.get("earliest_result_date"),
                        "fits_capacity": slot.get("fits_capacity"),
                        "fits_deadline": slot.get("fits_deadline"),
                        "feasible": s_feasible,
                    }
                )
            feasible_slots = [s for s in slot_evaluations if s["feasible"]]
            if feasible_slots:
                chosen = max(
                    feasible_slots,
                    key=lambda s: (int(s.get("target_per_arm") or 0), -float(s["estimated_cost_usd"])),
                )
                selected_slot_name: Optional[str] = str(chosen["slot_name"])
            else:
                chosen = max(
                    slot_evaluations,
                    key=lambda s: (int(bool(s["fits_budget"])), int(s.get("target_per_arm") or 0)),
                )
                selected_slot_name = None

            testing_eval = {
                "estimated_cost_usd": chosen["estimated_cost_usd"],
                "available_for_test_usd": chosen["available_for_test_usd"],
                "fits_budget": chosen["fits_budget"],
                "surplus_usd": chosen["surplus_usd"],
                "shortfall_usd": chosen["shortfall_usd"],
                "deducted_from_unallocated_budget": False,
                "multi_slot": True,
                "selected_slot": selected_slot_name,
                "feasible": bool(feasible_slots),
                "target_per_arm": chosen.get("target_per_arm"),
                "available_per_arm": chosen.get("available_per_arm"),
                "earliest_result_date": chosen.get("earliest_result_date"),
                "result_deadline": chosen.get("result_deadline"),
                "fits_capacity": chosen.get("fits_capacity"),
                "fits_deadline": chosen.get("fits_deadline"),
                "slot_evaluations": slot_evaluations,
            }
        elif isinstance(test_cfg, dict):
            arm_cost_val = test_cfg.get("arm_cost_usd")
            total_cost_val = test_cfg.get("total_test_cost_usd")
            num_arms_val = test_cfg.get("num_arms")
            one_time_fee_raw = test_cfg.get("one_time_fee_usd")
            one_time_fee_val = float(one_time_fee_raw) if one_time_fee_raw is not None else 0.0
            if (
                test_cfg.get("unresolved")
                or arm_cost_val is None
                or num_arms_val is None
            ):
                testing_eval = {
                    "estimated_cost_usd": None,
                    "available_for_test_usd": _clean_usd(allocation_decision.unallocated_budget_usd),
                    "fits_budget": None,
                    "surplus_usd": None,
                    "shortfall_usd": None,
                    "deducted_from_unallocated_budget": False,
                    "arm_cost_usd": _clean_usd(float(arm_cost_val)) if arm_cost_val is not None else None,
                    "num_arms": int(num_arms_val) if num_arms_val is not None else None,
                    "one_time_fee_usd": _clean_usd(one_time_fee_val) if one_time_fee_raw is not None else None,
                    "multi_slot": False,
                    "target_per_arm": test_cfg.get("target_per_arm"),
                    "available_per_arm": test_cfg.get("available_per_arm"),
                    "earliest_result_date": test_cfg.get("earliest_result_date"),
                    "result_deadline": test_cfg.get("result_deadline"),
                    "fits_capacity": test_cfg.get("fits_capacity"),
                    "fits_deadline": test_cfg.get("fits_deadline"),
                    "feasible": None,
                    "unresolved": True,
                    "unresolved_reason": test_cfg.get("unresolved_reason") or "missing_or_ambiguous_test_terms",
                }
            else:
                eff_arm_cost = (
                    float(total_cost_val) / float(num_arms_val)
                    if total_cost_val is not None and int(num_arms_val) > 0
                    else float(arm_cost_val)
                )
                base_teval = evaluate_test_budget_allowance(
                    unallocated_budget_usd=allocation_decision.unallocated_budget_usd,
                    arm_cost_usd=eff_arm_cost,
                    num_arms=int(num_arms_val),
                    one_time_fee_usd=one_time_fee_val,
                )
                t_cap_ok = test_cfg.get("fits_capacity") is not False
                t_dead_ok = test_cfg.get("fits_deadline") is not False
                testing_eval = {
                    **base_teval,
                    "deducted_from_unallocated_budget": False,
                    "arm_cost_usd": _clean_usd(eff_arm_cost),
                    "num_arms": int(num_arms_val),
                    "one_time_fee_usd": _clean_usd(one_time_fee_val),
                    "multi_slot": False,
                    "target_per_arm": test_cfg.get("target_per_arm"),
                    "available_per_arm": test_cfg.get("available_per_arm"),
                    "earliest_result_date": test_cfg.get("earliest_result_date"),
                    "result_deadline": test_cfg.get("result_deadline"),
                    "fits_capacity": test_cfg.get("fits_capacity"),
                    "fits_deadline": test_cfg.get("fits_deadline"),
                    "feasible": bool(base_teval["fits_budget"]) and t_cap_ok and t_dead_ok,
                    "unresolved": False,
                    "unresolved_reason": None,
                }

        required_phase2_ext = safety_audit.get("required_phase2_extension")
        unresolved_assumptions: List[str] = list(allocation_decision.unresolved_assumptions)
        unresolved_assumptions.extend(creative_gate_result.get("unresolved_observations", []))
        unresolved_assumptions.extend(safety_audit.get("unresolved_notes", []))
        if isinstance(testing_eval, dict) and testing_eval.get("unresolved"):
            unresolved_assumptions.append(
                f"testing_allowance_unresolved:{testing_eval.get('unresolved_reason')}"
            )
        if isinstance(test_cfg, dict) and test_cfg.get("unresolved_target_region"):
            unresolved_assumptions.append(
                f"single_market_test_arms_ungrounded:{test_cfg['unresolved_target_region']}"
            )
        if model_res.status in ("model_unavailable_unresolved", "failed_invalid_output"):
            unresolved_assumptions.extend(model_res.errors)
        unresolved_assumptions = list(dict.fromkeys(unresolved_assumptions))

        # Determine final auditable decision status & concurrent unresolved flags (never hide blockers!)
        unresolved_status_flags: List[str] = []
        if required_phase2_ext is not None:
            unresolved_status_flags.append("phase2_interface_extension_required")
        if model_res.status == "failed_invalid_output" and needs_sem:
            unresolved_status_flags.append("invalid_model_output")
        if model_res.status == "model_unavailable_unresolved" and needs_sem:
            unresolved_status_flags.append("model_unavailable")
        if creative_gate_result.get("has_unresolved_creative_evidence"):
            unresolved_status_flags.append("creative_evidence_unresolved")
        if isinstance(testing_eval, dict) and testing_eval.get("unresolved"):
            unresolved_status_flags.append("testing_feasibility_unresolved")

        flag_to_single_status = {
            "phase2_interface_extension_required": "unresolved_phase2_interface_extension_required",
            "invalid_model_output": "unresolved_invalid_model_output",
            "model_unavailable": "unresolved_model_unavailable",
            "creative_evidence_unresolved": "unresolved_creative_evidence",
            "testing_feasibility_unresolved": "unresolved_testing_feasibility",
        }
        if not allocation_decision.validation.get("passed", False):
            decision_status = "failed_validation"
        elif len(unresolved_status_flags) > 1:
            decision_status = "unresolved_multiple_blockers"
        elif len(unresolved_status_flags) == 1:
            decision_status = flag_to_single_status[unresolved_status_flags[0]]
        else:
            decision_status = "resolved"

        assert decision_status in VALID_DECISION_STATUSES

        # Step 10: Assemble complete `output_json.md`-compliant decision & append-only trace
        allocations_json = allocation_decision.to_output_allocations_json()
        unallocated_clean = _clean_usd(allocation_decision.unallocated_budget_usd)
        official_decision_metrics_json = self._build_official_decision_metrics_json(
            bundle, allocation_decision, final_interp
        )
        comparisons_json = self._build_comparisons_json(
            bundle, allocation_decision.recomputed_metrics, testing_eval, final_interp, allocation_decision
        )
        creative_recs_json = self._build_creative_recommendations_json(
            bundle, creative_gate_result, allocation_decision, final_interp, testing_eval=testing_eval
        )
        evidence_refs_json = self._collect_evidence_refs(bundle, creative_gate_result)
        rationale = self._build_rationale(
            req=request,
            decision_status=decision_status,
            allocation_decision=allocation_decision,
            creative_gate_result=creative_gate_result,
            safety_audit=safety_audit,
            testing_eval=testing_eval,
            required_phase2_extension=required_phase2_ext,
        )

        # Serializable audit copies (convert tuple keys to strings for JSON tracing)
        creative_gate_audit_serializable = dict(creative_gate_result)
        creative_gate_audit_serializable["excluded_candidates"] = {
            f"{sid}|{aid}": rsn for (sid, aid), rsn in sorted(creative_gate_result["excluded_candidates"].items())
        }
        safety_audit_serializable = dict(safety_audit)
        safety_audit_serializable["excluded_candidates"] = {
            f"{sid}|{aid}": rsn for (sid, aid), rsn in sorted(safety_audit["excluded_candidates"].items())
        }

        decision = OrchestratedDecision(
            case_id=request.case_id,
            campaign_id=request.campaign_id,
            as_of=request.as_of,
            objective=request.objective,
            budget_usd=_round2(request.budget_usd),
            decision_status=decision_status,
            allocations_json=allocations_json,
            unallocated_budget_usd=unallocated_clean,
            decision_metrics_json=official_decision_metrics_json,
            comparisons_json=comparisons_json,
            creative_recommendations_json=creative_recs_json,
            evidence_refs_json=evidence_refs_json,
            rationale=rationale,
            allocation_decision=allocation_decision,
            interpretation=final_interp,
            brief_passages=brief_passages,
            model_audit=model_res.to_audit_dict(),
            llm_verification_audit=llm_verification_audit,
            creative_gate_audit=creative_gate_audit_serializable,
            safety_audit=safety_audit_serializable,
            testing_allowance_evaluation=testing_eval,
            required_phase2_extension=required_phase2_ext,
            unresolved_assumptions=unresolved_assumptions,
            unresolved_status_flags=unresolved_status_flags,
        )

        if trace_logger is not None:
            trace_logger.append_event(
                case_id=request.case_id,
                stage="phase4_orchestration",
                event_type="orchestrated_decision",
                tool=ORCHESTRATOR_VERSION,
                payload={
                    "orchestrator_version": ORCHESTRATOR_VERSION,
                    "schema_version": SCHEMA_VERSION,
                    "parsed_request": parsed_req,
                    "decision_status": decision_status,
                    "unresolved_status_flags": unresolved_status_flags,
                    "brief_passage_count": len(brief_passages),
                    "extracted_constraint_count": len(final_interp.get("extracted_constraints", [])),
                    "model_audit": decision.model_audit,
                    "llm_verification_audit": decision.llm_verification_audit,
                    "creative_gate_audit": {
                        "index_inspection_mode": creative_gate_audit_serializable["index_inspection_mode"],
                        "active_restriction_count": creative_gate_audit_serializable["active_restriction_count"],
                        "excluded_candidates": creative_gate_audit_serializable["excluded_candidates"],
                        "has_unresolved_creative_evidence": creative_gate_audit_serializable[
                            "has_unresolved_creative_evidence"
                        ],
                        "authorizes_funding": False,
                    },
                    "safety_audit": safety_audit_serializable,
                    "allocator_inputs": {
                        "allocation_mode": allocation_decision.allocation_mode,
                        "excluded_candidates": {
                            f"{sid}|{aid}": rsn for (sid, aid), rsn in sorted(combined_exclusions.items())
                        },
                        "fixed_bundle_option_ids": [o.option_id for o in (fixed_bundle_opts or [])],
                        "per_scope_secondary_limit_pct": per_scope_sec_limit,
                        "per_ad_outcome_values_usd": verified_per_ad_vals,
                    },
                    "allocations_json": allocations_json,
                    "unallocated_budget_usd": unallocated_clean,
                    "validation": allocation_decision.validation,
                    "testing_allowance_evaluation": testing_eval,
                    "required_phase2_extension": required_phase2_ext,
                    "unresolved_assumptions": unresolved_assumptions,
                },
            )

        return decision
