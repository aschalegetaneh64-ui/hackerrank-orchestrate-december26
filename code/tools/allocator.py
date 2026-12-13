"""Deterministic budget allocation, cap resolution, and feasibility engine.

Converts validated Phase 1 evidence (`CaseEvidenceBundle`) and metrics (`ComputedCaseMetrics`)
into feasible, budget-reconciled funding allocations across all three challenge objectives:
- `cost_per_outcome`
- `net_value`
- `max_confirmed_outcomes`

Enforces strictly:
- Eligible scopes only (`scope.eligible == 1`)
- Campaign ads only (`ad_source == "campaign"`; peer ads can never be funded)
- Active spending limits (`reported_on <= as_of` and `effective_on <= as_of`)
- Remaining fulfillment capacity (`remaining_capacity`), explicitly distinguishing authoritative
  hard USD caps from historical-CPO estimated spend caps
- Confirmed primary metrics and passing (`meets_limit is True`) secondary limits
- Reservation-only full-budget `net_value` alternatives (at most one, positive net value required)
- Indivisible complete-block `max_confirmed_outcomes` reservations (at most one, no partial blocks)
- Fixed combinatorial bundle plans with both `exclusive_group` and symmetric pairwise `conflicts_with`
- Cent-exact budget reconciliation: `sum(allocation_usd) + unallocated_budget_usd == budget_usd`
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from code.tools.db_tools import MarketingRequest
from code.tools.evidence_retriever import CaseEvidenceBundle
from code.tools.metrics_engine import ComputedCaseMetrics, MetricsEngine


_EPS: float = 1e-9

# Pattern for question-embedded signed contribution terms, e.g.:
# "The signed contribution terms published and effective on 2026-12-15 are $22 per qualifying unit for ad_09 and $25 for ad_11."
_Q_EFFECTIVE_DATE_RE = re.compile(
    r"signed contribution terms published and effective on (\d{4}-\d{2}-\d{2})\s+are\s+([^.]+)\.",
    re.IGNORECASE,
)
_Q_AD_CONTRIB_PAIR_RE = re.compile(
    r"\$([0-9]+(?:\.[0-9]+)?)\s*(?:per qualifying (?:unit|order)\s*)?for\s+(ad_\d+)",
    re.IGNORECASE,
)
# Pattern for ad_limits.reason signed finance contribution, e.g.:
# "Contribution is $9.20 per qualifying order, after merchandise and fulfillment costs and before the per-order incentive."
_LIM_CONTRIB_RE = re.compile(
    r"Contribution is \$([0-9]+(?:\.[0-9]+)?)\s+per qualifying (?:order|unit)",
    re.IGNORECASE,
)


def _round2(value: float) -> float:
    val = round(float(value), 2)
    return 0.0 if abs(val) < _EPS else val


def _clean_usd(value: float) -> Any:
    """Return int when exact whole dollar, otherwise 2-decimal float (matches sample_output.csv)."""
    r = _round2(value)
    if abs(r - round(r)) < _EPS:
        return int(round(r))
    return r


def _id_num_key(raw_id: str) -> Tuple[str, int, str]:
    m = re.match(r"^(.*?)(\d+)$", str(raw_id))
    if m:
        return (m.group(1), int(m.group(2)), str(raw_id))
    return (str(raw_id), -1, str(raw_id))


def _build_symmetric_conflict_map(options: Sequence["FixedBundleOption"]) -> Dict[str, Set[str]]:
    """Build symmetric pairwise conflict adjacency map across FixedBundleOption IDs."""
    conflict_map: Dict[str, Set[str]] = {opt.option_id: set() for opt in options}
    for opt in options:
        for other_id in opt.conflicts_with:
            if other_id == opt.option_id:
                continue
            conflict_map[opt.option_id].add(other_id)
            if other_id in conflict_map:
                conflict_map[other_id].add(opt.option_id)
    return conflict_map


@dataclass(frozen=True)
class QuestionEconomicsContext:
    """Deterministically extracted economic rules and reservation modes from request + active limits."""

    allocation_mode: str  # "standard", "reservation_net_value", "indivisible_block_outcomes"
    per_ad_outcome_values_usd: Dict[str, float] = field(default_factory=dict)
    per_scope_ad_contribution_usd: Dict[Tuple[str, str], float] = field(default_factory=dict)
    question_terms_effective_on: Optional[str] = None
    question_terms_post_cutoff: bool = False
    requires_positive_net_value: bool = True
    notes: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class FixedBundleLeg:
    """One (scope_id, ad_variant_id) spend leg inside a fixed non-proratable bundle option."""

    scope_id: str
    ad_variant_id: str
    allocation_usd: float
    projected_outcomes: int
    projected_secondary_numerator: int
    projected_secondary_denominator: int


@dataclass(frozen=True)
class FixedBundleOption:
    """One discrete, non-proratable booking option (e.g. standalone buy or multi-market bundle).

    Supports both:
    - `exclusive_group`: transitive mutual exclusion (options sharing the same non-None group cannot coexist).
    - `conflicts_with`: explicit pairwise conflicts enforced symmetrically even if declared on only one side.
    """

    option_id: str
    label: str
    legs: Tuple[FixedBundleLeg, ...]
    exclusive_group: Optional[str] = None
    conflicts_with: Tuple[str, ...] = ()


@dataclass
class AllocationDecision:
    """Complete deterministic allocation output, audit trail, and validation checks for one case."""

    case_id: str
    objective: str
    allocation_mode: str
    budget_usd: float
    allocations: List[Dict[str, Any]]
    unallocated_budget_usd: float
    candidates_considered: List[Dict[str, Any]]
    rejected_candidates: List[Dict[str, Any]]
    applicable_caps: Dict[str, Any]
    validation: Dict[str, Any]
    recomputed_metrics: ComputedCaseMetrics
    economics_context: QuestionEconomicsContext
    unresolved_assumptions: List[str] = field(default_factory=list)

    def to_output_allocations_json(self) -> List[Dict[str, Any]]:
        """Serialize allocations in exact `output_json.md` format."""
        return [
            {
                "ad_variant_id": a["ad_variant_id"],
                "scope": {"scope_id": a["scope"]["scope_id"]},
                "allocation_usd": _clean_usd(a["allocation_usd"]),
            }
            for a in self.allocations
        ]


def extract_question_economics(
    request: MarketingRequest,
    bundle: CaseEvidenceBundle,
) -> QuestionEconomicsContext:
    """Deterministically extract signed per-ad contribution terms and reservation modes.

    Strictly respects `request.as_of` for any dated terms in the question text and reads
    reservation terms only from `bundle.active_ad_limits` (which already enforces
    `reported_on <= as_of` and `effective_on <= as_of`). Never invents missing values.
    """
    q = request.question or ""
    q_lower = q.lower()
    notes: List[str] = []

    per_ad_vals: Dict[str, float] = {}
    q_eff_date: Optional[str] = None
    q_post_cutoff = False

    eff_match = _Q_EFFECTIVE_DATE_RE.search(q)
    if eff_match:
        q_eff_date = eff_match.group(1)
        clause = eff_match.group(2)
        if q_eff_date > request.as_of:
            q_post_cutoff = True
            notes.append(
                f"Question contribution terms effective {q_eff_date} > as_of {request.as_of}; ignored."
            )
        else:
            for val_str, ad_id in _Q_AD_CONTRIB_PAIR_RE.findall(clause):
                per_ad_vals[ad_id] = float(val_str)
            if per_ad_vals:
                notes.append(
                    f"Loaded question signed contribution terms effective {q_eff_date}: {per_ad_vals}"
                )

    per_scope_ad_contrib: Dict[Tuple[str, str], float] = {}
    has_indivisible_limit = False
    for key, lim in sorted(bundle.active_ad_limits.items()):
        reason = str(lim.get("reason") or "")
        cm = _LIM_CONTRIB_RE.search(reason)
        if cm:
            per_scope_ad_contrib[key] = float(cm.group(1))
        if "indivisible" in reason.lower() or "no partial placement" in reason.lower():
            has_indivisible_limit = True

    is_full_budget_nv_res = (
        request.objective == "net_value"
        and (
            "full-budget alternatives" in q_lower
            or ("reservation price" in q_lower and "at most one" in q_lower)
        )
    )
    is_indivisible_block_outcomes = (
        request.objective == "max_confirmed_outcomes"
        and (
            ("complete block" in q_lower and "no partial" in q_lower)
            or (has_indivisible_limit and "at most one" in q_lower)
        )
    )

    if is_full_budget_nv_res:
        mode = "reservation_net_value"
        notes.append("Detected full-budget mutually exclusive net_value reservation mode.")
    elif is_indivisible_block_outcomes:
        mode = "indivisible_block_outcomes"
        notes.append("Detected indivisible complete-block max_confirmed_outcomes reservation mode.")
    else:
        mode = "standard"

    return QuestionEconomicsContext(
        allocation_mode=mode,
        per_ad_outcome_values_usd=per_ad_vals,
        per_scope_ad_contribution_usd=per_scope_ad_contrib,
        question_terms_effective_on=q_eff_date,
        question_terms_post_cutoff=q_post_cutoff,
        requires_positive_net_value=(request.objective == "net_value"),
        notes=notes,
    )


def evaluate_test_budget_allowance(
    unallocated_budget_usd: float,
    arm_cost_usd: float,
    num_arms: int = 2,
    one_time_fee_usd: float = 0.0,
) -> Dict[str, Any]:
    """Evaluate proposed A/B test cost against post-rollout unallocated budget.

    Per `problem_statement.md`, proposed test costs are NEVER deducted from
    `unallocated_budget_usd`; instead `available_for_test_usd == unallocated_budget_usd`.
    """
    if num_arms < 1 or arm_cost_usd < 0 or one_time_fee_usd < 0:
        raise ValueError("Test cost inputs must be non-negative with num_arms >= 1.")
    estimated = _round2(float(arm_cost_usd) * int(num_arms) + float(one_time_fee_usd))
    available = _round2(float(unallocated_budget_usd))
    surplus = _round2(available - estimated)
    shortfall = _round2(max(0.0, estimated - available))
    return {
        "estimated_cost_usd": _clean_usd(estimated),
        "available_for_test_usd": _clean_usd(available),
        "fits_budget": bool(available + _EPS >= estimated),
        "surplus_usd": _clean_usd(max(0.0, surplus)),
        "shortfall_usd": _clean_usd(shortfall),
    }


class BudgetAllocator:
    """Deterministic allocation and cap enforcement engine."""

    def __init__(self, metrics_engine: Optional[MetricsEngine] = None) -> None:
        self._metrics_engine = metrics_engine or MetricsEngine()

    def allocate_case(
        self,
        bundle: CaseEvidenceBundle,
        metrics: Optional[ComputedCaseMetrics] = None,
        per_ad_outcome_values_usd: Optional[Dict[str, float]] = None,
        excluded_candidates: Optional[Dict[Tuple[str, str], str]] = None,
        fixed_bundle_options: Optional[Sequence[FixedBundleOption]] = None,
        per_scope_secondary_limit_pct: Optional[float] = None,
    ) -> AllocationDecision:
        """Compute deterministic, cap-compliant allocations for one case.

        Args:
            bundle: Phase 1 temporally clean `CaseEvidenceBundle`.
            metrics: Optional precomputed `ComputedCaseMetrics`. Recomputed automatically if
                question-embedded or caller-supplied per-ad contribution terms apply.
            per_ad_outcome_values_usd: Optional explicit caller override for per-ad unit values.
            excluded_candidates: Optional downstream exclusions keyed by `(scope_id, ad_id)`
                mapping to a reason string (e.g., creative/slot compliance exclusions in Phase 4).
            fixed_bundle_options: Optional discrete combinatorial bundle options for bundle cases.
            per_scope_secondary_limit_pct: Optional per-market secondary ceiling in bundle mode.
        """
        req = bundle.request
        econ = extract_question_economics(req, bundle)
        explicit_per_ad_vals: Dict[str, float] = {
            k: float(v) for k, v in (per_ad_outcome_values_usd or {}).items() if v is not None
        }
        merged_per_ad_vals: Dict[str, float] = dict(econ.per_ad_outcome_values_usd)
        merged_per_ad_vals.update(explicit_per_ad_vals)

        # Ensure metrics incorporate any active per-ad outcome values when objective == net_value
        if metrics is None or (merged_per_ad_vals and req.objective == "net_value"):
            effective_metrics = self._metrics_engine.compute_case_metrics(
                bundle, per_ad_outcome_values_usd=merged_per_ad_vals or None
            )
        else:
            effective_metrics = metrics

        exclusions = dict(excluded_candidates or {})
        scope_by_id = {s["scope_id"]: s for s in bundle.scopes}
        unresolved_assumptions: List[str] = list(effective_metrics.unresolved_semantics)

        applicable_caps = self._build_applicable_caps_summary(bundle, scope_by_id)

        # Dispatch to combinatorial fixed-bundle solver if structured options were provided
        if fixed_bundle_options is not None:
            return self._allocate_fixed_bundles(
                bundle=bundle,
                metrics=effective_metrics,
                econ=econ,
                scope_by_id=scope_by_id,
                applicable_caps=applicable_caps,
                options=list(fixed_bundle_options),
                per_scope_secondary_limit_pct=per_scope_secondary_limit_pct,
                unresolved_assumptions=unresolved_assumptions,
            )

        # Evaluate every observed placement candidate (eligible + ineligible)
        candidates_considered: List[Dict[str, Any]] = []
        rejected_candidates: List[Dict[str, Any]] = []
        eligible_pool: List[Dict[str, Any]] = []

        all_placements = list(effective_metrics.decision_metrics) + list(
            effective_metrics.ineligible_scope_metrics
        )

        for dm in all_placements:
            sid = dm["scope"]["scope_id"]
            aid = dm["ad_variant_id"]
            key = (sid, aid)

            scope_row = scope_by_id.get(sid)
            ad_meta = bundle.ads_by_id.get(aid, {})
            active_lim = bundle.active_ad_limits.get(key)

            cand_eval = self._evaluate_candidate(
                req=req,
                dm=dm,
                scope_row=scope_row,
                ad_meta=ad_meta,
                active_lim=active_lim,
                econ=econ,
                merged_per_ad_vals=merged_per_ad_vals,
                explicit_per_ad_vals=explicit_per_ad_vals,
                exclusion_reason=exclusions.get(key),
                unresolved_assumptions=unresolved_assumptions,
            )
            candidates_considered.append(cand_eval)
            if cand_eval["eligible_for_funding"]:
                eligible_pool.append(cand_eval)
            else:
                rejected_candidates.append(
                    {
                        "scope_id": sid,
                        "ad_variant_id": aid,
                        "reasons": list(cand_eval["rejection_reasons"]),
                    }
                )

        # Record peer ads explicitly as non-fundable in audit trail (never enter eligible_pool)
        for peer in bundle.peer_evidence:
            peer_ad = peer.get("ad", {})
            peer_aid = peer_ad.get("ad_id")
            if peer_aid:
                peer_entry = {
                    "scope_id": None,
                    "ad_variant_id": peer_aid,
                    "ad_source": peer_ad.get("ad_source", "peer"),
                    "eligible_for_funding": False,
                    "rejection_reasons": ["non_campaign_peer_ad"],
                }
                candidates_considered.append(peer_entry)
                rejected_candidates.append(
                    {
                        "scope_id": None,
                        "ad_variant_id": peer_aid,
                        "reasons": ["non_campaign_peer_ad"],
                    }
                )

        # Execute mode-specific allocation
        if req.budget_usd <= _EPS:
            allocations: List[Dict[str, Any]] = []
            for c in eligible_pool:
                c["allocated_usd"] = 0.0
                c["rejection_reasons"].append("zero_case_budget")
                rejected_candidates.append(
                    {
                        "scope_id": c["scope_id"],
                        "ad_variant_id": c["ad_variant_id"],
                        "reasons": ["zero_case_budget"],
                    }
                )
        elif econ.allocation_mode == "reservation_net_value":
            allocations = self._select_exclusive_reservation_net_value(
                req=req,
                eligible_pool=eligible_pool,
                rejected_candidates=rejected_candidates,
            )
        elif econ.allocation_mode == "indivisible_block_outcomes":
            allocations = self._select_exclusive_indivisible_block(
                req=req,
                eligible_pool=eligible_pool,
                rejected_candidates=rejected_candidates,
            )
        else:
            allocations = self._allocate_standard_greedy(
                req=req,
                scope_by_id=scope_by_id,
                eligible_pool=eligible_pool,
                rejected_candidates=rejected_candidates,
            )

        total_allocated = _round2(sum(float(a["allocation_usd"]) for a in allocations))
        unallocated = _round2(_round2(float(req.budget_usd)) - total_allocated)

        validation = self._validate_allocation_decision(
            bundle=bundle,
            metrics=effective_metrics,
            scope_by_id=scope_by_id,
            allocations=allocations,
            unallocated_budget_usd=unallocated,
            allocation_mode=econ.allocation_mode,
        )

        return AllocationDecision(
            case_id=req.case_id,
            objective=req.objective,
            allocation_mode=econ.allocation_mode,
            budget_usd=_round2(req.budget_usd),
            allocations=allocations,
            unallocated_budget_usd=unallocated,
            candidates_considered=candidates_considered,
            rejected_candidates=rejected_candidates,
            applicable_caps=applicable_caps,
            validation=validation,
            recomputed_metrics=effective_metrics,
            economics_context=econ,
            unresolved_assumptions=list(dict.fromkeys(unresolved_assumptions)),
        )

    def _build_applicable_caps_summary(
        self,
        bundle: CaseEvidenceBundle,
        scope_by_id: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        return {
            "budget_usd": _round2(bundle.request.budget_usd),
            "as_of": bundle.request.as_of,
            "scope_caps": [
                {
                    "scope_id": s["scope_id"],
                    "eligible": bool(s.get("eligible")),
                    "max_spend_usd": s.get("max_spend_usd"),
                }
                for s in bundle.scopes
            ],
            "active_ad_limits": [
                {
                    "limit_id": lim["limit_id"],
                    "scope_id": lim["scope_id"],
                    "ad_id": lim["ad_id"],
                    "max_spend_usd": lim.get("max_spend_usd"),
                    "remaining_capacity": lim.get("remaining_capacity"),
                    "effective_on": lim["effective_on"],
                    "reported_on": lim["reported_on"],
                    "reason": lim.get("reason"),
                }
                for _k, lim in sorted(bundle.active_ad_limits.items())
            ],
            "future_scheduled_ad_limits_ignored": [
                {
                    "limit_id": lim["limit_id"],
                    "scope_id": lim["scope_id"],
                    "ad_id": lim["ad_id"],
                    "max_spend_usd": lim.get("max_spend_usd"),
                    "remaining_capacity": lim.get("remaining_capacity"),
                    "effective_on": lim["effective_on"],
                    "reported_on": lim["reported_on"],
                }
                for lim in bundle.future_scheduled_ad_limits
            ],
        }

    def _evaluate_candidate(
        self,
        req: MarketingRequest,
        dm: Dict[str, Any],
        scope_row: Optional[Dict[str, Any]],
        ad_meta: Dict[str, Any],
        active_lim: Optional[Dict[str, Any]],
        econ: QuestionEconomicsContext,
        merged_per_ad_vals: Dict[str, float],
        explicit_per_ad_vals: Dict[str, float],
        exclusion_reason: Optional[str],
        unresolved_assumptions: List[str],
    ) -> Dict[str, Any]:
        sid = dm["scope"]["scope_id"]
        aid = dm["ad_variant_id"]
        key = (sid, aid)
        reasons: List[str] = []

        # 1. Campaign ad isolation
        ad_source = ad_meta.get("ad_source", dm.get("ad_source", "unknown"))
        if ad_source != "campaign":
            reasons.append("non_campaign_ad")
        if ad_meta.get("campaign_id") is not None and ad_meta.get("campaign_id") != req.campaign_id:
            reasons.append("cross_campaign_ad")

        # 2. Scope eligibility and authoritative scope spend cap
        scope_eligible = bool(scope_row and scope_row.get("eligible") == 1 and dm.get("scope_eligible"))
        if not scope_eligible:
            reasons.append("ineligible_scope")
        scope_cap: Optional[float] = None
        if scope_row is not None and scope_row.get("max_spend_usd") is not None:
            scope_cap = float(scope_row["max_spend_usd"])
            if scope_cap <= _EPS:
                reasons.append("scope_cap_zero")

        # 3. External downstream exclusion (e.g. creative/slot compliance)
        if exclusion_reason:
            reasons.append(f"excluded:{exclusion_reason}")

        # 4. Secondary metric status & limit check (strict: must be confirmed AND meets_limit is True)
        sec = dm["secondary"]
        if sec.get("status") == "pending":
            reasons.append("secondary_metric_pending")
        elif sec.get("status") != "confirmed":
            reasons.append("secondary_metric_unavailable")
        elif sec.get("meets_limit") is not True:
            reasons.append("secondary_limit_failed")

        # 5. Primary metric status & historical inputs
        prim = dm["primary"]
        hist_spend = float(dm["spend_usd"])
        hist_outcomes = dm["qualifying_outcomes"]

        if hist_outcomes is None:
            if prim.get("status") == "pending":
                reasons.append("primary_outcome_pending")
            else:
                reasons.append("primary_outcome_unavailable")
        elif hist_spend <= _EPS:
            reasons.append("historical_spend_non_positive")

        # Mode-specific primary validation & ranking score
        ranking_metric_name = req.objective
        ranking_score: Optional[float] = None
        projected_outcomes: Optional[int] = None
        projected_net_value: Optional[float] = None
        reservation_price_usd: Optional[float] = None
        unit_contribution_usd: Optional[float] = None

        # 6. Active ad limit (authoritative hard cap) & remaining fulfillment capacity (estimated spend cap when > 0)
        ad_limit_id: Optional[str] = active_lim["limit_id"] if active_lim else None
        ad_max_spend: Optional[float] = (
            float(active_lim["max_spend_usd"])
            if (active_lim is not None and active_lim.get("max_spend_usd") is not None)
            else None
        )
        remaining_capacity: Optional[int] = (
            int(active_lim["remaining_capacity"])
            if (active_lim is not None and active_lim.get("remaining_capacity") is not None)
            else None
        )
        capacity_spend_cap: Optional[float] = None
        capacity_cap_is_estimated = False
        capacity_cap_binds_authoritative = False

        if ad_max_spend is not None and ad_max_spend <= _EPS:
            reasons.append("ad_limit_zero")

        authoritative_caps: List[float] = [float(req.budget_usd)]
        if scope_cap is not None:
            authoritative_caps.append(scope_cap)
        if ad_max_spend is not None:
            authoritative_caps.append(ad_max_spend)
        authoritative_hard_cap_usd: float = _round2(min(authoritative_caps))

        if remaining_capacity is not None:
            if remaining_capacity <= 0:
                capacity_spend_cap = 0.0
                authoritative_hard_cap_usd = 0.0
                reasons.append("remaining_capacity_zero")
            elif hist_outcomes is not None and hist_outcomes > 0 and hist_spend > _EPS:
                hist_cpo = hist_spend / float(hist_outcomes)
                capacity_spend_cap = _round2(float(remaining_capacity) * hist_cpo)
                capacity_cap_is_estimated = True
                # Positive remaining_capacity conversion binds whenever it is strictly tighter than
                # the authoritative USD caps (including when ad_max_spend is NULL).
                if capacity_spend_cap + _EPS < authoritative_hard_cap_usd or (
                    ad_max_spend is None and capacity_spend_cap <= authoritative_hard_cap_usd + _EPS
                ):
                    capacity_cap_binds_authoritative = True
                    ad_cap_label = f"${ad_max_spend:.2f}" if ad_max_spend is not None else "NULL"
                    unresolved_assumptions.append(
                        f"estimated_remaining_capacity_spend_cap: ({sid}, {aid}) derived estimated cap "
                        f"${capacity_spend_cap:.2f} from remaining_capacity={remaining_capacity} using "
                        f"historical CPO ${hist_cpo:.2f} (authoritative ad_max_spend_usd={ad_cap_label}, "
                        f"authoritative_hard_cap_usd=${authoritative_hard_cap_usd:.2f}); historical-CPO "
                        f"conversion is an explicit estimation assumption, not an authoritative USD rule."
                    )
            else:
                capacity_spend_cap = 0.0
                reasons.append("remaining_capacity_unconvertible_without_outcomes")

        # Compute effective ad spend cap from authoritative caps + estimated capacity cap
        cap_components: List[float] = []
        if ad_max_spend is not None:
            cap_components.append(ad_max_spend)
        if capacity_spend_cap is not None:
            cap_components.append(capacity_spend_cap)
        if scope_cap is not None:
            cap_components.append(scope_cap)
        effective_cap_usd: Optional[float] = _round2(min(cap_components)) if cap_components else None
        effective_cap_source = (
            "estimated_remaining_capacity"
            if capacity_cap_binds_authoritative
            else ("authoritative_hard_cap" if cap_components else "budget_only")
        )

        if econ.allocation_mode == "reservation_net_value":
            # Full-budget mutually exclusive net_value reservation
            # Precedence: explicit caller override -> active limit finance term -> question term -> CSV outcome_value_usd
            if aid in explicit_per_ad_vals:
                unit_contribution_usd = explicit_per_ad_vals[aid]
            else:
                unit_contribution_usd = econ.per_scope_ad_contribution_usd.get(key)
                if unit_contribution_usd is None:
                    unit_contribution_usd = merged_per_ad_vals.get(aid, req.outcome_value_usd)

            if unit_contribution_usd is None:
                reasons.append("missing_reservation_contribution_terms")
                unresolved_assumptions.append(
                    f"net_value reservation contribution missing for ({sid}, {aid}); candidate rejected without inventing value."
                )
            if ad_max_spend is None or ad_max_spend <= _EPS:
                reasons.append("missing_reservation_price")
            else:
                reservation_price_usd = ad_max_spend
                if reservation_price_usd > req.budget_usd + _EPS:
                    reasons.append("reservation_exceeds_budget")
                if scope_cap is not None and reservation_price_usd > scope_cap + _EPS:
                    reasons.append("reservation_exceeds_scope_cap")
                if capacity_spend_cap is not None and reservation_price_usd > capacity_spend_cap + _EPS:
                    reasons.append("reservation_exceeds_remaining_capacity")

            if (
                reservation_price_usd is not None
                and unit_contribution_usd is not None
                and hist_outcomes is not None
                and hist_spend > _EPS
            ):
                projected_outcomes = math.floor((reservation_price_usd * float(hist_outcomes)) / hist_spend)
                incentive = float(req.incentive_cost_usd) if req.incentive_cost_usd is not None else 0.0
                projected_net_value = _round2(
                    float(projected_outcomes) * (unit_contribution_usd - incentive) - reservation_price_usd
                )
                ranking_metric_name = "projected_net_value"
                ranking_score = projected_net_value
                if projected_net_value <= _EPS:
                    reasons.append("non_positive_projected_net_value")

        elif econ.allocation_mode == "indivisible_block_outcomes":
            # Indivisible complete-block max_confirmed_outcomes reservation
            if ad_max_spend is None or ad_max_spend <= _EPS:
                reasons.append("missing_indivisible_block_price")
            else:
                reservation_price_usd = ad_max_spend
                if reservation_price_usd > req.budget_usd + _EPS:
                    reasons.append("block_exceeds_budget")
                if scope_cap is not None and reservation_price_usd > scope_cap + _EPS:
                    reasons.append("block_exceeds_scope_cap")
                if capacity_spend_cap is not None and reservation_price_usd > capacity_spend_cap + _EPS:
                    reasons.append("block_exceeds_remaining_capacity")

            if (
                reservation_price_usd is not None
                and hist_outcomes is not None
                and hist_spend > _EPS
            ):
                projected_outcomes = math.floor((reservation_price_usd * float(hist_outcomes)) / hist_spend)
                ranking_metric_name = "projected_confirmed_outcomes"
                ranking_score = float(projected_outcomes)
                if projected_outcomes <= 0:
                    reasons.append("zero_projected_outcomes")

        else:
            # Standard divisible allocation mode
            if prim.get("status") == "pending":
                if "primary_outcome_pending" not in reasons:
                    reasons.append("primary_metric_pending")
            elif prim.get("status") != "confirmed" or prim.get("value") is None:
                if prim.get("missing_inputs"):
                    reasons.append("missing_net_value_inputs")
                elif "primary_outcome_unavailable" not in reasons:
                    reasons.append("primary_metric_unavailable")
            else:
                if req.objective == "cost_per_outcome":
                    if hist_outcomes is None or hist_outcomes <= 0:
                        reasons.append("zero_qualifying_outcomes")
                    else:
                        # Exact unrounded CPO (lower is better -> negate for unified higher-is-better score)
                        exact_cpo = hist_spend / float(hist_outcomes)
                        ranking_metric_name = "exact_cost_per_outcome"
                        ranking_score = -exact_cpo
                elif req.objective == "net_value":
                    # Verified on sample case_12: maximize net contribution per dollar of observed ad spend.
                    # Use merged per-ad outcome values (question terms + explicit caller overrides) -> CSV fallback.
                    unit_val = merged_per_ad_vals.get(aid, req.outcome_value_usd)
                    if unit_val is None:
                        reasons.append("missing_net_value_inputs")
                        unresolved_assumptions.append(
                            f"net_value unit contribution missing for ({sid}, {aid}); candidate rejected without inventing value."
                        )
                    else:
                        unit_contribution_usd = float(unit_val)
                        incentive = float(req.incentive_cost_usd) if req.incentive_cost_usd is not None else 0.0
                        exact_nv = float(hist_outcomes) * (unit_contribution_usd - incentive) - hist_spend
                        if exact_nv <= _EPS:
                            reasons.append("non_positive_net_value")
                        else:
                            ranking_metric_name = "net_value_per_spend_usd"
                            ranking_score = exact_nv / hist_spend
                elif req.objective == "max_confirmed_outcomes":
                    if hist_outcomes is None or hist_outcomes <= 0:
                        reasons.append("zero_qualifying_outcomes")
                    else:
                        # Confirmed outcomes per dollar of observed ad spend (equivalent to raw count
                        # when historical spend is equal, and optimal per-dollar when spend differs).
                        ranking_metric_name = "confirmed_outcomes_per_spend_usd"
                        ranking_score = float(hist_outcomes) / hist_spend
                else:
                    reasons.append(f"unsupported_objective:{req.objective}")

        dedup_reasons = list(dict.fromkeys(reasons))
        eligible_for_funding = len(dedup_reasons) == 0

        # Secondary safety margin for deterministic tie-breaking (larger margin is better)
        sec_margin = 0.0
        if sec.get("value") is not None and sec.get("limit") is not None:
            if req.secondary_operator == "<=":
                sec_margin = float(sec["limit"]) - float(sec["value"])
            else:
                sec_margin = float(sec["value"]) - float(sec["limit"])

        return {
            "scope_id": sid,
            "ad_variant_id": aid,
            "ad_source": ad_source,
            "scope_eligible": scope_eligible,
            "historical_spend_usd": hist_spend,
            "historical_qualifying_outcomes": hist_outcomes,
            "primary_metric": dict(prim),
            "secondary_metric": dict(sec),
            "ranking_metric_name": ranking_metric_name,
            "ranking_score": ranking_score,
            "secondary_margin": _round2(sec_margin),
            "scope_cap_usd": scope_cap,
            "active_ad_limit_id": ad_limit_id,
            "ad_limit_max_spend_usd": ad_max_spend,
            "authoritative_hard_cap_usd": authoritative_hard_cap_usd,
            "remaining_capacity": remaining_capacity,
            "capacity_implied_max_spend_usd": capacity_spend_cap,
            "capacity_cap_is_estimated": capacity_cap_is_estimated,
            "capacity_cap_binds_authoritative": capacity_cap_binds_authoritative,
            "effective_cap_usd": effective_cap_usd,
            "effective_cap_source": effective_cap_source,
            "reservation_price_usd": reservation_price_usd,
            "unit_contribution_usd": unit_contribution_usd,
            "projected_outcomes": projected_outcomes,
            "projected_net_value_usd": projected_net_value,
            "eligible_for_funding": eligible_for_funding,
            "rejection_reasons": dedup_reasons,
            "allocated_usd": 0.0,
        }

    def _rank_candidates(self, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Deterministic global ordering: higher ranking_score, then larger secondary margin, then IDs."""
        return sorted(
            candidates,
            key=lambda c: (
                -(c["ranking_score"] if c["ranking_score"] is not None else float("-inf")),
                -float(c.get("secondary_margin", 0.0)),
                _id_num_key(c["scope_id"]),
                _id_num_key(c["ad_variant_id"]),
            ),
        )

    def _allocate_standard_greedy(
        self,
        req: MarketingRequest,
        scope_by_id: Dict[str, Dict[str, Any]],
        eligible_pool: List[Dict[str, Any]],
        rejected_candidates: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        ranked = self._rank_candidates(eligible_pool)
        remaining_budget = _round2(float(req.budget_usd))
        remaining_scope_cap: Dict[str, Optional[float]] = {
            sid: (float(s["max_spend_usd"]) if s.get("max_spend_usd") is not None else None)
            for sid, s in scope_by_id.items()
        }

        allocations: List[Dict[str, Any]] = []
        for cand in ranked:
            sid = cand["scope_id"]
            aid = cand["ad_variant_id"]
            if remaining_budget <= _EPS:
                cand["rejection_reasons"].append("budget_exhausted_by_higher_ranked_candidates")
                rejected_candidates.append(
                    {
                        "scope_id": sid,
                        "ad_variant_id": aid,
                        "reasons": ["budget_exhausted_by_higher_ranked_candidates"],
                    }
                )
                continue

            sc_rem = remaining_scope_cap.get(sid)
            if sc_rem is not None and sc_rem <= _EPS:
                cand["rejection_reasons"].append("scope_cap_exhausted_by_higher_ranked_candidate")
                rejected_candidates.append(
                    {
                        "scope_id": sid,
                        "ad_variant_id": aid,
                        "reasons": ["scope_cap_exhausted_by_higher_ranked_candidate"],
                    }
                )
                continue

            limits = [remaining_budget]
            if sc_rem is not None:
                limits.append(sc_rem)
            if cand["ad_limit_max_spend_usd"] is not None:
                limits.append(float(cand["ad_limit_max_spend_usd"]))
            if cand["capacity_implied_max_spend_usd"] is not None:
                limits.append(float(cand["capacity_implied_max_spend_usd"]))

            alloc_amt = _round2(max(0.0, min(limits)))
            if alloc_amt <= _EPS:
                cand["rejection_reasons"].append("effective_cap_zero")
                rejected_candidates.append(
                    {"scope_id": sid, "ad_variant_id": aid, "reasons": ["effective_cap_zero"]}
                )
                continue

            cand["allocated_usd"] = alloc_amt
            remaining_budget = _round2(remaining_budget - alloc_amt)
            if sc_rem is not None:
                remaining_scope_cap[sid] = _round2(sc_rem - alloc_amt)

            allocations.append(
                {
                    "ad_variant_id": aid,
                    "scope": {"scope_id": sid},
                    "allocation_usd": _clean_usd(alloc_amt),
                }
            )

        return allocations

    def _select_exclusive_reservation_net_value(
        self,
        req: MarketingRequest,
        eligible_pool: List[Dict[str, Any]],
        rejected_candidates: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        if not eligible_pool:
            return []
        ranked = self._rank_candidates(eligible_pool)
        winner = ranked[0]
        alloc_amt = _round2(float(winner["reservation_price_usd"]))
        winner["allocated_usd"] = alloc_amt

        for loser in ranked[1:]:
            loser["rejection_reasons"].append("mutually_exclusive_reservation_outperformed")
            rejected_candidates.append(
                {
                    "scope_id": loser["scope_id"],
                    "ad_variant_id": loser["ad_variant_id"],
                    "reasons": ["mutually_exclusive_reservation_outperformed"],
                }
            )

        return [
            {
                "ad_variant_id": winner["ad_variant_id"],
                "scope": {"scope_id": winner["scope_id"]},
                "allocation_usd": _clean_usd(alloc_amt),
            }
        ]

    def _select_exclusive_indivisible_block(
        self,
        req: MarketingRequest,
        eligible_pool: List[Dict[str, Any]],
        rejected_candidates: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        if not eligible_pool:
            return []
        # Maximize projected whole outcomes; tie-break by lower block cost, then higher secondary margin, then IDs
        ranked = sorted(
            eligible_pool,
            key=lambda c: (
                -int(c["projected_outcomes"]),
                float(c["reservation_price_usd"]),
                -float(c.get("secondary_margin", 0.0)),
                _id_num_key(c["scope_id"]),
                _id_num_key(c["ad_variant_id"]),
            ),
        )
        winner = ranked[0]
        alloc_amt = _round2(float(winner["reservation_price_usd"]))
        winner["allocated_usd"] = alloc_amt

        for loser in ranked[1:]:
            loser["rejection_reasons"].append("indivisible_block_outperformed")
            rejected_candidates.append(
                {
                    "scope_id": loser["scope_id"],
                    "ad_variant_id": loser["ad_variant_id"],
                    "reasons": ["indivisible_block_outperformed"],
                }
            )

        return [
            {
                "ad_variant_id": winner["ad_variant_id"],
                "scope": {"scope_id": winner["scope_id"]},
                "allocation_usd": _clean_usd(alloc_amt),
            }
        ]

    def _allocate_fixed_bundles(
        self,
        bundle: CaseEvidenceBundle,
        metrics: ComputedCaseMetrics,
        econ: QuestionEconomicsContext,
        scope_by_id: Dict[str, Dict[str, Any]],
        applicable_caps: Dict[str, Any],
        options: List[FixedBundleOption],
        per_scope_secondary_limit_pct: Optional[float],
        unresolved_assumptions: List[str],
    ) -> AllocationDecision:
        """Exact subset solver for discrete non-proratable media-plan bundle options.

        Enforces both legacy `exclusive_group` mutual exclusion and symmetric pairwise
        `conflicts_with` during subset search, plus scope caps, ad caps, positive/zero
        `remaining_capacity`, combined secondary limits, and optional per-scope secondary ceilings.
        """
        req = bundle.request
        candidates_considered: List[Dict[str, Any]] = []
        rejected_candidates: List[Dict[str, Any]] = []
        conflict_map = _build_symmetric_conflict_map(options)

        best_subset: Optional[List[FixedBundleOption]] = None
        best_score: Tuple[float, float, Tuple[str, ...]] = (-1.0, float("-inf"), ())
        n = len(options)

        for mask in range(1, 1 << n):
            subset = [options[i] for i in range(n) if (mask & (1 << i))]
            reasons: List[str] = []

            # 1. Exclusive group check (transitive mutual exclusion)
            used_groups: Set[str] = set()
            for opt in subset:
                if opt.exclusive_group is not None:
                    if opt.exclusive_group in used_groups:
                        reasons.append("exclusive_option_overlap")
                        break
                    used_groups.add(opt.exclusive_group)

            # 2. Symmetric pairwise conflicts_with check
            subset_ids = {opt.option_id for opt in subset}
            for opt in subset:
                if conflict_map.get(opt.option_id, set()) & subset_ids:
                    reasons.append("pairwise_option_conflict")
                    break

            # 3. Aggregate spend, projected outcomes, and secondary counts
            total_spend = 0.0
            scope_spend: Dict[str, float] = {}
            scope_ad_spend: Dict[Tuple[str, str], float] = {}
            scope_ad_outcomes: Dict[Tuple[str, str], int] = {}
            scope_sec_num: Dict[str, int] = {}
            scope_sec_den: Dict[str, int] = {}
            total_outcomes = 0
            total_sec_num = 0
            total_sec_den = 0

            for opt in subset:
                for leg in opt.legs:
                    sid = leg.scope_id
                    aid = leg.ad_variant_id
                    sc = scope_by_id.get(sid)
                    ad_meta = bundle.ads_by_id.get(aid, {})
                    if not sc or sc.get("eligible") != 1:
                        reasons.append(f"ineligible_scope:{sid}")
                    if ad_meta.get("ad_source") != "campaign":
                        reasons.append(f"non_campaign_ad:{aid}")
                    if ad_meta.get("campaign_id") is not None and ad_meta.get("campaign_id") != req.campaign_id:
                        reasons.append(f"cross_campaign_ad:{aid}")
                    total_spend += float(leg.allocation_usd)
                    scope_spend[sid] = scope_spend.get(sid, 0.0) + float(leg.allocation_usd)
                    scope_ad_spend[(sid, aid)] = scope_ad_spend.get((sid, aid), 0.0) + float(leg.allocation_usd)
                    scope_ad_outcomes[(sid, aid)] = scope_ad_outcomes.get((sid, aid), 0) + int(leg.projected_outcomes)
                    scope_sec_num[sid] = scope_sec_num.get(sid, 0) + int(leg.projected_secondary_numerator)
                    scope_sec_den[sid] = scope_sec_den.get(sid, 0) + int(leg.projected_secondary_denominator)
                    total_outcomes += int(leg.projected_outcomes)
                    total_sec_num += int(leg.projected_secondary_numerator)
                    total_sec_den += int(leg.projected_secondary_denominator)

            if total_spend > req.budget_usd + _EPS:
                reasons.append("exceeds_budget")

            for sid, sp in scope_spend.items():
                sc = scope_by_id.get(sid)
                if sc and sc.get("max_spend_usd") is not None and sp > float(sc["max_spend_usd"]) + _EPS:
                    reasons.append(f"exceeds_scope_cap:{sid}")

            for (sid, aid), sp in scope_ad_spend.items():
                lim = bundle.active_ad_limits.get((sid, aid))
                if lim is not None:
                    if lim.get("max_spend_usd") is not None and sp > float(lim["max_spend_usd"]) + _EPS:
                        reasons.append(f"exceeds_ad_limit:{sid}/{aid}")
                    rem = lim.get("remaining_capacity")
                    if rem is not None:
                        if int(rem) <= 0:
                            reasons.append(f"remaining_capacity_zero:{sid}/{aid}")
                        elif scope_ad_outcomes.get((sid, aid), 0) > int(rem):
                            reasons.append(f"exceeds_remaining_capacity:{sid}/{aid}")

            # 4. Account-wide combined secondary limit check
            if total_sec_den <= 0:
                reasons.append("secondary_denominator_zero")
            else:
                combined_rate = (100.0 * total_sec_num) / float(total_sec_den)
                if req.secondary_operator == "<=" and combined_rate > req.secondary_limit_pct + _EPS:
                    reasons.append("combined_secondary_limit_failed")
                elif req.secondary_operator == ">=" and combined_rate < req.secondary_limit_pct - _EPS:
                    reasons.append("combined_secondary_limit_failed")

            # 5. Optional per-market secondary cap check (e.g. case_442 12% per funded market)
            if per_scope_secondary_limit_pct is not None:
                for sid, den in scope_sec_den.items():
                    if den <= 0:
                        reasons.append(f"scope_secondary_denominator_zero:{sid}")
                    else:
                        sc_rate = (100.0 * scope_sec_num[sid]) / float(den)
                        if req.secondary_operator == "<=" and sc_rate > per_scope_secondary_limit_pct + _EPS:
                            reasons.append(f"per_scope_secondary_limit_failed:{sid}")
                        elif req.secondary_operator == ">=" and sc_rate < per_scope_secondary_limit_pct - _EPS:
                            reasons.append(f"per_scope_secondary_limit_failed:{sid}")

            dedup_reasons = list(dict.fromkeys(reasons))
            subset_record = {
                "option_ids": [o.option_id for o in subset],
                "total_spend_usd": _round2(total_spend),
                "projected_outcomes": total_outcomes,
                "combined_secondary_pct": _round2((100.0 * total_sec_num) / total_sec_den) if total_sec_den > 0 else None,
                "eligible_for_funding": len(dedup_reasons) == 0,
                "rejection_reasons": dedup_reasons,
            }
            candidates_considered.append(subset_record)
            if dedup_reasons:
                rejected_candidates.append(
                    {"option_ids": [o.option_id for o in subset], "reasons": dedup_reasons}
                )
            else:
                opt_tuple = tuple(sorted(o.option_id for o in subset))
                # Higher outcomes, lower spend, deterministic lexicographically smaller option_ids on exact tie
                if (
                    best_subset is None
                    or total_outcomes > best_score[0]
                    or (total_outcomes == best_score[0] and -total_spend > best_score[1] + _EPS)
                    or (
                        total_outcomes == best_score[0]
                        and abs(-total_spend - best_score[1]) <= _EPS
                        and opt_tuple < best_score[2]
                    )
                ):
                    best_score = (float(total_outcomes), -total_spend, opt_tuple)
                    best_subset = subset

        allocations: List[Dict[str, Any]] = []
        if best_subset:
            merged_legs: Dict[Tuple[str, str], float] = {}
            for opt in best_subset:
                for leg in opt.legs:
                    key = (leg.scope_id, leg.ad_variant_id)
                    merged_legs[key] = _round2(merged_legs.get(key, 0.0) + float(leg.allocation_usd))
            for (sid, aid), amt in sorted(
                merged_legs.items(),
                key=lambda kv: (_id_num_key(kv[0][0]), _id_num_key(kv[0][1])),
            ):
                if amt > _EPS:
                    allocations.append(
                        {
                            "ad_variant_id": aid,
                            "scope": {"scope_id": sid},
                            "allocation_usd": _clean_usd(amt),
                        }
                    )

        total_allocated = _round2(sum(float(a["allocation_usd"]) for a in allocations))
        unallocated = _round2(_round2(float(req.budget_usd)) - total_allocated)

        validation = self._validate_allocation_decision(
            bundle=bundle,
            metrics=metrics,
            scope_by_id=scope_by_id,
            allocations=allocations,
            unallocated_budget_usd=unallocated,
            allocation_mode="fixed_bundles",
            fixed_bundle_options=options,
            selected_bundle_options=best_subset or [],
            per_scope_secondary_limit_pct=per_scope_secondary_limit_pct,
        )

        return AllocationDecision(
            case_id=req.case_id,
            objective=req.objective,
            allocation_mode="fixed_bundles",
            budget_usd=_round2(req.budget_usd),
            allocations=allocations,
            unallocated_budget_usd=unallocated,
            candidates_considered=candidates_considered,
            rejected_candidates=rejected_candidates,
            applicable_caps=applicable_caps,
            validation=validation,
            recomputed_metrics=metrics,
            economics_context=econ,
            unresolved_assumptions=list(dict.fromkeys(unresolved_assumptions)),
        )

    def _validate_allocation_decision(
        self,
        bundle: CaseEvidenceBundle,
        metrics: ComputedCaseMetrics,
        scope_by_id: Dict[str, Dict[str, Any]],
        allocations: List[Dict[str, Any]],
        unallocated_budget_usd: float,
        allocation_mode: str,
        fixed_bundle_options: Optional[Sequence[FixedBundleOption]] = None,
        selected_bundle_options: Optional[Sequence[FixedBundleOption]] = None,
        per_scope_secondary_limit_pct: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Independent, allocation-mode-independent post-allocation invariant verification.

        Checks:
        1. Every allocation references an eligible campaign scope and campaign ad (matching campaign_id).
        2. No duplicate `(scope_id, ad_variant_id)` entries exist.
        3. Every applicable scope cap and active ad cap is respected, and every allocation > 0.
        4. Positive and zero `remaining_capacity` are respected across all modes (including fixed_bundles).
        5. Combined and per-scope secondary constraints are satisfied (including fixed_bundles).
        6. Pending, unavailable, and failing secondary checks (and unsettled primary metrics) cannot be funded.
        7. Fixed-bundle option membership, pairwise/group conflicts, and leg reconciliation remain valid.
        8. Reconciled totals equal the rounded budget exactly to the cent (`<= _EPS`).
        """
        req = bundle.request
        errors: List[str] = []

        dm_by_key = {
            (d["scope"]["scope_id"], d["ad_variant_id"]): d for d in metrics.decision_metrics
        }

        total_alloc = 0.0
        spend_by_scope: Dict[str, float] = {}
        spend_by_scope_ad: Dict[Tuple[str, str], float] = {}
        seen_alloc_keys: Set[Tuple[str, str]] = set()

        for alloc in allocations:
            sid = alloc["scope"]["scope_id"]
            aid = alloc["ad_variant_id"]
            key = (sid, aid)
            amt = _round2(float(alloc["allocation_usd"]))

            if key in seen_alloc_keys:
                errors.append(f"duplicate_allocation_key:({sid},{aid})")
            seen_alloc_keys.add(key)

            total_alloc = _round2(total_alloc + amt)
            spend_by_scope[sid] = _round2(spend_by_scope.get(sid, 0.0) + amt)
            spend_by_scope_ad[key] = _round2(spend_by_scope_ad.get(key, 0.0) + amt)

            if amt <= _EPS:
                errors.append(f"non_positive_allocation:({sid},{aid})={amt}")

            # 1. Eligible campaign scope & campaign ad isolation
            sc = scope_by_id.get(sid)
            if not sc or sc.get("eligible") != 1:
                errors.append(f"ineligible_scope_funded:{sid}")

            ad_meta = bundle.ads_by_id.get(aid)
            if not ad_meta or ad_meta.get("ad_source") != "campaign":
                errors.append(f"non_campaign_ad_funded:{aid}")
            elif ad_meta.get("campaign_id") is not None and ad_meta.get("campaign_id") != req.campaign_id:
                errors.append(f"cross_campaign_ad_funded:{aid}")

            # 6. Historical secondary & primary checks for non-bundle modes
            if allocation_mode != "fixed_bundles":
                dm = dm_by_key.get(key)
                if dm is None:
                    errors.append(f"missing_decision_metric:({sid},{aid})")
                else:
                    sec = dm["secondary"]
                    if sec.get("status") != "confirmed" or sec.get("meets_limit") is not True:
                        errors.append(
                            f"secondary_limit_not_met:({sid},{aid}):status={sec.get('status')},meets={sec.get('meets_limit')}"
                        )
                    if allocation_mode == "standard" and dm["primary"].get("status") != "confirmed":
                        errors.append(
                            f"primary_not_confirmed:({sid},{aid}):status={dm['primary'].get('status')}"
                        )
                    if dm.get("qualifying_outcomes") is None:
                        errors.append(f"primary_outcomes_unsettled:({sid},{aid})")

        # 8. Cent-exact budget reconciliation
        expected_budget = _round2(float(req.budget_usd))
        rounded_unalloc = _round2(float(unallocated_budget_usd))
        reconciled_sum = _round2(total_alloc + rounded_unalloc)
        budget_reconciled = abs(reconciled_sum - expected_budget) <= _EPS
        if not budget_reconciled:
            errors.append(
                f"budget_reconciliation_failed:alloc={total_alloc}+unalloc={rounded_unalloc}!=budget={expected_budget}"
            )
        if rounded_unalloc < -_EPS:
            errors.append(f"negative_unallocated_budget:{rounded_unalloc}")
        if total_alloc > expected_budget + _EPS:
            errors.append(f"total_allocation_exceeds_budget:{total_alloc}>{expected_budget}")

        # 3. Scope cap checks
        for sid, sp in spend_by_scope.items():
            sc = scope_by_id.get(sid)
            if sc and sc.get("max_spend_usd") is not None and sp > _round2(float(sc["max_spend_usd"])) + _EPS:
                errors.append(f"scope_cap_exceeded:{sid}:{sp}>{sc['max_spend_usd']}")

        # 5 & 7. Fixed-bundle independent safety, conflict, capacity, and secondary verification
        bundle_outcomes_by_key: Dict[Tuple[str, str], int] = {}
        if allocation_mode == "fixed_bundles":
            if selected_bundle_options is None:
                if allocations:
                    errors.append("fixed_bundles_missing_selected_options")
            else:
                sel_list = list(selected_bundle_options)
                opt_catalog = (
                    {o.option_id: o for o in fixed_bundle_options}
                    if fixed_bundle_options is not None
                    else {o.option_id: o for o in sel_list}
                )
                conflict_map = _build_symmetric_conflict_map(
                    list(fixed_bundle_options) if fixed_bundle_options is not None else sel_list
                )

                seen_opt_ids: Set[str] = set()
                used_groups: Set[str] = set()
                expected_legs_spend: Dict[Tuple[str, str], float] = {}
                scope_sec_num: Dict[str, int] = {}
                scope_sec_den: Dict[str, int] = {}
                total_sec_num = 0
                total_sec_den = 0

                for opt in sel_list:
                    if opt.option_id in seen_opt_ids:
                        errors.append(f"fixed_bundle_duplicate_option:{opt.option_id}")
                    seen_opt_ids.add(opt.option_id)
                    if opt.option_id not in opt_catalog:
                        errors.append(f"fixed_bundle_unknown_option:{opt.option_id}")
                    if opt.exclusive_group is not None:
                        if opt.exclusive_group in used_groups:
                            errors.append(f"fixed_bundle_exclusive_group_conflict:{opt.exclusive_group}")
                        used_groups.add(opt.exclusive_group)
                    for leg in opt.legs:
                        lkey = (leg.scope_id, leg.ad_variant_id)
                        expected_legs_spend[lkey] = _round2(
                            expected_legs_spend.get(lkey, 0.0) + float(leg.allocation_usd)
                        )
                        bundle_outcomes_by_key[lkey] = bundle_outcomes_by_key.get(lkey, 0) + int(
                            leg.projected_outcomes
                        )
                        scope_sec_num[leg.scope_id] = scope_sec_num.get(leg.scope_id, 0) + int(
                            leg.projected_secondary_numerator
                        )
                        scope_sec_den[leg.scope_id] = scope_sec_den.get(leg.scope_id, 0) + int(
                            leg.projected_secondary_denominator
                        )
                        total_sec_num += int(leg.projected_secondary_numerator)
                        total_sec_den += int(leg.projected_secondary_denominator)

                # Symmetric pairwise conflict re-verification
                for opt in sel_list:
                    overlapping = sorted(conflict_map.get(opt.option_id, set()) & seen_opt_ids)
                    if overlapping:
                        errors.append(f"fixed_bundle_pairwise_conflict:{opt.option_id}:{','.join(overlapping)}")

                # Reconcile selected bundle legs with emitted allocations
                if expected_legs_spend != spend_by_scope_ad:
                    errors.append("fixed_bundle_allocations_mismatch_selected_legs")

                # Combined and per-scope secondary checks when any option is selected
                if sel_list:
                    if total_sec_den <= 0:
                        errors.append("fixed_bundle_secondary_denominator_zero")
                    else:
                        combined_rate = (100.0 * total_sec_num) / float(total_sec_den)
                        if req.secondary_operator == "<=" and combined_rate > req.secondary_limit_pct + _EPS:
                            errors.append(
                                f"fixed_bundle_combined_secondary_failed:{combined_rate:.4f}>{req.secondary_limit_pct}"
                            )
                        elif req.secondary_operator == ">=" and combined_rate < req.secondary_limit_pct - _EPS:
                            errors.append(
                                f"fixed_bundle_combined_secondary_failed:{combined_rate:.4f}<{req.secondary_limit_pct}"
                            )
                    if per_scope_secondary_limit_pct is not None:
                        for sid, den in scope_sec_den.items():
                            if den <= 0:
                                errors.append(f"fixed_bundle_scope_secondary_denominator_zero:{sid}")
                            else:
                                sc_rate = (100.0 * scope_sec_num[sid]) / float(den)
                                if req.secondary_operator == "<=" and sc_rate > per_scope_secondary_limit_pct + _EPS:
                                    errors.append(
                                        f"fixed_bundle_per_scope_secondary_failed:{sid}:{sc_rate:.4f}>{per_scope_secondary_limit_pct}"
                                    )
                                elif req.secondary_operator == ">=" and sc_rate < per_scope_secondary_limit_pct - _EPS:
                                    errors.append(
                                        f"fixed_bundle_per_scope_secondary_failed:{sid}:{sc_rate:.4f}<{per_scope_secondary_limit_pct}"
                                    )

        # 3 & 4. Active ad limit & remaining_capacity checks (all modes including fixed_bundles)
        for (sid, aid), sp in spend_by_scope_ad.items():
            lim = bundle.active_ad_limits.get((sid, aid))
            if lim is not None:
                if lim.get("max_spend_usd") is not None and sp > _round2(float(lim["max_spend_usd"])) + _EPS:
                    errors.append(f"ad_limit_exceeded:({sid},{aid}):{sp}>{lim['max_spend_usd']}")
                rem = lim.get("remaining_capacity")
                if rem is not None:
                    if int(rem) <= 0 and sp > _EPS:
                        errors.append(f"remaining_capacity_zero_violated:({sid},{aid})")
                    elif int(rem) > 0:
                        if allocation_mode == "fixed_bundles":
                            proj_out = bundle_outcomes_by_key.get((sid, aid))
                            if proj_out is not None and proj_out > int(rem):
                                errors.append(
                                    f"fixed_bundle_remaining_capacity_exceeded:({sid},{aid}):{proj_out}>{int(rem)}"
                                )
                        else:
                            dm = dm_by_key.get((sid, aid))
                            if dm and dm.get("qualifying_outcomes") and dm["qualifying_outcomes"] > 0:
                                cap_usd = _round2(
                                    int(rem) * (float(dm["spend_usd"]) / float(dm["qualifying_outcomes"]))
                                )
                                if sp > cap_usd + _EPS:
                                    errors.append(
                                        f"remaining_capacity_cap_exceeded:({sid},{aid}):{sp}>{cap_usd}"
                                    )

        # Reservation exclusivity check
        if allocation_mode in ("reservation_net_value", "indivisible_block_outcomes") and len(allocations) > 1:
            errors.append(f"exclusive_mode_multiple_allocations:{len(allocations)}")

        return {
            "passed": len(errors) == 0,
            "budget_reconciled": budget_reconciled,
            "total_allocated_usd": total_alloc,
            "unallocated_budget_usd": rounded_unalloc,
            "budget_usd": expected_budget,
            "errors": list(dict.fromkeys(errors)),
        }
