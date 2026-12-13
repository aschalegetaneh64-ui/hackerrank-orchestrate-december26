"""Phase 2.1 Critical Allocation Defect Remediation — Regression & Adversarial Suite.

Covers all 6 independent Phase 2 source-audit findings:
- HIGH 1: Per-ad `outcome_value_usd` overrides propagated consistently into standard divisible
  `net_value` and `reservation_net_value` paths without inventing missing values, while preserving
  `effective_on` cutoff validation and negative-net-value refusal.
- HIGH 2: Symmetric pairwise `conflicts_with` on `FixedBundleOption` (with backward-compatible
  `exclusive_group`), including the exact audit adversarial fixture ($200 budget, $200 scope caps,
  `seattle_standalone` + `boston_standalone` coexisting, `two_market_bundle` conflicting with both),
  asymmetric & symmetric declarations, and coexistence verification.
- MEDIUM 1: Positive `remaining_capacity` historical-CPO conversion always surfaces explicit
  machine-readable `unresolved_assumptions` whenever it binds—even when `ad_limits.max_spend_usd`
  is `NULL`—and clearly distinguishes authoritative hard caps vs estimated capacity caps in both
  `AllocationDecision` and appended JSONL trace events.
- MEDIUM 2: Allocation-mode-independent `_validate_allocation_decision()` checking all 8 invariants
  (including `fixed_bundles` secondary, capacity, option/conflict/leg reconciliation, duplicate keys,
  and cent-exact budget reconciliation `<= _EPS`) verified via direct adversarial injections.
- LOW 1: Removal of dead `seen_keys` variable in `BudgetAllocator.allocate_case()` (verified via AST).
- LOW 2: `EvidenceTraceLogger.record_case_foundation_trace()` never truncates existing trace files;
  supports `"reject"` (default `FileExistsError`) and `"append_idempotent"` (`foundation_reinit_skipped`
  event appended without altering any prior bytes), plus on-disk sample trace immutability check.
"""

from __future__ import annotations

import ast
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from code.config import AppConfig
from code.tools.allocator import (
    BudgetAllocator,
    FixedBundleLeg,
    FixedBundleOption,
)
from code.tools.db_tools import MarketingRequest, ReadOnlyDatabasePool, load_requests_csv
from code.tools.evidence_retriever import CaseEvidenceBundle, EvidenceRetriever, TemporalAudit
from code.tools.metrics_engine import MetricsEngine
from code.tools.trace_logger import EvidenceTraceLogger


def _make_bundle(
    *,
    case_id: str,
    objective: str,
    budget_usd: float,
    question: str = "Allocate budget.",
    as_of: str = "2026-06-10",
    outcome_value_usd: float | None = None,
    incentive_cost_usd: float | None = None,
    secondary_operator: str = "<=",
    secondary_limit_pct: float = 10.0,
    scopes: List[Dict[str, Any]],
    ads_by_id: Dict[str, Dict[str, Any]],
    deliveries: List[Dict[str, Any]],
    outcome_reports: Dict[str, Dict[str, Any]],
    secondary_reports: Dict[str, Dict[str, Any]],
    active_ad_limits: Dict[Tuple[str, str], Dict[str, Any]] | None = None,
    future_scheduled_ad_limits: List[Dict[str, Any]] | None = None,
    peer_evidence: List[Dict[str, Any]] | None = None,
) -> CaseEvidenceBundle:
    req = MarketingRequest(
        case_id=case_id,
        campaign_id="campaign_test",
        question=question,
        as_of=as_of,
        decision_deadline="2026-06-11",
        budget_usd=budget_usd,
        objective=objective,
        success_event="fulfilled_order",
        outcome_value_usd=outcome_value_usd,
        incentive_cost_usd=incentive_cost_usd,
        secondary_metric="return_rate",
        secondary_operator=secondary_operator,
        secondary_limit_pct=secondary_limit_pct,
    )
    return CaseEvidenceBundle(
        request=req,
        campaign_brief={
            "campaign_id": "campaign_test",
            "filename": "test.md",
            "path": "test.md",
            "title": "Test",
            "content": "# Test",
        },
        scopes=scopes,
        ads_by_id=ads_by_id,
        deliveries=deliveries,
        outcome_reports_by_delivery=outcome_reports,
        superseded_outcome_reports_by_delivery={},
        funnel_reports_by_delivery={},
        mismatched_outcome_reports_by_delivery={},
        secondary_reports_by_delivery=secondary_reports,
        superseded_secondary_reports_by_delivery={},
        other_secondary_reports_by_delivery={},
        active_ad_limits=active_ad_limits or {},
        superseded_ad_limits={},
        future_scheduled_ad_limits=future_scheduled_ad_limits or [],
        ab_tests={},
        video_segments_by_delivery={},
        peer_evidence=peer_evidence or [],
        temporal_audit=TemporalAudit(as_of=as_of, decision_deadline="2026-06-11"),
        retrieved_source_ids=[case_id, "campaign_test"],
    )


def _canon(allocs: List[Dict[str, Any]]) -> List[Tuple[str, str, float]]:
    return sorted(
        (a["scope"]["scope_id"], a["ad_variant_id"], round(float(a["allocation_usd"]), 2))
        for a in allocs
    )


def test_high1_per_ad_outcome_value_overrides() -> Tuple[bool, str]:
    allocator = BudgetAllocator()

    # 1A. Standard divisible net_value with outcome_value_usd=None and no question terms:
    #     Previously crashed with TypeError: float() argument must be a string or a real number, not 'NoneType'.
    b_std = _make_bundle(
        case_id="p21_high1_std",
        objective="net_value",
        budget_usd=100.0,
        outcome_value_usd=None,
        incentive_cost_usd=1.0,
        scopes=[{"scope_id": "scope_1", "eligible": 1, "max_spend_usd": 100.0}],
        ads_by_id={
            "ad_1": {"ad_id": "ad_1", "campaign_id": "campaign_test", "ad_source": "campaign"},
            "ad_2": {"ad_id": "ad_2", "campaign_id": "campaign_test", "ad_source": "campaign"},
            "ad_missing": {"ad_id": "ad_missing", "campaign_id": "campaign_test", "ad_source": "campaign"},
        },
        deliveries=[
            {"delivery_id": "d1", "scope_id": "scope_1", "ad_id": "ad_1", "delivery_date": "2026-06-05", "spend_usd": 100.0},
            {"delivery_id": "d2", "scope_id": "scope_1", "ad_id": "ad_2", "delivery_date": "2026-06-05", "spend_usd": 100.0},
            {"delivery_id": "d3", "scope_id": "scope_1", "ad_id": "ad_missing", "delivery_date": "2026-06-05", "spend_usd": 100.0},
        ],
        outcome_reports={
            "d1": {"report_id": "o1", "count": 10, "reported_on": "2026-06-09"},  # ad_1: 10*(16-1)-100 = +50
            "d2": {"report_id": "o2", "count": 8, "reported_on": "2026-06-09"},   # ad_2: 8*(26-1)-100 = +100 (winner)
            "d3": {"report_id": "o3", "count": 50, "reported_on": "2026-06-09"},  # ad_missing: no value -> MUST reject!
        },
        secondary_reports={
            "d1": {"report_id": "s1", "numerator": 1, "denominator": 25, "reported_on": "2026-06-09", "window_days": 7},
            "d2": {"report_id": "s2", "numerator": 1, "denominator": 25, "reported_on": "2026-06-09", "window_days": 7},
            "d3": {"report_id": "s3", "numerator": 0, "denominator": 25, "reported_on": "2026-06-09", "window_days": 7},
        },
    )
    d_std = allocator.allocate_case(b_std, per_ad_outcome_values_usd={"ad_1": 16.0, "ad_2": 26.0})
    assert d_std.validation["passed"], f"Validation failed: {d_std.validation['errors']}"
    assert d_std.to_output_allocations_json() == [
        {"ad_variant_id": "ad_2", "scope": {"scope_id": "scope_1"}, "allocation_usd": 100}
    ]
    assert d_std.unallocated_budget_usd == 0.0
    # Verify ad_missing was rejected cleanly (no invented numeric value, no crash)
    assert any(
        r["ad_variant_id"] == "ad_missing" and "missing_net_value_inputs" in r["reasons"]
        for r in d_std.rejected_candidates
    )

    # 1B. Negative override on standard divisible net_value must still be refused
    d_std_neg = allocator.allocate_case(b_std, per_ad_outcome_values_usd={"ad_1": 5.0, "ad_2": 8.0})
    assert d_std_neg.validation["passed"]
    assert d_std_neg.allocations == [] and d_std_neg.unallocated_budget_usd == 100.0
    assert any(r["ad_variant_id"] == "ad_1" and "non_positive_net_value" in r["reasons"] for r in d_std_neg.rejected_candidates)
    assert any(r["ad_variant_id"] == "ad_2" and "non_positive_net_value" in r["reasons"] for r in d_std_neg.rejected_candidates)

    # 1C. Reservation net_value path: explicit per_ad_outcome_values_usd must propagate and override
    q_res = (
        "The reservations are full-budget alternatives. Use at most one and leave the budget "
        "unallocated if neither offers positive net value. For each, project whole qualifying "
        "outcomes by multiplying its reservation price by historical outcomes per historical ad "
        "dollar and rounding down. Use the signed contribution per qualifying order before "
        "incentives, subtract the per-order incentive in this request, then subtract the "
        "reservation price from total contribution."
    )
    b_res = _make_bundle(
        case_id="p21_high1_res",
        objective="net_value",
        budget_usd=135.0,
        incentive_cost_usd=0.55,
        question=q_res,
        scopes=[{"scope_id": "scope_1", "eligible": 1, "max_spend_usd": 135.0}],
        ads_by_id={
            "ad_101": {"ad_id": "ad_101", "campaign_id": "campaign_test", "ad_source": "campaign"},
            "ad_102": {"ad_id": "ad_102", "campaign_id": "campaign_test", "ad_source": "campaign"},
        },
        deliveries=[
            {"delivery_id": "d1", "scope_id": "scope_1", "ad_id": "ad_101", "delivery_date": "2026-06-05", "spend_usd": 1000.0},
            {"delivery_id": "d2", "scope_id": "scope_1", "ad_id": "ad_102", "delivery_date": "2026-06-05", "spend_usd": 1000.0},
        ],
        outcome_reports={
            "d1": {"report_id": "o1", "count": 150, "reported_on": "2026-06-09"},  # floor(135*150/1000) = 20
            "d2": {"report_id": "o2", "count": 200, "reported_on": "2026-06-09"},  # floor(135*200/1000) = 27
        },
        secondary_reports={
            "d1": {"report_id": "s1", "numerator": 1, "denominator": 25, "reported_on": "2026-06-09", "window_days": 7},
            "d2": {"report_id": "s2", "numerator": 1, "denominator": 25, "reported_on": "2026-06-09", "window_days": 7},
        },
        active_ad_limits={
            ("scope_1", "ad_101"): {
                "limit_id": "lim_1", "scope_id": "scope_1", "ad_id": "ad_101",
                "max_spend_usd": 135.0, "remaining_capacity": None,
                "effective_on": "2026-06-09", "reported_on": "2026-06-09",
                "reason": "Full $135 booking. Contribution is $9.00 per qualifying order.",
            },
            ("scope_1", "ad_102"): {
                "limit_id": "lim_2", "scope_id": "scope_1", "ad_id": "ad_102",
                "max_spend_usd": 135.0, "remaining_capacity": None,
                "effective_on": "2026-06-09", "reported_on": "2026-06-09",
                "reason": "Full $135 booking without inline contribution figure.",
            },
        },
    )
    # Without override, ad_102 has no contribution term (rejected) and ad_101 wins: 20*(9.00-0.55)-135 = +34.00
    d_res_base = allocator.allocate_case(b_res)
    assert d_res_base.validation["passed"]
    assert d_res_base.to_output_allocations_json() == [
        {"ad_variant_id": "ad_101", "scope": {"scope_id": "scope_1"}, "allocation_usd": 135}
    ]
    assert any(
        r["ad_variant_id"] == "ad_102" and "missing_reservation_contribution_terms" in r["reasons"]
        for r in d_res_base.rejected_candidates
    )

    # With explicit per_ad_outcome_values_usd overriding ad_102 to $8.00:
    # ad_102: 27*(8.00-0.55)-135 = +66.15 > ad_101 (+34.00) -> ad_102 MUST now win!
    d_res_ovr = allocator.allocate_case(b_res, per_ad_outcome_values_usd={"ad_102": 8.00})
    assert d_res_ovr.validation["passed"]
    assert d_res_ovr.to_output_allocations_json() == [
        {"ad_variant_id": "ad_102", "scope": {"scope_id": "scope_1"}, "allocation_usd": 135}
    ]
    c102 = next(c for c in d_res_ovr.candidates_considered if c["ad_variant_id"] == "ad_102")
    assert c102["unit_contribution_usd"] == 8.00 and c102["projected_net_value_usd"] == 66.15

    # Explicit override making both reservations negative -> MUST leave full $135 unallocated
    d_res_neg = allocator.allocate_case(b_res, per_ad_outcome_values_usd={"ad_101": 4.00, "ad_102": 4.00})
    assert d_res_neg.validation["passed"]
    assert d_res_neg.allocations == [] and d_res_neg.unallocated_budget_usd == 135.0

    # 1D. Effective-date cutoff still enforced when question terms are post-cutoff and no override passed
    b_post = _make_bundle(
        case_id="p21_high1_post_cutoff",
        objective="net_value",
        budget_usd=100.0,
        as_of="2026-06-10",
        outcome_value_usd=None,
        question=(
            "Maximize net contribution. The signed contribution terms published and effective on "
            "2026-06-15 are $25 per qualifying unit for ad_1 and $30 for ad_2."
        ),
        scopes=b_std.scopes,
        ads_by_id=b_std.ads_by_id,
        deliveries=b_std.deliveries[:2],
        outcome_reports={"d1": b_std.outcome_reports_by_delivery["d1"], "d2": b_std.outcome_reports_by_delivery["d2"]},
        secondary_reports={"d1": b_std.secondary_reports_by_delivery["d1"], "d2": b_std.secondary_reports_by_delivery["d2"]},
    )
    d_post = allocator.allocate_case(b_post)
    assert d_post.economics_context.question_terms_post_cutoff is True
    assert d_post.allocations == [] and d_post.unallocated_budget_usd == 100.0 and d_post.validation["passed"]

    return True, "Propagated per_ad_outcome_values_usd across standard & reservation net_value paths; preserved missing-value, cutoff, and negative-NV rejections"


def test_high2_pairwise_fixed_bundle_conflicts() -> Tuple[bool, str]:
    allocator = BudgetAllocator()

    # Exact audit adversarial fixture: $200 budget, $200 scope caps in both Seattle & Boston
    # Seattle standalone ($60, 12 outcomes, 3/20=15%) + Boston standalone ($60, 8 outcomes, 1/20=5%)
    #   -> Coexistence valid: $120 spend, 20 outcomes, combined 4/40=10% <= 10%.
    # Two-market bundle ($42 Seattle + $58 Boston = $100, 17 outcomes, 2/30=6.67%) conflicts with BOTH.
    # Previously with only exclusive_group on Seattle+Bundle, Boston+Bundle ($160, 25 outcomes) illegally won!
    b = _make_bundle(
        case_id="p21_high2_audit_fixture",
        objective="max_confirmed_outcomes",
        budget_usd=200.0,
        secondary_operator="<=",
        secondary_limit_pct=10.0,
        scopes=[
            {"scope_id": "scope_seattle", "eligible": 1, "max_spend_usd": 200.0},
            {"scope_id": "scope_boston", "eligible": 1, "max_spend_usd": 200.0},
        ],
        ads_by_id={
            "ad_12": {"ad_id": "ad_12", "campaign_id": "campaign_test", "ad_source": "campaign"},
            "ad_13": {"ad_id": "ad_13", "campaign_id": "campaign_test", "ad_source": "campaign"},
        },
        deliveries=[],
        outcome_reports={},
        secondary_reports={},
    )

    # 2A. Asymmetric declaration: ONLY two_market_bundle declares conflicts_with
    opts_asym_bundle = [
        FixedBundleOption(
            option_id="seattle_standalone",
            label="Seattle standalone",
            legs=(FixedBundleLeg("scope_seattle", "ad_13", 60.0, 12, 3, 20),),
        ),
        FixedBundleOption(
            option_id="boston_standalone",
            label="Boston standalone",
            legs=(FixedBundleLeg("scope_boston", "ad_12", 60.0, 8, 1, 20),),
        ),
        FixedBundleOption(
            option_id="two_market_bundle",
            label="Two-market bundle",
            legs=(
                FixedBundleLeg("scope_seattle", "ad_13", 42.0, 10, 1, 12),
                FixedBundleLeg("scope_boston", "ad_12", 58.0, 7, 1, 18),
            ),
            conflicts_with=("seattle_standalone", "boston_standalone"),
        ),
    ]
    d_asym1 = allocator.allocate_case(b, fixed_bundle_options=opts_asym_bundle)
    assert d_asym1.validation["passed"], f"Validation failed: {d_asym1.validation['errors']}"
    assert _canon(d_asym1.to_output_allocations_json()) == [
        ("scope_boston", "ad_12", 60.0),
        ("scope_seattle", "ad_13", 60.0),
    ], f"Expected Seattle+Boston coexistence ($120), got {d_asym1.to_output_allocations_json()}"
    assert d_asym1.unallocated_budget_usd == 80.0
    # Verify illegal subset ['boston_standalone', 'two_market_bundle'] was explicitly rejected
    assert any(
        set(r["option_ids"]) == {"boston_standalone", "two_market_bundle"} and "pairwise_option_conflict" in r["reasons"]
        for r in d_asym1.rejected_candidates
    )

    # 2B. Reverse asymmetric declaration: ONLY standalones declare conflicts_with=("two_market_bundle",)
    opts_asym_standalones = [
        FixedBundleOption(
            option_id="seattle_standalone",
            label="Seattle standalone",
            legs=(FixedBundleLeg("scope_seattle", "ad_13", 60.0, 12, 3, 20),),
            conflicts_with=("two_market_bundle",),
        ),
        FixedBundleOption(
            option_id="boston_standalone",
            label="Boston standalone",
            legs=(FixedBundleLeg("scope_boston", "ad_12", 60.0, 8, 1, 20),),
            conflicts_with=("two_market_bundle",),
        ),
        FixedBundleOption(
            option_id="two_market_bundle",
            label="Two-market bundle",
            legs=(
                FixedBundleLeg("scope_seattle", "ad_13", 42.0, 10, 1, 12),
                FixedBundleLeg("scope_boston", "ad_12", 58.0, 7, 1, 18),
            ),
        ),
    ]
    d_asym2 = allocator.allocate_case(b, fixed_bundle_options=opts_asym_standalones)
    assert d_asym2.validation["passed"]
    assert _canon(d_asym2.to_output_allocations_json()) == [
        ("scope_boston", "ad_12", 60.0),
        ("scope_seattle", "ad_13", 60.0),
    ]
    assert d_asym2.unallocated_budget_usd == 80.0

    # 2C. Symmetric declaration (both sides declare conflicts_with) + per-scope 12% limit selects two_market_bundle alone
    opts_sym = [
        FixedBundleOption(
            option_id="seattle_standalone",
            label="Seattle standalone",
            legs=(FixedBundleLeg("scope_seattle", "ad_13", 60.0, 12, 3, 20),),
            conflicts_with=("two_market_bundle",),
        ),
        FixedBundleOption(
            option_id="boston_standalone",
            label="Boston standalone",
            legs=(FixedBundleLeg("scope_boston", "ad_12", 60.0, 8, 1, 20),),
            conflicts_with=("two_market_bundle",),
        ),
        FixedBundleOption(
            option_id="two_market_bundle",
            label="Two-market bundle",
            legs=(
                FixedBundleLeg("scope_seattle", "ad_13", 42.0, 10, 1, 12),
                FixedBundleLeg("scope_boston", "ad_12", 58.0, 7, 1, 18),
            ),
            conflicts_with=("seattle_standalone", "boston_standalone"),
        ),
    ]
    d_sym_mkt = allocator.allocate_case(b, fixed_bundle_options=opts_sym, per_scope_secondary_limit_pct=12.0)
    assert d_sym_mkt.validation["passed"]
    assert _canon(d_sym_mkt.to_output_allocations_json()) == [
        ("scope_boston", "ad_12", 58.0),
        ("scope_seattle", "ad_13", 42.0),
    ]
    assert d_sym_mkt.unallocated_budget_usd == 100.0

    # 2D. Backward-compatible exclusive_group still enforced
    opts_grp = [
        FixedBundleOption(
            option_id="opt_a",
            label="Option A",
            legs=(FixedBundleLeg("scope_seattle", "ad_13", 50.0, 10, 1, 20),),
            exclusive_group="grp_1",
        ),
        FixedBundleOption(
            option_id="opt_b",
            label="Option B",
            legs=(FixedBundleLeg("scope_boston", "ad_12", 50.0, 9, 1, 20),),
            exclusive_group="grp_1",
        ),
    ]
    d_grp = allocator.allocate_case(b, fixed_bundle_options=opts_grp)
    assert d_grp.validation["passed"]
    assert _canon(d_grp.to_output_allocations_json()) == [("scope_seattle", "ad_13", 50.0)]
    assert any(
        set(r["option_ids"]) == {"opt_a", "opt_b"} and "exclusive_option_overlap" in r["reasons"]
        for r in d_grp.rejected_candidates
    )

    return True, "Verified symmetric/asymmetric pairwise conflicts_with on $200/$200 audit fixture, valid coexistence, and backward-compatible exclusive_group"


def test_medium1_positive_remaining_capacity_surface(pool: ReadOnlyDatabasePool) -> Tuple[bool, str]:
    metrics_engine = MetricsEngine()
    allocator = BudgetAllocator(metrics_engine)

    # Exact required regression fixture:
    # max_spend_usd=None, remaining_capacity=5, historical spend=$50, historical outcomes=10 (CPO=$5 -> est cap $25)
    b = _make_bundle(
        case_id="p21_medium1_null_max_spend",
        objective="cost_per_outcome",
        budget_usd=100.0,
        scopes=[{"scope_id": "scope_1", "eligible": 1, "max_spend_usd": 100.0}],
        ads_by_id={"ad_1": {"ad_id": "ad_1", "campaign_id": "campaign_test", "ad_source": "campaign"}},
        deliveries=[
            {"delivery_id": "d1", "scope_id": "scope_1", "ad_id": "ad_1", "delivery_date": "2026-06-05", "spend_usd": 50.0}
        ],
        outcome_reports={"d1": {"report_id": "o1", "count": 10, "reported_on": "2026-06-09"}},
        secondary_reports={"d1": {"report_id": "s1", "numerator": 1, "denominator": 25, "reported_on": "2026-06-09", "window_days": 7}},
        active_ad_limits={
            ("scope_1", "ad_1"): {
                "limit_id": "lim_cap_only",
                "scope_id": "scope_1",
                "ad_id": "ad_1",
                "max_spend_usd": None,
                "remaining_capacity": 5,
                "effective_on": "2026-06-09",
                "reported_on": "2026-06-09",
                "reason": "Only 5 fulfillment slots remain; no dollar cap specified.",
            }
        },
    )
    metrics = metrics_engine.compute_case_metrics(b)
    decision = allocator.allocate_case(b, metrics)

    assert decision.validation["passed"], f"Validation failed: {decision.validation['errors']}"
    assert decision.to_output_allocations_json() == [
        {"ad_variant_id": "ad_1", "scope": {"scope_id": "scope_1"}, "allocation_usd": 25}
    ]
    assert decision.unallocated_budget_usd == 75.0

    # Candidate metadata must clearly distinguish authoritative hard cap ($100) vs estimated capacity cap ($25)
    c1 = decision.candidates_considered[0]
    assert c1["ad_limit_max_spend_usd"] is None
    assert c1["authoritative_hard_cap_usd"] == 100.0
    assert c1["capacity_implied_max_spend_usd"] == 25.0
    assert c1["capacity_cap_is_estimated"] is True
    assert c1["capacity_cap_binds_authoritative"] is True
    assert c1["effective_cap_usd"] == 25.0
    assert c1["effective_cap_source"] == "estimated_remaining_capacity"

    # Must surface explicit machine-readable assumption in AllocationDecision
    assert any(
        a.startswith("estimated_remaining_capacity_spend_cap:") and "ad_max_spend_usd=NULL" in a
        for a in decision.unresolved_assumptions
    ), f"Expected estimated_remaining_capacity_spend_cap assumption, got {decision.unresolved_assumptions}"

    # Must ALSO surface in appended JSONL trace
    with tempfile.TemporaryDirectory() as tmpdir:
        logger = EvidenceTraceLogger(traces_dir=Path(tmpdir), run_label="medium1_trace")
        path = logger.record_case_foundation_trace(b, metrics)
        logger.append_allocation_trace(decision)
        events = EvidenceTraceLogger.read_trace(path)
        assert len(events) == 5
        trace_assumptions = events[4]["payload"]["unresolved_assumptions"]
        assert any(a.startswith("estimated_remaining_capacity_spend_cap:") for a in trace_assumptions)
        trace_cand = events[4]["payload"]["candidates_considered"][0]
        assert trace_cand["effective_cap_source"] == "estimated_remaining_capacity"
        assert trace_cand["authoritative_hard_cap_usd"] == 100.0
        assert trace_cand["capacity_implied_max_spend_usd"] == 25.0

    # Verify real case_01 (where authoritative max_spend=55 < estimated 12*9=108) does NOT spuriously flag binding assumption
    samples = load_requests_csv(pool._config.csv_paths["sample_requests"])
    req01 = next(r for r in samples if r.case_id == "case_01")
    b01 = EvidenceRetriever(pool).retrieve_case_evidence(req01)
    d01 = allocator.allocate_case(b01)
    assert d01.validation["passed"]
    assert not any(a.startswith("estimated_remaining_capacity_spend_cap:") for a in d01.unresolved_assumptions)

    return True, "Surfaced estimated_remaining_capacity_spend_cap when max_spend_usd=NULL in both AllocationDecision & trace; non-binding case_01 stays clean"


def test_medium2_validator_adversarial_injections() -> Tuple[bool, str]:
    metrics_engine = MetricsEngine()
    allocator = BudgetAllocator(metrics_engine)

    # Rich fixture for non-bundle validator checks
    b_std = _make_bundle(
        case_id="p21_medium2_std",
        objective="cost_per_outcome",
        budget_usd=100.0,
        secondary_operator="<=",
        secondary_limit_pct=10.0,
        scopes=[
            {"scope_id": "scope_elig", "eligible": 1, "max_spend_usd": 60.0},
            {"scope_id": "scope_inelig", "eligible": 0, "max_spend_usd": 100.0},
        ],
        ads_by_id={
            "ad_ok": {"ad_id": "ad_ok", "campaign_id": "campaign_test", "ad_source": "campaign"},
            "ad_cap_zero": {"ad_id": "ad_cap_zero", "campaign_id": "campaign_test", "ad_source": "campaign"},
            "ad_cap_pos": {"ad_id": "ad_cap_pos", "campaign_id": "campaign_test", "ad_source": "campaign"},
            "ad_sec_pend": {"ad_id": "ad_sec_pend", "campaign_id": "campaign_test", "ad_source": "campaign"},
            "ad_sec_fail": {"ad_id": "ad_sec_fail", "campaign_id": "campaign_test", "ad_source": "campaign"},
            "ad_sec_unavail": {"ad_id": "ad_sec_unavail", "campaign_id": "campaign_test", "ad_source": "campaign"},
            "ad_prim_pend": {"ad_id": "ad_prim_pend", "campaign_id": "campaign_test", "ad_source": "campaign"},
            "ad_peer": {"ad_id": "ad_peer", "campaign_id": "campaign_test", "ad_source": "peer"},
            "ad_other_camp": {"ad_id": "ad_other_camp", "campaign_id": "campaign_other", "ad_source": "campaign"},
        },
        deliveries=[
            {"delivery_id": "d_ok", "scope_id": "scope_elig", "ad_id": "ad_ok", "delivery_date": "2026-06-05", "spend_usd": 50.0},
            {"delivery_id": "d_cz", "scope_id": "scope_elig", "ad_id": "ad_cap_zero", "delivery_date": "2026-06-05", "spend_usd": 50.0},
            {"delivery_id": "d_cp", "scope_id": "scope_elig", "ad_id": "ad_cap_pos", "delivery_date": "2026-06-05", "spend_usd": 50.0},
            {"delivery_id": "d_sp", "scope_id": "scope_elig", "ad_id": "ad_sec_pend", "delivery_date": "2026-06-05", "spend_usd": 50.0},
            {"delivery_id": "d_sf", "scope_id": "scope_elig", "ad_id": "ad_sec_fail", "delivery_date": "2026-06-05", "spend_usd": 50.0},
            {"delivery_id": "d_su", "scope_id": "scope_elig", "ad_id": "ad_sec_unavail", "delivery_date": "2026-06-05", "spend_usd": 50.0},
            {"delivery_id": "d_pp", "scope_id": "scope_elig", "ad_id": "ad_prim_pend", "delivery_date": "2026-06-05", "spend_usd": 50.0},
        ],
        outcome_reports={
            "d_ok": {"report_id": "o1", "count": 10, "reported_on": "2026-06-09"},
            "d_cz": {"report_id": "o2", "count": 10, "reported_on": "2026-06-09"},
            "d_cp": {"report_id": "o3", "count": 10, "reported_on": "2026-06-09"},  # CPO = $5
            "d_sp": {"report_id": "o4", "count": 10, "reported_on": "2026-06-09"},
            "d_sf": {"report_id": "o5", "count": 10, "reported_on": "2026-06-09"},
            "d_su": {"report_id": "o6", "count": 10, "reported_on": "2026-06-09"},
            "d_pp": {"report_id": "o7", "count": None, "reported_on": "2026-06-09", "settles_on": "2026-06-15"},
        },
        secondary_reports={
            "d_ok": {"report_id": "s1", "numerator": 1, "denominator": 25, "reported_on": "2026-06-09", "window_days": 7},
            "d_cz": {"report_id": "s2", "numerator": 1, "denominator": 25, "reported_on": "2026-06-09", "window_days": 7},
            "d_cp": {"report_id": "s3", "numerator": 1, "denominator": 25, "reported_on": "2026-06-09", "window_days": 7},
            "d_sp": {"report_id": "s4", "numerator": None, "denominator": 25, "reported_on": "2026-06-09", "window_days": 7, "settles_on": "2026-06-15"},
            "d_sf": {"report_id": "s5", "numerator": 5, "denominator": 25, "reported_on": "2026-06-09", "window_days": 7},  # 20% > 10%
            # d_su intentionally has no secondary report -> unavailable
            "d_pp": {"report_id": "s7", "numerator": 1, "denominator": 25, "reported_on": "2026-06-09", "window_days": 7},
        },
        active_ad_limits={
            ("scope_elig", "ad_ok"): {
                "limit_id": "l_ok", "scope_id": "scope_elig", "ad_id": "ad_ok",
                "max_spend_usd": 45.0, "remaining_capacity": None,
                "effective_on": "2026-06-09", "reported_on": "2026-06-09", "reason": "Cap $45",
            },
            ("scope_elig", "ad_cap_zero"): {
                "limit_id": "l_cz", "scope_id": "scope_elig", "ad_id": "ad_cap_zero",
                "max_spend_usd": 50.0, "remaining_capacity": 0,
                "effective_on": "2026-06-09", "reported_on": "2026-06-09", "reason": "0 rem cap",
            },
            ("scope_elig", "ad_cap_pos"): {
                "limit_id": "l_cp", "scope_id": "scope_elig", "ad_id": "ad_cap_pos",
                "max_spend_usd": None, "remaining_capacity": 5,  # est cap $25
                "effective_on": "2026-06-09", "reported_on": "2026-06-09", "reason": "5 rem cap",
            },
        },
    )
    m_std = metrics_engine.compute_case_metrics(b_std)
    sc_map = {s["scope_id"]: s for s in b_std.scopes}

    def check_rejects(allocs: List[Dict[str, Any]], unalloc: float, expected_prefix: str, mode: str = "standard") -> None:
        v = allocator._validate_allocation_decision(
            bundle=b_std,
            metrics=m_std,
            scope_by_id=sc_map,
            allocations=allocs,
            unallocated_budget_usd=unalloc,
            allocation_mode=mode,
        )
        assert v["passed"] is False, f"Expected failure ({expected_prefix}) but validator PASSED!"
        assert any(e.startswith(expected_prefix) for e in v["errors"]), (
            f"Expected error starting with {expected_prefix!r}, got {v['errors']}"
        )

    # Invariant 1: Ineligible scope, peer ad, cross-campaign ad
    check_rejects([{"ad_variant_id": "ad_ok", "scope": {"scope_id": "scope_inelig"}, "allocation_usd": 20}], 80.0, "ineligible_scope_funded:")
    check_rejects([{"ad_variant_id": "ad_peer", "scope": {"scope_id": "scope_elig"}, "allocation_usd": 20}], 80.0, "non_campaign_ad_funded:")
    check_rejects([{"ad_variant_id": "ad_other_camp", "scope": {"scope_id": "scope_elig"}, "allocation_usd": 20}], 80.0, "cross_campaign_ad_funded:")

    # Invariant 2: Duplicate (scope_id, ad_variant_id) entries
    check_rejects(
        [
            {"ad_variant_id": "ad_ok", "scope": {"scope_id": "scope_elig"}, "allocation_usd": 20},
            {"ad_variant_id": "ad_ok", "scope": {"scope_id": "scope_elig"}, "allocation_usd": 20},
        ],
        60.0,
        "duplicate_allocation_key:",
    )

    # Invariant 3: Scope cap exceeded & active ad cap exceeded
    check_rejects([{"ad_variant_id": "ad_ok", "scope": {"scope_id": "scope_elig"}, "allocation_usd": 50}], 50.0, "ad_limit_exceeded:")
    check_rejects(
        [
            {"ad_variant_id": "ad_ok", "scope": {"scope_id": "scope_elig"}, "allocation_usd": 45},
            {"ad_variant_id": "ad_cap_pos", "scope": {"scope_id": "scope_elig"}, "allocation_usd": 20},
        ],
        35.0,
        "scope_cap_exceeded:",
    )

    # Invariant 4: Zero & positive remaining_capacity violated in standard mode
    check_rejects([{"ad_variant_id": "ad_cap_zero", "scope": {"scope_id": "scope_elig"}, "allocation_usd": 10}], 90.0, "remaining_capacity_zero_violated:")
    check_rejects([{"ad_variant_id": "ad_cap_pos", "scope": {"scope_id": "scope_elig"}, "allocation_usd": 30}], 70.0, "remaining_capacity_cap_exceeded:")

    # Invariant 6: Pending / failing / unavailable secondary & unsettled primary
    check_rejects([{"ad_variant_id": "ad_sec_pend", "scope": {"scope_id": "scope_elig"}, "allocation_usd": 10}], 90.0, "secondary_limit_not_met:")
    check_rejects([{"ad_variant_id": "ad_sec_fail", "scope": {"scope_id": "scope_elig"}, "allocation_usd": 10}], 90.0, "secondary_limit_not_met:")
    check_rejects([{"ad_variant_id": "ad_sec_unavail", "scope": {"scope_id": "scope_elig"}, "allocation_usd": 10}], 90.0, "secondary_limit_not_met:")
    check_rejects([{"ad_variant_id": "ad_prim_pend", "scope": {"scope_id": "scope_elig"}, "allocation_usd": 10}], 90.0, "primary_not_confirmed:")

    # Invariant 8: Cent-exact budget reconciliation (1-cent drift MUST FAIL!)
    check_rejects([{"ad_variant_id": "ad_ok", "scope": {"scope_id": "scope_elig"}, "allocation_usd": 40}], 59.99, "budget_reconciliation_failed:")
    check_rejects([{"ad_variant_id": "ad_ok", "scope": {"scope_id": "scope_elig"}, "allocation_usd": 40}], 60.01, "budget_reconciliation_failed:")

    # Fixed-bundles adversarial validator injections (Invariants 4, 5, 7)
    b_fb = _make_bundle(
        case_id="p21_medium2_fb",
        objective="max_confirmed_outcomes",
        budget_usd=200.0,
        secondary_operator="<=",
        secondary_limit_pct=10.0,
        scopes=[
            {"scope_id": "scope_seattle", "eligible": 1, "max_spend_usd": 200.0},
            {"scope_id": "scope_boston", "eligible": 1, "max_spend_usd": 200.0},
        ],
        ads_by_id={
            "ad_12": {"ad_id": "ad_12", "campaign_id": "campaign_test", "ad_source": "campaign"},
            "ad_13": {"ad_id": "ad_13", "campaign_id": "campaign_test", "ad_source": "campaign"},
        },
        deliveries=[],
        outcome_reports={},
        secondary_reports={},
        active_ad_limits={
            ("scope_seattle", "ad_13"): {
                "limit_id": "lim_fb_cap", "scope_id": "scope_seattle", "ad_id": "ad_13",
                "max_spend_usd": 100.0, "remaining_capacity": 10,
                "effective_on": "2026-06-09", "reported_on": "2026-06-09", "reason": "Max 10 units",
            }
        },
    )
    m_fb = metrics_engine.compute_case_metrics(b_fb)
    sc_fb = {s["scope_id"]: s for s in b_fb.scopes}

    opt_sea = FixedBundleOption(
        option_id="seattle_standalone",
        label="Seattle",
        legs=(FixedBundleLeg("scope_seattle", "ad_13", 60.0, 12, 3, 20),),  # 12 outcomes > 10 rem_cap AND 15% > 10%
    )
    opt_bos = FixedBundleOption(
        option_id="boston_standalone",
        label="Boston",
        legs=(FixedBundleLeg("scope_boston", "ad_12", 60.0, 8, 1, 20),),
        exclusive_group="g1",
    )
    opt_bun = FixedBundleOption(
        option_id="two_market_bundle",
        label="Bundle",
        legs=(
            FixedBundleLeg("scope_seattle", "ad_13", 42.0, 10, 1, 12),
            FixedBundleLeg("scope_boston", "ad_12", 58.0, 7, 1, 18),
        ),
        conflicts_with=("seattle_standalone", "boston_standalone"),
    )
    opt_grp2 = FixedBundleOption(
        option_id="boston_alt",
        label="Boston Alt",
        legs=(FixedBundleLeg("scope_boston", "ad_12", 40.0, 5, 0, 20),),
        exclusive_group="g1",
    )
    catalog = [opt_sea, opt_bos, opt_bun, opt_grp2]

    # FB-1: Pairwise conflict violated (boston + bundle)
    v_pair = allocator._validate_allocation_decision(
        bundle=b_fb, metrics=m_fb, scope_by_id=sc_fb,
        allocations=[
            {"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_seattle"}, "allocation_usd": 42},
            {"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_boston"}, "allocation_usd": 118},
        ],
        unallocated_budget_usd=40.0,
        allocation_mode="fixed_bundles",
        fixed_bundle_options=catalog,
        selected_bundle_options=[opt_bos, opt_bun],
    )
    assert not v_pair["passed"] and any(e.startswith("fixed_bundle_pairwise_conflict:") for e in v_pair["errors"])

    # FB-2: Combined secondary failed (seattle_standalone alone: 3/20 = 15% > 10%) AND positive remaining_capacity exceeded (12 > 10)
    v_sec_cap = allocator._validate_allocation_decision(
        bundle=b_fb, metrics=m_fb, scope_by_id=sc_fb,
        allocations=[{"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_seattle"}, "allocation_usd": 60}],
        unallocated_budget_usd=140.0,
        allocation_mode="fixed_bundles",
        fixed_bundle_options=catalog,
        selected_bundle_options=[opt_sea],
    )
    assert not v_sec_cap["passed"]
    assert any(e.startswith("fixed_bundle_combined_secondary_failed:") for e in v_sec_cap["errors"])
    assert any(e.startswith("fixed_bundle_remaining_capacity_exceeded:") for e in v_sec_cap["errors"])

    # FB-3: Per-scope secondary limit failed (seattle + boston = 4/40=10% combined OK, but Seattle 15% > 12% per-scope!)
    v_per_sc = allocator._validate_allocation_decision(
        bundle=b_fb, metrics=m_fb, scope_by_id=sc_fb,
        allocations=[
            {"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_seattle"}, "allocation_usd": 60},
            {"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_boston"}, "allocation_usd": 60},
        ],
        unallocated_budget_usd=80.0,
        allocation_mode="fixed_bundles",
        fixed_bundle_options=catalog,
        selected_bundle_options=[opt_sea, opt_bos],
        per_scope_secondary_limit_pct=12.0,
    )
    assert not v_per_sc["passed"]
    assert any(e.startswith("fixed_bundle_per_scope_secondary_failed:scope_seattle:") for e in v_per_sc["errors"])

    # FB-4: exclusive_group violation + duplicate option + unknown option + leg mismatch
    v_grp = allocator._validate_allocation_decision(
        bundle=b_fb, metrics=m_fb, scope_by_id=sc_fb,
        allocations=[{"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_boston"}, "allocation_usd": 100}],
        unallocated_budget_usd=100.0,
        allocation_mode="fixed_bundles",
        fixed_bundle_options=catalog,
        selected_bundle_options=[opt_bos, opt_grp2],
    )
    assert not v_grp["passed"] and any(e.startswith("fixed_bundle_exclusive_group_conflict:") for e in v_grp["errors"])

    v_mismatch = allocator._validate_allocation_decision(
        bundle=b_fb, metrics=m_fb, scope_by_id=sc_fb,
        allocations=[{"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_boston"}, "allocation_usd": 50}],
        unallocated_budget_usd=150.0,
        allocation_mode="fixed_bundles",
        fixed_bundle_options=catalog,
        selected_bundle_options=[opt_bos],
    )
    assert not v_mismatch["passed"] and "fixed_bundle_allocations_mismatch_selected_legs" in v_mismatch["errors"]

    v_missing_sel = allocator._validate_allocation_decision(
        bundle=b_fb, metrics=m_fb, scope_by_id=sc_fb,
        allocations=[{"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_boston"}, "allocation_usd": 60}],
        unallocated_budget_usd=140.0,
        allocation_mode="fixed_bundles",
        fixed_bundle_options=catalog,
        selected_bundle_options=None,
    )
    assert not v_missing_sel["passed"] and "fixed_bundles_missing_selected_options" in v_missing_sel["errors"]

    return True, "All 20 adversarial validator injections across standard & fixed_bundles modes were rejected with exact error codes"


def test_low1_no_dead_seen_keys() -> Tuple[bool, str]:
    allocator_src = (REPO_ROOT / "code" / "tools" / "allocator.py").read_text(encoding="utf-8")
    tree = ast.parse(allocator_src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == "seen_keys":
            raise AssertionError("Dead variable 'seen_keys' still present in code/tools/allocator.py")
    return True, "Verified dead variable seen_keys removed from code/tools/allocator.py"


def test_low2_foundation_trace_overwrite_protection(pool: ReadOnlyDatabasePool) -> Tuple[bool, str]:
    samples = load_requests_csv(pool._config.csv_paths["sample_requests"])
    req01 = next(r for r in samples if r.case_id == "case_01")
    retriever = EvidenceRetriever(pool)
    metrics_engine = MetricsEngine()
    allocator = BudgetAllocator(metrics_engine)

    bundle = retriever.retrieve_case_evidence(req01)
    metrics = metrics_engine.compute_case_metrics(bundle)
    decision = allocator.allocate_case(bundle, metrics)

    with tempfile.TemporaryDirectory() as tmpdir:
        logger = EvidenceTraceLogger(traces_dir=Path(tmpdir), run_label="low2_protection")

        # 1. Initialize foundation trace (4 events) and append Phase 2 allocation (5th event)
        path = logger.record_case_foundation_trace(bundle, metrics)
        logger.append_allocation_trace(decision)
        raw_after_5 = path.read_bytes()
        events_after_5 = EvidenceTraceLogger.read_trace(path)
        assert len(events_after_5) == 5

        # 2. Default policy on_existing="reject" MUST raise FileExistsError and leave bytes 100% unchanged
        raised_exists = False
        try:
            logger.record_case_foundation_trace(bundle, metrics)
        except FileExistsError:
            raised_exists = True
        assert raised_exists, "record_case_foundation_trace() failed to raise FileExistsError on existing trace"
        assert path.read_bytes() == raw_after_5, "Existing trace bytes were modified on rejected re-invocation!"

        # 3. on_existing="append_idempotent" MUST preserve original 5 lines byte-for-byte & append 6th event
        logger.record_case_foundation_trace(bundle, metrics, on_existing="append_idempotent")
        raw_after_6 = path.read_bytes()
        assert raw_after_6.startswith(raw_after_5), "append_idempotent altered or truncated original trace bytes!"
        events_after_6 = EvidenceTraceLogger.read_trace(path)
        assert len(events_after_6) == 6
        assert events_after_6[:5] == events_after_5
        assert events_after_6[5]["event_type"] == "foundation_reinit_skipped"
        assert events_after_6[5]["payload"]["existing_trace_preserved"] is True

        # 4. Invalid policy must raise ValueError
        raised_val = False
        try:
            logger.record_case_foundation_trace(bundle, metrics, on_existing="overwrite")
        except ValueError:
            raised_val = True
        assert raised_val, "Invalid on_existing policy did not raise ValueError"

    # 5. Verify on-disk existing phase1_sample (37 files x 4 events) and phase2_sample (37 files x 5 events) intact
    p1_dir = pool._config.traces_dir / "phase1_sample"
    p2_dir = pool._config.traces_dir / "phase2_sample"
    p1_files = sorted(p1_dir.glob("*.jsonl"))
    p2_files = sorted(p2_dir.glob("*.jsonl"))
    assert len(p1_files) == 37, f"Expected 37 phase1_sample traces, found {len(p1_files)}"
    assert len(p2_files) == 37, f"Expected 37 phase2_sample traces, found {len(p2_files)}"
    for pf in p1_files:
        assert len(EvidenceTraceLogger.read_trace(pf)) == 4
    for pf in p2_files:
        assert len(EvidenceTraceLogger.read_trace(pf)) == 5

    return True, "Verified default FileExistsError rejection, byte-preserving append_idempotent (5 -> 6 events), and 37+37 on-disk sample traces intact"


def main() -> int:
    cfg = AppConfig.from_env()
    all_passed = True
    print("=== PHASE 2.1 CRITICAL DEFECT REMEDIATION VALIDATION SUITE ===")

    with ReadOnlyDatabasePool(cfg) as pool:
        for name, fn in [
            ("HIGH 1: Per-ad outcome_value_usd overrides (standard + reservation)", lambda: test_high1_per_ad_outcome_value_overrides()),
            ("HIGH 2: Symmetric pairwise fixed-bundle conflicts_with", lambda: test_high2_pairwise_fixed_bundle_conflicts()),
            ("MEDIUM 1: Positive remaining_capacity assumption surfacing (max_spend=NULL)", lambda: test_medium1_positive_remaining_capacity_surface(pool)),
            ("MEDIUM 2: Allocation-mode-independent validator adversarial injections", lambda: test_medium2_validator_adversarial_injections()),
            ("LOW 1: Dead variable seen_keys removed", lambda: test_low1_no_dead_seen_keys()),
            ("LOW 2: Foundation trace overwrite protection & immutability", lambda: test_low2_foundation_trace_overwrite_protection(pool)),
        ]:
            ok, msg = fn()
            print(f"[{'PASS' if ok else 'FAIL'}] {name}: {msg}")
            if not ok:
                all_passed = False

    print("\nOVERALL:", "ALL TESTS PASSED" if all_passed else "FAILURES DETECTED")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
