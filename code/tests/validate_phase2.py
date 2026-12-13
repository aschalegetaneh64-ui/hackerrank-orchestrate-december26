"""Phase 2 deterministic allocation, cap resolution, and adversarial validation suite.

Tests:
1. All 37 sample requests vs `dataset/sample_output.csv`:
   - 37/37 exact budget reconciliations (`sum(allocations) + unallocated_budget_usd == budget_usd`)
   - 37/37 exact allocation & `unallocated_budget_usd` matches
   - Zero ineligible scope allocations
   - Zero peer ad allocations
   - Zero cap or capacity violations
   - Zero pending-secondary or failing-secondary allocations
   - Append-only traceability under `code/traces/phase2_sample/` (Phase 1 events preserved intact + Phase 2 event appended)
2. Zero-budget handling (real `case_34` + synthetic zero-budget with passing candidates).
3. Objective-specific allocation verification across `cost_per_outcome`, `net_value` (including
   per-dollar ROI ranking on `case_12` and negative/missing-input refusal), and `max_confirmed_outcomes`.
4. Question-embedded signed contribution terms (active `effective_on <= as_of` vs post-cutoff ignored).
5. Reservation-only full-budget `net_value` alternatives (positive winner selected at full reservation
   price; all-negative alternatives -> $0 allocated and full budget unallocated; never funds >1 option).
6. Indivisible complete-block `max_confirmed_outcomes` reservations (no partial blocks; selects single
   highest projected whole-outcome block; leaves remainder unallocated; blocks unaffordable quotes).
7. Combinatorial fixed-bundle options (account-wide vs per-market secondary cap enforcement).
8. Adversarial conflicting caps & capacity limits:
   - `ad_limit.max_spend_usd > 0` vs `remaining_capacity == 0` -> blocked ($0)
   - `remaining_capacity > 0` tighter than `ad_limit.max_spend_usd` -> capacity cap binds & spills to next ad
   - `ad_limit.max_spend_usd > scope.max_spend_usd` -> scope cap binds
   - Future-scheduled `ad_limit` (`effective_on > as_of`) -> ignored today
   - Peer ad injected with best CPO -> rejected (`non_campaign_ad`)
   - Pending primary or pending secondary metric with best CPO -> rejected
9. Testing allowance semantics (`evaluate_test_budget_allowance` on `case_636` & `case_637`, verifying
   `unallocated_budget_usd` is unaffected by proposed test costs).
10. Append-only trace preservation test (multiple appends never overwrite prior events).
"""

from __future__ import annotations

import copy
import csv
import json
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
    evaluate_test_budget_allowance,
    extract_question_economics,
)
from code.tools.db_tools import MarketingRequest, ReadOnlyDatabasePool, load_requests_csv
from code.tools.evidence_retriever import CaseEvidenceBundle, EvidenceRetriever, TemporalAudit
from code.tools.metrics_engine import MetricsEngine
from code.tools.trace_logger import EvidenceTraceLogger


def _make_synthetic_bundle(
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


def _canonicalize_allocs(allocs: List[Dict[str, Any]]) -> List[Tuple[str, str, float]]:
    return sorted(
        (a["scope"]["scope_id"], a["ad_variant_id"], round(float(a["allocation_usd"]), 2))
        for a in allocs
    )


def test_all_37_samples(pool: ReadOnlyDatabasePool) -> Tuple[bool, str, Dict[str, Any]]:
    samples = load_requests_csv(pool._config.csv_paths["sample_requests"])
    with pool._config.csv_paths["sample_output"].open("r", encoding="utf-8", newline="") as f:
        expected_by_case = {row["case_id"]: row for row in csv.DictReader(f)}

    retriever = EvidenceRetriever(pool)
    metrics_engine = MetricsEngine()
    allocator = BudgetAllocator(metrics_engine)
    existing_p1_tracer = EvidenceTraceLogger(traces_dir=pool._config.traces_dir, run_label="phase1_sample")
    existing_p2_tracer = EvidenceTraceLogger(traces_dir=pool._config.traces_dir, run_label="phase2_sample")

    # Snapshot existing on-disk traces so we verify byte-for-byte preservation
    p1_bytes_before = {
        req.case_id: existing_p1_tracer.trace_path(req.case_id).read_bytes()
        for req in samples
        if existing_p1_tracer.trace_path(req.case_id).exists()
    }
    p2_bytes_before = {
        req.case_id: existing_p2_tracer.trace_path(req.case_id).read_bytes()
        for req in samples
        if existing_p2_tracer.trace_path(req.case_id).exists()
    }

    reconciled_count = 0
    exact_alloc_matches = 0
    exact_unalloc_matches = 0
    order_matches = 0
    validation_passes = 0
    traces_verified = 0
    mismatches: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        fresh_tracer = EvidenceTraceLogger(traces_dir=Path(tmpdir), run_label="phase2_sample_fresh")

        for req in samples:
            bundle = retriever.retrieve_case_evidence(req)
            metrics = metrics_engine.compute_case_metrics(bundle)
            decision = allocator.allocate_case(bundle, metrics)

            # Verify fresh Phase 1 foundation trace + APPEND Phase 2 allocation trace in isolated temp dir
            trace_path = fresh_tracer.record_case_foundation_trace(bundle, metrics)
            before_events = EvidenceTraceLogger.read_trace(trace_path)
            assert len(before_events) == 4
            fresh_tracer.append_allocation_trace(decision)
            after_events = EvidenceTraceLogger.read_trace(trace_path)
            assert len(after_events) == 5, f"Expected 5 events after append on {req.case_id}, got {len(after_events)}"
            assert after_events[:4] == before_events, f"Phase 1 events altered on {req.case_id}!"

            # Also verify existing on-disk Phase 2 trace file remains intact with 5 events
            existing_p2_path = existing_p2_tracer.trace_path(req.case_id)
            assert existing_p2_path.exists(), f"Missing existing Phase 2 trace for {req.case_id}"
            existing_p2_events = EvidenceTraceLogger.read_trace(existing_p2_path)
            assert len(existing_p2_events) == 5, (
                f"Expected 5 events in existing Phase 2 trace for {req.case_id}, got {len(existing_p2_events)}"
            )

            for events_to_check in (after_events, existing_p2_events):
                p2_payload = events_to_check[4]["payload"]
                for required_key in (
                    "applicable_caps",
                    "candidates_considered",
                    "rejected_candidates",
                    "selected_allocations",
                    "unallocated_budget_usd",
                    "validation",
                ):
                    assert required_key in p2_payload, f"Missing trace key {required_key} on {req.case_id}"
            traces_verified += 1

            if decision.validation["budget_reconciled"]:
                reconciled_count += 1
            if decision.validation["passed"]:
                validation_passes += 1

            exp_row = expected_by_case[req.case_id]
            exp_allocs = json.loads(exp_row["allocations_json"])
            exp_unalloc = round(float(exp_row["unallocated_budget_usd"]), 2)
            got_allocs = decision.to_output_allocations_json()
            got_unalloc = round(float(decision.unallocated_budget_usd), 2)

            alloc_match = _canonicalize_allocs(got_allocs) == _canonicalize_allocs(exp_allocs)
            unalloc_match = abs(got_unalloc - exp_unalloc) <= 1e-6
            if alloc_match:
                exact_alloc_matches += 1
            if unalloc_match:
                exact_unalloc_matches += 1
            if got_allocs == exp_allocs:
                order_matches += 1

            if not (alloc_match and unalloc_match and decision.validation["passed"]):
                mismatches.append(
                    {
                        "case_id": req.case_id,
                        "got_allocs": got_allocs,
                        "exp_allocs": exp_allocs,
                        "got_unalloc": got_unalloc,
                        "exp_unalloc": exp_unalloc,
                        "validation_errors": decision.validation["errors"],
                    }
                )

    # Assert on-disk phase1_sample & phase2_sample traces are byte-for-byte unchanged
    for req in samples:
        assert existing_p1_tracer.trace_path(req.case_id).read_bytes() == p1_bytes_before[req.case_id]
        assert existing_p2_tracer.trace_path(req.case_id).read_bytes() == p2_bytes_before[req.case_id]

    ok = (
        len(samples) == 37
        and reconciled_count == 37
        and exact_alloc_matches == 37
        and exact_unalloc_matches == 37
        and validation_passes == 37
        and traces_verified == 37
        and len(mismatches) == 0
    )
    summary = {
        "total": len(samples),
        "reconciled": reconciled_count,
        "exact_alloc_matches": exact_alloc_matches,
        "exact_order_matches": order_matches,
        "exact_unalloc_matches": exact_unalloc_matches,
        "validation_passes": validation_passes,
        "traces_verified": traces_verified,
        "mismatches": mismatches,
    }
    msg = (
        f"reconciled={reconciled_count}/37, exact_allocs={exact_alloc_matches}/37 "
        f"(order_exact={order_matches}/37), exact_unalloc={exact_unalloc_matches}/37, "
        f"validation={validation_passes}/37, traces={traces_verified}/37"
    )
    return ok, msg, summary


def test_zero_budget_handling(pool: ReadOnlyDatabasePool) -> Tuple[bool, str]:
    samples = load_requests_csv(pool._config.csv_paths["sample_requests"])
    req34 = next(r for r in samples if r.case_id == "case_34")
    retriever = EvidenceRetriever(pool)
    allocator = BudgetAllocator()

    b34 = retriever.retrieve_case_evidence(req34)
    d34 = allocator.allocate_case(b34)
    assert d34.allocations == [] and d34.unallocated_budget_usd == 0.0 and d34.validation["passed"]

    # Synthetic zero-budget case where candidate has positive scope cap and passing metrics
    syn = _make_synthetic_bundle(
        case_id="syn_zero_budget",
        objective="cost_per_outcome",
        budget_usd=0.0,
        scopes=[{"scope_id": "scope_1", "eligible": 1, "max_spend_usd": 100.0}],
        ads_by_id={"ad_1": {"ad_id": "ad_1", "campaign_id": "campaign_test", "ad_source": "campaign"}},
        deliveries=[{"delivery_id": "d1", "scope_id": "scope_1", "ad_id": "ad_1", "delivery_date": "2026-06-05", "spend_usd": 50.0}],
        outcome_reports={"d1": {"report_id": "o1", "count": 10, "reported_on": "2026-06-09"}},
        secondary_reports={"d1": {"report_id": "s1", "numerator": 1, "denominator": 25, "reported_on": "2026-06-09", "window_days": 7}},
    )
    dsyn = allocator.allocate_case(syn)
    assert dsyn.allocations == [] and dsyn.unallocated_budget_usd == 0.0 and dsyn.validation["passed"]
    assert any("zero_case_budget" in r["reasons"] for r in dsyn.rejected_candidates)
    return True, "Verified real case_34 ($0 budget) and synthetic $0 budget with passing candidate"


def test_question_embedded_net_value_and_cutoff() -> Tuple[bool, str]:
    allocator = BudgetAllocator()

    # Active signed contribution terms published <= as_of
    q_active = (
        "Maximize net contribution. The signed contribution terms published and effective on "
        "2026-06-09 are $18 per qualifying unit for ad_1 and $25 for ad_2."
    )
    b_active = _make_synthetic_bundle(
        case_id="syn_q_terms_active",
        objective="net_value",
        budget_usd=125.0,
        as_of="2026-06-10",
        outcome_value_usd=None,
        question=q_active,
        scopes=[{"scope_id": "scope_1", "eligible": 1, "max_spend_usd": 125.0}],
        ads_by_id={
            "ad_1": {"ad_id": "ad_1", "campaign_id": "campaign_test", "ad_source": "campaign"},
            "ad_2": {"ad_id": "ad_2", "campaign_id": "campaign_test", "ad_source": "campaign"},
        },
        deliveries=[
            {"delivery_id": "d1", "scope_id": "scope_1", "ad_id": "ad_1", "delivery_date": "2026-06-05", "spend_usd": 100.0},
            {"delivery_id": "d2", "scope_id": "scope_1", "ad_id": "ad_2", "delivery_date": "2026-06-05", "spend_usd": 100.0},
        ],
        outcome_reports={
            "d1": {"report_id": "o1", "count": 10, "reported_on": "2026-06-09"},  # nv = 10*18 - 100 = 80
            "d2": {"report_id": "o2", "count": 8, "reported_on": "2026-06-09"},   # nv = 8*25 - 100 = 100 (higher!)
        },
        secondary_reports={
            "d1": {"report_id": "s1", "numerator": 1, "denominator": 20, "reported_on": "2026-06-09", "window_days": 7},
            "d2": {"report_id": "s2", "numerator": 1, "denominator": 20, "reported_on": "2026-06-09", "window_days": 7},
        },
    )
    d_act = allocator.allocate_case(b_active)
    assert d_act.validation["passed"]
    assert d_act.to_output_allocations_json() == [{"ad_variant_id": "ad_2", "scope": {"scope_id": "scope_1"}, "allocation_usd": 125}]
    assert d_act.unallocated_budget_usd == 0.0

    # Post-cutoff signed contribution terms (effective_on > as_of) -> MUST be ignored, $0 allocated
    q_future = (
        "Maximize net contribution. The signed contribution terms published and effective on "
        "2026-06-15 are $18 per qualifying unit for ad_1 and $25 for ad_2."
    )
    b_future = _make_synthetic_bundle(
        case_id="syn_q_terms_future",
        objective="net_value",
        budget_usd=125.0,
        as_of="2026-06-10",
        outcome_value_usd=None,
        question=q_future,
        scopes=b_active.scopes,
        ads_by_id=b_active.ads_by_id,
        deliveries=b_active.deliveries,
        outcome_reports=b_active.outcome_reports_by_delivery,
        secondary_reports=b_active.secondary_reports_by_delivery,
    )
    d_fut = allocator.allocate_case(b_future)
    assert d_fut.economics_context.question_terms_post_cutoff is True
    assert d_fut.allocations == [] and d_fut.unallocated_budget_usd == 125.0 and d_fut.validation["passed"]

    # Negative historical net_value must NOT be funded
    b_neg = _make_synthetic_bundle(
        case_id="syn_neg_nv",
        objective="net_value",
        budget_usd=100.0,
        outcome_value_usd=5.0,
        incentive_cost_usd=1.0,
        scopes=[{"scope_id": "scope_1", "eligible": 1, "max_spend_usd": 100.0}],
        ads_by_id={"ad_1": {"ad_id": "ad_1", "campaign_id": "campaign_test", "ad_source": "campaign"}},
        deliveries=[{"delivery_id": "d1", "scope_id": "scope_1", "ad_id": "ad_1", "delivery_date": "2026-06-05", "spend_usd": 100.0}],
        outcome_reports={"d1": {"report_id": "o1", "count": 10, "reported_on": "2026-06-09"}},  # 10*(5-1) - 100 = -60
        secondary_reports={"d1": {"report_id": "s1", "numerator": 1, "denominator": 20, "reported_on": "2026-06-09", "window_days": 7}},
    )
    d_neg = allocator.allocate_case(b_neg)
    assert d_neg.allocations == [] and d_neg.unallocated_budget_usd == 100.0
    assert any("non_positive_net_value" in r["reasons"] for r in d_neg.rejected_candidates)

    return True, "Verified active question-embedded net_value terms, post-cutoff rejection, and negative net_value refusal"


def test_reservation_only_alternatives() -> Tuple[bool, str]:
    allocator = BudgetAllocator()

    q_nv_res = (
        "The reservations are full-budget alternatives. Use at most one and leave the budget "
        "unallocated if neither offers positive net value. For each, project whole qualifying "
        "outcomes by multiplying its reservation price by historical outcomes per historical ad "
        "dollar and rounding down. Use the signed contribution per qualifying order before "
        "incentives, subtract the per-order incentive in this request, then subtract the "
        "reservation price from total contribution. Use the settled historical secondary rate to check eligibility."
    )

    # 1. Positive net_value winner (ad_101: floor(135*160/1024.2)=21 -> 21*(9.20-0.55)-135 = +46.65;
    #    ad_102: floor(135*220/1024.2)=28 -> 28*(6.30-0.55)-135 = +26.00 -> pick ad_101 ONLY)
    b_pos = _make_synthetic_bundle(
        case_id="syn_res_nv_pos",
        objective="net_value",
        budget_usd=135.0,
        incentive_cost_usd=0.55,
        question=q_nv_res,
        scopes=[{"scope_id": "scope_1", "eligible": 1, "max_spend_usd": 135.0}],
        ads_by_id={
            "ad_101": {"ad_id": "ad_101", "campaign_id": "campaign_test", "ad_source": "campaign"},
            "ad_102": {"ad_id": "ad_102", "campaign_id": "campaign_test", "ad_source": "campaign"},
        },
        deliveries=[
            {"delivery_id": "d1", "scope_id": "scope_1", "ad_id": "ad_101", "delivery_date": "2026-06-05", "spend_usd": 1024.20},
            {"delivery_id": "d2", "scope_id": "scope_1", "ad_id": "ad_102", "delivery_date": "2026-06-05", "spend_usd": 1024.20},
        ],
        outcome_reports={
            "d1": {"report_id": "o1", "count": 160, "reported_on": "2026-06-09"},
            "d2": {"report_id": "o2", "count": 220, "reported_on": "2026-06-09"},
        },
        secondary_reports={
            "d1": {"report_id": "s1", "numerator": 2, "denominator": 50, "reported_on": "2026-06-09", "window_days": 7},
            "d2": {"report_id": "s2", "numerator": 2, "denominator": 50, "reported_on": "2026-06-09", "window_days": 7},
        },
        active_ad_limits={
            ("scope_1", "ad_101"): {
                "limit_id": "lim_1", "scope_id": "scope_1", "ad_id": "ad_101",
                "max_spend_usd": 135.0, "remaining_capacity": None,
                "effective_on": "2026-06-09", "reported_on": "2026-06-09",
                "reason": "Signed account finance terms for this full $135 booking. Contribution is $9.20 per qualifying order, after merchandise and fulfillment costs and before the per-order incentive.",
            },
            ("scope_1", "ad_102"): {
                "limit_id": "lim_2", "scope_id": "scope_1", "ad_id": "ad_102",
                "max_spend_usd": 135.0, "remaining_capacity": None,
                "effective_on": "2026-06-09", "reported_on": "2026-06-09",
                "reason": "Signed account finance terms for this full $135 booking. Contribution is $6.30 per qualifying order, after merchandise and fulfillment costs and before the per-order incentive.",
            },
        },
    )
    d_pos = allocator.allocate_case(b_pos)
    assert d_pos.allocation_mode == "reservation_net_value"
    assert d_pos.validation["passed"]
    assert d_pos.to_output_allocations_json() == [{"ad_variant_id": "ad_101", "scope": {"scope_id": "scope_1"}, "allocation_usd": 135}]
    assert d_pos.unallocated_budget_usd == 0.0
    c101 = next(c for c in d_pos.candidates_considered if c["ad_variant_id"] == "ad_101")
    assert c101["projected_outcomes"] == 21 and c101["projected_net_value_usd"] == 46.65

    # 2. All-negative reservation alternatives -> $0 allocated, $135 unallocated
    b_all_neg = copy.deepcopy(b_pos)
    b_all_neg.request = MarketingRequest(
        case_id="syn_res_nv_neg",
        campaign_id="campaign_test",
        question=q_nv_res,
        as_of="2026-06-10",
        decision_deadline="2026-06-11",
        budget_usd=135.0,
        objective="net_value",
        success_event="fulfilled_order",
        outcome_value_usd=None,
        incentive_cost_usd=0.60,
        secondary_metric="return_rate",
        secondary_operator="<=",
        secondary_limit_pct=10.0,
    )
    b_all_neg.active_ad_limits[("scope_1", "ad_101")]["reason"] = (
        "Signed account finance terms for this full $135 booking. Contribution is $5.85 per qualifying order."
    )
    b_all_neg.active_ad_limits[("scope_1", "ad_102")]["reason"] = (
        "Signed account finance terms for this full $135 booking. Contribution is $4.10 per qualifying order."
    )
    d_all_neg = allocator.allocate_case(b_all_neg)
    assert d_all_neg.allocations == [] and d_all_neg.unallocated_budget_usd == 135.0 and d_all_neg.validation["passed"]

    # 3. Indivisible complete-block max_confirmed_outcomes reservation (no partial blocks, at most one)
    q_block = (
        "Book at most one complete block at its signed amount. No partial blocks. "
        "For each block, divide its quoted budget by the historical spend on that ad and multiply "
        "by the qualifying outcomes from that same delivery. Round the projected count down to a whole outcome."
    )
    b_blk = _make_synthetic_bundle(
        case_id="syn_indiv_block",
        objective="max_confirmed_outcomes",
        budget_usd=130.0,
        question=q_block,
        scopes=[{"scope_id": "scope_1", "eligible": 1, "max_spend_usd": None}],
        ads_by_id={
            "ad_12": {"ad_id": "ad_12", "campaign_id": "campaign_test", "ad_source": "campaign"},
            "ad_13": {"ad_id": "ad_13", "campaign_id": "campaign_test", "ad_source": "campaign"},
        },
        deliveries=[
            {"delivery_id": "d1", "scope_id": "scope_1", "ad_id": "ad_12", "delivery_date": "2026-06-05", "spend_usd": 811.30},
            {"delivery_id": "d2", "scope_id": "scope_1", "ad_id": "ad_13", "delivery_date": "2026-06-05", "spend_usd": 811.30},
        ],
        outcome_reports={
            "d1": {"report_id": "o1", "count": 119, "reported_on": "2026-06-09"},  # floor(60*119/811.3) = 8
            "d2": {"report_id": "o2", "count": 91, "reported_on": "2026-06-09"},   # floor(123*91/811.3) = 13 (winner!)
        },
        secondary_reports={
            "d1": {"report_id": "s1", "numerator": 2, "denominator": 28, "reported_on": "2026-06-09", "window_days": 7},
            "d2": {"report_id": "s2", "numerator": 3, "denominator": 38, "reported_on": "2026-06-09", "window_days": 7},
        },
        active_ad_limits={
            ("scope_1", "ad_12"): {
                "limit_id": "lim_b1", "scope_id": "scope_1", "ad_id": "ad_12",
                "max_spend_usd": 60.0, "remaining_capacity": None,
                "effective_on": "2026-06-09", "reported_on": "2026-06-09",
                "reason": "Signed indivisible booking for the next flight: $60 total. No partial placement.",
            },
            ("scope_1", "ad_13"): {
                "limit_id": "lim_b2", "scope_id": "scope_1", "ad_id": "ad_13",
                "max_spend_usd": 123.0, "remaining_capacity": None,
                "effective_on": "2026-06-09", "reported_on": "2026-06-09",
                "reason": "Signed indivisible booking for the next flight: $123 total. No partial placement.",
            },
        },
    )
    d_blk = allocator.allocate_case(b_blk)
    assert d_blk.allocation_mode == "indivisible_block_outcomes"
    assert d_blk.validation["passed"]
    assert d_blk.to_output_allocations_json() == [{"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_1"}, "allocation_usd": 123}]
    assert d_blk.unallocated_budget_usd == 7.0

    # 4. Block exceeding budget cannot be partially funded
    b_unafford = copy.deepcopy(b_blk)
    b_unafford.active_ad_limits[("scope_1", "ad_13")]["max_spend_usd"] = 140.0  # > $130 budget
    d_unaff = allocator.allocate_case(b_unafford)
    assert d_unaff.to_output_allocations_json() == [{"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_1"}, "allocation_usd": 60}]
    assert d_unaff.unallocated_budget_usd == 70.0
    assert any(r["ad_variant_id"] == "ad_13" and "block_exceeds_budget" in r["reasons"] for r in d_unaff.rejected_candidates)

    return True, "Verified full-budget net_value reservations (positive & all-negative) and indivisible max_confirmed_outcomes blocks"


def test_fixed_bundle_solver() -> Tuple[bool, str]:
    allocator = BudgetAllocator()
    b = _make_synthetic_bundle(
        case_id="syn_bundle",
        objective="max_confirmed_outcomes",
        budget_usd=120.0,
        secondary_operator="<=",
        secondary_limit_pct=10.0,
        scopes=[
            {"scope_id": "scope_seattle", "eligible": 1, "max_spend_usd": 80.0},
            {"scope_id": "scope_boston", "eligible": 1, "max_spend_usd": 64.0},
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
                "limit_id": "lim_s", "scope_id": "scope_seattle", "ad_id": "ad_13",
                "max_spend_usd": 62.0, "remaining_capacity": None,
                "effective_on": "2026-06-09", "reported_on": "2026-06-09", "reason": "Cap",
            }
        },
    )
    # Mirroring Starbucks 3 fixed options:
    # Seattle standalone ($60, 12 orders, 3/20 = 15% uninstalls) + Boston standalone ($60, 8 orders, 1/20 = 5%)
    # Combined = $120, 20 orders, 4/40 = 10% (passes account-wide 10%, FAILS 12% per-market in Seattle!)
    # Bundle ($42 Seattle + $58 Boston = $100, 17 orders, 1/12=8.33% & 1/18=5.56%, combined 2/30=6.67%)
    options = [
        FixedBundleOption(
            option_id="seattle_standalone",
            label="Seattle video",
            legs=(FixedBundleLeg("scope_seattle", "ad_13", 60.0, 12, 3, 20),),
        ),
        FixedBundleOption(
            option_id="boston_standalone",
            label="Boston text",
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
    d_acct = allocator.allocate_case(b, fixed_bundle_options=options, per_scope_secondary_limit_pct=None)
    assert d_acct.validation["passed"]
    assert _canonicalize_allocs(d_acct.to_output_allocations_json()) == [
        ("scope_boston", "ad_12", 60.0),
        ("scope_seattle", "ad_13", 60.0),
    ]
    assert d_acct.unallocated_budget_usd == 0.0

    # With 12% per-market ceiling, Seattle standalone (15%) is rejected -> Two-market bundle ($42+$58=$100, unalloc=$20) wins!
    d_mkt = allocator.allocate_case(b, fixed_bundle_options=options, per_scope_secondary_limit_pct=12.0)
    assert d_mkt.validation["passed"]
    assert _canonicalize_allocs(d_mkt.to_output_allocations_json()) == [
        ("scope_boston", "ad_12", 58.0),
        ("scope_seattle", "ad_13", 42.0),
    ]
    assert d_mkt.unallocated_budget_usd == 20.0

    return True, "Verified combinatorial fixed-bundle solver under account-wide (10%) vs per-market (12%) ceilings"


def test_adversarial_conflicting_caps_and_isolation() -> Tuple[bool, str]:
    allocator = BudgetAllocator()

    # Conflict 1: ad_limit.max_spend_usd=100 vs remaining_capacity=0 -> MUST block ad_1, fund ad_2
    # Conflict 2: ad_2 has ad_limit.max_spend_usd=100, remaining_capacity=5 at hist CPO $8 (implies $40 cap)
    #             -> MUST cap ad_2 at $40 and spill remaining $20 of scope cap ($60) to ad_3!
    # Conflict 3: ad_3 has ad_limit.max_spend_usd=200 > scope.max_spend_usd=60 -> scope cap ($60 total) binds!
    # Conflict 4: ad_peer has best CPO ($1.00) -> MUST NEVER be funded!
    # Conflict 5: ad_pending has CPO ($2.00) but pending secondary -> MUST NEVER be funded!
    # Conflict 6: future-scheduled ad_limit releases $150 on ad_1 after as_of -> MUST be ignored today!
    b = _make_synthetic_bundle(
        case_id="adv_conflicts",
        objective="cost_per_outcome",
        budget_usd=120.0,
        as_of="2026-06-10",
        scopes=[
            {"scope_id": "scope_elig", "eligible": 1, "max_spend_usd": 60.0},
            {"scope_id": "scope_inelig", "eligible": 0, "max_spend_usd": 100.0},
        ],
        ads_by_id={
            "ad_1": {"ad_id": "ad_1", "campaign_id": "campaign_test", "ad_source": "campaign"},
            "ad_2": {"ad_id": "ad_2", "campaign_id": "campaign_test", "ad_source": "campaign"},
            "ad_3": {"ad_id": "ad_3", "campaign_id": "campaign_test", "ad_source": "campaign"},
            "ad_pending": {"ad_id": "ad_pending", "campaign_id": "campaign_test", "ad_source": "campaign"},
            "ad_peer": {"ad_id": "ad_peer", "campaign_id": "campaign_test", "ad_source": "peer"},
        },
        deliveries=[
            {"delivery_id": "d1", "scope_id": "scope_elig", "ad_id": "ad_1", "delivery_date": "2026-06-05", "spend_usd": 50.0},
            {"delivery_id": "d2", "scope_id": "scope_elig", "ad_id": "ad_2", "delivery_date": "2026-06-05", "spend_usd": 80.0},
            {"delivery_id": "d3", "scope_id": "scope_elig", "ad_id": "ad_3", "delivery_date": "2026-06-05", "spend_usd": 100.0},
            {"delivery_id": "d_pend", "scope_id": "scope_elig", "ad_id": "ad_pending", "delivery_date": "2026-06-05", "spend_usd": 20.0},
            {"delivery_id": "d_peer", "scope_id": "scope_elig", "ad_id": "ad_peer", "delivery_date": "2026-06-05", "spend_usd": 10.0},
            {"delivery_id": "d_inel", "scope_id": "scope_inelig", "ad_id": "ad_3", "delivery_date": "2026-06-05", "spend_usd": 10.0},
        ],
        outcome_reports={
            "d1": {"report_id": "o1", "count": 20, "reported_on": "2026-06-09"},     # CPO = $2.50 (blocked by rem_cap=0)
            "d2": {"report_id": "o2", "count": 10, "reported_on": "2026-06-09"},     # CPO = $8.00 (rem_cap=5 -> $40)
            "d3": {"report_id": "o3", "count": 10, "reported_on": "2026-06-09"},     # CPO = $10.00 (gets remaining $20 of $60 scope cap)
            "d_pend": {"report_id": "op", "count": 10, "reported_on": "2026-06-09"}, # CPO = $2.00 (pending sec -> blocked)
            "d_peer": {"report_id": "opr", "count": 10, "reported_on": "2026-06-09"},# CPO = $1.00 (peer -> blocked)
            "d_inel": {"report_id": "oi", "count": 10, "reported_on": "2026-06-09"}, # CPO = $1.00 (ineligible scope -> blocked)
        },
        secondary_reports={
            "d1": {"report_id": "s1", "numerator": 1, "denominator": 25, "reported_on": "2026-06-09", "window_days": 7},
            "d2": {"report_id": "s2", "numerator": 1, "denominator": 25, "reported_on": "2026-06-09", "window_days": 7},
            "d3": {"report_id": "s3", "numerator": 1, "denominator": 25, "reported_on": "2026-06-09", "window_days": 7},
            "d_pend": {"report_id": "sp", "numerator": None, "denominator": 25, "reported_on": "2026-06-09", "window_days": 7, "settles_on": "2026-06-14"},
            "d_peer": {"report_id": "spr", "numerator": 0, "denominator": 25, "reported_on": "2026-06-09", "window_days": 7},
            "d_inel": {"report_id": "si", "numerator": 0, "denominator": 25, "reported_on": "2026-06-09", "window_days": 7},
        },
        active_ad_limits={
            ("scope_elig", "ad_1"): {
                "limit_id": "lim_1", "scope_id": "scope_elig", "ad_id": "ad_1",
                "max_spend_usd": 100.0, "remaining_capacity": 0,
                "effective_on": "2026-06-09", "reported_on": "2026-06-09", "reason": "Conflicting cap: $100 spend but 0 capacity.",
            },
            ("scope_elig", "ad_2"): {
                "limit_id": "lim_2", "scope_id": "scope_elig", "ad_id": "ad_2",
                "max_spend_usd": 100.0, "remaining_capacity": 5,
                "effective_on": "2026-06-09", "reported_on": "2026-06-09", "reason": "5 units remaining capacity.",
            },
            ("scope_elig", "ad_3"): {
                "limit_id": "lim_3", "scope_id": "scope_elig", "ad_id": "ad_3",
                "max_spend_usd": 200.0, "remaining_capacity": None,
                "effective_on": "2026-06-09", "reported_on": "2026-06-09", "reason": "Ad cap exceeds scope cap.",
            },
        },
        future_scheduled_ad_limits=[
            {
                "limit_id": "lim_future", "scope_id": "scope_elig", "ad_id": "ad_1",
                "max_spend_usd": 150.0, "remaining_capacity": 50,
                "effective_on": "2026-06-15", "reported_on": "2026-06-10", "reason": "Future release.",
            }
        ],
        peer_evidence=[{"ad": {"ad_id": "ad_peer", "ad_source": "peer"}, "fundable": False, "deliveries": []}],
    )

    d = allocator.allocate_case(b)
    assert d.validation["passed"], f"Validation failed: {d.validation['errors']}"
    assert d.to_output_allocations_json() == [
        {"ad_variant_id": "ad_2", "scope": {"scope_id": "scope_elig"}, "allocation_usd": 40},
        {"ad_variant_id": "ad_3", "scope": {"scope_id": "scope_elig"}, "allocation_usd": 20},
    ]
    assert d.unallocated_budget_usd == 60.0
    assert any(r["ad_variant_id"] == "ad_1" and "remaining_capacity_zero" in r["reasons"] for r in d.rejected_candidates)
    assert any(r["ad_variant_id"] == "ad_pending" and "secondary_metric_pending" in r["reasons"] for r in d.rejected_candidates)
    assert any(r["ad_variant_id"] == "ad_peer" and "non_campaign_peer_ad" in r["reasons"] for r in d.rejected_candidates)
    assert any(r["scope_id"] == "scope_inelig" and "ineligible_scope" in r["reasons"] for r in d.rejected_candidates)
    assert len(d.unresolved_assumptions) >= 1  # Explicitly flagged remaining_capacity < ad_max_spend derivation

    return True, "All 6 conflicting cap, capacity, future-limit, peer, pending, and ineligible-scope adversarial checks passed"


def test_testing_allowance_semantics(pool: ReadOnlyDatabasePool) -> Tuple[bool, str]:
    samples = load_requests_csv(pool._config.csv_paths["sample_requests"])
    retriever = EvidenceRetriever(pool)
    allocator = BudgetAllocator()

    # case_636: $150 budget, $90 rollout cap -> $60 unallocated; 2 arms x $25 = $50 -> fits with $10 surplus
    req636 = next(r for r in samples if r.case_id == "case_636")
    d636 = allocator.allocate_case(retriever.retrieve_case_evidence(req636))
    assert d636.unallocated_budget_usd == 60.0
    t636 = evaluate_test_budget_allowance(d636.unallocated_budget_usd, arm_cost_usd=25.0, num_arms=2)
    assert t636 == {
        "estimated_cost_usd": 50,
        "available_for_test_usd": 60,
        "fits_budget": True,
        "surplus_usd": 10,
        "shortfall_usd": 0,
    }
    assert d636.unallocated_budget_usd == 60.0  # Unchanged by proposed test

    # case_637: $150 budget, $120 rollout cap -> $30 unallocated; 2 arms x $25 = $50 -> fails with $20 shortfall
    req637 = next(r for r in samples if r.case_id == "case_637")
    d637 = allocator.allocate_case(retriever.retrieve_case_evidence(req637))
    assert d637.unallocated_budget_usd == 30.0
    t637 = evaluate_test_budget_allowance(d637.unallocated_budget_usd, arm_cost_usd=25.0, num_arms=2)
    assert t637 == {
        "estimated_cost_usd": 50,
        "available_for_test_usd": 30,
        "fits_budget": False,
        "surplus_usd": 0,
        "shortfall_usd": 20,
    }
    assert d637.unallocated_budget_usd == 30.0

    return True, "Verified case_636 ($10 surplus) & case_637 ($20 shortfall) without mutating unallocated_budget_usd"


def test_trace_append_only_preservation(pool: ReadOnlyDatabasePool) -> Tuple[bool, str]:
    samples = load_requests_csv(pool._config.csv_paths["sample_requests"])
    req01 = next(r for r in samples if r.case_id == "case_01")
    retriever = EvidenceRetriever(pool)
    metrics_engine = MetricsEngine()
    allocator = BudgetAllocator(metrics_engine)

    bundle = retriever.retrieve_case_evidence(req01)
    metrics = metrics_engine.compute_case_metrics(bundle)
    decision = allocator.allocate_case(bundle, metrics)

    with tempfile.TemporaryDirectory() as tmpdir:
        logger = EvidenceTraceLogger(traces_dir=Path(tmpdir), run_label="append_verify")
        path = logger.record_case_foundation_trace(bundle, metrics)
        e4 = EvidenceTraceLogger.read_trace(path)
        assert len(e4) == 4

        logger.append_allocation_trace(decision)
        e5 = EvidenceTraceLogger.read_trace(path)
        assert len(e5) == 5 and e5[:4] == e4 and e5[4]["stage"] == "phase2_allocation"

        # Second append must NOT overwrite either Phase 1 or first Phase 2 event
        logger.append_event(
            case_id=req01.case_id,
            stage="phase2_verification",
            event_type="post_check",
            payload={"ok": True},
        )
        e6 = EvidenceTraceLogger.read_trace(path)
        assert len(e6) == 6 and e6[:5] == e5 and e6[5]["event_type"] == "post_check"

    return True, "Verified append_allocation_trace preserves all prior Phase 1 & subsequent events (4 -> 5 -> 6)"


def main() -> int:
    cfg = AppConfig.from_env()
    all_passed = True
    print("=== PHASE 2 ALLOCATION & CAP ENGINE VALIDATION SUITE ===")

    with ReadOnlyDatabasePool(cfg) as pool:
        ok_samples, msg_samples, summary = test_all_37_samples(pool)
        print(f"[{'PASS' if ok_samples else 'FAIL'}] 37-sample allocation & budget validation: {msg_samples}")
        if not ok_samples:
            all_passed = False
            for mm in summary["mismatches"][:10]:
                print("  MISMATCH:", mm)

        for name, fn in [
            ("Zero-budget handling", lambda: test_zero_budget_handling(pool)),
            ("Question-embedded net_value & cutoff", lambda: test_question_embedded_net_value_and_cutoff()),
            ("Reservation-only & indivisible-block alternatives", lambda: test_reservation_only_alternatives()),
            ("Combinatorial fixed-bundle solver", lambda: test_fixed_bundle_solver()),
            ("Adversarial conflicting caps, capacity & isolation", lambda: test_adversarial_conflicting_caps_and_isolation()),
            ("Testing allowance semantics (case_636 & case_637)", lambda: test_testing_allowance_semantics(pool)),
            ("Append-only traceability preservation", lambda: test_trace_append_only_preservation(pool)),
        ]:
            ok, msg = fn()
            print(f"[{'PASS' if ok else 'FAIL'}] {name}: {msg}")
            if not ok:
                all_passed = False

    print("\nOVERALL:", "ALL TESTS PASSED" if all_passed else "FAILURES DETECTED")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
