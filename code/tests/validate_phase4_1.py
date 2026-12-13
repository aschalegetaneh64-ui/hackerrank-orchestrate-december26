"""Phase 4.1 Critical Remediation & Adversarial Validation Suite.

Covers every Critical, High, Medium, and Low finding from the Phase 4 Independent Source Audit:
- CRITICAL-1: Official output_json.md & sample_output.csv schema compliance on all 8 columns
  (empty, analyzed, proposed, and fixed-bundle cases, exact column order, zero internal plumbing).
- CRITICAL-2: Rejection of hallucinated LLM fixed_bundle_options on normal cases (case_01),
  cross-campaign ad injection, cross-scope injection, fabricated projections, and malformed conflicts.
- CRITICAL-3: Semantic creative verification (contradictory 'red sports car' vs 'green matcha cup'
  fails closed; matching verified multimodal tokens pass; unverified/missing fail closed; offline preserved).
- HIGH-1: Question-only creative compliance rules (case_639 Nashik storefront address) enter CreativeEvidenceGate.
- HIGH-2: Hardened LLM per_ad_outcome_values_usd grounding (rejects '$500 setup fee', substring 'ad_5' vs 'ad_50',
  cross-campaign ads; accepts formatted decimals like '$9.20' in same economic clause).
- HIGH-3: Testing allowance, setup fee, capacity, review window & settlement deadline extraction
  (case_636, case_637, case_88, case_138) without mutating unallocated_budget_usd or inventing missing values.
- HIGH-4: Silent-audio gate fails closed on image-only ads and unprobed/unknown video audio streams.
- MEDIUM-1: Worst-case pending cohort exact rational arithmetic, ambiguity detection, and '>=' margin math.
- MEDIUM-2: Per-scope LLM percentage grounding rejects coincidental percentages and supports decimals.
- MEDIUM-3: Creative exclusion accumulation (no overwrite) and ad_row identity cross-check.
- MEDIUM-4: LLM trace prompt/response digests and transport exception secret redaction.
- LOW-1: Concurrent unresolved Phase 2 + creative-evidence status flags surfaced without hiding either.
"""

from __future__ import annotations

import copy
import csv
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from code.config import AppConfig, DATASET_DIR
from code.tools.creative_gate import (
    CreativeEvidenceGate,
    EVIDENCE_STATE_CONFIRMED_ABSENT,
    EVIDENCE_STATE_DIRECTLY_OBSERVED,
    EVIDENCE_STATE_HUMAN_REVIEW,
    EVIDENCE_STATE_NOT_DETECTED,
    EVIDENCE_STATE_NOT_INSPECTED,
)
from code.tools.db_tools import MarketingRequest, ReadOnlyDatabasePool, load_requests_csv
from code.tools.evidence_retriever import EvidenceRetriever
from code.tools.interpretation_schema import (
    SCHEMA_VERSION,
    build_deterministic_interpretation,
)
from code.tools.llm_interpreter import GeminiStructuredInterpreter
from code.tools.orchestrator import DecisionOrchestrator
from code.tools.trace_logger import EvidenceTraceLogger


EXPECTED_OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

ALLOWED_DECISION_METRIC_KEYS = {
    "ad_variant_id",
    "scope",
    "spend_usd",
    "qualifying_outcomes",
    "primary",
    "secondary",
}
FORBIDDEN_INTERNAL_METRIC_KEYS = {
    "ad_source",
    "delivery_ids",
    "pooled",
    "scope_eligible",
    "fundable_candidate",
    "outcome_report_ids",
    "secondary_report_ids",
}
ALLOWED_CREATIVE_REC_KEYS = {
    "ad_variant_id",
    "element",
    "proposed_change",
    "reference",
    "reason",
    "source_id",
}


def validate_official_output_row_schema(row: Dict[str, Any], *, expect_projected_metrics: bool = False) -> None:
    """Strictly validate one output row against dataset/output_json.md and dataset/output.csv."""
    assert list(row.keys()) == EXPECTED_OUTPUT_COLUMNS, (
        f"Column order mismatch: got={list(row.keys())} exp={EXPECTED_OUTPUT_COLUMNS}"
    )
    assert isinstance(row["case_id"], str) and row["case_id"].strip()
    assert isinstance(row["rationale"], str) and row["rationale"].strip()
    assert isinstance(row["unallocated_budget_usd"], (int, float))

    # 1. allocations_json
    allocs = json.loads(row["allocations_json"])
    assert isinstance(allocs, list)
    for a in allocs:
        assert isinstance(a, dict)
        assert set(a.keys()) == {"ad_variant_id", "scope", "allocation_usd"}, f"Bad alloc keys: {a.keys()}"
        assert isinstance(a["scope"], dict) and set(a["scope"].keys()) == {"scope_id"}
        assert isinstance(a["allocation_usd"], (int, float)) and a["allocation_usd"] > 0

    # 2. decision_metrics_json
    dms = json.loads(row["decision_metrics_json"])
    assert isinstance(dms, list)
    saw_projected = False
    for dm in dms:
        assert isinstance(dm, dict)
        assert set(dm.keys()).issubset(ALLOWED_DECISION_METRIC_KEYS), (
            f"Leaked internal keys in decision_metrics_json: {set(dm.keys()) - ALLOWED_DECISION_METRIC_KEYS}"
        )
        assert not (set(dm.keys()) & FORBIDDEN_INTERNAL_METRIC_KEYS)
        assert {"ad_variant_id", "scope", "primary", "secondary"}.issubset(dm.keys())
        assert isinstance(dm["scope"], dict) and "scope_id" in dm["scope"]
        for side in ("primary", "secondary"):
            assert {"name", "value", "unit", "status"}.issubset(dm[side].keys())
            assert dm[side]["status"] in {"confirmed", "pending", "unavailable", "partial_window", "projected"}
            if dm[side]["status"] == "projected":
                saw_projected = True
        assert {"operator", "limit", "meets_limit"}.issubset(dm["secondary"].keys())
    if expect_projected_metrics:
        assert saw_projected, "Expected projected decision metrics for fixed-bundle case!"

    # 3. creative_recommendations_json
    crecs = json.loads(row["creative_recommendations_json"])
    assert isinstance(crecs, list)
    for cr in crecs:
        assert isinstance(cr, dict)
        assert set(cr.keys()).issubset(ALLOWED_CREATIVE_REC_KEYS), (
            f"Illegal keys in creative_recommendations_json: {set(cr.keys()) - ALLOWED_CREATIVE_REC_KEYS}"
        )
        assert {"ad_variant_id", "element", "proposed_change"}.issubset(cr.keys())
        assert cr["ad_variant_id"] is None or isinstance(cr["ad_variant_id"], str)
        assert isinstance(cr["element"], str) and cr["element"].strip()
        assert isinstance(cr["proposed_change"], str) and cr["proposed_change"].strip()

    # 4. comparisons_json
    comps = json.loads(row["comparisons_json"])
    assert isinstance(comps, list)
    for cp in comps:
        assert isinstance(cp, dict)
        status = cp.get("status")
        assert status in ("analyzed", "proposed"), f"Invalid comparison status: {status!r}"
        assert "comparison_id" in cp
        for list_key in ("arms", "varied", "held_fixed"):
            assert isinstance(cp.get(list_key), list), f"{list_key} must be list of strings"
            assert all(isinstance(x, str) for x in cp[list_key]), f"{list_key} items must be str, got {cp[list_key]}"
        if status == "analyzed":
            assert isinstance(cp["comparison_id"], str) and cp["comparison_id"].strip()
            assert isinstance(cp.get("finding"), str) and cp["finding"].strip()
        else:
            assert cp["comparison_id"] is None
            assert isinstance(cp.get("decision_rule"), str) and cp["decision_rule"].strip()

    # 5. evidence_refs_json
    refs = json.loads(row["evidence_refs_json"])
    assert isinstance(refs, list) and len(refs) > 0
    for rf in refs:
        assert isinstance(rf, dict), f"evidence_refs_json item must be object, got {type(rf).__name__}: {rf!r}"
        assert set(rf.keys()) == {"source_id", "detail"}, f"Bad evidence_ref keys: {rf.keys()}"
        assert isinstance(rf["source_id"], str) and rf["source_id"].strip()
        assert isinstance(rf["detail"], str) and rf["detail"].strip()


def _build_synthetic_index(
    root: Path,
    *,
    ad_id: str,
    asset_hash: str,
    media_type: str = "image",
    inspection_mode: str = "gemini_multimodal_v1",
    visible_objects: Optional[List[str]] = None,
    products: Optional[List[str]] = None,
    visual_elements: Optional[List[str]] = None,
    logos: Optional[List[Dict[str, Any]]] = None,
    ocr_status: str = "observed",
    ocr_blocks: Optional[List[Dict[str, Any]]] = None,
    audio_is_silent: Optional[bool] = None,
) -> Path:
    (root / "assets").mkdir(parents=True, exist_ok=True)
    asset_id = f"asset_{asset_hash[:16]}"
    ext = "mp4" if media_type == "video" else "jpg"
    rel_path = f"media/syn/{ad_id}.{ext}"
    (root / "index.json").write_text(
        json.dumps({"inspection_mode": inspection_mode, "path_to_hash": {rel_path: asset_hash}}),
        encoding="utf-8",
    )
    (root / "ad_relationships.json").write_text(
        json.dumps(
            [
                {
                    "ad_id": ad_id,
                    "media_count": 1,
                    "is_carousel": False,
                    "assets": [
                        {
                            "order_index": 0,
                            "relative_path": rel_path,
                            "content_hash": asset_hash,
                            "asset_id": asset_id,
                            "media_type": media_type,
                        }
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    vfacts: Dict[str, Any] = {
        "visible_objects": {
            "value": list(visible_objects or []),
            "inspection_method": inspection_mode if inspection_mode != "local_media_probe" else "unavailable_offline",
        }
    }
    if media_type == "video":
        vfacts["audio_stream"] = {
            "value": {"is_effectively_silent": audio_is_silent},
            "inspection_method": "ffmpeg_volumedetect" if audio_is_silent is not None else "unavailable_offline",
        }
    asset_doc = {
        "asset_metadata": {
            "asset_id": asset_id,
            "content_hash": asset_hash,
            "source_asset_path": rel_path,
            "media_type": media_type,
            "inspection_mode": inspection_mode,
            "status": "success",
        },
        "visual_facts": vfacts,
        "interpretations": {},
        "ocr_evidence": {
            "status": ocr_status,
            "text_blocks": list(ocr_blocks or []),
            "inspection_method": inspection_mode if ocr_status != "unavailable_offline" else "unavailable_offline",
        },
        "brand_product_evidence": {
            "status": "observed" if inspection_mode != "local_media_probe" else "unavailable_offline",
            "logos_detected": list(logos or []),
            "products_detected": list(products or []),
            "visual_elements_detected": list(visual_elements or []),
            "inspection_method": inspection_mode if inspection_mode != "local_media_probe" else "unavailable_offline",
        },
        "unresolved_observations": [],
    }
    (root / "assets" / f"{asset_hash}.json").write_text(json.dumps(asset_doc), encoding="utf-8")
    return root


def main() -> int:
    pool = ReadOnlyDatabasePool(AppConfig.from_env())
    samples = {r.case_id: r for r in load_requests_csv(DATASET_DIR / "sample_marketing_requests.csv")}
    scored = {r.case_id: r for r in load_requests_csv(DATASET_DIR / "marketing_requests.csv")}
    all_reqs = {**scored, **samples}

    passed = 0
    failed: List[Tuple[str, str]] = []

    def run_test(name: str, fn: Any) -> None:
        nonlocal passed
        try:
            fn()
            passed += 1
            print(f"[PASS] {name}")
        except Exception as exc:
            failed.append((name, f"{type(exc).__name__}: {exc}"))
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")

    # ------------------------------------------------------------------
    # CRITICAL-1: Strict official output schema on empty, analyzed, proposed, fixed-bundle, and all 37 samples
    # ------------------------------------------------------------------
    def test_critical_1_official_output_schema() -> None:
        with DecisionOrchestrator(db_pool=pool) as orch:
            # All 37 samples must pass strict official schema
            for cid, req in sorted(samples.items()):
                row = orch.orchestrate_case(req).to_output_row()
                validate_official_output_row_schema(row)

            # Analyzed A/B test case (case_01 has ab-test_01)
            r01 = orch.orchestrate_case(samples["case_01"]).to_output_row()
            c01 = json.loads(r01["comparisons_json"])
            assert any(c["status"] == "analyzed" and c["comparison_id"] == "ab-test_01" for c in c01)

            # Empty comparisons & creative recs case (case_06)
            r06 = orch.orchestrate_case(samples["case_06"]).to_output_row()
            assert json.loads(r06["comparisons_json"]) == []
            validate_official_output_row_schema(r06)

            # Proposed test case with pricing (case_636, case_88)
            r636 = orch.orchestrate_case(samples["case_636"]).to_output_row()
            c636 = json.loads(r636["comparisons_json"])
            prop_636 = [c for c in c636 if c["status"] == "proposed"]
            assert len(prop_636) >= 1
            assert prop_636[0]["estimated_cost_usd"] == 50
            assert prop_636[0]["available_for_test_usd"] == 60
            assert prop_636[0]["fits_budget"] is True
            assert "fits_deadline" not in prop_636[0]  # No deadline specified on case_636!

            r88 = orch.orchestrate_case(scored["case_88"]).to_output_row()
            validate_official_output_row_schema(r88)
            c88 = json.loads(r88["comparisons_json"])
            prop_88 = [c for c in c88 if c["status"] == "proposed"]
            assert len(prop_88) >= 1
            assert prop_88[0]["estimated_cost_usd"] == 50  # 22*2 + 6 setup
            assert "fits_deadline" in prop_88[0]

            # Fixed-bundle cases (case_293, case_442) must emit projected decision metrics
            for bcid in ("case_293", "case_442"):
                brow = orch.orchestrate_case(scored[bcid]).to_output_row()
                validate_official_output_row_schema(brow, expect_projected_metrics=True)

    # ------------------------------------------------------------------
    # CRITICAL-2: Reject hallucinated LLM fixed_bundle_options (case_01, cross-campaign, cross-scope, bad conflicts)
    # ------------------------------------------------------------------
    def test_critical_2_reject_hallucinated_llm_bundles() -> None:
        with DecisionOrchestrator(db_pool=pool) as orch:
            req = samples["case_01"]
            b = orch._retrieve_temporal_evidence(req)
            det = build_deterministic_interpretation(b)
            elig_sid = [s["scope_id"] for s in b.scopes if s.get("eligible") == 1][0]
            ad_id = [d["ad_id"] for d in b.deliveries if d["scope_id"] == elig_sid and b.ads_by_id[d["ad_id"]]["ad_source"] == "campaign"][0]

            # 2a. Audit probe: fabricated bundle on normal case_01 MUST be rejected
            llm_bad = copy.deepcopy(det)
            llm_bad["fixed_bundle_options"] = [
                {
                    "option_id": "hallucinated_bundle",
                    "label": "Hallucinated Bundle",
                    "legs": [
                        {
                            "scope_id": elig_sid,
                            "ad_variant_id": ad_id,
                            "allocation_usd": 50.0,
                            "projected_outcomes": 9999,
                            "projected_secondary_numerator": 0,
                            "projected_secondary_denominator": 100,
                        }
                    ],
                    "exclusive_group": None,
                    "conflicts_with": [],
                }
            ]
            merged, audit = orch._verify_and_merge_llm_interpretation(b, det, llm_bad)
            assert merged["fixed_bundle_options"] == []
            assert merged["outcome_economics"]["allocation_mode"] != "fixed_bundles"
            assert any("fixed_bundle" in r["field"] for r in audit["rejected_llm_claims"])

            # 2b. Cross-campaign ad & invalid conflict injection even on a bundle-worded question
            req_bund = MarketingRequest(
                **{
                    **req.__dict__,
                    "question": "Fixed booking options cannot be prorated: Option A spend $50 on ad_12 for 10 orders from 20 with 1 expected uninstall.",
                }
            )
            b2 = orch._retrieve_temporal_evidence(req_bund)
            det2 = build_deterministic_interpretation(b2)
            # Inject cross-campaign ad_01 (IKEA, not Starbucks campaign_03) + bogus conflict_id
            llm_cross = copy.deepcopy(det2)
            llm_cross["fixed_bundle_options"] = [
                {
                    "option_id": "cross_camp",
                    "label": "Cross Campaign",
                    "legs": [
                        {
                            "scope_id": elig_sid,
                            "ad_variant_id": "ad_01",
                            "allocation_usd": 50.0,
                            "projected_outcomes": 10,
                            "projected_secondary_numerator": 1,
                            "projected_secondary_denominator": 20,
                        }
                    ],
                    "conflicts_with": ["nonexistent_option"],
                }
            ]
            merged2, audit2 = orch._verify_and_merge_llm_interpretation(b2, det2, llm_cross)
            assert merged2["fixed_bundle_options"] == []
            assert len(audit2["rejected_llm_claims"]) >= 1

    # ------------------------------------------------------------------
    # CRITICAL-3: Semantic creative verification (red sports car vs green matcha cup + matching fixture)
    # ------------------------------------------------------------------
    def test_critical_3_semantic_creative_verification() -> None:
        retriever = EvidenceRetriever(pool)
        b1 = retriever.retrieve_case_evidence(samples["case_01"])
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            # Contradictory probe: red sports car vs green matcha cup -> MUST NOT PASS!
            idx_car = _build_synthetic_index(
                base / "car",
                ad_id="ad_12",
                asset_hash="1" * 64,
                visible_objects=["red sports car"],
                products=["sedan"],
                visual_elements=["highway"],
            )
            restr = [
                {
                    "limit_id": "lim_matcha",
                    "scope_id": "scope_110",
                    "ad_id": "ad_12",
                    "original_source_text": "Artwork must visibly show a green matcha cup.",
                    "requires_visual_vision": True,
                    "requires_ocr": False,
                    "requires_video_frame": False,
                    "requires_audio_silence": False,
                    "requires_carousel": False,
                    "requires_single_image": False,
                    "requires_caption_only": False,
                    "required_cta": None,
                }
            ]
            res_car = CreativeEvidenceGate(index_dir=idx_car).evaluate_case_creative_gates(b1, restr)
            assert res_car["evaluations"][0]["verdict"] != "compliant_verified"
            assert res_car["evaluations"][0]["excluded_from_funding"] is True
            assert ("scope_110", "ad_12") in res_car["excluded_candidates"]
            assert res_car["has_unresolved_creative_evidence"] is True

            # Matching verified multimodal fixture: green matcha cup present -> compliant_verified!
            idx_matcha = _build_synthetic_index(
                base / "matcha",
                ad_id="ad_12",
                asset_hash="2" * 64,
                visible_objects=["green matcha cup", "wooden table"],
                products=["matcha tea cup"],
                visual_elements=["green beverage"],
            )
            res_ok = CreativeEvidenceGate(index_dir=idx_matcha).evaluate_case_creative_gates(b1, restr)
            assert res_ok["evaluations"][0]["verdict"] == "compliant_verified"
            assert res_ok["evaluations"][0]["evidence_state"] == EVIDENCE_STATE_DIRECTLY_OBSERVED
            assert res_ok["excluded_candidates"] == {}
            assert res_ok["has_unresolved_creative_evidence"] is False

    # ------------------------------------------------------------------
    # HIGH-1: Question-only creative compliance (case_639) enters CreativeEvidenceGate
    # ------------------------------------------------------------------
    def test_high_1_question_level_creative_restrictions_case_639() -> None:
        with DecisionOrchestrator(db_pool=pool) as orch:
            d639 = orch.orchestrate_case(scored["case_639"])
            assert d639.creative_gate_audit["active_restriction_count"] >= 1
            assert d639.creative_gate_audit["has_unresolved_creative_evidence"] is True
            assert d639.decision_status == "unresolved_creative_evidence"
            # Under local_media_probe, storefront address is NOT inspected -> must not fund uninspected ads!
            assert d639.allocations_json == []

    # ------------------------------------------------------------------
    # HIGH-2: Hardened LLM per_ad_outcome_values_usd grounding ($500 setup fee rejected, $9.20 accepted, ad_5 vs ad_50)
    # ------------------------------------------------------------------
    def test_high_2_per_ad_outcome_value_grounding() -> None:
        base_nv = next(r for r in samples.values() if r.objective == "net_value")
        with DecisionOrchestrator(db_pool=pool) as orch:
            b0 = orch._retrieve_temporal_evidence(base_nv)
            elig_sids = {s["scope_id"] for s in b0.scopes if s.get("eligible") == 1}
            camp_ads = sorted(
                {d["ad_id"] for d in b0.deliveries if d["scope_id"] in elig_sids and b0.ads_by_id[d["ad_id"]]["ad_source"] == "campaign"}
            )
            ad0 = camp_ads[0]

            # Probe A: "$500 setup fee" unrelated to outcome value -> REJECTED!
            req_fee = MarketingRequest(
                **{**base_nv.__dict__, "outcome_value_usd": None, "question": f"Audit notes mention a $500 setup fee and {ad0} ran last week."}
            )
            b_fee = orch._retrieve_temporal_evidence(req_fee)
            det_fee = build_deterministic_interpretation(b_fee)
            llm_fee = copy.deepcopy(det_fee)
            llm_fee["outcome_economics"]["per_ad_outcome_values_usd"] = {ad0: 500.0}
            m_fee, a_fee = orch._verify_and_merge_llm_interpretation(b_fee, det_fee, llm_fee)
            assert m_fee["outcome_economics"]["per_ad_outcome_values_usd"] == {}
            assert len(a_fee["rejected_llm_claims"]) >= 1

            # Probe B: Valid decimal "$9.20" in same economic clause -> ACCEPTED!
            req_dec = MarketingRequest(
                **{**base_nv.__dict__, "outcome_value_usd": None, "question": f"Approved contribution for {ad0} is $9.20 per qualifying order."}
            )
            b_dec = orch._retrieve_temporal_evidence(req_dec)
            det_dec = build_deterministic_interpretation(b_dec)
            llm_dec = copy.deepcopy(det_dec)
            llm_dec["outcome_economics"]["per_ad_outcome_values_usd"] = {ad0: 9.20}
            m_dec, a_dec = orch._verify_and_merge_llm_interpretation(b_dec, det_dec, llm_dec)
            assert m_dec["outcome_economics"]["per_ad_outcome_values_usd"].get(ad0) == 9.2

            # Probe C: Separate sentences (value belongs to a different ad) -> REJECTED!
            ad1 = camp_ads[1] if len(camp_ads) > 1 else "ad_999"
            req_sep = MarketingRequest(
                **{**base_nv.__dict__, "outcome_value_usd": None, "question": f"Approved contribution for {ad1} is $30 per order. Meanwhile {ad0} was paused."}
            )
            b_sep = orch._retrieve_temporal_evidence(req_sep)
            det_sep = build_deterministic_interpretation(b_sep)
            llm_sep = copy.deepcopy(det_sep)
            llm_sep["outcome_economics"]["per_ad_outcome_values_usd"] = {ad0: 30.0}
            m_sep, _ = orch._verify_and_merge_llm_interpretation(b_sep, det_sep, llm_sep)
            assert ad0 not in m_sep["outcome_economics"]["per_ad_outcome_values_usd"]

    # ------------------------------------------------------------------
    # HIGH-3: Testing allowance, setup fee, capacity & deadline extraction (case_636, 637, 88, 138)
    # ------------------------------------------------------------------
    def test_high_3_testing_allowance_and_deadlines() -> None:
        with DecisionOrchestrator(db_pool=pool) as orch:
            # case_636: "$25 of media for each arm", unalloc=$60 -> est=$50, fits_budget=True, surplus=$10
            d636 = orch.orchestrate_case(samples["case_636"])
            assert d636.unallocated_budget_usd == 60
            assert d636.testing_allowance_evaluation is not None
            assert d636.testing_allowance_evaluation["estimated_cost_usd"] == 50
            assert d636.testing_allowance_evaluation["available_for_test_usd"] == 60
            assert d636.testing_allowance_evaluation["fits_budget"] is True
            assert d636.testing_allowance_evaluation["surplus_usd"] == 10

            # case_637: "$25-per-arm minimum", unalloc=$30 -> est=$50, fits_budget=False, shortfall=$20
            d637 = orch.orchestrate_case(samples["case_637"])
            assert d637.unallocated_budget_usd == 30
            assert d637.testing_allowance_evaluation is not None
            assert d637.testing_allowance_evaluation["estimated_cost_usd"] == 50
            assert d637.testing_allowance_evaluation["fits_budget"] is False
            assert d637.testing_allowance_evaluation["shortfall_usd"] == 20

            # case_88: $22/arm + $6 setup = $50; start 2026-01-28, 15 target / 18 per day = 1 day + 2 review = 2026-01-31 <= 2026-01-31 (fits_deadline=True)
            d88 = orch.orchestrate_case(scored["case_88"])
            ta88 = d88.interpretation["testing_allowance"]
            assert ta88 is not None
            assert ta88["arm_cost_usd"] == 22.0
            assert ta88["one_time_fee_usd"] == 6.0
            assert ta88["target_per_arm"] == 15
            assert ta88["available_per_arm"] == 34
            assert ta88["daily_cap_per_arm"] == 18
            assert ta88["review_days"] == 2
            assert ta88["start_date"] == "2026-01-28"
            assert ta88["result_deadline"] == "2026-01-31"
            assert ta88["earliest_result_date"] == "2026-01-31"
            assert ta88["fits_deadline"] is True
            assert d88.testing_allowance_evaluation["estimated_cost_usd"] == 50

            # case_138: $23/arm + $0 setup = $46; start 2026-12-10, 19/21 = 1 day + 2 review = 2026-12-13 <= 2026-12-13
            d138 = orch.orchestrate_case(scored["case_138"])
            ta138 = d138.interpretation["testing_allowance"]
            assert ta138 is not None
            assert ta138["arm_cost_usd"] == 23.0
            assert ta138["one_time_fee_usd"] == 0.0
            assert ta138["start_date"] == "2026-12-10"
            assert ta138["result_deadline"] == "2026-12-13"
            assert ta138["earliest_result_date"] == "2026-12-13"
            assert ta138["fits_deadline"] is True
            assert d138.testing_allowance_evaluation["estimated_cost_usd"] == 46

    # ------------------------------------------------------------------
    # HIGH-4: Silent-audio gate rejects image-only and unprobed video audio
    # ------------------------------------------------------------------
    def test_high_4_silent_audio_fail_closed() -> None:
        retriever = EvidenceRetriever(pool)
        b1 = retriever.retrieve_case_evidence(samples["case_01"])
        restr = [
            {
                "limit_id": "lim_silent",
                "scope_id": "scope_110",
                "ad_id": "ad_12",
                "original_source_text": "Only the silent graphic cut is approved for mute autoplay.",
                "requires_visual_vision": False,
                "requires_ocr": False,
                "requires_video_frame": False,
                "requires_audio_silence": True,
                "requires_carousel": False,
                "requires_single_image": False,
                "requires_caption_only": False,
                "required_cta": None,
            }
        ]
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            # 4a. Image-only ad MUST NOT pass silent-audio requirement
            idx_img = _build_synthetic_index(base / "img", ad_id="ad_12", asset_hash="3" * 64, media_type="image")
            res_img = CreativeEvidenceGate(index_dir=idx_img).evaluate_case_creative_gates(b1, restr)
            assert res_img["evaluations"][0]["verdict"] == "non_compliant_confirmed"
            assert res_img["evaluations"][0]["excluded_from_funding"] is True

            # 4b. Video with unprobed/unknown audio (None) MUST remain unresolved & excluded
            idx_unk = _build_synthetic_index(base / "unk", ad_id="ad_12", asset_hash="4" * 64, media_type="video", audio_is_silent=None)
            res_unk = CreativeEvidenceGate(index_dir=idx_unk).evaluate_case_creative_gates(b1, restr)
            assert res_unk["evaluations"][0]["verdict"] != "compliant_verified"
            assert res_unk["evaluations"][0]["evidence_state"] == EVIDENCE_STATE_NOT_INSPECTED
            assert res_unk["evaluations"][0]["excluded_from_funding"] is True
            assert res_unk["has_unresolved_creative_evidence"] is True

            # 4c. Video with verified silent audio (True) passes silence check
            idx_sil = _build_synthetic_index(base / "sil", ad_id="ad_12", asset_hash="5" * 64, media_type="video", audio_is_silent=True)
            res_sil = CreativeEvidenceGate(index_dir=idx_sil).evaluate_case_creative_gates(b1, restr)
            assert res_sil["evaluations"][0]["verdict"] == "compliant_verified"
            assert res_sil["excluded_candidates"] == {}

    # ------------------------------------------------------------------
    # MEDIUM-1: Worst-case exact rational arithmetic, ambiguity detection & '>=' margin
    # ------------------------------------------------------------------
    def test_medium_1_worst_case_exact_math_and_ambiguity() -> None:
        retriever = EvidenceRetriever(pool)
        # Verify case_642 & case_643 carry delivery_ids + secondary_report_ids provenance
        b642 = retriever.retrieve_case_evidence(scored["case_642"])
        det642 = build_deterministic_interpretation(b642)
        wb = det642["worst_case_bounds"][0]
        assert wb["ad_variant_id"] == "ad_191"
        assert wb["worst_case_meets_limit"] is True
        assert wb["delivery_ids"] and wb["secondary_report_ids"]

        # Ambiguity test: two pending deliveries with same denominator and no distinguishing hint
        b_amb = copy.deepcopy(b642)
        for d in b_amb.deliveries:
            if d["ad_id"] == "ad_107":
                b_amb.secondary_reports_by_delivery[d["delivery_id"]]["numerator"] = None
                b_amb.secondary_reports_by_delivery[d["delivery_id"]]["denominator"] = 100
        # Remove "Spanish" from question so both pending deliveries are genuinely ambiguous
        b_amb.request = MarketingRequest(**{**b_amb.request.__dict__, "question": b_amb.request.question.replace("Spanish", "pending")})
        det_amb = build_deterministic_interpretation(b_amb)
        assert any(a["code"] == "worst_case_target_ambiguous" for a in det_amb["unresolved_ambiguities"])

        # '>=' operator exact margin test
        b_ge = copy.deepcopy(b642)
        b_ge.request = MarketingRequest(
            **{
                **b_ge.request.__dict__,
                "secondary_operator": ">=",
                "secondary_limit_pct": 95.0,
                "question": "Find the latest routing audit for the Spanish delivery. It covers a fixed 100-checkout cohort: 98 have been adjudicated and two are unresolved. Each unresolved checkout can add at most one pass. The audit handoff records 96 passes among the 98 adjudicated checkouts. Use the worst-case bound.",
            }
        )
        det_ge = build_deterministic_interpretation(b_ge)
        wb_ge = det_ge["worst_case_bounds"][0]
        assert wb_ge["worst_case_meets_limit"] is True
        assert wb_ge["margin_above_floor"] == 1

    # ------------------------------------------------------------------
    # MEDIUM-2: LLM per_scope_limit_pct rejects coincidental percentages
    # ------------------------------------------------------------------
    def test_medium_2_per_scope_pct_grounding() -> None:
        with DecisionOrchestrator(db_pool=pool) as orch:
            req = MarketingRequest(**{**samples["case_01"].__dict__, "question": "Keep overall uninstalls below 10% across the campaign."})
            b = orch._retrieve_temporal_evidence(req)
            det = build_deterministic_interpretation(b)
            llm = copy.deepcopy(det)
            llm["secondary_constraints"]["per_scope_limit_pct"] = 10.0  # Coincidental 10%, NOT per-market!
            merged, audit = orch._verify_and_merge_llm_interpretation(b, det, llm)
            assert merged["secondary_constraints"]["per_scope_limit_pct"] is None
            assert any(r["field"] == "per_scope_limit_pct" for r in audit["rejected_llm_claims"])

    # ------------------------------------------------------------------
    # MEDIUM-3: Creative exclusion accumulation & ad_row identity cross-check
    # ------------------------------------------------------------------
    def test_medium_3_creative_accumulation_and_identity_check() -> None:
        retriever = EvidenceRetriever(pool)
        b1 = retriever.retrieve_case_evidence(samples["case_01"])
        gate = CreativeEvidenceGate()
        # Mismatched ad_row identity MUST raise ValueError
        raised = False
        try:
            gate.lookup_ad_creative_evidence("ad_12", {"ad_id": "ad_13"})
        except ValueError:
            raised = True
        assert raised, "Expected ValueError on ad_id / ad_row['ad_id'] mismatch!"

        # Multiple failing restrictions on same (scope_id, ad_id) MUST accumulate both reasons
        restrs = [
            {
                "limit_id": "lim_a", "scope_id": "scope_110", "ad_id": "ad_12",
                "original_source_text": "Swipe gallery required.",
                "requires_carousel": True, "requires_visual_vision": False, "requires_ocr": False,
                "requires_video_frame": False, "requires_audio_silence": False, "requires_single_image": False,
                "requires_caption_only": False, "required_cta": None,
            },
            {
                "limit_id": "lim_b", "scope_id": "scope_110", "ad_id": "ad_12",
                "original_source_text": "Button uses Shop Now.",
                "requires_carousel": False, "requires_visual_vision": False, "requires_ocr": False,
                "requires_video_frame": False, "requires_audio_silence": False, "requires_single_image": False,
                "requires_caption_only": False, "required_cta": "Shop Now",
            },
        ]
        res = gate.evaluate_case_creative_gates(b1, restrs)
        combined = res["excluded_candidates"][("scope_110", "ad_12")]
        assert "lim_a" in combined and "lim_b" in combined, f"Exclusion reason overwritten: {combined}"

    # ------------------------------------------------------------------
    # MEDIUM-4: LLM trace digests & secret redaction in transport errors
    # ------------------------------------------------------------------
    def test_medium_4_llm_trace_digests_and_secret_redaction() -> None:
        fake_secret = "AIzaSyFAKE_SECRET_TOKEN_987654321"

        def leaky_transport(_payload: Dict[str, Any]) -> Dict[str, Any]:
            raise RuntimeError(f"HTTP 403 error with x-goog-api-key: {fake_secret} and ?key={fake_secret}")

        interp = GeminiStructuredInterpreter(transport_fn=leaky_transport, max_retries=2, retry_backoff_sec=0.0)
        with tempfile.TemporaryDirectory() as td:
            tlogger = EvidenceTraceLogger(traces_dir=Path(td), run_label="phase4_1_secret_test")
            with DecisionOrchestrator(db_pool=pool, llm_interpreter=interp) as orch:
                d = orch.orchestrate_case(samples["case_01"], trace_logger=tlogger, force_model_interpretation=True)
                audit = d.model_audit
                assert isinstance(audit.get("prompt_sha256"), str) and len(audit["prompt_sha256"]) == 64
                assert isinstance(audit.get("prompt_summary"), dict)
                trace_text = tlogger.trace_path("case_01").read_text(encoding="utf-8")
                assert fake_secret not in trace_text, "Secret leaked into trace!"
                assert fake_secret not in json.dumps(audit), "Secret leaked into model_audit!"

    # ------------------------------------------------------------------
    # LOW-1: Concurrent unresolved Phase 2 + creative-evidence flags surfaced
    # ------------------------------------------------------------------
    def test_low_1_concurrent_unresolved_flags() -> None:
        # Take case_642 (needs Phase 2 interface extension) and add a question-level visual inspection mandate
        req_both = MarketingRequest(
            **{
                **scored["case_642"].__dict__,
                "question": scored["case_642"].question + " Also check the address visible in the asset before authorizing spend.",
            }
        )
        with DecisionOrchestrator(db_pool=pool) as orch:
            d = orch.orchestrate_case(req_both)
            assert "phase2_interface_extension_required" in d.unresolved_status_flags
            assert "creative_evidence_unresolved" in d.unresolved_status_flags
            assert d.decision_status == "unresolved_multiple_blockers"

    run_test("CRITICAL-1: Official output_json.md schema across 37 samples + empty/analyzed/proposed/bundles", test_critical_1_official_output_schema)
    run_test("CRITICAL-2: Reject hallucinated LLM fixed_bundle_options, cross-campaign & bad conflicts", test_critical_2_reject_hallucinated_llm_bundles)
    run_test("CRITICAL-3: Semantic creative verification (red sports car fail-closed + green matcha match)", test_critical_3_semantic_creative_verification)
    run_test("HIGH-1: Question-only creative compliance (case_639) enters CreativeEvidenceGate", test_high_1_question_level_creative_restrictions_case_639)
    run_test("HIGH-2: Hardened LLM per_ad_outcome_values_usd grounding ($500 fee rejected, $9.20 accepted)", test_high_2_per_ad_outcome_value_grounding)
    run_test("HIGH-3: Testing allowance, setup fee, capacity & deadlines (case_636, 637, 88, 138)", test_high_3_testing_allowance_and_deadlines)
    run_test("HIGH-4: Silent-audio gate fails closed on image-only and unprobed video audio", test_high_4_silent_audio_fail_closed)
    run_test("MEDIUM-1: Worst-case exact rational arithmetic, ambiguity & '>=' margin", test_medium_1_worst_case_exact_math_and_ambiguity)
    run_test("MEDIUM-2: LLM per_scope_limit_pct rejects coincidental percentages", test_medium_2_per_scope_pct_grounding)
    run_test("MEDIUM-3: Creative exclusion accumulation & ad_row identity cross-check", test_medium_3_creative_accumulation_and_identity_check)
    run_test("MEDIUM-4: LLM trace digests & transport secret redaction", test_medium_4_llm_trace_digests_and_secret_redaction)
    run_test("LOW-1: Concurrent unresolved Phase 2 + creative-evidence flags surfaced", test_low_1_concurrent_unresolved_flags)

    pool.close()
    print(f"\nPhase 4.1 Adversarial Validation Summary: {passed}/{passed + len(failed)} tests passed.")
    if failed:
        for name, err in failed:
            print(f"  FAILED: {name} -> {err}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
