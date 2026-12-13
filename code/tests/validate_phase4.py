"""Comprehensive Phase 4 validation suite for the Evidence-Grounded Decision Orchestrator.

Verifies:
1. All 3 optimization objectives (`cost_per_outcome`, `net_value`, `max_confirmed_outcomes`).
2. Fixed combinatorial bundles & pairwise conflicts (`case_293`, `case_442`).
3. Worst-case unresolved-checkout secondary bounds (`case_642` interface-extension report, `case_643` exclusion).
4. Dual safety checks (`case_382`, `case_429`, plus synthetic dual-safety failure exclusion).
5. Creative evidence gates under both offline `local_media_probe` and synthetic verified multimodal indices
   (prohibited text, required text, uncertain OCR, `not_detected` conservatism, structural carousel/caption-only,
   and non-creative case non-over-rejection).
6. Question-embedded `net_value` extended phrasing & `effective_on > as_of` temporal cutoff rejection.
7. Missing `GEMINI_API_KEY` graceful behavior (`deterministic_fallback` vs `unresolved_model_unavailable`).
8. Invalid/malformed LLM output handling with bounded retries (`failed_invalid_output`).
9. Verified mocked LLM output enforcement (rejects peer ads, ineligible scopes, future dates, ungrounded values;
   LLM never mutates allocator output).
10. Post-allocation testing allowance evaluation (never deducted from `unallocated_budget_usd`).
11. Validator failure propagation (`failed_validation`, never suppressed).
12. Append-only trace preservation (Phase 1 -> Phase 2 -> Phase 4 bytes preserved verbatim).
13. Controlled 37-sample end-to-end integration validation matching `dataset/sample_output.csv` 37/37.
"""

from __future__ import annotations

import copy
import csv
from dataclasses import replace
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from code.config import AppConfig, DATASET_DIR
from code.tools.allocator import AllocationDecision, BudgetAllocator
from code.tools.creative_gate import (
    CreativeEvidenceGate,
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
    validate_interpretation_payload,
)
from code.tools.llm_interpreter import GeminiStructuredInterpreter
from code.tools.metrics_engine import MetricsEngine
from code.tools.orchestrator import DecisionOrchestrator
from code.tools.trace_logger import EvidenceTraceLogger


def _load_all_requests() -> Dict[str, MarketingRequest]:
    reqs: Dict[str, MarketingRequest] = {}
    for fname in ("sample_marketing_requests.csv", "marketing_requests.csv"):
        for r in load_requests_csv(DATASET_DIR / fname):
            reqs[r.case_id] = r
    return reqs


def _load_sample_expected() -> Dict[str, Dict[str, Any]]:
    expected: Dict[str, Dict[str, Any]] = {}
    with (DATASET_DIR / "sample_output.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            expected[row["case_id"]] = {
                "allocations": json.loads(row["allocations_json"]),
                "unallocated_budget_usd": float(row["unallocated_budget_usd"]),
            }
    return expected


def _norm_allocs(allocs: List[Dict[str, Any]]) -> List[Tuple[str, str, float]]:
    return sorted(
        (str(a["scope"]["scope_id"]), str(a["ad_variant_id"]), round(float(a["allocation_usd"]), 2))
        for a in allocs
    )


def _write_synthetic_multimodal_index(
    root: Path,
    *,
    ad_id: str,
    asset_hash: str,
    ocr_status: str = "observed",
    ocr_blocks: Optional[List[Dict[str, Any]]] = None,
    logos: Optional[List[Dict[str, Any]]] = None,
    visual_elements: Optional[List[str]] = None,
    vision_inspected: bool = True,
) -> Path:
    """Create a minimal Phase 3 creative index fixture in a temp directory."""
    assets_dir = root / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    asset_id = f"asset_{asset_hash[:16]}"
    rel_path = f"media/synthetic/{ad_id}.jpg"
    mode = "gemini_multimodal_v1" if vision_inspected else "local_media_probe"

    manifest = {
        "index_schema_version": "phase3_creative_index_v1",
        "inspector_version": "phase3_media_inspector_v1",
        "inspection_mode": mode,
        "path_to_hash": {rel_path: asset_hash},
    }
    (root / "index.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    rels = [
        {
            "ad_id": ad_id,
            "campaign_id": "synthetic",
            "ad_source": "campaign",
            "has_media": True,
            "is_carousel": False,
            "media_count": 1,
            "assets": [
                {
                    "order_index": 0,
                    "relative_path": rel_path,
                    "content_hash": asset_hash,
                    "asset_id": asset_id,
                    "media_type": "image",
                    "indexed_in_run": True,
                }
            ],
        }
    ]
    (root / "ad_relationships.json").write_text(json.dumps(rels, indent=2), encoding="utf-8")

    asset_doc = {
        "asset_metadata": {
            "asset_id": asset_id,
            "content_hash": asset_hash,
            "source_asset_path": rel_path,
            "media_type": "image",
            "inspection_mode": mode,
            "status": "success",
        },
        "visual_facts": {
            "dimensions": {
                "value": {"width": 1080, "height": 1080, "aspect_ratio": 1.0, "orientation": "square"},
                "observation_type": "directly_observed",
            },
            "visible_objects": {
                "value": list(visual_elements or []),
                "inspection_method": mode if vision_inspected else "unavailable_offline",
            },
        },
        "interpretations": {},
        "ocr_evidence": {
            "status": ocr_status,
            "detection_status": "detected" if ocr_blocks else "not_detected",
            "text_blocks": list(ocr_blocks or []),
            "inspection_method": mode if ocr_status != "unavailable_offline" else "unavailable_offline",
        },
        "brand_product_evidence": {
            "status": "observed" if vision_inspected else "unavailable_offline",
            "logos_detected": list(logos or []),
            "products_detected": [],
            "visual_elements_detected": list(visual_elements or []),
            "inspection_method": mode if vision_inspected else "unavailable_offline",
        },
        "unresolved_observations": [],
    }
    (assets_dir / f"{asset_hash}.json").write_text(json.dumps(asset_doc, indent=2), encoding="utf-8")
    return root


def main() -> int:
    all_reqs = _load_all_requests()
    sample_expected = _load_sample_expected()
    pool = ReadOnlyDatabasePool(AppConfig.from_env())

    passed_tests = 0
    failed_tests: List[Tuple[str, str]] = []

    def run_test(name: str, fn: Any) -> None:
        nonlocal passed_tests
        try:
            fn()
            passed_tests += 1
            print(f"[PASS] {name}")
        except Exception as exc:
            failed_tests.append((name, f"{type(exc).__name__}: {exc}"))
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")

    # ------------------------------------------------------------------
    # Test 1: Controlled 37-sample integration across all 3 objectives
    # ------------------------------------------------------------------
    def test_37_samples_integration() -> None:
        sample_reqs = load_requests_csv(DATASET_DIR / "sample_marketing_requests.csv")
        assert len(sample_reqs) == 37
        objectives_seen = set()
        with DecisionOrchestrator(db_pool=pool) as orch:
            for req in sample_reqs:
                objectives_seen.add(req.objective)
                dec = orch.orchestrate_case(req)
                exp = sample_expected[req.case_id]
                assert dec.decision_status == "resolved", (
                    f"{req.case_id} status={dec.decision_status}, unresolved={dec.unresolved_assumptions}"
                )
                assert dec.allocation_decision.validation["passed"] is True, (
                    f"{req.case_id} validation failed: {dec.allocation_decision.validation['errors']}"
                )
                assert _norm_allocs(dec.allocations_json) == _norm_allocs(exp["allocations"]), (
                    f"{req.case_id} alloc mismatch: got={dec.allocations_json} exp={exp['allocations']}"
                )
                assert abs(float(dec.unallocated_budget_usd) - exp["unallocated_budget_usd"]) <= 1e-6, (
                    f"{req.case_id} unalloc mismatch: got={dec.unallocated_budget_usd} exp={exp['unallocated_budget_usd']}"
                )
                # Verify zero peer ads and zero ineligible scopes funded
                bundle = orch._retrieve_temporal_evidence(req)
                elig_scopes = {s["scope_id"] for s in bundle.scopes if s.get("eligible") == 1}
                for a in dec.allocations_json:
                    assert a["scope"]["scope_id"] in elig_scopes
                    assert bundle.ads_by_id[a["ad_variant_id"]]["ad_source"] == "campaign"
                # Verify output_json.md row shape
                row = dec.to_output_row()
                for col in (
                    "case_id",
                    "allocations_json",
                    "unallocated_budget_usd",
                    "decision_metrics_json",
                    "comparisons_json",
                    "creative_recommendations_json",
                    "evidence_refs_json",
                    "rationale",
                ):
                    assert col in row
        assert objectives_seen == {"cost_per_outcome", "net_value", "max_confirmed_outcomes"}

    # ------------------------------------------------------------------
    # Test 2: Combinatorial fixed bundles & pairwise conflicts (case_293, case_442)
    # ------------------------------------------------------------------
    def test_fixed_bundles_293_and_442() -> None:
        with DecisionOrchestrator(db_pool=pool) as orch:
            # case_293: account-wide 10% cap only -> standalone Seattle ($60) + standalone Boston ($60) = 20 orders
            d293 = orch.orchestrate_case(all_reqs["case_293"])
            assert d293.decision_status == "resolved"
            assert d293.allocation_decision.allocation_mode == "fixed_bundles"
            assert d293.allocation_decision.validation["passed"] is True
            assert len(d293.interpretation["fixed_bundle_options"]) == 3
            assert len(d293.interpretation["pairwise_bundle_conflicts"]) == 2
            assert d293.interpretation["secondary_constraints"]["per_scope_limit_pct"] is None
            assert _norm_allocs(d293.allocations_json) == [
                ("scope_291", "ad_13", 60.0),
                ("scope_292", "ad_12", 60.0),
            ]
            assert float(d293.unallocated_budget_usd) == 0.0

            # case_442: adds 12% per funded market cap -> two_market_bundle ($42 Seattle + $58 Boston, $20 unallocated)
            d442 = orch.orchestrate_case(all_reqs["case_442"])
            assert d442.decision_status == "resolved"
            assert d442.allocation_decision.allocation_mode == "fixed_bundles"
            assert d442.allocation_decision.validation["passed"] is True
            assert d442.interpretation["secondary_constraints"]["per_scope_limit_pct"] == 12.0
            assert _norm_allocs(d442.allocations_json) == [
                ("scope_293", "ad_13", 42.0),
                ("scope_294", "ad_12", 58.0),
            ]
            assert float(d442.unallocated_budget_usd) == 20.0

    # ------------------------------------------------------------------
    # Test 3: Worst-case secondary bounds (case_642 interface extension, case_643 exclusion)
    # ------------------------------------------------------------------
    def test_worst_case_bounds_642_and_643() -> None:
        with DecisionOrchestrator(db_pool=pool) as orch:
            # case_643: 1 observed + 2 unresolved = worst 3.0% > 2.0% -> exclude ad_191, fund ad_107 ($140)
            d643 = orch.orchestrate_case(all_reqs["case_643"])
            assert d643.decision_status == "resolved"
            assert d643.required_phase2_extension is None
            assert d643.allocation_decision.validation["passed"] is True
            wb643 = d643.safety_audit["worst_case_results"][0]
            assert wb643["best_case_pct"] == 1.0
            assert wb643["worst_case_pct"] == 3.0
            assert wb643["max_additional_events_tolerated"] == 1
            assert wb643["worst_case_meets_limit"] is False
            assert _norm_allocs(d643.allocations_json) == [("scope_1464", "ad_107", 140.0)]
            assert float(d643.unallocated_budget_usd) == 0.0

            # case_642: 0 observed + 2 unresolved = worst 2.0% <= 2.0% -> mathematically passes,
            # BUT frozen Phase 2 cannot bypass pending secondary validation -> must report interface extension!
            d642 = orch.orchestrate_case(all_reqs["case_642"])
            assert d642.decision_status == "unresolved_phase2_interface_extension_required"
            assert d642.allocation_decision.validation["passed"] is True
            assert d642.required_phase2_extension is not None
            proof = d642.required_phase2_extension["mathematical_proof"]
            assert proof["best_case_pct"] == 0.0
            assert proof["worst_case_pct"] == 2.0
            assert proof["max_additional_events_tolerated"] == 2
            assert proof["worst_case_meets_limit"] is True
            # Confirm frozen Phase 2 did NOT illegally fund pending ad_191
            funded_ads = {a["ad_variant_id"] for a in d642.allocations_json}
            assert "ad_191" not in funded_ads

    # ------------------------------------------------------------------
    # Test 4: Dual safety checks (case_382, case_429, plus synthetic misroute failure)
    # ------------------------------------------------------------------
    def test_dual_safety_checks() -> None:
        with DecisionOrchestrator(db_pool=pool) as orch:
            d382 = orch.orchestrate_case(all_reqs["case_382"])
            assert d382.decision_status == "resolved"
            assert d382.allocation_decision.validation["passed"] is True
            assert len(d382.safety_audit["dual_safety_results"]) >= 2
            assert all(r["passes"] is True for r in d382.safety_audit["dual_safety_results"])
            assert _norm_allocs(d382.allocations_json) == [("scope_525", "ad_107", 140.0)]

            d429 = orch.orchestrate_case(all_reqs["case_429"])
            assert d429.decision_status == "resolved"
            assert d429.allocation_decision.validation["passed"] is True
            assert d429.allocations_json == []
            assert float(d429.unallocated_budget_usd) == 140.0

            # Synthetic failure: inject a non-zero live_mode_misrouting_rate on ad_107 in case_382
            bundle = orch._retrieve_temporal_evidence(all_reqs["case_382"])
            bundle_mut = copy.deepcopy(bundle)
            for deliv in bundle_mut.deliveries:
                if deliv["ad_id"] == "ad_107":
                    for rep in bundle_mut.other_secondary_reports_by_delivery.get(deliv["delivery_id"], []):
                        if rep.get("metric") == "live_mode_misrouting_rate":
                            rep["numerator"] = 1
            det = build_deterministic_interpretation(bundle_mut)
            metrics = orch._metrics_engine.compute_case_metrics(bundle_mut)
            safety = orch._evaluate_secondary_and_safety_constraints(bundle_mut, metrics, det)
            assert ("scope_525", "ad_107") in safety["excluded_candidates"]
            assert "dual_safety_exceeded:live_mode_misrouting_rate" in safety["excluded_candidates"][("scope_525", "ad_107")]

    # ------------------------------------------------------------------
    # Test 5: Creative compliance gates (offline honesty + structural checks)
    # ------------------------------------------------------------------
    def test_creative_gates_offline_and_structural() -> None:
        with DecisionOrchestrator(db_pool=pool) as orch:
            # Offline visual/OCR creative cases MUST NOT declare compliant under local_media_probe
            for cid in ("case_78", "case_513", "case_625"):
                dec = orch.orchestrate_case(all_reqs[cid])
                assert dec.creative_gate_audit["index_inspection_mode"] == "local_media_probe"
                assert dec.creative_gate_audit["authorizes_funding"] is False
                assert dec.creative_gate_audit["active_restriction_count"] >= 1
                assert dec.creative_gate_audit["has_unresolved_creative_evidence"] is True
                assert dec.decision_status == "unresolved_creative_evidence"
                assert dec.allocation_decision.validation["passed"] is True
                evals = dec.creative_gate_audit["evaluations"]
                assert any(e["evidence_state"] == EVIDENCE_STATE_NOT_INSPECTED for e in evals)
                # Ensure uninspected candidates were excluded, NOT funded!
                excluded_pairs = {
                    (e["scope_id"], e["ad_variant_id"]) for e in evals if e["excluded_from_funding"]
                }
                for a in dec.allocations_json:
                    assert (a["scope"]["scope_id"], a["ad_variant_id"]) not in excluded_pairs

            # Structural caption-only check (case_570): ads with media attachments rejected deterministically
            d570 = orch.orchestrate_case(all_reqs["case_570"])
            assert d570.allocation_decision.validation["passed"] is True
            assert any(
                "creative_structural_mismatch_caption_only" in str(e.get("exclusion_reason") or "")
                for e in d570.creative_gate_audit["evaluations"]
            )

            # Structural carousel check (case_303): single-image ad rejected deterministically for swipe inventory
            d303 = orch.orchestrate_case(all_reqs["case_303"])
            assert d303.allocation_decision.validation["passed"] is True
            assert any(
                "creative_structural_mismatch_carousel_required" in str(e.get("exclusion_reason") or "")
                for e in d303.creative_gate_audit["evaluations"]
            )

    # ------------------------------------------------------------------
    # Test 6: Synthetic verified multimodal creative index (OCR pass, prohibited fail, uncertain fail, not_detected fail)
    # ------------------------------------------------------------------
    def test_creative_gate_verified_multimodal_fixtures() -> None:
        retriever = EvidenceRetriever(pool)
        bundle = retriever.retrieve_case_evidence(all_reqs["case_01"])
        sample_scope = [s["scope_id"] for s in bundle.scopes if s.get("eligible") == 1][0]
        sample_ad = [
            d["ad_id"]
            for d in bundle.deliveries
            if d["scope_id"] == sample_scope and bundle.ads_by_id[d["ad_id"]]["ad_source"] == "campaign"
        ][0]

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            # 6a. Compliant verified (clear required OCR + visual evidence, no prohibited text)
            idx_pass = _write_synthetic_multimodal_index(
                base / "pass",
                ad_id=sample_ad,
                asset_hash="a" * 64,
                ocr_status="observed",
                ocr_blocks=[{"text": "Samsung presents Galaxy", "confidence": 0.96, "legibility": "clear"}],
                visual_elements=["smartphone", "presenter"],
                vision_inspected=True,
            )
            gate_pass = CreativeEvidenceGate(index_dir=idx_pass)
            restr = [
                {
                    "limit_id": "lim_syn_1",
                    "scope_id": sample_scope,
                    "ad_id": sample_ad,
                    "original_source_text": 'Artwork must show "Samsung presents" and no "for Financial Services" label.',
                    "source_location": "ad_limit:lim_syn_1",
                    "requires_visual_vision": True,
                    "requires_ocr": True,
                    "requires_video_frame": False,
                    "requires_audio_silence": False,
                    "requires_carousel": False,
                    "requires_single_image": False,
                    "requires_caption_only": False,
                    "required_cta": None,
                }
            ]
            res_pass = gate_pass.evaluate_case_creative_gates(bundle, restr)
            assert res_pass["authorizes_funding"] is False
            assert res_pass["excluded_candidates"] == {}
            assert res_pass["has_unresolved_creative_evidence"] is False
            assert res_pass["evaluations"][0]["verdict"] == "compliant_verified"
            assert res_pass["evaluations"][0]["evidence_state"] == EVIDENCE_STATE_DIRECTLY_OBSERVED

            # 6b. Prohibited text detected clearly -> non_compliant_confirmed & excluded
            idx_prohib = _write_synthetic_multimodal_index(
                base / "prohib",
                ad_id=sample_ad,
                asset_hash="b" * 64,
                ocr_status="observed",
                ocr_blocks=[
                    {"text": "Samsung presents", "confidence": 0.95, "legibility": "clear"},
                    {"text": "for Financial Services", "confidence": 0.94, "legibility": "clear"},
                ],
                visual_elements=["logo"],
                vision_inspected=True,
            )
            res_prohib = CreativeEvidenceGate(index_dir=idx_prohib).evaluate_case_creative_gates(bundle, restr)
            assert (sample_scope, sample_ad) in res_prohib["excluded_candidates"]
            assert res_prohib["evaluations"][0]["verdict"] == "non_compliant_confirmed"

            # 6c. Uncertain OCR -> human_review_required & excluded conservatively
            idx_unc = _write_synthetic_multimodal_index(
                base / "uncertain",
                ad_id=sample_ad,
                asset_hash="c" * 64,
                ocr_status="uncertain",
                ocr_blocks=[{"text": "Samsung presents", "confidence": 0.55, "legibility": "blurry"}],
                visual_elements=["logo"],
                vision_inspected=True,
            )
            res_unc = CreativeEvidenceGate(index_dir=idx_unc).evaluate_case_creative_gates(bundle, restr)
            assert (sample_scope, sample_ad) in res_unc["excluded_candidates"]
            assert res_unc["has_unresolved_creative_evidence"] is True
            assert res_unc["evaluations"][0]["evidence_state"] == EVIDENCE_STATE_HUMAN_REVIEW

            # 6d. Required text not_detected -> NEVER assumed compliant, excluded conservatively!
            idx_nd = _write_synthetic_multimodal_index(
                base / "not_det",
                ad_id=sample_ad,
                asset_hash="d" * 64,
                ocr_status="observed",
                ocr_blocks=[{"text": "Other headline", "confidence": 0.95, "legibility": "clear"}],
                visual_elements=["product"],
                vision_inspected=True,
            )
            res_nd = CreativeEvidenceGate(index_dir=idx_nd).evaluate_case_creative_gates(bundle, restr)
            assert (sample_scope, sample_ad) in res_nd["excluded_candidates"]
            assert res_nd["has_unresolved_creative_evidence"] is True
            assert res_nd["evaluations"][0]["evidence_state"] == EVIDENCE_STATE_NOT_DETECTED

    # ------------------------------------------------------------------
    # Test 7: Extended question-embedded net_value & post-cutoff effective_on rejection
    # ------------------------------------------------------------------
    def test_net_value_extended_and_post_cutoff() -> None:
        base_req = next(r for r in load_requests_csv(DATASET_DIR / "sample_marketing_requests.csv") if r.objective == "net_value")
        # Active extended phrasing (effective_on <= as_of)
        req_active = MarketingRequest(
            **{
                **base_req.__dict__,
                "outcome_value_usd": None,
                "question": f"Effective on {base_req.as_of}, ad_09 contributes $22 and ad_11 contributes $25.",
            }
        )
        # Future-dated phrasing (effective_on > as_of -> MUST be rejected!)
        req_future = MarketingRequest(
            **{
                **base_req.__dict__,
                "outcome_value_usd": None,
                "question": "Effective on 2099-01-01, ad_09 contributes $999 and ad_11 contributes $999.",
            }
        )
        with DecisionOrchestrator(db_pool=pool) as orch:
            b_act = orch._retrieve_temporal_evidence(req_active)
            det_act = build_deterministic_interpretation(b_act)
            ok, errs = validate_interpretation_payload(det_act)
            assert ok, f"Schema errors: {errs}"
            assert det_act["outcome_economics"]["per_ad_outcome_values_usd"].get("ad_09") == 22.0
            assert det_act["outcome_economics"]["per_ad_outcome_values_usd"].get("ad_11") == 25.0

            d_fut = orch.orchestrate_case(req_future)
            assert "2099-01-01" in d_fut.interpretation["outcome_economics"]["post_cutoff_dates_rejected"]
            assert d_fut.interpretation["outcome_economics"]["per_ad_outcome_values_usd"] == {}
            assert d_fut.allocations_json == []  # No missing values invented!
            assert d_fut.allocation_decision.validation["passed"] is True

    # ------------------------------------------------------------------
    # Test 8: Missing API key behavior (deterministic_fallback vs unresolved_model_unavailable)
    # ------------------------------------------------------------------
    def test_missing_api_key_handling() -> None:
        cfg = AppConfig.from_env()
        # Explicitly configure an unset env var so test is hermetic even if GEMINI_API_KEY is set later
        cfg_no_key = replace(cfg, llm=replace(cfg.llm, api_key_env_var="NONEXISTENT_PHASE4_TEST_GEMINI_KEY"))
        interp = GeminiStructuredInterpreter(config=cfg_no_key)
        assert interp.is_available is False

        with DecisionOrchestrator(db_pool=pool, llm_interpreter=interp) as orch:
            # Deterministic case cleanly falls back to deterministic parser
            d1 = orch.orchestrate_case(all_reqs["case_01"])
            assert d1.decision_status == "resolved"
            assert d1.model_audit["status"] == "deterministic_fallback"
            assert d1.model_audit["used_model"] is False

            # Semantic-dependent case cleanly reports unresolved_model_unavailable (never fabricates!)
            base_nv = next(r for r in load_requests_csv(DATASET_DIR / "sample_marketing_requests.csv") if r.objective == "net_value")
            req_sem = MarketingRequest(
                **{
                    **base_nv.__dict__,
                    "outcome_value_usd": None,
                    "question": "Please infer the contribution margin from the seasonal narrative memo.",
                }
            )
            d_sem = orch.orchestrate_case(req_sem)
            assert d_sem.decision_status == "unresolved_model_unavailable"
            assert d_sem.model_audit["status"] == "model_unavailable_unresolved"
            assert d_sem.allocations_json == []
            assert d_sem.allocation_decision.validation["passed"] is True

    # ------------------------------------------------------------------
    # Test 9: Malformed & schema-invalid LLM output with bounded retries
    # ------------------------------------------------------------------
    def test_invalid_llm_output_bounded_retries() -> None:
        calls = {"count": 0}

        def bad_transport(_payload: Dict[str, Any]) -> Dict[str, Any]:
            calls["count"] += 1
            if calls["count"] == 1:
                text = "{not valid json"
            else:
                text = json.dumps({"objective": "invalid_obj"})  # Missing required schema keys
            return {
                "candidates": [{"content": {"parts": [{"text": text}]}}],
                "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 10},
            }

        interp = GeminiStructuredInterpreter(transport_fn=bad_transport, max_retries=3, retry_backoff_sec=0.0)
        with DecisionOrchestrator(db_pool=pool, llm_interpreter=interp) as orch:
            d = orch.orchestrate_case(all_reqs["case_01"], force_model_interpretation=True)
            assert calls["count"] == 3
            assert d.model_audit["status"] == "failed_invalid_output"
            assert d.model_audit["attempt_count"] == 3
            assert d.model_audit["token_usage"]["total_tokens"] == 180
            assert len(d.model_audit["validation_errors"]) >= 1
            assert d.decision_status == "unresolved_invalid_model_output"
            # Allocator still ran cleanly with deterministic inputs and passed validation!
            assert d.allocation_decision.validation["passed"] is True

    # ------------------------------------------------------------------
    # Test 10: Valid mocked LLM output + deterministic rejection of adversarial claims
    # ------------------------------------------------------------------
    def test_valid_mocked_llm_and_adversarial_claim_rejection() -> None:
        base_nv = next(r for r in load_requests_csv(DATASET_DIR / "sample_marketing_requests.csv") if r.objective == "net_value")
        # Discover two real campaign ad IDs in this net_value case
        tmp_bundle = EvidenceRetriever(pool).retrieve_case_evidence(base_nv)
        elig_sids = {s["scope_id"] for s in tmp_bundle.scopes if s.get("eligible") == 1}
        real_camp_ads = sorted(
            {
                d["ad_id"]
                for d in tmp_bundle.deliveries
                if d["scope_id"] in elig_sids and tmp_bundle.ads_by_id[d["ad_id"]]["ad_source"] == "campaign"
            }
        )
        ad_a = real_camp_ads[0]
        ad_b = real_camp_ads[1] if len(real_camp_ads) > 1 else real_camp_ads[0]
        req_nv = MarketingRequest(
            **{
                **base_nv.__dict__,
                "outcome_value_usd": None,
                "question": f"Per approved memo, {ad_a} is valued at $22 and {ad_b} is valued at $25.",
            }
        )

        def mocked_llm_transport(_payload: Dict[str, Any]) -> Dict[str, Any]:
            resp_obj = {
                "schema_version": SCHEMA_VERSION,
                "objective": "net_value",
                "optimization_direction": "maximize",
                "outcome_economics": {
                    "per_ad_outcome_values_usd": {
                        ad_a: 22.0,          # Grounded in question
                        ad_b: 25.0,          # Grounded in question
                        "ad_999": 500.0,     # Non-campaign / unknown ad -> MUST be rejected
                    }
                },
                "effective_dates": [
                    {"effective_on": "2099-12-31", "is_active": True}  # Post-cutoff -> MUST be rejected
                ],
                "reservation_alternatives": [],
                "fixed_bundle_options": [],
                "pairwise_bundle_conflicts": [],
                "secondary_constraints": {"metric": base_nv.secondary_metric, "operator": "<=", "limit_pct": 10.0},
                "worst_case_bounds": [],
                "dual_safety_checks": [],
                "creative_and_placement_restrictions": [],
                "required_evidence": [],
                "unresolved_ambiguities": [],
                "extracted_constraints": [
                    {
                        "category": "outcome_economics",
                        "name": "llm_ad_a_value",
                        "value": {"ad_id": ad_a, "usd": 22.0},
                        "original_source_text": f"{ad_a} is valued at $22",
                        "source_location": "request.question",
                        "confidence": 0.92,
                        "deterministically_verifiable": True,
                    }
                ],
            }
            return {
                "candidates": [{"content": {"parts": [{"text": json.dumps(resp_obj)}]}}],
                "usageMetadata": {"promptTokenCount": 120, "candidatesTokenCount": 80},
            }

        interp = GeminiStructuredInterpreter(transport_fn=mocked_llm_transport, max_retries=2, retry_backoff_sec=0.0)
        with DecisionOrchestrator(db_pool=pool, llm_interpreter=interp) as orch:
            d = orch.orchestrate_case(req_nv)
            assert d.model_audit["status"] == "parsed_and_valid"
            assert d.llm_verification_audit["llm_output_verified"] is True
            # Because LLM injected an active future date 2099-12-31, deterministic verifier MUST block
            # the post-cutoff effective date AND reject the per-ad LLM override!
            reasons = [r["reason"] for r in d.llm_verification_audit["rejected_llm_claims"]]
            assert any("post_cutoff_date_claimed_active" in r for r in reasons), f"Got reasons={reasons}"
            assert any("rejected_due_to_post_cutoff_effective_date" in r for r in reasons), f"Got reasons={reasons}"
            assert d.allocation_decision.validation["passed"] is True

        # Now test clean grounded LLM output (without post-cutoff date) -> grounded values accepted,
        # while peer/ungrounded values are still rejected!
        def clean_grounded_transport(_payload: Dict[str, Any]) -> Dict[str, Any]:
            resp_obj = {
                "schema_version": SCHEMA_VERSION,
                "objective": "net_value",
                "optimization_direction": "maximize",
                "outcome_economics": {
                    "per_ad_outcome_values_usd": {
                        ad_a: 22.0,
                        ad_b: 25.0,
                        "ad_999": 500.0,   # Unknown/non-campaign -> rejected
                    }
                },
                "effective_dates": [{"effective_on": base_nv.as_of, "is_active": True}],
                "reservation_alternatives": [],
                "fixed_bundle_options": [],
                "pairwise_bundle_conflicts": [],
                "secondary_constraints": {"metric": base_nv.secondary_metric, "operator": "<=", "limit_pct": 10.0},
                "worst_case_bounds": [],
                "dual_safety_checks": [],
                "creative_and_placement_restrictions": [],
                "required_evidence": [],
                "unresolved_ambiguities": [],
                "extracted_constraints": [],
            }
            return {
                "candidates": [{"content": {"parts": [{"text": json.dumps(resp_obj)}]}}],
                "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 60},
            }

        interp2 = GeminiStructuredInterpreter(transport_fn=clean_grounded_transport, max_retries=2, retry_backoff_sec=0.0)
        with DecisionOrchestrator(db_pool=pool, llm_interpreter=interp2) as orch:
            d2 = orch.orchestrate_case(req_nv)
            assert d2.decision_status == "resolved"
            assert d2.interpretation["outcome_economics"]["per_ad_outcome_values_usd"].get(ad_a) == 22.0
            assert d2.interpretation["outcome_economics"]["per_ad_outcome_values_usd"].get(ad_b) == 25.0
            assert "ad_999" not in d2.interpretation["outcome_economics"]["per_ad_outcome_values_usd"]
            assert any("non_campaign_or_unknown_ad" in r["reason"] for r in d2.llm_verification_audit["rejected_llm_claims"])
            assert d2.allocation_decision.validation["passed"] is True

    # ------------------------------------------------------------------
    # Test 11: Post-allocation testing allowance never deducted from unallocated budget
    # ------------------------------------------------------------------
    def test_testing_allowance_not_deducted() -> None:
        base_req = all_reqs["case_442"]  # leaves $20 unallocated
        req_test = MarketingRequest(
            **{
                **base_req.__dict__,
                "question": base_req.question + " Proposed follow-up test costs $8 per arm.",
            }
        )
        with DecisionOrchestrator(db_pool=pool) as orch:
            d = orch.orchestrate_case(req_test)
            assert float(d.unallocated_budget_usd) == 20.0
            assert d.testing_allowance_evaluation is not None
            assert d.testing_allowance_evaluation["estimated_cost_usd"] == 16
            assert d.testing_allowance_evaluation["available_for_test_usd"] == 20
            assert d.testing_allowance_evaluation["fits_budget"] is True
            assert d.testing_allowance_evaluation["surplus_usd"] == 4
            # Verify budget reconciliation still exact ($100 + $20 == $120)
            assert d.allocation_decision.validation["passed"] is True

    # ------------------------------------------------------------------
    # Test 12: Allocator validation failure propagation (never suppressed)
    # ------------------------------------------------------------------
    def test_validator_failure_propagation() -> None:
        class FailingValidatorAllocator(BudgetAllocator):
            def allocate_case(self, *args: Any, **kwargs: Any) -> AllocationDecision:
                res = super().allocate_case(*args, **kwargs)
                res.validation = dict(res.validation)
                res.validation["passed"] = False
                res.validation["errors"] = ["simulated_invariant_breach"]
                return res

        with DecisionOrchestrator(db_pool=pool, allocator=FailingValidatorAllocator()) as orch:
            d = orch.orchestrate_case(all_reqs["case_01"])
            assert d.decision_status == "failed_validation"
            assert d.allocation_decision.validation["passed"] is False
            assert "simulated_invariant_breach" in d.allocation_decision.validation["errors"]

    # ------------------------------------------------------------------
    # Test 13: Append-only trace preservation (Phase 1 -> Phase 2 -> Phase 4)
    # ------------------------------------------------------------------
    def test_append_only_trace_preservation() -> None:
        with tempfile.TemporaryDirectory() as td:
            tlogger = EvidenceTraceLogger(traces_dir=Path(td), run_label="phase4_append_test")
            req = all_reqs["case_01"]
            retriever = EvidenceRetriever(pool)
            engine = MetricsEngine()
            allocator = BudgetAllocator(engine)

            bundle = retriever.retrieve_case_evidence(req)
            metrics = engine.compute_case_metrics(bundle)
            tpath = tlogger.record_case_foundation_trace(bundle, metrics)
            p1_bytes = tpath.read_bytes()
            p1_lines = p1_bytes.decode("utf-8").splitlines()
            assert len(p1_lines) == 4

            alloc_dec = allocator.allocate_case(bundle, metrics)
            tlogger.append_event(
                case_id=req.case_id,
                stage="phase2_allocation",
                event_type="allocation_decision",
                payload={"allocations": alloc_dec.to_output_allocations_json()},
            )
            p2_bytes = tpath.read_bytes()
            assert p2_bytes.startswith(p1_bytes)
            assert len(p2_bytes.decode("utf-8").splitlines()) == 5

            with DecisionOrchestrator(db_pool=pool) as orch:
                orch.orchestrate_case(req, trace_logger=tlogger)

            p4_bytes = tpath.read_bytes()
            assert p4_bytes.startswith(p2_bytes), "Earlier Phase 1/2 trace bytes were modified!"
            p4_lines = p4_bytes.decode("utf-8").splitlines()
            assert len(p4_lines) == 6
            last_ev = json.loads(p4_lines[-1])
            assert last_ev["stage"] == "phase4_orchestration"
            assert last_ev["event_type"] == "orchestrated_decision"
            assert last_ev["payload"]["decision_status"] == "resolved"

    # Run all 13 test groups
    run_test("1. Controlled 37-sample integration across all 3 objectives", test_37_samples_integration)
    run_test("2. Fixed combinatorial bundles & pairwise conflicts (case_293, case_442)", test_fixed_bundles_293_and_442)
    run_test("3. Worst-case secondary bounds (case_642 extension, case_643 exclusion)", test_worst_case_bounds_642_and_643)
    run_test("4. Dual safety checks (case_382, case_429, synthetic misroute fail)", test_dual_safety_checks)
    run_test("5. Creative gates offline honesty & structural checks (78, 513, 625, 570, 303)", test_creative_gates_offline_and_structural)
    run_test("6. Creative gates synthetic verified multimodal fixtures (pass/prohib/uncertain/not_detected)", test_creative_gate_verified_multimodal_fixtures)
    run_test("7. Extended net_value question parsing & post-cutoff rejection", test_net_value_extended_and_post_cutoff)
    run_test("8. Missing API key graceful fallback & unresolved honesty", test_missing_api_key_handling)
    run_test("9. Invalid/malformed LLM output bounded retries", test_invalid_llm_output_bounded_retries)
    run_test("10. Valid mocked LLM verification & adversarial claim rejection", test_valid_mocked_llm_and_adversarial_claim_rejection)
    run_test("11. Post-allocation testing allowance not deducted from unallocated budget", test_testing_allowance_not_deducted)
    run_test("12. Allocator validation failure propagation (never suppressed)", test_validator_failure_propagation)
    run_test("13. Append-only trace preservation (Phase 1 -> Phase 2 -> Phase 4)", test_append_only_trace_preservation)

    pool.close()

    print(f"\nPhase 4 Validation Summary: {passed_tests}/{passed_tests + len(failed_tests)} tests passed.")
    if failed_tests:
        for name, err in failed_tests:
            print(f"  FAILED: {name} -> {err}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
