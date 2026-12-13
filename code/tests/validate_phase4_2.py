"""Stage 2 - Phase 4.2 Adversarial Compliance, Grounding, and Feasibility Validation Suite.

Covers every remediation item (2A-2G, 3A-3C, 4) with adversarial test cases structured around:
(1) prior vulnerability / attack surface
(2) adversarial input
(3) corrected behavior
(4) verified deterministic output / verdict
"""

from __future__ import annotations

import copy
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from code.config import AppConfig, DATASET_DIR
from code.tests.validate_phase4_1 import validate_official_output_row_schema
from code.tools.creative_gate import (
    CreativeEvidenceGate,
    EVIDENCE_STATE_CONFIRMED_ABSENT,
    EVIDENCE_STATE_DIRECTLY_OBSERVED,
    EVIDENCE_STATE_HUMAN_REVIEW,
    EVIDENCE_STATE_NOT_DETECTED,
    EVIDENCE_STATE_NOT_INSPECTED,
)
from code.tools.db_tools import MarketingRequest, ReadOnlyDatabasePool, load_requests_csv
from code.tools.interpretation_schema import (
    _parse_calendar_date,
    build_deterministic_interpretation,
)
from code.tools.orchestrator import DecisionOrchestrator


def _build_multi_asset_index(
    root: Path,
    *,
    ad_id: str,
    cards: List[Dict[str, Any]],
    index_mode: str = "gemini_multimodal_v1",
) -> Path:
    """Create a synthetic single- or multi-asset creative index with per-card media types & modes."""
    (root / "assets").mkdir(parents=True, exist_ok=True)
    path_to_hash: Dict[str, str] = {}
    assets_meta: List[Dict[str, Any]] = []

    for idx, card in enumerate(cards):
        mtype = card.get("media_type", "image")
        ext = "mp4" if mtype == "video" else "jpg"
        rel_path = f"media/synthetic/{ad_id}_card_{idx}.{ext}"
        chash = card["asset_hash"]
        aid_asset = f"asset_{chash[:16]}"
        cmode = card.get("inspection_mode", "gemini_multimodal_v1")
        path_to_hash[rel_path] = chash
        assets_meta.append(
            {
                "order_index": idx,
                "relative_path": rel_path,
                "content_hash": chash,
                "asset_id": aid_asset,
                "media_type": mtype,
                "indexed_in_run": True,
            }
        )

        vision_ok = cmode in ("gemini_multimodal_v1", "human_verified_multimodal")
        ocr_status = card.get("ocr_status", "observed" if vision_ok else "unavailable_offline")
        ocr_blocks = card.get("ocr_blocks", [])
        bpe_status = card.get("bpe_status", "observed" if vision_ok else "unavailable_offline")

        visual_facts: Dict[str, Any] = {
            "visible_objects": {
                "value": list(card.get("visible_objects") or []),
                "inspection_method": cmode if vision_ok else "unavailable_offline",
            },
            "visible_products": {
                "value": list(card.get("products") or []),
                "inspection_method": cmode if vision_ok else "unavailable_offline",
            },
        }
        if mtype == "video":
            visual_facts["audio_stream"] = {
                "value": {"is_effectively_silent": card.get("audio_is_silent", True)},
                "observation_type": "directly_observed",
            }
            if card.get("representative_frames") is not None:
                visual_facts["representative_frames"] = card["representative_frames"]

        asset_doc = {
            "asset_metadata": {
                "asset_id": aid_asset,
                "content_hash": chash,
                "source_asset_path": rel_path,
                "media_type": mtype,
                "inspection_mode": cmode,
                "status": "success",
            },
            "visual_facts": visual_facts,
            "interpretations": {},
            "ocr_evidence": {
                "status": ocr_status,
                "detection_status": "detected" if ocr_blocks else "not_detected",
                "text_blocks": list(ocr_blocks),
                "inspection_method": cmode if ocr_status != "unavailable_offline" else "unavailable_offline",
            },
            "brand_product_evidence": {
                "status": bpe_status,
                "logos_detected": list(card.get("logos") or []),
                "products_detected": list(card.get("products") or []),
                "visual_elements_detected": list(card.get("visual_elements") or []),
                "inspection_method": cmode if vision_ok else "unavailable_offline",
            },
            "unresolved_observations": [],
        }
        if not card.get("omit_asset_file"):
            (root / "assets" / f"{chash}.json").write_text(json.dumps(asset_doc, indent=2), encoding="utf-8")

    (root / "index.json").write_text(
        json.dumps(
            {
                "index_schema_version": "phase3_creative_index_v1",
                "inspector_version": "phase3_media_inspector_v1",
                "inspection_mode": index_mode,
                "path_to_hash": path_to_hash,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (root / "ad_relationships.json").write_text(
        json.dumps(
            [
                {
                    "ad_id": ad_id,
                    "campaign_id": "synthetic",
                    "ad_source": "campaign",
                    "has_media": True,
                    "is_carousel": len(cards) > 1,
                    "media_count": len(cards),
                    "assets": assets_meta,
                }
            ],
            indent=2,
        ),
        encoding="utf-8",
    )
    return root


def main() -> int:
    pool = ReadOnlyDatabasePool(AppConfig.from_env())
    samples = {r.case_id: r for r in load_requests_csv(DATASET_DIR / "sample_marketing_requests.csv")}
    scored = {r.case_id: r for r in load_requests_csv(DATASET_DIR / "marketing_requests.csv")}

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
    # 2A: Question-level creative mandates (20 missed cases + 638/639 + co-occurrence)
    # ------------------------------------------------------------------
    def test_2a_question_creative_mandates_and_cooccurrence() -> None:
        question_only_cases = [
            "case_61", "case_64", "case_132", "case_157", "case_171",
            "case_242", "case_257", "case_267", "case_276", "case_304",
            "case_326", "case_407", "case_451", "case_452", "case_516",
            "case_572", "case_581", "case_595", "case_599", "case_610",
            "case_638", "case_639",
        ]
        visual_must_stay_unresolved = {
            "case_61", "case_64", "case_132", "case_157", "case_171",
            "case_242", "case_257", "case_276", "case_304", "case_407",
            "case_451", "case_452", "case_516", "case_581", "case_595",
            "case_610", "case_638", "case_639",
        }
        with DecisionOrchestrator(db_pool=pool) as orch:
            for cid in question_only_cases:
                dec = orch.orchestrate_case(scored[cid])
                restrs = dec.interpretation["creative_and_placement_restrictions"]
                assert len(restrs) > 0, f"{cid} had no creative restriction extracted"
                assert any(r["source_location"] == "request.question" for r in restrs), (
                    f"{cid} missing request.question provenance"
                )
                if cid in visual_must_stay_unresolved:
                    assert dec.allocations_json == [], (
                        f"FAIL-CLOSED VIOLATION on {cid}: funded {dec.allocations_json}"
                    )
                    assert dec.decision_status == "unresolved_creative_evidence", (
                        f"{cid} unexpected status={dec.decision_status}"
                    )

            # Text/copy verification parity on exact dataset copy mandates
            d326 = orch.orchestrate_case(scored["case_326"])
            assert d326.decision_status == "resolved"
            assert [a["ad_variant_id"] for a in d326.allocations_json] == ["ad_61"]

            d599 = orch.orchestrate_case(scored["case_599"])
            assert d599.decision_status == "resolved"
            assert [a["ad_variant_id"] for a in d599.allocations_json] == ["ad_58"]

            d267 = orch.orchestrate_case(scored["case_267"])
            assert d267.decision_status == "resolved"
            assert [a["ad_variant_id"] for a in d267.allocations_json] == ["ad_47"]

            d572 = orch.orchestrate_case(scored["case_572"])
            assert d572.decision_status == "resolved"
            assert [a["ad_variant_id"] for a in d572.allocations_json] == ["ad_131"]

            # case_610: video ad_124 violates requires_single_image (still), image ad_123 is not_inspected
            d610 = orch.orchestrate_case(scored["case_610"])
            ev610 = {e["ad_variant_id"]: e for e in d610.creative_gate_audit["evaluations"]}
            assert ev610["ad_124"]["verdict"] == "non_compliant_confirmed"
            assert ev610["ad_123"]["verdict"] == "unresolved_uninspected_offline"

            # Co-occurring case_237 preserves BOTH ad_limit:* AND request.question restrictions
            d237 = orch.orchestrate_case(scored["case_237"])
            locs_237 = {r["source_location"] for r in d237.interpretation["creative_and_placement_restrictions"]}
            assert "request.question" in locs_237
            assert any(loc.startswith("ad_limit:") for loc in locs_237)
            assert d237.allocations_json == []

            # Adversarial explicit ad_id target narrowing + unmapped ad_id ambiguity
            req_unmapped = MarketingRequest(
                **{
                    **scored["case_610"].__dict__,
                    "question": "ad_999 must visibly show Coastal Collection open-ear earbuds still.",
                }
            )
            b_unm = orch._retrieve_temporal_evidence(req_unmapped)
            det_unm = build_deterministic_interpretation(b_unm)
            assert any(a["code"] == "question_creative_target_unmapped" for a in det_unm["unresolved_ambiguities"])

    # ------------------------------------------------------------------
    # 2B: Semantic visual negation & uncertainty
    # ------------------------------------------------------------------
    def test_2b_semantic_visual_negation_and_uncertainty() -> None:
        base_req = scored["case_588"]  # ad_218, ad_219 active limit: must show black SKU / shoe
        b = EvidenceRetrieverHelper(pool).retrieve(base_req)
        target_sid = [s["scope_id"] for s in b.scopes if s.get("eligible") == 1][0]

        with tempfile.TemporaryDirectory() as tmp:
            idx_dir = _build_multi_asset_index(
                Path(tmp),
                ad_id="ad_218",
                cards=[
                    {
                        "asset_hash": "hash_neg_218",
                        "media_type": "image",
                        "visible_objects": ["no black shoe", "not an all-black shoe", "unclear product"],
                        "visual_elements": ["no black SKU"],
                    }
                ],
            )
            gate = CreativeEvidenceGate(index_dir=idx_dir)
            res = gate.evaluate_case_creative_gates(
                b,
                [
                    {
                        "limit_id": "adv_neg_test",
                        "scope_id": target_sid,
                        "ad_id": "ad_218",
                        "original_source_text": "The artwork must visibly show black shoe and no red logo.",
                        "source_location": "ad_limit:adv_neg_test",
                        "requires_visual_vision": True,
                        "requires_ocr": False,
                        "requires_video_frame": False,
                        "requires_audio_silence": False,
                    }
                ],
            )
            ev = res["evaluations"][0]
            assert ev["verdict"] != "compliant_verified", f"Negated observation wrongly passed: {ev}"
            assert (target_sid, "ad_218") in res["excluded_candidates"]

        # Contradictory positive + explicit negation MUST NOT pass
        with tempfile.TemporaryDirectory() as tmp2:
            idx_dir2 = _build_multi_asset_index(
                Path(tmp2),
                ad_id="ad_218",
                cards=[
                    {
                        "asset_hash": "hash_contra_218",
                        "media_type": "image",
                        "visible_objects": ["black shoe", "no black shoe"],
                        "visual_elements": ["no red logo"],
                    }
                ],
            )
            res2 = CreativeEvidenceGate(index_dir=idx_dir2).evaluate_case_creative_gates(
                b,
                [
                    {
                        "limit_id": "adv_contra_test",
                        "scope_id": target_sid,
                        "ad_id": "ad_218",
                        "original_source_text": "The artwork must visibly show black shoe and must not show red logo.",
                        "source_location": "ad_limit:adv_contra_test",
                        "requires_visual_vision": True,
                        "requires_ocr": False,
                        "requires_video_frame": False,
                        "requires_audio_silence": False,
                    }
                ],
            )
            assert res2["evaluations"][0]["verdict"] != "compliant_verified"

    # ------------------------------------------------------------------
    # 2C: Carousel all-card provenance enforcement
    # ------------------------------------------------------------------
    def test_2c_carousel_all_card_provenance() -> None:
        base_req = scored["case_588"]
        b = EvidenceRetrieverHelper(pool).retrieve(base_req)
        target_sid = [s["scope_id"] for s in b.scopes if s.get("eligible") == 1][0]
        restr = [
            {
                "limit_id": "adv_carousel_test",
                "scope_id": target_sid,
                "ad_id": "ad_218",
                "original_source_text": "Must visibly show green matcha cup.",
                "source_location": "ad_limit:adv_carousel_test",
                "requires_visual_vision": True,
                "requires_ocr": True,
                "requires_video_frame": False,
                "requires_audio_silence": False,
                "requires_carousel": True,
            }
        ]

        # Attack: Card 0 verified multimodal, Card 1 offline local_media_probe -> MUST fail closed!
        with tempfile.TemporaryDirectory() as tmp:
            idx_mixed = _build_multi_asset_index(
                Path(tmp),
                ad_id="ad_218",
                cards=[
                    {
                        "asset_hash": "c0_verified",
                        "media_type": "image",
                        "inspection_mode": "gemini_multimodal_v1",
                        "visible_objects": ["green matcha cup"],
                        "ocr_status": "observed",
                    },
                    {
                        "asset_hash": "c1_offline",
                        "media_type": "image",
                        "inspection_mode": "local_media_probe",
                        "ocr_status": "unavailable_offline",
                    },
                ],
            )
            res = CreativeEvidenceGate(index_dir=idx_mixed).evaluate_case_creative_gates(b, restr)
            ev = res["evaluations"][0]
            assert ev["verdict"] == "unresolved_uninspected_offline"
            assert ev["evidence_state"] == EVIDENCE_STATE_NOT_INSPECTED
            assert any("card[1]" in ch["detail"] for ch in ev["checks"])
            assert res["has_unresolved_creative_evidence"] is True

        # Clean control: ALL cards verified multimodal -> compliant_verified!
        with tempfile.TemporaryDirectory() as tmp2:
            idx_clean = _build_multi_asset_index(
                Path(tmp2),
                ad_id="ad_218",
                cards=[
                    {
                        "asset_hash": "c0_ok",
                        "media_type": "image",
                        "inspection_mode": "gemini_multimodal_v1",
                        "visible_objects": ["green matcha cup"],
                        "ocr_status": "observed",
                    },
                    {
                        "asset_hash": "c1_ok",
                        "media_type": "image",
                        "inspection_mode": "gemini_multimodal_v1",
                        "visible_objects": ["cafe table"],
                        "ocr_status": "observed",
                    },
                ],
            )
            res_ok = CreativeEvidenceGate(index_dir=idx_clean).evaluate_case_creative_gates(b, restr)
            assert res_ok["evaluations"][0]["verdict"] == "compliant_verified"

    # ------------------------------------------------------------------
    # 2D: Video-frame requirements reject image-only & require video observations
    # ------------------------------------------------------------------
    def test_2d_video_frame_requirements() -> None:
        base_req = scored["case_588"]
        b = EvidenceRetrieverHelper(pool).retrieve(base_req)
        target_sid = [s["scope_id"] for s in b.scopes if s.get("eligible") == 1][0]
        restr = [
            {
                "limit_id": "adv_vframe_test",
                "scope_id": target_sid,
                "ad_id": "ad_218",
                "original_source_text": "Opening shot footage must visibly show bar.",
                "source_location": "ad_limit:adv_vframe_test",
                "requires_visual_vision": True,
                "requires_ocr": False,
                "requires_video_frame": True,
                "requires_audio_silence": False,
            }
        ]

        # Image-only asset MUST fail as non_compliant_confirmed (not compliant!)
        with tempfile.TemporaryDirectory() as tmp:
            idx_img = _build_multi_asset_index(
                Path(tmp),
                ad_id="ad_218",
                cards=[
                    {
                        "asset_hash": "img_only_vframe",
                        "media_type": "image",
                        "inspection_mode": "gemini_multimodal_v1",
                        "visible_objects": ["bar"],
                    }
                ],
            )
            res_img = CreativeEvidenceGate(index_dir=idx_img).evaluate_case_creative_gates(b, restr)
            ev = res_img["evaluations"][0]
            assert ev["verdict"] == "non_compliant_confirmed"
            assert "creative_video_frame_non_video" in str(ev["exclusion_reason"])

        # Mixed image+video where ONLY image has "bar" and video is empty -> MUST NOT pass!
        with tempfile.TemporaryDirectory() as tmp2:
            idx_mix = _build_multi_asset_index(
                Path(tmp2),
                ad_id="ad_218",
                cards=[
                    {
                        "asset_hash": "mix_img",
                        "media_type": "image",
                        "inspection_mode": "gemini_multimodal_v1",
                        "visible_objects": ["bar"],
                    },
                    {
                        "asset_hash": "mix_vid",
                        "media_type": "video",
                        "inspection_mode": "gemini_multimodal_v1",
                        "visible_objects": ["empty background"],
                    },
                ],
            )
            res_mix = CreativeEvidenceGate(index_dir=idx_mix).evaluate_case_creative_gates(b, restr)
            assert res_mix["evaluations"][0]["verdict"] != "compliant_verified"

        # Verified video asset with "bar" -> compliant_verified
        with tempfile.TemporaryDirectory() as tmp3:
            idx_vid = _build_multi_asset_index(
                Path(tmp3),
                ad_id="ad_218",
                cards=[
                    {
                        "asset_hash": "vid_ok",
                        "media_type": "video",
                        "inspection_mode": "gemini_multimodal_v1",
                        "visible_objects": ["bar"],
                    }
                ],
            )
            res_vid = CreativeEvidenceGate(index_dir=idx_vid).evaluate_case_creative_gates(b, restr)
            assert res_vid["evaluations"][0]["verdict"] == "compliant_verified"

    # ------------------------------------------------------------------
    # 2E: Visual OR alternatives & clean prohibition-only compliance
    # ------------------------------------------------------------------
    def test_2e_visual_or_and_prohibition_only() -> None:
        base_req = scored["case_588"]
        b = EvidenceRetrieverHelper(pool).retrieve(base_req)
        target_sid = [s["scope_id"] for s in b.scopes if s.get("eligible") == 1][0]

        # 1. OR alternatives ("green cup or mug" satisfied by "green mug"; "receipt or phone screen" by "phone screen")
        with tempfile.TemporaryDirectory() as tmp:
            idx_or = _build_multi_asset_index(
                Path(tmp),
                ad_id="ad_218",
                cards=[
                    {
                        "asset_hash": "or_mug",
                        "media_type": "image",
                        "inspection_mode": "gemini_multimodal_v1",
                        "visible_objects": ["green mug", "phone screen"],
                    }
                ],
            )
            res_or = CreativeEvidenceGate(index_dir=idx_or).evaluate_case_creative_gates(
                b,
                [
                    {
                        "limit_id": "adv_or_1",
                        "scope_id": target_sid,
                        "ad_id": "ad_218",
                        "original_source_text": "Creative must visibly show a green cup or mug and must display receipt or phone screen.",
                        "source_location": "ad_limit:adv_or_1",
                        "requires_visual_vision": True,
                        "requires_ocr": False,
                        "requires_video_frame": False,
                        "requires_audio_silence": False,
                    }
                ],
            )
            assert res_or["evaluations"][0]["verdict"] == "compliant_verified"

        # 2. Prohibition-only clean asset (bpe status='not_detected', empty visible_objects) -> compliant_verified!
        with tempfile.TemporaryDirectory() as tmp2:
            idx_proh_ok = _build_multi_asset_index(
                Path(tmp2),
                ad_id="ad_218",
                cards=[
                    {
                        "asset_hash": "proh_clean",
                        "media_type": "image",
                        "inspection_mode": "gemini_multimodal_v1",
                        "bpe_status": "not_detected",
                        "visible_objects": [],
                    }
                ],
            )
            proh_rule = [
                {
                    "limit_id": "adv_proh_only",
                    "scope_id": target_sid,
                    "ad_id": "ad_218",
                    "original_source_text": "Must not depict competitor logo or alcohol.",
                    "source_location": "ad_limit:adv_proh_only",
                    "requires_visual_vision": True,
                    "requires_ocr": False,
                    "requires_video_frame": False,
                    "requires_audio_silence": False,
                }
            ]
            res_proh_ok = CreativeEvidenceGate(index_dir=idx_proh_ok).evaluate_case_creative_gates(b, proh_rule)
            assert res_proh_ok["evaluations"][0]["verdict"] == "compliant_verified"
            assert res_proh_ok["evaluations"][0]["evidence_state"] == EVIDENCE_STATE_DIRECTLY_OBSERVED

        # 3. Single prohibited branch ("alcohol" present without "competitor logo") -> non_compliant_confirmed!
        with tempfile.TemporaryDirectory() as tmp3:
            idx_proh_fail = _build_multi_asset_index(
                Path(tmp3),
                ad_id="ad_218",
                cards=[
                    {
                        "asset_hash": "proh_fail",
                        "media_type": "image",
                        "inspection_mode": "gemini_multimodal_v1",
                        "visible_objects": ["alcohol"],
                    }
                ],
            )
            res_proh_fail = CreativeEvidenceGate(index_dir=idx_proh_fail).evaluate_case_creative_gates(b, proh_rule)
            assert res_proh_fail["evaluations"][0]["verdict"] == "non_compliant_confirmed"

    # ------------------------------------------------------------------
    # 2F & 2G: Calendar rollovers, deadlines (50, 88, 138, 426) & multi-slot (433, 459)
    # ------------------------------------------------------------------
    def test_2fg_deadlines_rollovers_and_multi_slot() -> None:
        assert _parse_calendar_date("January 5", "2026-12-28") == "2027-01-05"
        assert _parse_calendar_date("December 20", "2026-01-05") == "2025-12-20"

        with DecisionOrchestrator(db_pool=pool) as orch:
            d50 = orch.orchestrate_case(scored["case_50"])
            assert d50.testing_allowance_evaluation["fits_budget"] is True
            assert d50.testing_allowance_evaluation["fits_deadline"] is True
            assert d50.testing_allowance_evaluation["earliest_result_date"] == "2026-01-31"

            d88 = orch.orchestrate_case(scored["case_88"])
            assert d88.testing_allowance_evaluation["fits_budget"] is False
            assert d88.testing_allowance_evaluation["fits_deadline"] is True

            d138 = orch.orchestrate_case(scored["case_138"])
            assert d138.testing_allowance_evaluation["fits_budget"] is True
            assert d138.testing_allowance_evaluation["fits_deadline"] is True
            assert d138.testing_allowance_evaluation["earliest_result_date"] == "2026-12-13"

            d426 = orch.orchestrate_case(scored["case_426"])
            assert d426.testing_allowance_evaluation["fits_budget"] is True
            assert d426.testing_allowance_evaluation["fits_deadline"] is False
            assert d426.testing_allowance_evaluation["earliest_result_date"] == "2026-12-14"
            assert d426.testing_allowance_evaluation["result_deadline"] == "2026-12-13"

            # Multi-slot case_433 selects Accelerated; unallocated_budget_usd stays 30
            d433 = orch.orchestrate_case(scored["case_433"])
            assert d433.unallocated_budget_usd == 30
            te433 = d433.testing_allowance_evaluation
            assert te433["multi_slot"] is True
            assert te433["selected_slot"] == "Accelerated"
            assert te433["feasible"] is True
            assert te433["fits_capacity"] is True
            assert te433["fits_deadline"] is True

            # Multi-slot case_459 has NO feasible slot (Standard misses deadline, Accelerated lacks capacity)
            d459 = orch.orchestrate_case(scored["case_459"])
            assert d459.unallocated_budget_usd == 30
            te459 = d459.testing_allowance_evaluation
            assert te459["multi_slot"] is True
            assert te459["selected_slot"] is None
            assert te459["feasible"] is False

    # ------------------------------------------------------------------
    # 3A: Adversarial fixed-bundle cross-leg recombination & asymmetric conflicts
    # ------------------------------------------------------------------
    def test_3a_adversarial_bundle_leg_pairing_and_conflict_symmetry() -> None:
        with DecisionOrchestrator(db_pool=pool) as orch:
            req442 = scored["case_442"]
            b442 = orch._retrieve_temporal_evidence(req442)
            det442 = build_deterministic_interpretation(b442)
            valid_opts = copy.deepcopy(det442["fixed_bundle_options"])

            # Clear deterministic options so LLM verifier exercises full bundle verification
            empty_det = copy.deepcopy(det442)
            empty_det["fixed_bundle_options"] = []
            empty_det["outcome_economics"]["allocation_mode"] = "standard"

            # Attack 1: Cross-leg recombination (swap projected outcomes/secondary numbers across legs)
            recombined = copy.deepcopy(valid_opts)
            two_leg = [o for o in recombined if len(o["legs"]) == 2][0]
            two_leg["conflicts_with"] = []  # Isolate leg pairing validation
            two_leg["legs"][0]["projected_outcomes"], two_leg["legs"][1]["projected_outcomes"] = (
                two_leg["legs"][1]["projected_outcomes"],
                two_leg["legs"][0]["projected_outcomes"],
            )
            llm_recomb = copy.deepcopy(empty_det)
            llm_recomb["fixed_bundle_options"] = [two_leg]
            m_recomb, aud_recomb = orch._verify_and_merge_llm_interpretation(b442, empty_det, llm_recomb)
            assert m_recomb["fixed_bundle_options"] == []
            assert any("ungrounded_or_recombined_bundle_leg" in r["reason"] for r in aud_recomb["rejected_llm_claims"])

            # Attack 2: Asymmetric conflicts_with (bundle claims conflict with standalone, standalone omits bundle)
            asym_opts = copy.deepcopy(valid_opts)
            standalones = [o for o in asym_opts if len(o["legs"]) == 1]
            standalones[0]["conflicts_with"] = []  # asymmetry!
            bundle_opt = [o for o in asym_opts if len(o["legs"]) == 2][0]
            assert standalones[0]["option_id"] in bundle_opt["conflicts_with"]
            llm_asym = copy.deepcopy(empty_det)
            llm_asym["fixed_bundle_options"] = asym_opts
            m_asym, aud_asym = orch._verify_and_merge_llm_interpretation(b442, empty_det, llm_asym)
            assert not any(o["option_id"] == bundle_opt["option_id"] for o in m_asym["fixed_bundle_options"])
            assert any("asymmetric_bundle_conflict" in r["reason"] for r in aud_asym["rejected_llm_claims"])

            # Control: Fully symmetric conflicts & leg-matched bundle passes!
            sym_opts = copy.deepcopy(valid_opts)
            s_ids = [o["option_id"] for o in sym_opts if len(o["legs"]) == 1]
            b_opt = [o for o in sym_opts if len(o["legs"]) == 2][0]
            for o in sym_opts:
                if o["option_id"] in s_ids:
                    o["conflicts_with"] = [b_opt["option_id"]]
            llm_sym = copy.deepcopy(empty_det)
            llm_sym["fixed_bundle_options"] = sym_opts
            m_sym, aud_sym = orch._verify_and_merge_llm_interpretation(b442, empty_det, llm_sym)
            assert len(m_sym["fixed_bundle_options"]) == 3

    # ------------------------------------------------------------------
    # 3B: Adversarial comma-separated swapped outcome values & pre-dollar non-outcome fees
    # ------------------------------------------------------------------
    def test_3b_outcome_value_clause_grounding_and_pre_dollar() -> None:
        with DecisionOrchestrator(db_pool=pool) as orch:
            base = samples["case_01"]
            b0 = orch._retrieve_temporal_evidence(base)
            camp_ads = sorted(
                {
                    d["ad_id"]
                    for d in b0.deliveries
                    if b0.ads_by_id.get(d["ad_id"], {}).get("ad_source") == "campaign"
                }
            )
            a1, a2 = camp_ads[0], camp_ads[1]

            # Attack 1: Swapped dollar values across comma/while clauses MUST be rejected!
            req_swap = MarketingRequest(
                **{
                    **base.__dict__,
                    "objective": "net_value",
                    "question": f"{a1} earns $12 per order, and {a2} earns $18 per order while setup fee of $500 applies.",
                }
            )
            b_sw = orch._retrieve_temporal_evidence(req_swap)
            det_sw = build_deterministic_interpretation(b_sw)
            det_sw["outcome_economics"]["per_ad_outcome_values_usd"] = {}
            llm_sw = copy.deepcopy(det_sw)
            llm_sw["outcome_economics"]["per_ad_outcome_values_usd"] = {a1: 18.0, a2: 12.0}
            m_sw, aud_sw = orch._verify_and_merge_llm_interpretation(b_sw, det_sw, llm_sw)
            assert m_sw["outcome_economics"]["per_ad_outcome_values_usd"] == {}
            assert len(aud_sw["rejected_llm_claims"]) == 2

            # Attack 2: Pre-dollar non-outcome phrases ("setup fee of $500", "budget of $500", "spend cap of $500")
            for phrase in ("setup fee of $500", "budget of $500", "spend cap of $500", "cost of $500"):
                req_pre = MarketingRequest(
                    **{
                        **base.__dict__,
                        "objective": "net_value",
                        "question": f"{a1} pays $9.20 per order with a {phrase}.",
                    }
                )
                b_pre = orch._retrieve_temporal_evidence(req_pre)
                det_pre = build_deterministic_interpretation(b_pre)
                det_pre["outcome_economics"]["per_ad_outcome_values_usd"] = {}
                llm_pre = copy.deepcopy(det_pre)
                llm_pre["outcome_economics"]["per_ad_outcome_values_usd"] = {a1: 500.0}
                m_pre, aud_pre = orch._verify_and_merge_llm_interpretation(b_pre, det_pre, llm_pre)
                assert a1 not in m_pre["outcome_economics"]["per_ad_outcome_values_usd"], f"Accepted {phrase}!"

                # Genuine $9.20 IS accepted!
                llm_ok = copy.deepcopy(det_pre)
                llm_ok["outcome_economics"]["per_ad_outcome_values_usd"] = {a1: 9.20}
                m_ok, _ = orch._verify_and_merge_llm_interpretation(b_pre, det_pre, llm_ok)
                assert m_ok["outcome_economics"]["per_ad_outcome_values_usd"].get(a1) == 9.20

    # ------------------------------------------------------------------
    # 3C: Adversarial per-scope % same-sentence cross-clause rejection
    # ------------------------------------------------------------------
    def test_3c_per_scope_percentage_subclause_grounding() -> None:
        with DecisionOrchestrator(db_pool=pool) as orch:
            req_pct = MarketingRequest(
                **{
                    **samples["case_01"].__dict__,
                    "question": "CTR rose 40% while every funded market has a 12% cap.",
                }
            )
            b_pct = orch._retrieve_temporal_evidence(req_pct)
            det_pct = build_deterministic_interpretation(b_pct)

            llm_bad = copy.deepcopy(det_pct)
            llm_bad["secondary_constraints"]["per_scope_limit_pct"] = 40.0
            m_bad, aud_bad = orch._verify_and_merge_llm_interpretation(b_pct, det_pct, llm_bad)
            assert m_bad["secondary_constraints"]["per_scope_limit_pct"] is None
            assert any("per_scope_limit_pct" == r["field"] for r in aud_bad["rejected_llm_claims"])

            llm_good = copy.deepcopy(det_pct)
            llm_good["secondary_constraints"]["per_scope_limit_pct"] = 12.0
            m_good, _ = orch._verify_and_merge_llm_interpretation(b_pct, det_pct, llm_good)
            assert m_good["secondary_constraints"]["per_scope_limit_pct"] == 12.0

    # ------------------------------------------------------------------
    # 4: Official output content parity across sample cases & multi-slot/deadline cases
    # ------------------------------------------------------------------
    def test_4_output_content_parity() -> None:
        with DecisionOrchestrator(db_pool=pool) as orch:
            # case_01: ab-test_01 + proposed opening test + video-segment_02 (00:03–00:04)
            r01 = orch.orchestrate_case(samples["case_01"]).to_output_row()
            validate_official_output_row_schema(r01)
            c01 = json.loads(r01["comparisons_json"])
            assert any(c["status"] == "analyzed" and c["comparison_id"] == "ab-test_01" for c in c01)
            assert any(c["status"] == "proposed" for c in c01)
            cr01 = json.loads(r01["creative_recommendations_json"])
            assert any(cr.get("source_id") == "video-segment_02" and "00:03" in str(cr.get("reference")) for cr in cr01)

            # case_34: video-segment_473 (00:04–00:07.8) + proposed
            r34 = orch.orchestrate_case(samples["case_34"]).to_output_row()
            validate_official_output_row_schema(r34)
            c34 = json.loads(r34["comparisons_json"])
            assert any(c["status"] == "proposed" for c in c34)
            cr34 = json.loads(r34["creative_recommendations_json"])
            assert any(cr.get("source_id") == "video-segment_473" and "00:04" in str(cr.get("reference")) for cr in cr34)

            # case_30, case_32, case_33: proposed comparisons & creative recommendations present cleanly
            for scid in ("case_30", "case_32", "case_33"):
                row = orch.orchestrate_case(samples[scid]).to_output_row()
                validate_official_output_row_schema(row)
                assert any(c["status"] == "proposed" for c in json.loads(row["comparisons_json"]))
                assert len(json.loads(row["creative_recommendations_json"])) >= 1

            # Non-test sample cases (case_02..case_29, case_35) keep creative_recommendations_json=[] unless needed
            for cid in [f"case_{i:02d}" for i in range(2, 30)] + ["case_35"]:
                row = orch.orchestrate_case(samples[cid]).to_output_row()
                validate_official_output_row_schema(row)
                assert json.loads(row["creative_recommendations_json"]) == [], (
                    f"{cid} polluted with unexpected creative recs: {row['creative_recommendations_json']}"
                )

            # case_433, case_459, case_88, case_138 comparisons_json include schedule/slot metadata
            r433 = orch.orchestrate_case(scored["case_433"]).to_output_row()
            validate_official_output_row_schema(r433)
            p433 = [c for c in json.loads(r433["comparisons_json"]) if c["status"] == "proposed"][0]
            assert p433["selected_slot"] == "Accelerated"
            assert p433["earliest_result_date"] == "2026-02-25"
            assert p433["fits_capacity"] is True and p433["fits_deadline"] is True

    run_test("2A. Question creative mandates (20+2 cases) & co-occurrence (case_237)", test_2a_question_creative_mandates_and_cooccurrence)
    run_test("2B. Semantic visual negation & uncertainty fail-closed gate", test_2b_semantic_visual_negation_and_uncertainty)
    run_test("2C. Carousel ALL-card verified provenance enforcement", test_2c_carousel_all_card_provenance)
    run_test("2D. Video-frame media-type & video-asset isolation", test_2d_video_frame_requirements)
    run_test("2E. Visual OR alternatives & clean prohibition-only compliance", test_2e_visual_or_and_prohibition_only)
    run_test("2FG. Date rollovers, schedule deadlines (50/88/138/426) & multi-slot (433/459)", test_2fg_deadlines_rollovers_and_multi_slot)
    run_test("3A. Adversarial bundle cross-leg recombination & asymmetric conflict rejection", test_3a_adversarial_bundle_leg_pairing_and_conflict_symmetry)
    run_test("3B. Adversarial swapped outcome values & pre-dollar non-outcome rejection", test_3b_outcome_value_clause_grounding_and_pre_dollar)
    run_test("3C. Adversarial per-scope percentage cross-clause rejection", test_3c_per_scope_percentage_subclause_grounding)
    run_test("4. Official output content parity (case_01/30/32/33/34/433/02-29/35)", test_4_output_content_parity)

    pool.close()
    print(f"\nPhase 4.2 Adversarial Validation Summary: {passed}/{passed + len(failed)} tests passed.")
    if failed:
        for name, err in failed:
            print(f"  FAILURE [{name}]: {err}")
        return 1
    return 0


class EvidenceRetrieverHelper:
    """Thin read-only helper for building CaseEvidenceBundle fixtures inside validate_phase4_2."""

    def __init__(self, pool: ReadOnlyDatabasePool) -> None:
        from code.tools.evidence_retriever import EvidenceRetriever

        self._retriever = EvidenceRetriever(pool)

    def retrieve(self, req: MarketingRequest) -> Any:
        return self._retriever.retrieve_case_evidence(req)


if __name__ == "__main__":
    raise SystemExit(main())
