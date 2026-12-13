"""Phase 4.4 Targeted Robustness Remediation Validation Suite.

Validates all six Phase 4.3 independent audit findings (Fixes A-F) plus
negative controls and deterministic repeatability:
- Fix A: Total media-cost extraction vs per-arm media cost (no double-multiplication, odd totals, setup fees).
- Fix B: Ambiguous and ranged media/setup cost handling fails closed (`unresolved=True`, None fields).
- Fix C: Unresolved testing feasibility gates executable creative-test recommendations & `resolved` status
  while preserving rollout allocations, analyzed comparisons, confirmed non-compliance fixes, and peer refs.
- Fix D: General grammatical experimental-focus extractor across diverse unseen formulations & negative controls.
- Fix E: Single-market comparison-arm grounding (case_50, 88, 138, 426, 433, 459 & synthetic ungrounded/failed
  targets) never pulls cross-market or failed ads, while preserving multi-market behavior.
- Fix F: Complete multi-sentence creative mandate `original_source_text` preservation (case_638, case_639)
  end-to-end into `CreativeEvidenceGate` under synthetic verified multimodal evidence.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from code.config import DATASET_DIR
from code.tests.validate_phase4_1 import validate_official_output_row_schema
from code.tools.creative_gate import CreativeEvidenceGate
from code.tools.db_tools import MarketingRequest, ReadOnlyDatabasePool, load_requests_csv, parse_media_paths
from code.tools.evidence_retriever import EvidenceRetriever
from code.tools.interpretation_schema import (
    _extract_test_focus,
    build_deterministic_interpretation,
)
from code.tools.orchestrator import DecisionOrchestrator


def _load_cases() -> Tuple[Dict[str, MarketingRequest], Dict[str, MarketingRequest]]:  # type: ignore[name-defined]
    samples = {r.case_id: r for r in load_requests_csv(DATASET_DIR / "sample_marketing_requests.csv")}
    scored = {r.case_id: r for r in load_requests_csv(DATASET_DIR / "marketing_requests.csv")}
    return samples, scored


def main() -> int:
    pool = ReadOnlyDatabasePool()
    samples, scored = _load_cases()

    passed = 0
    failed: List[tuple[str, str]] = []

    def run_test(name: str, fn: Callable[[], None]) -> None:
        nonlocal passed
        try:
            fn()
            print(f"[PASS] {name}")
            passed += 1
        except Exception as exc:
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
            failed.append((name, f"{type(exc).__name__}: {exc}"))

    # ------------------------------------------------------------------
    # Fix A: Total media-cost extraction vs per-arm cost
    # ------------------------------------------------------------------
    def test_fix_a_total_media_cost() -> None:
        base = samples["case_636"]  # unallocated = $60
        with DecisionOrchestrator(db_pool=pool) as orch:
            variants = [
                ("Run a 2-arm creative test with $24 total media cost.", 2, 12.0, 0.0, 24.0, True, 36.0),
                ("A useful comparison requires total media cost of $24.", 2, 12.0, 0.0, 24.0, True, 36.0),
                ("Assess a 2-arm test slot with a total test media budget of $24.", 2, 12.0, 0.0, 24.0, True, 36.0),
                ("Run a 3-arm creative test with $24 total media cost.", 3, 8.0, 0.0, 24.0, True, 36.0),
                ("Assess a 2-arm test with a total test media budget of $25.", 2, 12.5, 0.0, 25.0, True, 35.0),
                (
                    "Run a 3-arm test with $25 total media cost plus a one-time $5 setup fee.",
                    3,
                    8.33,
                    5.0,
                    30.0,
                    True,
                    30.0,
                ),
                ("Run a 2-arm test with $70 total media cost.", 2, 35.0, 0.0, 70.0, False, 0.0),
            ]
            for prompt, exp_arms, exp_arm_cost, exp_fee, exp_total, exp_fits, exp_surplus in variants:
                req = MarketingRequest(**{**base.__dict__, "question": prompt})
                d = orch.orchestrate_case(req)
                te = d.testing_allowance_evaluation
                assert te is not None, f"Missing testing_allowance_evaluation for: {prompt}"
                assert te["unresolved"] is False, f"Unexpected unresolved for: {prompt} -> {te}"
                assert te["num_arms"] == exp_arms, f"arms mismatch for {prompt}: {te}"
                assert abs(float(te["arm_cost_usd"]) - exp_arm_cost) <= 1e-2, f"arm_cost mismatch for {prompt}: {te}"
                assert float(te["one_time_fee_usd"]) == exp_fee, f"fee mismatch for {prompt}: {te}"
                assert float(te["estimated_cost_usd"]) == exp_total, f"NEVER double-multiply total cost! {prompt}: {te}"
                assert te["fits_budget"] is exp_fits, f"fits mismatch for {prompt}: {te}"
                assert float(te["surplus_usd"]) == exp_surplus
                assert float(d.unallocated_budget_usd) == 60.0
                row = d.to_output_row()
                validate_official_output_row_schema(row)

            # Total media cost without arm count / comparison wording still extracts total_test_cost_usd & fails closed on missing arm count
            r_no_arms = MarketingRequest(**{**base.__dict__, "question": "Assess a separate test slot with total media cost of $24."})
            d_na = orch.orchestrate_case(r_no_arms)
            assert d_na.interpretation["testing_allowance"]["total_test_cost_usd"] == 24.0
            assert d_na.testing_allowance_evaluation["unresolved"] is True
            assert d_na.testing_allowance_evaluation["unresolved_reason"] == "missing_arm_count"

    # ------------------------------------------------------------------
    # Fix B: Ambiguous and ranged media/setup costs fail closed
    # ------------------------------------------------------------------
    def test_fix_b_ambiguous_and_ranged_costs() -> None:
        base = samples["case_636"]  # unallocated = $60
        with DecisionOrchestrator(db_pool=pool) as orch:
            ambiguous_prompts = [
                "A useful comparison requires $24 of media per arm or $30 of media per arm.",
                "Assess a separate test slot requiring between $20 and $30 of media per arm.",
                "Assess a separate test slot requiring $20–$30 per arm.",
                "Run a 2-arm creative test requiring $20-$30 per arm.",
                "Run a 2-arm creative test requiring $20 to $30 per arm.",
                "Per finance note, test requires $24 per arm; per growth note, test requires $30 per arm.",
                "Run a 2-arm test costing $24 of media per arm with a total test media budget of $70.",
                "Assess a separate test slot requiring $24 per arm plus a one-time $8 setup fee; another note says $12 setup fee.",
                "Assess a separate test slot requiring $24 per arm plus a one-time $8 setup fee with no setup fee.",
            ]
            for prompt in ambiguous_prompts:
                req = MarketingRequest(**{**base.__dict__, "question": prompt})
                d = orch.orchestrate_case(req)
                ta = d.interpretation["testing_allowance"]
                assert ta is not None and ta["unresolved"] is True, f"Expected unresolved ta for: {prompt}"
                te = d.testing_allowance_evaluation
                assert te is not None, f"Expected te for: {prompt}"
                assert te["unresolved"] is True, f"Expected unresolved te for: {prompt}"
                assert te["estimated_cost_usd"] is None, f"Must not guess estimated_cost_usd for: {prompt}"
                assert te["fits_budget"] is None, f"Must not guess fits_budget for: {prompt}"
                assert te["feasible"] is None, f"Must not guess feasible for: {prompt}"
                assert d.decision_status != "resolved", f"Must not mark resolved for: {prompt}"
                row = d.to_output_row()
                validate_official_output_row_schema(row)
                pc = [c for c in json.loads(row["comparisons_json"]) if c["status"] == "proposed"][0]
                assert pc["estimated_cost_usd"] is None
                assert pc["fits_budget"] is None
                assert pc["feasible"] is None

            # Negative controls: clean valid single costs (and repeated identical value / consistent total)
            clean_prompts = [
                ("Run a 2-arm test requiring $24 of media per arm.", 48.0),
                ("Budget note: $18 of media per arm. Confirmed again: $18 per arm.", 36.0),
                ("Run a 2-arm test requiring $24 of media per arm with $48 total media cost.", 48.0),
            ]
            for prompt, exp_cost in clean_prompts:
                req = MarketingRequest(**{**base.__dict__, "question": prompt})
                d = orch.orchestrate_case(req)
                te = d.testing_allowance_evaluation
                assert te is not None and te["unresolved"] is False, f"False conflict on clean prompt: {prompt} -> {te}"
                assert float(te["estimated_cost_usd"]) == exp_cost
                assert te["fits_budget"] is True
                assert d.decision_status == "resolved"

    # ------------------------------------------------------------------
    # Fix C: Unresolved testing feasibility gates executable recommendations
    # ------------------------------------------------------------------
    def test_fix_c_unresolved_gates_recommendations() -> None:
        base_636 = samples["case_636"]  # unallocated = $60, rollout allocation exists
        base_01 = samples["case_01"]    # analyzed comparison + video timestamp test
        base_33 = samples["case_33"]    # wants_peer_reference

        with DecisionOrchestrator(db_pool=pool) as orch:
            # C1: Unresolved media cost on case with test focus -> NO executable test rec, NOT resolved
            req_amb_focus = MarketingRequest(
                **{
                    **base_636.__dict__,
                    "question": (
                        base_636.question
                        + " Propose a 2-arm test focused on verification-message clarity requiring $20–$30 per arm."
                    ),
                }
            )
            d1 = orch.orchestrate_case(req_amb_focus)
            assert d1.testing_allowance_evaluation is not None
            assert d1.testing_allowance_evaluation["unresolved"] is True
            assert d1.decision_status in ("unresolved_testing_feasibility", "unresolved_multiple_blockers")
            assert any("testing_allowance_unresolved:" in u for u in d1.unresolved_assumptions)
            assert d1.creative_recommendations_json == [], (
                f"Expected no executable creative test recs when unresolved, got: {d1.creative_recommendations_json}"
            )
            assert len(d1.allocations_json) >= 1 and float(d1.unallocated_budget_usd) == 60.0
            assert "unresolved" in d1.rationale.lower() and "feasible=None" in d1.rationale
            assert "hold test execution" in d1.comparisons_json[-1]["decision_rule"].lower()

            # C2: Analyzed comparison preserved while video-segment executable test rec suppressed (case_01 + fee only)
            req_01_unres = MarketingRequest(
                **{
                    **base_01.__dict__,
                    "question": base_01.question + " Assess a separate test slot; only a one-time $10 setup fee is confirmed.",
                }
            )
            d2 = orch.orchestrate_case(req_01_unres)
            assert d2.testing_allowance_evaluation["unresolved"] is True
            assert d2.decision_status in ("unresolved_testing_feasibility", "unresolved_multiple_blockers")
            assert any(c["status"] == "analyzed" for c in d2.comparisons_json), "Historical analyzed comparison lost!"
            assert not any(
                rc.get("element") == "opening shot" for rc in d2.creative_recommendations_json
            ), f"Executable opening-shot test rec leaked despite unresolved feasibility: {d2.creative_recommendations_json}"
            assert len(d2.allocations_json) >= 1 and float(d2.unallocated_budget_usd) == 15.0

            # C3: Peer creative_reference preserved while executable copy test rec suppressed (case_33 + range cost)
            req_33_unres = MarketingRequest(
                **{
                    **base_33.__dict__,
                    "question": base_33.question + " The 2-arm test costs between $20 and $30 per arm.",
                }
            )
            d3 = orch.orchestrate_case(req_33_unres)
            assert d3.decision_status in ("unresolved_testing_feasibility", "unresolved_multiple_blockers")
            rec_elems = {rc["element"] for rc in d3.creative_recommendations_json}
            assert "creative_reference" in rec_elems, "Peer creative_reference was wrongly suppressed!"
            assert "primary copy" not in rec_elems, "Executable primary copy test rec leaked!"

            # C4: Confirmed non-compliance fix preserved while executable test rec suppressed + multiple blockers
            base_570 = scored["case_570"]  # has non_compliant_confirmed creative gate items
            req_570_unres = MarketingRequest(
                **{
                    **base_570.__dict__,
                    "question": base_570.question + " Propose a 2-arm test focused on clearer savings CTA costing $20–$30 per arm.",
                }
            )
            d4 = orch.orchestrate_case(req_570_unres)
            assert d4.decision_status in ("unresolved_testing_feasibility", "unresolved_multiple_blockers")
            assert d4.decision_status != "resolved"
            assert any(
                ev["verdict"] == "non_compliant_confirmed" for ev in d4.creative_gate_audit.get("evaluations", [])
            )
            compliance_recs = [
                rc for rc in d4.creative_recommendations_json if str(rc.get("source_id", "")).startswith("ad-limit")
            ]
            test_recs = [
                rc for rc in d4.creative_recommendations_json if not str(rc.get("source_id", "")).startswith("ad-limit")
            ]
            assert len(compliance_recs) >= 1, "Confirmed compliance fix was wrongly suppressed!"
            assert test_recs == [], f"Executable test rec leaked under unresolved feasibility: {test_recs}"

    # ------------------------------------------------------------------
    # Fix D: General experimental-focus extraction & negative controls
    # ------------------------------------------------------------------
    def test_fix_d_general_focus_extraction() -> None:
        positive_cases = [
            (
                "Propose a 2-arm test to evaluate whether showing upfront shipping fees earlier reduces cart dropoff.",
                "showing upfront shipping fees earlier",
                "primary copy",
            ),
            (
                "Recommend an A/B design comparing free-shipping badge vs standard hero image in the opening frame.",
                "free-shipping badge vs standard hero image in the opening frame",
                "visual framing",
            ),
            (
                "Run a 2-arm creative test focused on clearer warranty coverage language in the primary text.",
                "clearer warranty coverage language in the primary text",
                "primary copy",
            ),
            (
                "Design a controlled comparison that highlights same-day installation guarantees in the CTA button.",
                "same-day installation guarantees in the CTA button",
                "cta",
            ),
            (
                "Propose a 2-arm test to measure if tightening the headline around SOC2 readiness lifts qualified demos.",
                "tightening the headline around SOC2 readiness",
                "primary copy",
            ),
            (
                "Sketch a 2-arm test evaluating lifestyle kitchen shot vs clean studio cutout.",
                "lifestyle kitchen shot vs clean studio cutout",
                "visual framing",
            ),
            (
                "Run a test putting verified clinician quotes at the top of the card.",
                "putting verified clinician quotes at the top of the card",
                "primary copy",
            ),
            (
                "Assess a separate test slot in Boston for adding a 30-day money-back guarantee line.",
                "adding a 30-day money-back guarantee line",
                "primary copy",
            ),
            (
                "Can Acme test surfacing transparent pricing tiers before the signup prompt?",
                "surfacing transparent pricing tiers before the signup prompt",
                "primary copy",
            ),
            (
                "Wants to try leading with customer case-study numbers instead of generic claims.",
                "leading with customer case-study numbers instead of generic claims",
                "primary copy",
            ),
            (
                "A/B test evaluating tighter product close-up photography against wide lifestyle framing.",
                "tighter product close-up photography against wide lifestyle framing",
                "visual framing",
            ),
        ]
        for prompt, expected_sub, expected_elem in positive_cases:
            res = _extract_test_focus(prompt)
            assert res is not None, f"Failed to extract focus for: {prompt}"
            phrase, elem = res
            assert expected_sub.lower() in phrase.lower(), f"Expected '{expected_sub}' in '{phrase}'"
            assert elem == expected_elem, f"Expected element='{expected_elem}', got '{elem}' for '{phrase}'"
            # Casing preservation check on SOC2 / CTA
            if "SOC2" in expected_sub:
                assert "SOC2" in phrase
            if "CTA" in expected_sub:
                assert "CTA" in phrase

        # Existing scored/sample test cases including case_433
        assert "first line aimed at platform engineering leads" in (
            _extract_test_focus(scored["case_433"].question) or ("", "")
        )[0].lower()

        # Negative controls: prompts with NO experimental focus -> None
        negative_prompts = [
            "Fund eligible placements to minimize cost per outcome while respecting the secondary limit.",
            "Assess a separate test slot using the remaining budget after rollout. Budget note only, $20 of media per arm.",
            "Report whether the unallocated balance can cover a 2-arm test costing $24 per arm with a $6 setup fee.",
            "Check whether current balance supports both arms at $25 per arm before the stated review date.",
            "Allocate the campaign budget across confirmed scopes and leave the balance unallocated.",
        ]
        for nprompt in negative_prompts:
            assert _extract_test_focus(nprompt) is None, f"False focus extracted on negative control: {nprompt}"

    # ------------------------------------------------------------------
    # Fix E: Single-market comparison-arm grounding & multi-market control
    # ------------------------------------------------------------------
    def test_fix_e_single_market_arm_grounding() -> None:
        with DecisionOrchestrator(db_pool=pool) as orch:
            # Real cross-market leak targets fixed
            for cid, expected_ad, forbidden_ad, expected_reg in [
                ("case_50", "ad_01", "ad_05", "New York City"),
                ("case_88", "ad_01", "ad_05", "New York City"),
                ("case_138", "ad_21", "ad_23", "Greater London"),
                ("case_426", "ad_21", "ad_23", "Greater London"),
                ("case_433", "ad_24", "arm_1", "United States"),
                ("case_459", "ad_24", "arm_1", "United States"),
            ]:
                d = orch.orchestrate_case(scored[cid])
                pc = [c for c in d.comparisons_json if c["status"] == "proposed"][0]
                arms_joined = " ".join(str(x) for x in pc["arms"])
                assert expected_ad in arms_joined, f"{cid}: expected {expected_ad} in arms {pc['arms']}"
                assert forbidden_ad not in arms_joined, f"{cid}: cross-market/generic {forbidden_ad} leaked into {pc['arms']}!"
                assert any(expected_reg in str(h) for h in pc["held_fixed"]), f"{cid}: missing {expected_reg} in held_fixed"
                for rc in d.creative_recommendations_json:
                    assert rc["ad_variant_id"] != forbidden_ad, f"{cid}: forbidden {forbidden_ad} in recs!"

            # Synthetic 1: Single-market target with only 1 compliant ad in NYC and NO focus phrase -> arms == []
            base_88 = scored["case_88"]
            req_nofocus_nyc = MarketingRequest(
                **{
                    **base_88.__dict__,
                    "question": (
                        "Allocate rollout budget first. Assess a separate test slot in New York City using the balance "
                        "after those rollout allocations. A useful 2-arm comparison requires $25 of media per arm."
                    ),
                }
            )
            d_nf = orch.orchestrate_case(req_nofocus_nyc)
            pc_nf = [c for c in d_nf.comparisons_json if c["status"] == "proposed"][0]
            assert pc_nf["arms"] == [], f"Pulled cross-market ad instead of empty arms: {pc_nf['arms']}"

            # Synthetic 2: Single-market target pointing to unknown or ineligible region -> arms == [] & no cross-market rec
            base_636 = samples["case_636"]
            req_unk_reg = MarketingRequest(
                **{
                    **base_636.__dict__,
                    "question": (
                        "Assess a separate test slot in Timbuktu for highlighting faster onboarding using $20 of media per arm."
                    ),
                }
            )
            d_unk = orch.orchestrate_case(req_unk_reg)
            pc_unk = [c for c in d_unk.comparisons_json if c["status"] == "proposed"][0]
            assert pc_unk["arms"] == [], f"Unknown target region pulled cross-market ad: {pc_unk['arms']}"
            assert d_unk.creative_recommendations_json == [], (
                f"Wrong-market rec emitted for unknown region: {d_unk.creative_recommendations_json}"
            )
            assert any("Timbuktu" in u for u in d_unk.unresolved_assumptions)

            # Synthetic 3: Ineligible scope specifically targeted (using a multi-scope case if present)
            ret = EvidenceRetriever(pool)
            inelig_case = None
            for r in list(scored.values())[:120]:
                b = ret.retrieve_case_evidence(r)
                elig_s = [s for s in b.scopes if s.get("eligible") == 1]
                inelig_s = [s for s in b.scopes if s.get("eligible") != 1 and s.get("region")]
                if elig_s and inelig_s:
                    inelig_case = (r, inelig_s[0]["region"])
                    break
            assert inelig_case is not None, "Expected a fixture case with both eligible and ineligible scopes"
            r_in, inelig_region = inelig_case
            req_inelig = MarketingRequest(
                **{
                    **r_in.__dict__,
                    "question": (
                        f"Assess a separate test slot in {inelig_region} for clearer offer headline using $15 of media per arm."
                    ),
                }
            )
            d_in = orch.orchestrate_case(req_inelig)
            pc_in = [c for c in d_in.comparisons_json if c["status"] == "proposed"][0]
            assert pc_in["arms"] == [], f"Ineligible scope {inelig_region} pulled cross-market ads: {pc_in['arms']}"

            # Synthetic 4: Single-market target whose eligible scope only has failed/pending ads (case_13 Northeast) -> arms == []
            req_failed_scope = MarketingRequest(
                **{
                    **samples["case_13"].__dict__,
                    "question": (
                        "Assess a separate test slot in Northeast for highlighting clearer booking terms using $15 of media per arm."
                    ),
                }
            )
            d_fs = orch.orchestrate_case(req_failed_scope)
            pc_fs = [c for c in d_fs.comparisons_json if c["status"] == "proposed"][0]
            assert pc_fs["arms"] == [], f"Failed-secondary scope leaked uncompliant/cross-market ad: {pc_fs['arms']}"
            assert d_fs.creative_recommendations_json == [], (
                f"Failed-secondary scope emitted ad rec: {d_fs.creative_recommendations_json}"
            )

            # Multi-market control: NO single target market specified -> keeps multi-market ad grounding
            req_multi = MarketingRequest(
                **{
                    **samples["case_02"].__dict__,
                    "question": (
                        "Allocate rollout budget across markets. Propose a 2-arm test with $25 of media per arm."
                    ),
                }
            )
            d_mm = orch.orchestrate_case(req_multi)
            pc_mm = [c for c in d_mm.comparisons_json if c["status"] == "proposed"][0]
            assert len(pc_mm["arms"]) == 2 and all(a.startswith("ad_") for a in pc_mm["arms"]), (
                f"Multi-market control lost grounded ads: {pc_mm['arms']}"
            )

    # ------------------------------------------------------------------
    # Fix F: Complete original source passages on creative mandates (case_638, 639)
    # ------------------------------------------------------------------
    def test_fix_f_complete_creative_mandates() -> None:
        ret = EvidenceRetriever(pool)
        # case_638: address + Panchvati copy + signed top 76% crop + no other asset changes
        b638 = ret.retrieve_case_evidence(scored["case_638"])
        itp638 = build_deterministic_interpretation(b638)
        creqs638 = itp638["creative_and_placement_restrictions"]
        assert creqs638, "Missing creative_and_placement_restrictions on case_638"
        for cr in creqs638:
            src = cr["original_source_text"]
            assert "Check the address visible in the asset" in src
            assert "shows the correct location or displays no other store address" in src
            assert "display only the top 76% of the image" in src
            assert "No other asset changes are approved" in src
            assert cr["requires_visual_vision"] is True and cr["requires_ocr"] is True

        # case_639: address + Panchvati copy + full storefront image locked + no alternate crop
        b639 = ret.retrieve_case_evidence(scored["case_639"])
        itp639 = build_deterministic_interpretation(b639)
        creqs639 = itp639["creative_and_placement_restrictions"]
        assert creqs639, "Missing creative_and_placement_restrictions on case_639"
        for cr in creqs639:
            src = cr["original_source_text"]
            assert "Check the address visible in the asset" in src
            assert "shows the correct location or displays no other store address" in src
            assert "storefront image must run in full" in src
            assert "No alternate artwork, crop, or text-only version is approved" in src
            assert cr["requires_visual_vision"] is True and cr["requires_ocr"] is True

        # Verify CreativeEvidenceGate receives full OR alternatives from original_source_text!
        target_creq = creqs639[0]
        target_ad_id = target_creq["ad_id"]
        ad_meta = b639.ads_by_id[target_ad_id]
        rel_path = parse_media_paths(ad_meta.get("media_path"))[0]
        asset_id = str(ad_meta.get("asset_id") or f"asset_{target_ad_id}")
        asset_hash = f"hash_{target_ad_id}_639"

        def _write_syn_dir(
            root: Path,
            *,
            visible_objects: List[str],
            visual_elements: List[str],
            ocr_blocks: List[Dict[str, Any]],
        ) -> Path:
            (root / "assets").mkdir(parents=True, exist_ok=True)
            (root / "index.json").write_text(
                json.dumps({"inspection_mode": "gemini_multimodal_v1", "path_to_hash": {rel_path: asset_hash}}),
                encoding="utf-8",
            )
            (root / "ad_relationships.json").write_text(
                json.dumps(
                    [
                        {
                            "ad_id": target_ad_id,
                            "media_count": 1,
                            "is_carousel": False,
                            "assets": [
                                {
                                    "order_index": 0,
                                    "relative_path": rel_path,
                                    "content_hash": asset_hash,
                                    "asset_id": asset_id,
                                    "media_type": "image",
                                }
                            ],
                        }
                    ]
                ),
                encoding="utf-8",
            )
            doc = {
                "asset_metadata": {
                    "asset_id": asset_id,
                    "content_hash": asset_hash,
                    "source_asset_path": rel_path,
                    "media_type": "image",
                    "inspection_mode": "gemini_multimodal_v1",
                    "status": "success",
                },
                "visual_facts": {
                    "visible_objects": {
                        "value": visible_objects,
                        "inspection_method": "gemini_multimodal_v1",
                    }
                },
                "interpretations": {},
                "ocr_evidence": {
                    "status": "observed",
                    "text_blocks": ocr_blocks,
                    "inspection_method": "gemini_multimodal_v1",
                },
                "brand_product_evidence": {
                    "status": "observed",
                    "logos_detected": [],
                    "products_detected": [],
                    "visual_elements_detected": visual_elements,
                    "inspection_method": "gemini_multimodal_v1",
                },
                "unresolved_observations": [],
            }
            (root / "assets" / f"{asset_hash}.json").write_text(json.dumps(doc), encoding="utf-8")
            return root

        # Synthetic verified record showing wrong/other store address -> MUST fail closed
        with tempfile.TemporaryDirectory() as td_fail:
            idx_fail = _write_syn_dir(
                Path(td_fail),
                visible_objects=["no correct location", "wrong store address"],
                visual_elements=["no correct location", "wrong store address"],
                ocr_blocks=[{"text": "Visit Koregaon Park Pune store address", "confidence": 0.95, "legibility": "clear"}],
            )
            res_fail = CreativeEvidenceGate(index_dir=idx_fail).evaluate_case_creative_gates(b639, [target_creq])
            assert res_fail["evaluations"][0]["verdict"] == "non_compliant_confirmed", res_fail

        # Synthetic verified record showing correct location & clear OCR -> MUST pass!
        with tempfile.TemporaryDirectory() as td_ok:
            idx_ok = _write_syn_dir(
                Path(td_ok),
                visible_objects=["correct location", "Panchvati parlour storefront"],
                visual_elements=["correct location", "Panchvati parlour storefront"],
                ocr_blocks=[{"text": "Panchvati, Nashik Amul Scooping Parlour", "confidence": 0.95, "legibility": "clear"}],
            )
            res_pass = CreativeEvidenceGate(index_dir=idx_ok).evaluate_case_creative_gates(b639, [target_creq])
            assert res_pass["evaluations"][0]["verdict"] == "compliant_verified", res_pass

    # ------------------------------------------------------------------
    # Fix G: Negative rollout controls & repeatability
    # ------------------------------------------------------------------
    def test_negative_rollout_controls_and_determinism() -> None:
        with DecisionOrchestrator(db_pool=pool) as orch:
            for cid in [f"case_{i:02d}" for i in range(2, 30)] + ["case_35"]:
                d = orch.orchestrate_case(samples[cid])
                assert d.interpretation["testing_allowance"] is None
                assert d.interpretation["proposed_test_request"] is None
                assert not any(c["status"] == "proposed" for c in d.comparisons_json)

            for cid in ["case_50", "case_88", "case_138", "case_426", "case_433", "case_459", "case_638", "case_639"]:
                r1 = orch.orchestrate_case(scored[cid]).to_output_row()
                r2 = orch.orchestrate_case(scored[cid]).to_output_row()
                assert r1 == r2, f"{cid}: non-deterministic output across back-to-back runs!"

    run_test("Fix A: Total media-cost extraction vs per-arm cost", test_fix_a_total_media_cost)
    run_test("Fix B: Ambiguous and ranged media/setup costs fail closed", test_fix_b_ambiguous_and_ranged_costs)
    run_test("Fix C: Unresolved testing feasibility gates executable recommendations", test_fix_c_unresolved_gates_recommendations)
    run_test("Fix D: General experimental-focus extraction & negative controls", test_fix_d_general_focus_extraction)
    run_test("Fix E: Single-market comparison-arm grounding & multi-market control", test_fix_e_single_market_arm_grounding)
    run_test("Fix F: Complete creative mandate passages end-to-end (case_638, 639)", test_fix_f_complete_creative_mandates)
    run_test("Fix G: Negative rollout controls & deterministic repeatability", test_negative_rollout_controls_and_determinism)

    pool.close()
    print(f"\nPhase 4.4 Validation Summary: {passed}/{passed + len(failed)} test groups passed.")
    if failed:
        for name, err in failed:
            print(f"  FAILURE [{name}]: {err}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
