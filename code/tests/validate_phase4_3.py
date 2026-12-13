"""Stage 2 - Phase 4.3 Targeted Testing-Allowance Parser & Feasibility Validation Suite.

Covers all 14 affected scored cases:
  case_91, case_113, case_121, case_122, case_153, case_182, case_233,
  case_352, case_374, case_414, case_446, case_490, case_592, case_598
and all required adversarial & boundary controls:
  1. Existing per-arm formats & non-confusion of total vs per-arm cost
  2. New "$X of media per arm" / "$X media per arm" / "$X for each arm"
  3. New "one-time $Y setup fee" / "one time $Y setup charge" + existing "setup is $Y"
  4. Explicit "no setup fee" & omitted setup fee (0.0)
  5. Setup fee ONLY with NO per-arm media cost -> unresolved (None), never fabricated
  6. Single-arm ("single-arm", "1 arm") and multi-arm ("3-arm", "three arms", total/3)
  7. Ordinary rollout statements do NOT falsely trigger testing_allowance or proposed_test_request
  8. Missing/ambiguous arm counts ("2- or 3-arm", "multi-arm", conflicting) remain unresolved
  9. Budget insufficiency cases (shortfall math & unallocated_budget_usd preserved)
 10. Combined deadline & capacity limits with "$X of media per arm" + "one-time $Y setup fee"
 11. Deterministic repeatability across back-to-back runs
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from code.config import AppConfig, DATASET_DIR
from code.tests.validate_phase4_1 import validate_official_output_row_schema
from code.tools.db_tools import MarketingRequest, ReadOnlyDatabasePool, load_requests_csv
from code.tools.interpretation_schema import build_deterministic_interpretation
from code.tools.orchestrator import DecisionOrchestrator


AFFECTED_14_CASES: Dict[str, Dict[str, Any]] = {
    "case_91": {
        "allocs": [("ad_58", 83), ("ad_61", 64)],
        "unalloc": 27,
        "target_ad": "ad_58",
        "arm_cost": 24,
        "fee": 0,
        "est": 48,
        "fits": False,
        "surplus": 0,
        "shortfall": 21,
        "rec_element": "primary copy",
        "focus": "workspace prompt",
    },
    "case_113": {
        "allocs": [("ad_58", 45), ("ad_61", 64)],
        "unalloc": 65,
        "target_ad": "ad_58",
        "arm_cost": 24,
        "fee": 0,
        "est": 48,
        "fits": True,
        "surplus": 17,
        "shortfall": 0,
        "rec_element": "primary copy",
        "focus": "workspace prompt",
    },
    "case_121": {
        "allocs": [("ad_92", 52), ("ad_93", 70)],
        "unalloc": 62,
        "target_ad": "ad_92",
        "arm_cost": 27,
        "fee": 6,
        "est": 60,
        "fits": True,
        "surplus": 2,
        "shortfall": 0,
        "rec_element": "primary copy",
        "focus": "size cue earlier",
    },
    "case_414": {
        "allocs": [("ad_92", 73), ("ad_93", 70)],
        "unalloc": 41,
        "target_ad": "ad_92",
        "arm_cost": 27,
        "fee": 6,
        "est": 60,
        "fits": False,
        "surplus": 0,
        "shortfall": 19,
        "rec_element": "primary copy",
        "focus": "size cue earlier",
    },
    "case_122": {
        "allocs": [("ad_102", 68), ("ad_101", 71)],
        "unalloc": 37,
        "target_ad": "ad_102",
        "arm_cost": 27,
        "fee": 0,
        "est": 54,
        "fits": False,
        "surplus": 0,
        "shortfall": 17,
        "rec_element": "visual framing",
        "focus": "larger product crop",
    },
    "case_446": {
        "allocs": [("ad_102", 51), ("ad_101", 71)],
        "unalloc": 54,
        "target_ad": "ad_102",
        "arm_cost": 27,
        "fee": 0,
        "est": 54,
        "fits": True,
        "surplus": 0,
        "shortfall": 0,
        "rec_element": "visual framing",
        "focus": "larger product crop",
    },
    "case_153": {
        "allocs": [("ad_54", 80), ("ad_55", 73)],
        "unalloc": 43,
        "target_ad": "ad_54",
        "arm_cost": 24,
        "fee": 12,
        "est": 60,
        "fits": False,
        "surplus": 0,
        "shortfall": 17,
        "rec_element": "primary copy",
        "focus": "concrete cost-ownership example",
    },
    "case_182": {
        "allocs": [("ad_54", 60), ("ad_55", 73)],
        "unalloc": 63,
        "target_ad": "ad_54",
        "arm_cost": 24,
        "fee": 12,
        "est": 60,
        "fits": True,
        "surplus": 3,
        "shortfall": 0,
        "rec_element": "primary copy",
        "focus": "concrete cost-ownership example",
    },
    "case_233": {
        "allocs": [("ad_28", 96), ("ad_29", 75)],
        "unalloc": 44,
        "target_ad": "ad_28",
        "arm_cost": 32,
        "fee": 0,
        "est": 64,
        "fits": False,
        "surplus": 0,
        "shortfall": 20,
        "rec_element": "primary copy",
        "focus": "qualify them earlier",
    },
    "case_352": {
        "allocs": [("ad_28", 69), ("ad_29", 75)],
        "unalloc": 71,
        "target_ad": "ad_28",
        "arm_cost": 32,
        "fee": 0,
        "est": 64,
        "fits": True,
        "surplus": 7,
        "shortfall": 0,
        "rec_element": "primary copy",
        "focus": "qualify them earlier",
    },
    "case_374": {
        "allocs": [("ad_33", 88), ("ad_34", 82)],
        "unalloc": 37,
        "target_ad": "ad_33",
        "arm_cost": 20,
        "fee": 16,
        "est": 56,
        "fits": False,
        "surplus": 0,
        "shortfall": 19,
        "rec_element": "primary copy",
        "focus": "leading with compatibility",
    },
    "case_598": {
        "allocs": [("ad_33", 60), ("ad_34", 82)],
        "unalloc": 65,
        "target_ad": "ad_33",
        "arm_cost": 20,
        "fee": 16,
        "est": 56,
        "fits": True,
        "surplus": 9,
        "shortfall": 0,
        "rec_element": "primary copy",
        "focus": "leading with compatibility",
    },
    "case_490": {
        "allocs": [("ad_75", 85), ("ad_76", 78)],
        "unalloc": 41,
        "target_ad": "ad_75",
        "arm_cost": 28,
        "fee": 0,
        "est": 56,
        "fits": False,
        "surplus": 0,
        "shortfall": 15,
        "rec_element": "primary copy",
        "focus": "clearer booking cue",
    },
    "case_592": {
        "allocs": [("ad_75", 69), ("ad_76", 78)],
        "unalloc": 57,
        "target_ad": "ad_75",
        "arm_cost": 28,
        "fee": 0,
        "est": 56,
        "fits": True,
        "surplus": 1,
        "shortfall": 0,
        "rec_element": "primary copy",
        "focus": "clearer booking cue",
    },
}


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
    # 1. All 14 affected scored cases: exact allocations, unallocated budget,
    #    testing_allowance_evaluation, comparisons_json & creative_recommendations_json
    # ------------------------------------------------------------------
    def test_1_all_14_affected_cases() -> None:
        with DecisionOrchestrator(db_pool=pool) as orch:
            for cid, exp in sorted(AFFECTED_14_CASES.items()):
                dec = orch.orchestrate_case(scored[cid])
                assert dec.decision_status == "resolved", f"{cid}: status={dec.decision_status}"
                assert dec.unallocated_budget_usd == exp["unalloc"], (
                    f"{cid}: unalloc={dec.unallocated_budget_usd} != {exp['unalloc']}"
                )
                got_allocs = [(a["ad_variant_id"], a["allocation_usd"]) for a in dec.allocations_json]
                assert got_allocs == exp["allocs"], f"{cid}: allocs={got_allocs} != {exp['allocs']}"

                ta = dec.interpretation.get("testing_allowance")
                assert isinstance(ta, dict), f"{cid}: testing_allowance is None"
                assert ta["arm_cost_usd"] == exp["arm_cost"], f"{cid}: arm_cost={ta['arm_cost_usd']}"
                assert ta["num_arms"] == 2, f"{cid}: num_arms={ta['num_arms']}"
                assert ta["one_time_fee_usd"] == exp["fee"], f"{cid}: fee={ta['one_time_fee_usd']}"
                assert ta["unresolved"] is False, f"{cid}: unexpectedly unresolved"

                te = dec.testing_allowance_evaluation
                assert te is not None, f"{cid}: testing_allowance_evaluation is None"
                assert te["estimated_cost_usd"] == exp["est"], f"{cid}: est={te['estimated_cost_usd']}"
                assert te["available_for_test_usd"] == exp["unalloc"], f"{cid}: avail={te['available_for_test_usd']}"
                assert te["fits_budget"] is exp["fits"], f"{cid}: fits={te['fits_budget']}"
                assert te["surplus_usd"] == exp["surplus"], f"{cid}: surplus={te['surplus_usd']}"
                assert te["shortfall_usd"] == exp["shortfall"], f"{cid}: shortfall={te['shortfall_usd']}"
                assert te["feasible"] is exp["fits"], f"{cid}: feasible={te['feasible']}"
                assert te["deducted_from_unallocated_budget"] is False
                assert te["fits_deadline"] is None

                row = dec.to_output_row()
                validate_official_output_row_schema(row)

                comps = json.loads(row["comparisons_json"])
                proposed = [c for c in comps if c["status"] == "proposed"]
                assert len(proposed) == 1, f"{cid}: expected 1 proposed comparison, got {len(proposed)}"
                pc = proposed[0]
                assert pc["comparison_id"] is None
                assert pc["arms"] == [
                    f"Current {exp['target_ad']}",
                    f"{exp['target_ad']} with {exp['focus']}",
                ], f"{cid}: bad arms={pc['arms']}"
                assert pc["estimated_cost_usd"] == exp["est"]
                assert pc["available_for_test_usd"] == exp["unalloc"]
                assert pc["fits_budget"] is exp["fits"]
                assert "fits_deadline" not in pc

                crecs = json.loads(row["creative_recommendations_json"])
                assert len(crecs) == 1, f"{cid}: expected 1 creative rec, got {crecs}"
                cr = crecs[0]
                assert cr["ad_variant_id"] == exp["target_ad"]
                assert cr["element"] == exp["rec_element"]
                assert cr["reference"], f"{cid}: empty reference"
                if exp["rec_element"] == "visual framing":
                    assert str(cr["reference"]).startswith("media/"), f"{cid}: bad media ref={cr['reference']}"
                ref_ids = {r["source_id"] for r in dec.evidence_refs_json}
                assert cr["source_id"] in ref_ids, f"{cid}: {cr['source_id']} not in evidence_refs_json"
                # Ensure no undelivered ad_151..ad_176 was cited
                assert not any(int(cr["ad_variant_id"].split("_")[1]) >= 150 for _ in [0])

    # ------------------------------------------------------------------
    # 2. Regression check on existing supported formats + total vs per-arm distinction
    # ------------------------------------------------------------------
    def test_2_existing_formats_and_total_vs_per_arm() -> None:
        with DecisionOrchestrator(db_pool=pool) as orch:
            d636 = orch.orchestrate_case(samples["case_636"])
            assert d636.testing_allowance_evaluation["estimated_cost_usd"] == 50
            assert d636.testing_allowance_evaluation["fits_budget"] is True
            assert d636.unallocated_budget_usd == 60

            d637 = orch.orchestrate_case(samples["case_637"])
            assert d637.testing_allowance_evaluation["estimated_cost_usd"] == 50
            assert d637.testing_allowance_evaluation["fits_budget"] is False
            assert d637.unallocated_budget_usd == 30

            d88 = orch.orchestrate_case(scored["case_88"])
            assert d88.testing_allowance_evaluation["estimated_cost_usd"] == 50
            assert d88.testing_allowance_evaluation["fits_deadline"] is True

            d138 = orch.orchestrate_case(scored["case_138"])
            assert d138.testing_allowance_evaluation["estimated_cost_usd"] == 46
            assert d138.testing_allowance_evaluation["fits_deadline"] is True

            # Total test cost "$60 total" must split by 2 arms -> $30/arm, NOT $60/arm ($120)!
            base = samples["case_636"]
            req_tot = MarketingRequest(
                **{
                    **base.__dict__,
                    "question": "Assess a separate two-arm test slot with a total cost of $60 and a one-time $10 setup fee.",
                }
            )
            dec_tot = orch.orchestrate_case(req_tot)
            assert dec_tot.testing_allowance_evaluation["arm_cost_usd"] == 30
            assert dec_tot.testing_allowance_evaluation["num_arms"] == 2
            assert dec_tot.testing_allowance_evaluation["one_time_fee_usd"] == 10
            assert dec_tot.testing_allowance_evaluation["estimated_cost_usd"] == 70

    # ------------------------------------------------------------------
    # 3 & 4 & 5. Synthetic phrasing variations, fee parsing & missing media cost
    # ------------------------------------------------------------------
    def test_3_4_5_wording_variants_setup_fees_and_missing_media_cost() -> None:
        base = samples["case_636"]
        with DecisionOrchestrator(db_pool=pool) as orch:
            # 3. "$25 media per arm" + "one time $8 setup charge"
            r_var = MarketingRequest(
                **{
                    **base.__dict__,
                    "question": "Assess a separate test slot using $25 media per arm plus a one time $8 setup charge.",
                }
            )
            d_var = orch.orchestrate_case(r_var)
            te_var = d_var.testing_allowance_evaluation
            assert te_var["arm_cost_usd"] == 25
            assert te_var["one_time_fee_usd"] == 8
            assert te_var["estimated_cost_usd"] == 58
            assert te_var["fits_budget"] is True
            assert te_var["surplus_usd"] == 2

            # 4a. Explicit "no setup fee"
            r_nofee = MarketingRequest(
                **{
                    **base.__dict__,
                    "question": "A useful comparison requires at least $27 of media per arm with no setup fee.",
                }
            )
            d_nofee = orch.orchestrate_case(r_nofee)
            assert d_nofee.testing_allowance_evaluation["one_time_fee_usd"] == 0
            assert d_nofee.testing_allowance_evaluation["estimated_cost_usd"] == 54

            # 4b. "$16 one-time setup fee" prefix variant
            r_prefix = MarketingRequest(
                **{
                    **base.__dict__,
                    "question": "A useful comparison requires $22 of media per arm plus a $16 one-time setup fee.",
                }
            )
            d_prefix = orch.orchestrate_case(r_prefix)
            assert d_prefix.testing_allowance_evaluation["arm_cost_usd"] == 22
            assert d_prefix.testing_allowance_evaluation["one_time_fee_usd"] == 16
            assert d_prefix.testing_allowance_evaluation["estimated_cost_usd"] == 60
            assert d_prefix.testing_allowance_evaluation["fits_budget"] is True

            # 5. Setup fee ONLY with NO per-arm media cost -> MUST stay unresolved, never fabricate $0!
            r_fee_only = MarketingRequest(
                **{
                    **base.__dict__,
                    "question": "Assess a separate test slot after rollout; a one-time $16 setup fee applies.",
                }
            )
            d_fee_only = orch.orchestrate_case(r_fee_only)
            ta_fo = d_fee_only.interpretation["testing_allowance"]
            assert ta_fo is not None and ta_fo["unresolved"] is True
            assert ta_fo["unresolved_reason"] == "missing_per_arm_media_cost"
            te_fo = d_fee_only.testing_allowance_evaluation
            assert te_fo is not None
            assert te_fo["unresolved"] is True
            assert te_fo["estimated_cost_usd"] is None
            assert te_fo["fits_budget"] is None
            assert te_fo["feasible"] is None
            assert any("testing_allowance_unresolved:missing_per_arm_media_cost" in u for u in d_fee_only.unresolved_assumptions)
            row_fo = d_fee_only.to_output_row()
            validate_official_output_row_schema(row_fo)
            comp_fo = [c for c in json.loads(row_fo["comparisons_json"]) if c["status"] == "proposed"][0]
            assert comp_fo["estimated_cost_usd"] is None
            assert comp_fo["fits_budget"] is None

    # ------------------------------------------------------------------
    # 6. Single-arm and multi-arm (3+) request math
    # ------------------------------------------------------------------
    def test_6_single_arm_and_multi_arm_counts() -> None:
        base = samples["case_636"]
        with DecisionOrchestrator(db_pool=pool) as orch:
            # Single-arm: 1 * $35 + $10 = $45 <= $60
            r_one = MarketingRequest(
                **{
                    **base.__dict__,
                    "question": "Assess a single-arm validation slot requiring $35 of media per arm plus a one-time $10 setup fee.",
                }
            )
            d_one = orch.orchestrate_case(r_one)
            te_one = d_one.testing_allowance_evaluation
            assert te_one["num_arms"] == 1
            assert te_one["arm_cost_usd"] == 35
            assert te_one["one_time_fee_usd"] == 10
            assert te_one["estimated_cost_usd"] == 45
            assert te_one["fits_budget"] is True
            row_one = d_one.to_output_row()
            validate_official_output_row_schema(row_one)
            pc_one = [c for c in json.loads(row_one["comparisons_json"]) if c["status"] == "proposed"][0]
            assert len(pc_one["arms"]) == 1

            # 3-arm: 3 * $18 + $6 = $60 <= $60
            r_three = MarketingRequest(
                **{
                    **base.__dict__,
                    "question": "Run a 3-arm creative test requiring $18 of media per arm plus a one-time $6 setup fee.",
                }
            )
            d_three = orch.orchestrate_case(r_three)
            te_three = d_three.testing_allowance_evaluation
            assert te_three["num_arms"] == 3
            assert te_three["estimated_cost_usd"] == 60
            assert te_three["fits_budget"] is True
            assert te_three["surplus_usd"] == 0
            pc_three = [c for c in json.loads(d_three.to_output_row()["comparisons_json"]) if c["status"] == "proposed"][0]
            assert len(pc_three["arms"]) == 3

            # Total cost $60 across three arms -> $20/arm * 3 + $6 = $66 > $60 (fits=False, shortfall=6)
            r_tot3 = MarketingRequest(
                **{
                    **base.__dict__,
                    "question": "Run a three-arm creative test with a total cost of $60 plus a one-time $6 setup fee.",
                }
            )
            d_tot3 = orch.orchestrate_case(r_tot3)
            te_tot3 = d_tot3.testing_allowance_evaluation
            assert te_tot3["num_arms"] == 3
            assert te_tot3["arm_cost_usd"] == 20
            assert te_tot3["estimated_cost_usd"] == 66
            assert te_tot3["fits_budget"] is False
            assert te_tot3["shortfall_usd"] == 6

    # ------------------------------------------------------------------
    # 7. Ordinary rollout statements do NOT falsely trigger testing_allowance
    # ------------------------------------------------------------------
    def test_7_ordinary_rollout_non_triggering() -> None:
        base = samples["case_02"]
        with DecisionOrchestrator(db_pool=pool) as orch:
            for cid in [f"case_{i:02d}" for i in range(2, 30)] + ["case_35"]:
                d = orch.orchestrate_case(samples[cid])
                assert d.interpretation["testing_allowance"] is None, f"{cid} triggered testing_allowance!"
                assert d.interpretation["proposed_test_request"] is None, f"{cid} triggered proposed_test_request!"
                assert d.testing_allowance_evaluation is None
                assert not any(c["status"] == "proposed" for c in d.comparisons_json), f"{cid} proposed comparison!"

            r_rollout = MarketingRequest(
                **{
                    **base.__dict__,
                    "question": (
                        "Fund approved rollout placements subject to the secondary limit. "
                        "A useful benchmark for comparison requires confirming active regional clearance first."
                    ),
                }
            )
            d_rollout = orch.orchestrate_case(r_rollout)
            assert d_rollout.interpretation["testing_allowance"] is None
            assert d_rollout.interpretation["proposed_test_request"] is None
            assert d_rollout.testing_allowance_evaluation is None

    # ------------------------------------------------------------------
    # 8. Missing or ambiguous arm counts stay unresolved (never guess 2!)
    # ------------------------------------------------------------------
    def test_8_ambiguous_and_missing_arm_counts_fail_closed() -> None:
        base = samples["case_636"]
        with DecisionOrchestrator(db_pool=pool) as orch:
            ambiguous_prompts = [
                "Run a 2- or 3-arm creative test requiring $24 of media per arm.",
                "Run a multi-arm test requiring $24 of media per arm plus a one-time $6 setup fee.",
                "Run a test with an unknown arm count requiring $24 of media per arm.",
                "Run a 2-arm or 3-arm split requiring $24 per arm; confirm 3 arms vs 2 arms later.",
                "Assess a separate test with a total cost of $60 across unconfirmed multi-arm variants.",
            ]
            for prompt in ambiguous_prompts:
                r_amb = MarketingRequest(**{**base.__dict__, "question": prompt})
                d_amb = orch.orchestrate_case(r_amb)
                ta = d_amb.interpretation["testing_allowance"]
                assert ta is not None, f"Missing testing_allowance for: {prompt}"
                assert ta["num_arms"] is None, f"Guessed num_arms={ta['num_arms']} on ambiguous prompt: {prompt}"
                assert ta["unresolved"] is True
                te = d_amb.testing_allowance_evaluation
                assert te is not None and te["unresolved"] is True
                assert te["estimated_cost_usd"] is None
                assert te["fits_budget"] is None
                assert te["feasible"] is None
                row = d_amb.to_output_row()
                validate_official_output_row_schema(row)
                pc = [c for c in json.loads(row["comparisons_json"]) if c["status"] == "proposed"][0]
                assert pc["estimated_cost_usd"] is None
                assert pc["fits_budget"] is None

    # ------------------------------------------------------------------
    # 9 & 10. Budget shortfall + Deadline & Capacity with new wording
    # ------------------------------------------------------------------
    def test_9_10_deadline_and_capacity_with_new_wording() -> None:
        base = samples["case_636"]
        with DecisionOrchestrator(db_pool=pool) as orch:
            # Passes budget ($24*2 + $8 = $56 <= $60), capacity (20 avail >= 15 target),
            # and deadline: start 2026-01-25 + ceil(15/8)=2 days + 2 review = 2026-01-29 <= 2026-01-30
            r_ok = MarketingRequest(
                **{
                    **base.__dict__,
                    "as_of": "2026-01-24",
                    "question": (
                        "Assess a separate test slot in Boston using the balance after those rollout allocations. "
                        "A useful comparison requires at least $24 of media per arm plus a one-time $8 setup fee. "
                        "Need 15 conversions per arm; 20 conversions per arm are available, daily cap is 8 per arm, "
                        "test starts January 25, review takes 2 days, and we need results by January 30."
                    ),
                }
            )
            d_ok = orch.orchestrate_case(r_ok)
            te_ok = d_ok.testing_allowance_evaluation
            assert te_ok["estimated_cost_usd"] == 56
            assert te_ok["fits_budget"] is True
            assert te_ok["fits_capacity"] is True
            assert te_ok["earliest_result_date"] == "2026-01-29"
            assert te_ok["result_deadline"] == "2026-01-30"
            assert te_ok["fits_deadline"] is True
            assert te_ok["feasible"] is True
            pc_ok = [c for c in json.loads(d_ok.to_output_row()["comparisons_json"]) if c["status"] == "proposed"][0]
            assert pc_ok["fits_capacity"] is True
            assert pc_ok["fits_deadline"] is True

            # Fails capacity (12 < 15) and deadline (ceil(15/5)=3 + 2 review => 2026-01-30 > 2026-01-29) even though budget fits!
            r_fail = MarketingRequest(
                **{
                    **base.__dict__,
                    "as_of": "2026-01-24",
                    "question": (
                        "Assess a separate test slot in Boston using the balance after those rollout allocations. "
                        "A useful comparison requires at least $24 of media per arm plus a one-time $8 setup fee. "
                        "Need 15 conversions per arm; only 12 conversions per arm are available, daily cap is 5 per arm, "
                        "test starts January 25, review takes 2 days, and we need results by January 29."
                    ),
                }
            )
            d_fail = orch.orchestrate_case(r_fail)
            te_fail = d_fail.testing_allowance_evaluation
            assert te_fail["fits_budget"] is True
            assert te_fail["fits_capacity"] is False
            assert te_fail["earliest_result_date"] == "2026-01-30"
            assert te_fail["result_deadline"] == "2026-01-29"
            assert te_fail["fits_deadline"] is False
            assert te_fail["feasible"] is False

    # ------------------------------------------------------------------
    # 11. Deterministic repeatability across back-to-back runs
    # ------------------------------------------------------------------
    def test_11_repeatability_across_runs() -> None:
        with DecisionOrchestrator(db_pool=pool) as orch:
            for cid in sorted(AFFECTED_14_CASES):
                r1 = orch.orchestrate_case(scored[cid]).to_output_row()
                r2 = orch.orchestrate_case(scored[cid]).to_output_row()
                assert r1 == r2, f"{cid}: non-deterministic output across identical runs!"

    run_test("1. All 14 affected scored cases end-to-end", test_1_all_14_affected_cases)
    run_test("2. Existing supported formats & total vs per-arm distinction", test_2_existing_formats_and_total_vs_per_arm)
    run_test("3-5. Wording variants, setup fees, no-fee & missing media cost", test_3_4_5_wording_variants_setup_fees_and_missing_media_cost)
    run_test("6. Single-arm and multi-arm (3+) request counts & math", test_6_single_arm_and_multi_arm_counts)
    run_test("7. Ordinary rollout statements do not trigger test allowance", test_7_ordinary_rollout_non_triggering)
    run_test("8. Ambiguous / missing arm counts fail closed without guessing", test_8_ambiguous_and_missing_arm_counts_fail_closed)
    run_test("9-10. Budget, capacity & deadline checks with new wording", test_9_10_deadline_and_capacity_with_new_wording)
    run_test("11. Deterministic repeatability across back-to-back runs", test_11_repeatability_across_runs)

    pool.close()
    print(f"\nPhase 4.3 Validation Summary: {passed}/{passed + len(failed)} test groups passed.")
    if failed:
        for name, err in failed:
            print(f"  FAILURE [{name}]: {err}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
