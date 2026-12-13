"""Phase 4.5 Focus Extraction Precision & Audit-Trail Validation Suite.

Validates:
1. The 7 specific required examples:
   - "Run a 2-arm Boston test costing $20 per arm." -> None
   - "Assess a separate test in California with $25 per arm." -> None
   - "Run a London experiment with two arms." -> None
   - "Test a new CTA in Boston with $20 per arm." -> cta
   - "Compare a larger product crop in California." -> visual framing
   - "Test whether a shorter headline improves conversion." -> primary copy
   - "Run a two-arm test in Mumbai comparing two CTA variants." -> cta
2. At least 20 unseen positive and negative adversarial prompts.
3. Geographic names in different grammatical positions, arm counts, and cost phrases.
4. Negative controls without experimental focus.
5. Regression tests for existing focus-extraction behavior (case_50, case_88, case_122, case_433, etc.).
6. 37/37 sample allocation and budget parity.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from code.config import DATASET_DIR
from code.tools.db_tools import MarketingRequest, ReadOnlyDatabasePool, load_requests_csv
from code.tools.evidence_retriever import EvidenceRetriever
from code.tools.interpretation_schema import _extract_test_focus
from code.tools.orchestrator import DecisionOrchestrator


def main() -> int:
    pool = ReadOnlyDatabasePool()
    samples = {r.case_id: r for r in load_requests_csv(DATASET_DIR / "sample_marketing_requests.csv")}
    scored = {r.case_id: r for r in load_requests_csv(DATASET_DIR / "marketing_requests.csv")}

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

    # 1. Seven required examples
    def test_seven_required_examples() -> None:
        reqs = [
            ("Run a 2-arm Boston test costing $20 per arm.", None),
            ("Assess a separate test in California with $25 per arm.", None),
            ("Run a London experiment with two arms.", None),
            ("Test a new CTA in Boston with $20 per arm.", "cta"),
            ("Compare a larger product crop in California.", "visual framing"),
            ("Test whether a shorter headline improves conversion.", "primary copy"),
            ("Run a two-arm test in Mumbai comparing two CTA variants.", "cta"),
        ]
        for prompt, expected_elem in reqs:
            res = _extract_test_focus(prompt)
            if expected_elem is None:
                assert res is None, f"Expected None for {prompt!r}, got {res}"
            else:
                assert res is not None, f"Expected focus for {prompt!r}, got None"
                assert res[1] == expected_elem, f"Expected element {expected_elem!r} for {prompt!r}, got {res}"

    # 2. 20+ unseen positive and negative adversarial examples
    def test_unseen_adversarial_examples() -> None:
        adversarial_tests = [
            # Positives
            ("Propose an A/B test comparing free-shipping badge in the opening frame.", "visual framing"),
            ("Run a 2-arm experiment testing a bolder 'Buy Now' button.", "cta"),
            ("Test if placing customer reviews at the top of the copy lifts orders.", "primary copy"),
            ("Design a controlled test evaluating lifestyle kitchen photo vs studio cutout.", "visual framing"),
            ("Check whether adding 30-day money-back guarantee text increases conversion.", "primary copy"),
            ("Compare a larger hero product zoom in Seattle.", "visual framing"),
            ("Run a test highlighting 24/7 customer support in the primary copy.", "primary copy"),
            ("Test swapping the green CTA button for an orange one in London.", "cta"),
            ("Evaluate whether shortening the headline text improves click-through rate.", "primary copy"),
            ("Run a two-arm test in Boston comparing two distinct opening video cuts.", "visual framing"),
            # Negatives (Locations, arm counts, budgets, rollout statements)
            ("Run a 2-arm Boston test costing $20 per arm with no setup fee.", None),
            ("Assess a separate test slot in Seattle requiring $25 per arm by March 1.", None),
            ("Run a London experiment with two arms and a total test media budget of $50.", None),
            ("Evaluate whether rollout budget in Chicago supports a 2-arm test.", None),
            ("Check if current balance in California can cover $30 per arm.", None),
            ("Allocate rollout budget across confirmed Boston and Seattle markets.", None),
            ("Report whether unallocated budget supports a 3-arm test in New York.", None),
            ("Design a 2-arm test in Mumbai to check capacity limits.", None),
            ("Run a 3-arm UK creative test with a one-time $10 setup fee.", None),
            ("Assess a separate test slot in US Eastern using remaining rollout funds.", None),
            ("Propose a rollout allocation for New York City and leave balance unallocated.", None),
        ]
        for prompt, expected_elem in adversarial_tests:
            res = _extract_test_focus(prompt)
            if expected_elem is None:
                assert res is None, f"Expected None (negative control) for {prompt!r}, got {res}"
            else:
                assert res is not None, f"Expected focus for {prompt!r}, got None"
                assert res[1] == expected_elem, f"Expected element {expected_elem!r} for {prompt!r}, got {res}"

    # 3. Regression tests for existing dataset focus extraction
    def test_dataset_regression_focus() -> None:
        assert _extract_test_focus(scored["case_50"].question) is not None
        assert _extract_test_focus(scored["case_88"].question) is not None
        assert _extract_test_focus(scored["case_122"].question) is not None
        assert _extract_test_focus(scored["case_433"].question) is not None

    # 4. 37-sample parity and budget reconciliation
    def test_sample_parity_and_budget() -> None:
        with DecisionOrchestrator(db_pool=pool) as orch:
            for case_id, req in list(samples.items()):
                d = orch.orchestrate_case(req)
                assert d.decision_status in ("resolved", "unresolved_creative_evidence", "unresolved_testing_feasibility")
                alloc_sum = sum(float(a["allocation_usd"]) for a in d.allocations_json)
                assert abs((alloc_sum + float(d.unallocated_budget_usd)) - float(req.budget_usd)) <= 1e-2

    run_test("Seven required focus-extraction examples", test_seven_required_examples)
    run_test("20+ unseen positive and negative adversarial examples", test_unseen_adversarial_examples)
    run_test("Dataset regression focus tests", test_dataset_regression_focus)
    run_test("37-sample parity and budget reconciliation", test_sample_parity_and_budget)

    pool.close()
    print(f"\nPhase 4.5 Validation Summary: {passed}/{passed + len(failed)} test groups passed.")
    if failed:
        for name, err in failed:
            print(f"  FAILURE [{name}]: {err}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
