#!/usr/bin/env python3
from __future__ import annotations
import argparse, csv, json, os, sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from code.config import AppConfig
from code.tools.db_tools import load_requests_csv
from code.tools.orchestrator import DecisionOrchestrator
from code.tools.trace_logger import EvidenceTraceLogger

FIELDS = [
    "case_id", "allocations_json", "unallocated_budget_usd",
    "decision_metrics_json", "creative_recommendations_json",
    "comparisons_json", "evidence_refs_json", "rationale",
]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit cannot be negative")

    config = AppConfig.from_env()
    if not config.llm.get_api_key():
        print("ERROR: GEMINI_API_KEY is not configured.")
        return 2

    requests = load_requests_csv(config.csv_paths["scored_requests"])
    if args.limit:
        requests = requests[:args.limit]
        label, output = "scored_run_test", ROOT / "output.test.csv"
    else:
        label, output = "scored_run", ROOT / "output.csv"

    traces = EvidenceTraceLogger(config.traces_dir, run_label=label)
    if traces.output_dir.exists() and any(traces.output_dir.iterdir()):
        print("ERROR: trace directory already contains files:", traces.output_dir)
        return 2

    temp = output.with_name(output.name + ".tmp")
    if temp.exists():
        temp.unlink()

    totals = {"prompt_tokens": 0, "output_tokens": 0, "total_tokens": 0,
              "attempts": 0, "model_calls": 0}
    failures = []
    completed = 0

    with DecisionOrchestrator(config=config) as agent:
        with temp.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()

            for i, request in enumerate(requests, 1):
                try:
                    bundle = agent._retrieve_temporal_evidence(request)
                    metrics = agent._metrics_engine.compute_case_metrics(bundle)
                    traces.record_case_foundation_trace(bundle, metrics)

                    decision = agent.orchestrate_case(
                        request,
                        trace_logger=traces,
                        force_model_interpretation=True,
                        allow_deterministic_fallback=True,
                    )
                    writer.writerow(decision.to_output_row())

                    audit = decision.model_audit
                    usage = audit.get("token_usage") or {}
                    totals["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
                    totals["output_tokens"] += int(usage.get("output_tokens") or 0)
                    totals["total_tokens"] += int(usage.get("total_tokens") or 0)
                    totals["attempts"] += int(audit.get("attempt_count") or 0)
                    totals["model_calls"] += int(bool(audit.get("used_model")))
                    completed += 1

                    if i == 1 or i % 10 == 0 or i == len(requests):
                        print(f"Progress: {i}/{len(requests)}; successful={completed}; "
                              f"model calls={totals['model_calls']}", flush=True)
                except Exception as exc:
                    failures.append((request.case_id, str(exc)))
                    print(f"FAILED {request.case_id}: {type(exc).__name__}: {exc}",
                          file=sys.stderr, flush=True)

            f.flush()
            os.fsync(f.fileno())

    if failures:
        print(f"INCOMPLETE: {completed}/{len(requests)} succeeded; "
              f"{len(failures)} failed. Temporary CSV: {temp}")
        return 1

    os.replace(temp, output)
    print(json.dumps({
        "status": "complete", "cases": completed,
        "output": str(output), "trace_dir": str(traces.output_dir),
        "usage": totals,
        "cost": "Unavailable: model pricing rates are not configured."
    }, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
