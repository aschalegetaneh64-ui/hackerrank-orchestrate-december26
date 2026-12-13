"""Structured JSONL trace logger for evidence retrieval, temporal auditing, and metrics.

Writes one JSONL file per case_id so the evaluator can verify evidence retrieval,
temporal cutoff enforcement, resolved caps, A/B arm summaries, and downstream agent steps.
Supports safe case_id filename sanitization, lazy directory creation, and append-only
event logging for later stages without overwriting Phase 1 events. Never logs secrets.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from code.config import TRACES_DIR
from code.tools.evidence_retriever import CaseEvidenceBundle
from code.tools.metrics_engine import ComputedCaseMetrics


_SAFE_CASE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sanitize_case_id(case_id: str) -> str:
    """Validate and return a safe filename stem for case_id, rejecting traversal/control chars."""
    if not isinstance(case_id, str):
        raise ValueError(f"case_id must be a string, got {type(case_id).__name__}")
    cleaned = case_id.strip()
    if (
        not cleaned
        or cleaned in (".", "..")
        or ".." in cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or "\x00" in cleaned
        or not _SAFE_CASE_ID_RE.match(cleaned)
    ):
        raise ValueError(f"Unsafe or invalid case_id for trace filename: {case_id!r}")
    return cleaned


def _serialize_limit_record(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "limit_id": row["limit_id"],
        "scope_id": row["scope_id"],
        "ad_id": row["ad_id"],
        "max_spend_usd": row.get("max_spend_usd"),
        "remaining_capacity": row.get("remaining_capacity"),
        "effective_on": row["effective_on"],
        "reported_on": row["reported_on"],
        "reason": row.get("reason"),
    }


def _summarize_ab_tests(ab_test_metrics: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    summaries: List[Dict[str, Any]] = []
    for comp in ab_test_metrics:
        arm_summaries: List[Dict[str, Any]] = []
        for arm in comp.get("arms", []):
            pooled = arm.get("pooled_metrics")
            arm_summaries.append(
                {
                    "arm_id": arm["arm_id"],
                    "delivery_ids": arm["delivery_ids"],
                    "scope_ids": arm["scope_ids"],
                    "ad_variant_ids": arm["ad_variant_ids"],
                    "poolable": arm["poolable"],
                    "poolability_issues": arm["poolability_issues"],
                    "pooled_metrics": (
                        {
                            "spend_usd": pooled["spend_usd"],
                            "qualifying_outcomes": pooled["qualifying_outcomes"],
                            "primary": pooled["primary"],
                            "secondary": pooled["secondary"],
                        }
                        if pooled is not None
                        else None
                    ),
                    "constituent_deliveries": [
                        {
                            "delivery_id": d["delivery_id"],
                            "scope_id": d["scope"]["scope_id"],
                            "scope_eligible": d["scope_eligible"],
                            "ad_variant_id": d["ad_variant_id"],
                            "spend_usd": d["spend_usd"],
                            "qualifying_outcomes": d["qualifying_outcomes"],
                            "primary": d["primary"],
                            "secondary": d["secondary"],
                        }
                        for d in arm.get("constituent_deliveries", [])
                    ],
                }
            )
        summaries.append(
            {
                "comparison_id": comp["comparison_id"],
                "reported_on": comp["reported_on"],
                "all_arms_poolable": comp.get("all_arms_poolable", False),
                "arms": arm_summaries,
            }
        )
    return summaries


class EvidenceTraceLogger:
    """Records structured per-case JSONL traces under a target traces directory."""

    def __init__(self, traces_dir: Optional[Path] = None, run_label: str = "phase1_sample") -> None:
        base = traces_dir or TRACES_DIR
        self.output_dir: Path = base / run_label

    def trace_path(self, case_id: str) -> Path:
        safe_id = sanitize_case_id(case_id)
        target = (self.output_dir / f"{safe_id}.jsonl").resolve()
        base_resolved = self.output_dir.resolve()
        if target.parent != base_resolved:
            raise ValueError(f"Resolved trace path escapes output directory for case_id={case_id!r}")
        return self.output_dir / f"{safe_id}.jsonl"

    def _ensure_output_dir(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def append_event(
        self,
        case_id: str,
        stage: str,
        event_type: str,
        payload: Dict[str, Any],
        tool: Optional[str] = None,
    ) -> Path:
        """Append one structured JSONL event without overwriting existing trace entries."""
        path = self.trace_path(case_id)
        self._ensure_output_dir()
        event: Dict[str, Any] = {
            "timestamp": _utc_now_iso(),
            "case_id": case_id,
            "stage": stage,
            "event_type": event_type,
        }
        if tool is not None:
            event["tool"] = tool
        event["payload"] = payload
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n")
        return path

    def record_case_foundation_trace(
        self,
        bundle: CaseEvidenceBundle,
        metrics: ComputedCaseMetrics,
        *,
        on_existing: str = "reject",
    ) -> Path:
        """Write a complete, deterministic Phase 1 evidence & metrics trace for one case.

        Never truncates or overwrites an existing non-empty trace file.
        Repeated invocation policy (`on_existing`):
        - `"reject"` (default): raises `FileExistsError` leaving existing bytes untouched.
        - `"append_idempotent"`: appends an explicit `foundation_reinit_skipped` event via
          `append_event()` without modifying or deleting any previous trace lines.

        Preserves all Phase 1 event types (`request_loaded`, `tool_call`, `temporal_filter`,
        `metrics_computed`) and existing keys while adding resolved cap details and A/B arm
        metric summaries.
        """
        if on_existing not in ("reject", "append_idempotent"):
            raise ValueError(
                f"Invalid on_existing policy {on_existing!r}; expected 'reject' or 'append_idempotent'."
            )

        req = bundle.request
        path = self.trace_path(req.case_id)
        if path.exists() and path.stat().st_size > 0:
            if on_existing == "reject":
                raise FileExistsError(
                    f"Foundation trace already exists for case_id={req.case_id!r} at {path}; "
                    "refusing to truncate existing trace events."
                )
            return self.append_event(
                case_id=req.case_id,
                stage="phase1_foundations",
                event_type="foundation_reinit_skipped",
                tool="EvidenceTraceLogger.record_case_foundation_trace",
                payload={
                    "reason": "existing_trace_preserved",
                    "existing_trace_preserved": True,
                },
            )

        active_caps = [
            _serialize_limit_record(row)
            for _key, row in sorted(bundle.active_ad_limits.items())
        ]
        future_caps = [_serialize_limit_record(row) for row in bundle.future_scheduled_ad_limits]
        scope_caps = [
            {
                "scope_id": s["scope_id"],
                "eligible": bool(s.get("eligible")),
                "max_spend_usd": s.get("max_spend_usd"),
            }
            for s in bundle.scopes
        ]
        ab_summaries = _summarize_ab_tests(metrics.ab_test_metrics)

        events: List[Dict[str, Any]] = [
            {
                "timestamp": _utc_now_iso(),
                "case_id": req.case_id,
                "stage": "phase1_foundations",
                "event_type": "request_loaded",
                "payload": {
                    "campaign_id": req.campaign_id,
                    "as_of": req.as_of,
                    "decision_deadline": req.decision_deadline,
                    "budget_usd": req.budget_usd,
                    "objective": req.objective,
                    "success_event": req.success_event,
                    "outcome_value_usd": req.outcome_value_usd,
                    "incentive_cost_usd": req.incentive_cost_usd,
                    "secondary_metric": req.secondary_metric,
                    "secondary_operator": req.secondary_operator,
                    "secondary_limit_pct": req.secondary_limit_pct,
                },
            },
            {
                "timestamp": _utc_now_iso(),
                "case_id": req.case_id,
                "stage": "phase1_foundations",
                "event_type": "tool_call",
                "tool": "EvidenceRetriever.retrieve_case_evidence",
                "payload": {
                    "brief_file": bundle.campaign_brief["filename"],
                    "scopes_count": len(bundle.scopes),
                    "eligible_scopes": [s["scope_id"] for s in bundle.scopes if s.get("eligible") == 1],
                    "ineligible_scopes": [s["scope_id"] for s in bundle.scopes if s.get("eligible") == 0],
                    "scope_caps": scope_caps,
                    "deliveries_count": len(bundle.deliveries),
                    "active_ad_limits_count": len(bundle.active_ad_limits),
                    "active_ad_limits": active_caps,
                    "future_scheduled_ad_limits_count": len(bundle.future_scheduled_ad_limits),
                    "future_scheduled_ad_limits": future_caps,
                    "ab_tests_count": len(bundle.ab_tests),
                    "video_segment_deliveries_count": len(bundle.video_segments_by_delivery),
                    "peer_ads_count": len(bundle.peer_evidence),
                    "retrieved_source_ids": bundle.retrieved_source_ids,
                },
            },
            {
                "timestamp": _utc_now_iso(),
                "case_id": req.case_id,
                "stage": "phase1_foundations",
                "event_type": "temporal_filter",
                "payload": bundle.temporal_audit.to_dict(),
            },
            {
                "timestamp": _utc_now_iso(),
                "case_id": req.case_id,
                "stage": "phase1_foundations",
                "event_type": "metrics_computed",
                "tool": "MetricsEngine.compute_case_metrics",
                "payload": {
                    "decision_metrics_count": len(metrics.decision_metrics),
                    "ineligible_scope_metrics_count": len(metrics.ineligible_scope_metrics),
                    "decision_metrics": metrics.decision_metrics,
                    "ab_test_comparisons": [c["comparison_id"] for c in metrics.ab_test_metrics],
                    "ab_test_summaries": ab_summaries,
                    "video_segments_count": len(metrics.video_segment_summaries),
                    "unresolved_semantics": metrics.unresolved_semantics,
                },
            },
        ]

        self._ensure_output_dir()
        # Use exclusive create ("x") for new files or append ("a") if an empty 0-byte placeholder exists;
        # never open in "w" truncate mode.
        mode = "a" if path.exists() else "x"
        with path.open(mode, encoding="utf-8", newline="\n") as handle:
            for event in events:
                handle.write(json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n")
        return path

    def append_allocation_trace(self, allocation_decision: Any) -> Path:
        """Append Phase 2 allocation candidates, caps, selections, and validation without overwriting prior events."""
        payload: Dict[str, Any] = {
            "objective": allocation_decision.objective,
            "allocation_mode": allocation_decision.allocation_mode,
            "budget_usd": allocation_decision.budget_usd,
            "applicable_caps": allocation_decision.applicable_caps,
            "candidates_considered": allocation_decision.candidates_considered,
            "rejected_candidates": allocation_decision.rejected_candidates,
            "selected_allocations": allocation_decision.to_output_allocations_json(),
            "unallocated_budget_usd": allocation_decision.unallocated_budget_usd,
            "validation": allocation_decision.validation,
            "economics_notes": list(allocation_decision.economics_context.notes),
            "unresolved_assumptions": list(allocation_decision.unresolved_assumptions),
        }
        return self.append_event(
            case_id=allocation_decision.case_id,
            stage="phase2_allocation",
            event_type="allocation_decided",
            payload=payload,
            tool="BudgetAllocator.allocate_case",
        )

    @staticmethod
    def read_trace(path: Path) -> List[Dict[str, Any]]:
        """Read back a JSONL trace file into a list of event dicts."""
        events: List[Dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    events.append(json.loads(stripped))
        return events
