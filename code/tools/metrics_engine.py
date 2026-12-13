"""Deterministic primary and secondary metric calculations, limit checks, and safe pooling.

Computes exact metrics from a CaseEvidenceBundle without guessing missing economic inputs.
Supports:
- Primary objectives: `cost_per_outcome`, `net_value`, `max_confirmed_outcomes`
- Secondary operators: `<=` and `>=` (inclusive at equality)
- Statuses: `confirmed`, `pending`, `unavailable`
- Strict campaign-only funding-candidate isolation (`ad_source == 'campaign'`)
- Safe A/B arm pooling with explicit poolability checks (never pools mixed/ineligible scopes)
- Video segment engagement rates and human-readable timestamp formatting
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from code.tools.db_tools import MarketingRequest
from code.tools.evidence_retriever import CaseEvidenceBundle


def _round2(value: float) -> float:
    return round(float(value), 2)


def _format_ms_timestamp(ms: int) -> str:
    """Format milliseconds into MM:SS or MM:SS.s (e.g. 3000 -> 00:03, 7800 -> 00:07.8)."""
    total_seconds = ms / 1000.0
    minutes = int(total_seconds // 60)
    seconds = total_seconds - (minutes * 60)
    if ms % 1000 == 0:
        return f"{minutes:02d}:{int(round(seconds)):02d}"
    sec_str = f"{seconds:06.3f}".rstrip("0").rstrip(".")
    return f"{minutes:02d}:{sec_str}"


def evaluate_secondary_limit(
    numerator: Optional[int],
    denominator: Optional[int],
    operator: str,
    limit_pct: float,
    has_report: bool,
    settles_on: Optional[str] = None,
) -> Dict[str, Any]:
    """Deterministically compute secondary rate (%) and inclusive limit pass/fail."""
    base: Dict[str, Any] = {
        "unit": "percent",
        "operator": operator,
        "limit": float(limit_pct),
        "numerator": numerator,
        "denominator": denominator,
    }
    if not has_report:
        base.update({"value": None, "status": "unavailable", "meets_limit": None})
        return base
    if numerator is None:
        base.update(
            {
                "value": None,
                "status": "pending",
                "meets_limit": None,
                "settles_on": settles_on,
            }
        )
        return base
    if denominator is None or denominator <= 0:
        base.update({"value": None, "status": "unavailable", "meets_limit": None})
        return base

    exact_pct = (100.0 * float(numerator)) / float(denominator)
    rounded_pct = _round2(exact_pct)
    eps = 1e-9
    if operator == "<=":
        meets = exact_pct <= float(limit_pct) + eps
    elif operator == ">=":
        meets = exact_pct >= float(limit_pct) - eps
    else:
        raise ValueError(f"Unsupported secondary_operator: {operator!r}")

    base.update({"value": rounded_pct, "status": "confirmed", "meets_limit": bool(meets)})
    return base


def compute_primary_metric(
    objective: str,
    spend_usd: float,
    qualifying_outcomes: Optional[int],
    has_outcome_report: bool,
    outcome_value_usd: Optional[float] = None,
    incentive_cost_usd: Optional[float] = None,
    settles_on: Optional[str] = None,
) -> Dict[str, Any]:
    """Deterministically compute primary metric value, unit, and status."""
    unit_map = {
        "cost_per_outcome": "USD",
        "net_value": "USD",
        "max_confirmed_outcomes": "count",
    }
    if objective not in unit_map:
        raise ValueError(f"Unsupported objective: {objective!r}")

    result: Dict[str, Any] = {
        "name": objective,
        "unit": unit_map[objective],
        "value": None,
        "status": "unavailable",
    }
    if not has_outcome_report:
        return result
    if qualifying_outcomes is None:
        result["status"] = "pending"
        if settles_on:
            result["settles_on"] = settles_on
        return result

    if objective == "cost_per_outcome":
        if qualifying_outcomes <= 0:
            result["status"] = "unavailable"
            result["value"] = None
        else:
            result["status"] = "confirmed"
            result["value"] = _round2(float(spend_usd) / float(qualifying_outcomes))
        return result

    if objective == "max_confirmed_outcomes":
        result["status"] = "confirmed"
        result["value"] = int(qualifying_outcomes)
        return result

    # objective == "net_value"
    if outcome_value_usd is None:
        result["status"] = "unavailable"
        result["value"] = None
        result["missing_inputs"] = ["outcome_value_usd"]
        return result

    incentive = float(incentive_cost_usd) if incentive_cost_usd is not None else 0.0
    net_val = float(qualifying_outcomes) * (float(outcome_value_usd) - incentive) - float(spend_usd)
    result["status"] = "confirmed"
    result["value"] = _round2(net_val)
    return result


@dataclass
class ComputedCaseMetrics:
    """Complete deterministic metrics payload for one CaseEvidenceBundle."""

    case_id: str
    as_of: str
    per_delivery_metrics: List[Dict[str, Any]]
    # Eligible campaign-ad placement metrics matching decision_metrics_json scope
    decision_metrics: List[Dict[str, Any]]
    # Ineligible scope (eligible=0) placement metrics retained for archive/explanation queries
    ineligible_scope_metrics: List[Dict[str, Any]]
    ab_test_metrics: List[Dict[str, Any]]
    video_segment_summaries: List[Dict[str, Any]]
    unresolved_semantics: List[str] = field(default_factory=list)


class MetricsEngine:
    """Computes deterministic delivery, decision, A/B comparison, and video segment metrics."""

    def compute_case_metrics(
        self,
        bundle: CaseEvidenceBundle,
        per_ad_outcome_values_usd: Optional[Dict[str, float]] = None,
    ) -> ComputedCaseMetrics:
        req: MarketingRequest = bundle.request
        per_ad_vals = per_ad_outcome_values_usd or {}
        unresolved: List[str] = []

        scope_by_id = {s["scope_id"]: s for s in bundle.scopes}
        per_delivery: List[Dict[str, Any]] = []
        grouped_by_scope_ad: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)

        for delivery in bundle.deliveries:
            did = delivery["delivery_id"]
            sid = delivery["scope_id"]
            aid = delivery["ad_id"]
            ad_meta = bundle.ads_by_id.get(aid, {})
            ad_source = ad_meta.get("ad_source", "unknown")
            ad_campaign_id = ad_meta.get("campaign_id")

            # Defense-in-depth: never let non-campaign ads (e.g. peer ads) enter client metrics
            if ad_source != "campaign":
                continue

            spend_usd = float(delivery["spend_usd"])
            out_row = bundle.outcome_reports_by_delivery.get(did)
            sec_row = bundle.secondary_reports_by_delivery.get(did)

            unit_val = per_ad_vals.get(aid, req.outcome_value_usd)
            primary = compute_primary_metric(
                objective=req.objective,
                spend_usd=spend_usd,
                qualifying_outcomes=out_row["count"] if out_row is not None else None,
                has_outcome_report=out_row is not None,
                outcome_value_usd=unit_val,
                incentive_cost_usd=req.incentive_cost_usd,
                settles_on=out_row.get("settles_on") if out_row else None,
            )
            if primary.get("missing_inputs"):
                unresolved.append(
                    f"net_value unit contribution missing in CSV for ({sid}, {aid}); check question text"
                )

            secondary = evaluate_secondary_limit(
                numerator=sec_row["numerator"] if sec_row is not None else None,
                denominator=sec_row["denominator"] if sec_row is not None else None,
                operator=req.secondary_operator,
                limit_pct=req.secondary_limit_pct,
                has_report=sec_row is not None,
                settles_on=sec_row.get("settles_on") if sec_row else None,
            )
            secondary["name"] = req.secondary_metric

            scope_eligible = bool(scope_by_id[sid]["eligible"]) if sid in scope_by_id else False
            rec = {
                "delivery_id": did,
                "ad_variant_id": aid,
                "ad_source": ad_source,
                "ad_campaign_id": ad_campaign_id,
                "scope": {"scope_id": sid},
                "scope_eligible": scope_eligible,
                "fundable_candidate": bool(scope_eligible and ad_source == "campaign"),
                "spend_usd": spend_usd,
                "qualifying_outcomes": out_row["count"] if out_row is not None else None,
                "outcome_report_id": out_row["report_id"] if out_row else None,
                "outcome_reported_on": out_row["reported_on"] if out_row else None,
                "outcome_measurement_definition": out_row.get("measurement_definition") if out_row else None,
                "secondary_report_id": sec_row["report_id"] if sec_row else None,
                "secondary_reported_on": sec_row["reported_on"] if sec_row else None,
                "secondary_window_days": sec_row["window_days"] if sec_row else None,
                "primary": primary,
                "secondary": secondary,
            }
            per_delivery.append(rec)
            grouped_by_scope_ad[(sid, aid)].append(rec)

        # Build pooled metrics at (scope_id, ad_variant_id) granularity, partitioned by eligibility
        decision_metrics: List[Dict[str, Any]] = []
        ineligible_scope_metrics: List[Dict[str, Any]] = []
        for (sid, aid), rows in grouped_by_scope_ad.items():
            pooled_metric = self._pool_records_to_decision_metric(
                req=req,
                scope_id=sid,
                ad_variant_id=aid,
                records=rows,
                unit_val=per_ad_vals.get(aid, req.outcome_value_usd),
            )
            if pooled_metric["fundable_candidate"]:
                decision_metrics.append(pooled_metric)
            else:
                ineligible_scope_metrics.append(pooled_metric)

        # Build A/B test arm metrics with strict poolability enforcement
        per_delivery_by_id = {r["delivery_id"]: r for r in per_delivery}
        ab_test_metrics = self._compute_ab_test_metrics(
            req=req,
            bundle=bundle,
            per_delivery_by_id=per_delivery_by_id,
            per_ad_vals=per_ad_vals,
        )

        # Build video segment engagement metrics
        video_segment_summaries = self._compute_video_segment_summaries(bundle)

        return ComputedCaseMetrics(
            case_id=req.case_id,
            as_of=req.as_of,
            per_delivery_metrics=per_delivery,
            decision_metrics=decision_metrics,
            ineligible_scope_metrics=ineligible_scope_metrics,
            ab_test_metrics=ab_test_metrics,
            video_segment_summaries=video_segment_summaries,
            unresolved_semantics=list(dict.fromkeys(unresolved)),
        )

    def _pool_records_to_decision_metric(
        self,
        req: MarketingRequest,
        scope_id: str,
        ad_variant_id: str,
        records: List[Dict[str, Any]],
        unit_val: Optional[float],
    ) -> Dict[str, Any]:
        """Pool 1+ homogeneous deliveries for the same (scope_id, ad_variant_id)."""
        if len(records) == 1:
            r = records[0]
            return {
                "ad_variant_id": ad_variant_id,
                "ad_source": r["ad_source"],
                "scope": {"scope_id": scope_id},
                "delivery_ids": [r["delivery_id"]],
                "pooled": False,
                "scope_eligible": r["scope_eligible"],
                "fundable_candidate": r["fundable_candidate"],
                "spend_usd": r["spend_usd"],
                "qualifying_outcomes": r["qualifying_outcomes"],
                "outcome_report_ids": [r["outcome_report_id"]] if r["outcome_report_id"] else [],
                "secondary_report_ids": [r["secondary_report_id"]] if r["secondary_report_id"] else [],
                "primary": dict(r["primary"]),
                "secondary": dict(r["secondary"]),
            }

        total_spend = _round2(sum(r["spend_usd"] for r in records))
        has_all_out = all(r["outcome_report_id"] is not None for r in records)
        any_pending_out = any(r["primary"]["status"] == "pending" for r in records)
        any_none_outcomes = any(r["qualifying_outcomes"] is None for r in records)
        if not has_all_out:
            pooled_outcomes: Optional[int] = None
            has_out_flag = False
        elif any_pending_out:
            pooled_outcomes = None
            has_out_flag = True
        elif any_none_outcomes:
            pooled_outcomes = None
            has_out_flag = False
        else:
            pooled_outcomes = sum(int(r["qualifying_outcomes"]) for r in records)
            has_out_flag = True

        primary = compute_primary_metric(
            objective=req.objective,
            spend_usd=total_spend,
            qualifying_outcomes=pooled_outcomes,
            has_outcome_report=has_out_flag,
            outcome_value_usd=unit_val,
            incentive_cost_usd=req.incentive_cost_usd,
        )

        has_all_sec = all(r["secondary_report_id"] is not None for r in records)
        any_pending_sec = any(r["secondary"]["status"] == "pending" for r in records)
        any_unavail_sec = any(
            r["secondary"]["status"] == "unavailable"
            or r["secondary"].get("denominator") is None
            for r in records
        )
        if not has_all_sec or (any_unavail_sec and not any_pending_sec):
            pooled_num, pooled_den, has_sec_flag = None, None, False
        elif any_pending_sec:
            pooled_num = None
            pooled_den = sum(
                int(r["secondary"]["denominator"])
                for r in records
                if r["secondary"].get("denominator") is not None
            )
            has_sec_flag = True
        else:
            pooled_num = sum(int(r["secondary"]["numerator"]) for r in records)
            pooled_den = sum(int(r["secondary"]["denominator"]) for r in records)
            has_sec_flag = True

        secondary = evaluate_secondary_limit(
            numerator=pooled_num,
            denominator=pooled_den,
            operator=req.secondary_operator,
            limit_pct=req.secondary_limit_pct,
            has_report=has_sec_flag,
        )
        secondary["name"] = req.secondary_metric

        all_campaign = all(r.get("ad_source") == "campaign" for r in records)
        all_eligible = all(r["scope_eligible"] for r in records)
        return {
            "ad_variant_id": ad_variant_id,
            "ad_source": "campaign" if all_campaign else "mixed",
            "scope": {"scope_id": scope_id},
            "delivery_ids": [r["delivery_id"] for r in records],
            "pooled": True,
            "scope_eligible": all_eligible,
            "fundable_candidate": bool(all_eligible and all_campaign),
            "spend_usd": total_spend,
            "qualifying_outcomes": pooled_outcomes,
            "outcome_report_ids": [r["outcome_report_id"] for r in records if r["outcome_report_id"]],
            "secondary_report_ids": [r["secondary_report_id"] for r in records if r["secondary_report_id"]],
            "primary": primary,
            "secondary": secondary,
        }

    def _compute_ab_test_metrics(
        self,
        req: MarketingRequest,
        bundle: CaseEvidenceBundle,
        per_delivery_by_id: Dict[str, Dict[str, Any]],
        per_ad_vals: Dict[str, float],
    ) -> List[Dict[str, Any]]:
        """Compute A/B arm metrics while refusing to pool heterogeneous or ineligible deliveries."""
        results: List[Dict[str, Any]] = []
        for comp_id, comp in sorted(bundle.ab_tests.items()):
            arms_out: List[Dict[str, Any]] = []
            for arm_id, arm in sorted(comp["arms"].items()):
                arm_records = [
                    per_delivery_by_id[did]
                    for did in arm["delivery_ids"]
                    if did in per_delivery_by_id
                ]
                if not arm_records:
                    continue

                ad_ids = sorted({r["ad_variant_id"] for r in arm_records})
                scope_ids = sorted({r["scope"]["scope_id"] for r in arm_records})
                poolability_issues: List[str] = []

                if len(arm_records) != len(arm["delivery_ids"]):
                    poolability_issues.append("missing_constituent_deliveries")
                if len(scope_ids) > 1:
                    poolability_issues.append("heterogeneous_scopes")
                if len(ad_ids) > 1:
                    poolability_issues.append("heterogeneous_ads")
                if not all(r["scope_eligible"] for r in arm_records):
                    poolability_issues.append("contains_ineligible_scope")
                if any(r.get("ad_source") != "campaign" for r in arm_records):
                    poolability_issues.append("contains_non_campaign_ad")
                if any(r.get("ad_campaign_id") != req.campaign_id for r in arm_records):
                    poolability_issues.append("cross_campaign_ad")

                poolable = len(poolability_issues) == 0
                pooled: Optional[Dict[str, Any]] = None
                if poolable:
                    unit_val = per_ad_vals.get(ad_ids[0], req.outcome_value_usd)
                    pooled = self._pool_records_to_decision_metric(
                        req=req,
                        scope_id=scope_ids[0],
                        ad_variant_id=ad_ids[0],
                        records=arm_records,
                        unit_val=unit_val,
                    )

                eligible_constituents = [r for r in arm_records if r["scope_eligible"]]
                ineligible_constituents = [r for r in arm_records if not r["scope_eligible"]]

                arms_out.append(
                    {
                        "arm_id": arm_id,
                        "delivery_ids": list(arm["delivery_ids"]),
                        "ad_variant_ids": ad_ids,
                        "scope_ids": scope_ids,
                        "poolable": poolable,
                        "poolability_issues": poolability_issues,
                        "assignment_method": arm["assignment_method"],
                        "changed_element": arm["changed_element"],
                        "held_fixed": arm["held_fixed"],
                        "assignment_methods": list(arm.get("assignment_methods", [])),
                        "changed_elements": list(arm.get("changed_elements", [])),
                        "held_fixed_descriptions": list(arm.get("held_fixed_descriptions", [])),
                        "delivery_records": list(arm.get("delivery_records", [])),
                        "pooled_metrics": pooled,
                        "constituent_deliveries": arm_records,
                        "eligible_constituent_deliveries": eligible_constituents,
                        "ineligible_constituent_deliveries": ineligible_constituents,
                    }
                )
            results.append(
                {
                    "comparison_id": comp_id,
                    "reported_on": comp["reported_on"],
                    "all_arms_poolable": all(a["poolable"] for a in arms_out) if arms_out else False,
                    "arms": arms_out,
                }
            )
        return results

    def _compute_video_segment_summaries(self, bundle: CaseEvidenceBundle) -> List[Dict[str, Any]]:
        deliv_by_id = {d["delivery_id"]: d for d in bundle.deliveries}
        summaries: List[Dict[str, Any]] = []
        for did, segments in sorted(bundle.video_segments_by_delivery.items()):
            deliv = deliv_by_id.get(did, {})
            for seg in segments:
                starts = int(seg["playbacks_at_start"])
                ends = int(seg["playbacks_at_end"])
                cta = seg.get("cta_clicks")
                retention_pct = _round2(100.0 * ends / starts) if starts > 0 else None
                cta_per_100 = _round2(100.0 * float(cta) / starts) if (cta is not None and starts > 0) else None
                summaries.append(
                    {
                        "segment_report_id": seg["segment_report_id"],
                        "delivery_id": did,
                        "ad_variant_id": deliv.get("ad_id"),
                        "scope_id": deliv.get("scope_id"),
                        "segment_start_ms": seg["segment_start_ms"],
                        "segment_end_ms": seg["segment_end_ms"],
                        "timestamp_range": f"{_format_ms_timestamp(seg['segment_start_ms'])}–{_format_ms_timestamp(seg['segment_end_ms'])}",
                        "playbacks_at_start": starts,
                        "playbacks_at_end": ends,
                        "retention_pct": retention_pct,
                        "cta_clicks": cta,
                        "cta_clicks_per_100_starts": cta_per_100,
                        "reported_on": seg["reported_on"],
                    }
                )
        return summaries
