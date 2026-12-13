"""Deterministic evidence retrieval with strict `as_of` and `effective_on` enforcement.

Retrieves all campaign, scope, ad, limit, delivery, outcome, secondary, A/B test,
video segment, and peer records for a single MarketingRequest while strictly:
- Blocking post-cutoff data (`reported_on > as_of` or `delivery_date > as_of`)
- Separating future-scheduled ad limits (`effective_on > as_of`) from active limits
- Enforcing `ad_source == 'campaign'` isolation for client deliveries/funding candidates
- Preserving full per-delivery metadata on multi-delivery A/B test arms
- Recording complete peer evidence source IDs (scope, delivery, outcome, secondary)
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from code.tools.db_tools import MarketingRequest, ReadOnlyDatabasePool, resolve_media_files


_TRAILING_INT_RE = re.compile(r"^(.*?)(\d+)$")


def _id_sort_key(raw_id: Any) -> Tuple[str, int, str]:
    """Numeric-aware sort key for IDs like `ad-limit_2` < `ad-limit_10`."""
    text = str(raw_id)
    match = _TRAILING_INT_RE.match(text)
    if match:
        return (match.group(1), int(match.group(2)), text)
    return (text, -1, text)


@dataclass
class TemporalAudit:
    """Audit counts of temporal and isolation filtering decisions without leaking excluded content."""

    as_of: str
    decision_deadline: str
    excluded_deliveries_post_cutoff: int = 0
    excluded_outcome_reports_post_cutoff: int = 0
    excluded_secondary_reports_post_cutoff: int = 0
    excluded_ad_limits_post_cutoff: int = 0
    excluded_ab_tests_post_cutoff: int = 0
    excluded_video_segments_post_cutoff: int = 0
    excluded_peer_records_post_cutoff: int = 0
    excluded_non_campaign_client_deliveries: int = 0
    mismatched_outcome_events_count: int = 0
    future_scheduled_ad_limits_count: int = 0
    superseded_outcome_snapshots_count: int = 0
    superseded_secondary_snapshots_count: int = 0
    superseded_ad_limits_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "as_of": self.as_of,
            "decision_deadline": self.decision_deadline,
            "excluded_deliveries_post_cutoff": self.excluded_deliveries_post_cutoff,
            "excluded_outcome_reports_post_cutoff": self.excluded_outcome_reports_post_cutoff,
            "excluded_secondary_reports_post_cutoff": self.excluded_secondary_reports_post_cutoff,
            "excluded_ad_limits_post_cutoff": self.excluded_ad_limits_post_cutoff,
            "excluded_ab_tests_post_cutoff": self.excluded_ab_tests_post_cutoff,
            "excluded_video_segments_post_cutoff": self.excluded_video_segments_post_cutoff,
            "excluded_peer_records_post_cutoff": self.excluded_peer_records_post_cutoff,
            "excluded_non_campaign_client_deliveries": self.excluded_non_campaign_client_deliveries,
            "mismatched_outcome_events_count": self.mismatched_outcome_events_count,
            "future_scheduled_ad_limits_count": self.future_scheduled_ad_limits_count,
            "superseded_outcome_snapshots_count": self.superseded_outcome_snapshots_count,
            "superseded_secondary_snapshots_count": self.superseded_secondary_snapshots_count,
            "superseded_ad_limits_count": self.superseded_ad_limits_count,
        }


@dataclass
class CaseEvidenceBundle:
    """Complete deterministic evidence snapshot for one marketing request at `as_of`."""

    request: MarketingRequest
    campaign_brief: Dict[str, str]
    scopes: List[Dict[str, Any]]
    ads_by_id: Dict[str, Dict[str, Any]]
    # Strictly campaign deliveries (`ad_source == 'campaign'`) in client scopes <= as_of
    deliveries: List[Dict[str, Any]]
    # Latest authoritative outcome report (stage='outcome', event=success_event) per delivery_id
    outcome_reports_by_delivery: Dict[str, Dict[str, Any]]
    superseded_outcome_reports_by_delivery: Dict[str, List[Dict[str, Any]]]
    # Auxiliary funnel reports (stage='funnel') per delivery_id (latest per event)
    funnel_reports_by_delivery: Dict[str, List[Dict[str, Any]]]
    # Unexpected stage='outcome' reports whose event != request.success_event (kept separate)
    mismatched_outcome_reports_by_delivery: Dict[str, List[Dict[str, Any]]]
    # Latest authoritative secondary report matching request.secondary_metric per delivery_id
    secondary_reports_by_delivery: Dict[str, Dict[str, Any]]
    superseded_secondary_reports_by_delivery: Dict[str, List[Dict[str, Any]]]
    # Non-matching secondary metrics (kept separate so they never contaminate limit checks)
    other_secondary_reports_by_delivery: Dict[str, List[Dict[str, Any]]]
    # Active ad limits (reported_on <= as_of AND effective_on <= as_of), latest per (scope_id, ad_id)
    active_ad_limits: Dict[Tuple[str, str], Dict[str, Any]]
    superseded_ad_limits: Dict[Tuple[str, str], List[Dict[str, Any]]]
    # Limits reported by as_of whose effective_on is strictly after as_of (not active today)
    future_scheduled_ad_limits: List[Dict[str, Any]]
    # Completed A/B tests grouped by comparison_id -> arm_id with full per-delivery records
    ab_tests: Dict[str, Dict[str, Any]]
    # Video segment metrics per delivery_id
    video_segments_by_delivery: Dict[str, List[Dict[str, Any]]]
    # Peer ads & peer delivery performance linked via campaign_id (strictly non-fundable)
    peer_evidence: List[Dict[str, Any]]
    temporal_audit: TemporalAudit
    retrieved_source_ids: List[str] = field(default_factory=list)


def _select_latest_snapshot(
    rows: List[Dict[str, Any]],
    settled_field: str,
    id_field: str = "report_id",
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Select latest authoritative snapshot by (reported_on, is_settled, numeric-aware id).

    Returns (latest_row, superseded_rows).
    """
    ordered = sorted(
        rows,
        key=lambda r: (
            str(r["reported_on"]),
            1 if r.get(settled_field) is not None else 0,
            _id_sort_key(r[id_field]),
        ),
    )
    return ordered[-1], ordered[:-1]


def _enrich_ad_row(ad_row: Dict[str, Any], dataset_dir: Path) -> Dict[str, Any]:
    """Attach parsed media asset list (handling newline-separated carousel paths)."""
    enriched = dict(ad_row)
    enriched["media_files"] = resolve_media_files(ad_row.get("media_path"), dataset_dir=dataset_dir)
    enriched["is_text_only"] = len(enriched["media_files"]) == 0
    enriched["is_carousel"] = len(enriched["media_files"]) > 1
    return enriched


class EvidenceRetriever:
    """Retrieves temporally clean, structured evidence bundles from ReadOnlyDatabasePool."""

    def __init__(self, db_pool: ReadOnlyDatabasePool) -> None:
        self._db = db_pool

    def retrieve_case_evidence(self, request: MarketingRequest) -> CaseEvidenceBundle:
        as_of = request.as_of
        dataset_dir = self._db._config.dataset_dir
        audit = TemporalAudit(as_of=as_of, decision_deadline=request.decision_deadline)
        source_ids: List[str] = [request.case_id, request.campaign_id]

        # 1. Campaign brief
        brief = self._db.get_campaign_brief(request.campaign_id)

        # 2. Client case scopes
        scopes = self._db.query_all(
            "case_scopes",
            'SELECT * FROM "case_scopes" WHERE "case_id" = ? ORDER BY "scope_id"',
            (request.case_id,),
        )
        scope_ids = [s["scope_id"] for s in scopes]
        source_ids.extend(scope_ids)

        # 3. Pre-load ads catalog for this campaign so ad_source isolation is enforced upfront
        campaign_ads = self._db.query_all(
            "ads",
            'SELECT * FROM "ads" WHERE "campaign_id" = ? ORDER BY "ad_id"',
            (request.campaign_id,),
        )
        ads_by_id: Dict[str, Dict[str, Any]] = {
            row["ad_id"]: _enrich_ad_row(row, dataset_dir=dataset_dir) for row in campaign_ads
        }

        # 4. Client deliveries (enforce delivery_date <= as_of AND ad_source == 'campaign')
        raw_deliveries = self._db.query_by_ids(
            "delivery_report",
            "delivery_report",
            "scope_id",
            scope_ids,
            order_by='"scope_id", "ad_id", "delivery_date", "delivery_id"',
        )
        extra_ad_ids = {d["ad_id"] for d in raw_deliveries} - set(ads_by_id.keys())
        if extra_ad_ids:
            for row in self._db.query_by_ids("ads", "ads", "ad_id", extra_ad_ids, order_by='"ad_id"'):
                ads_by_id[row["ad_id"]] = _enrich_ad_row(row, dataset_dir=dataset_dir)

        deliveries: List[Dict[str, Any]] = []
        for row in raw_deliveries:
            if str(row["delivery_date"]) > as_of:
                audit.excluded_deliveries_post_cutoff += 1
                continue
            ad_meta = ads_by_id.get(row["ad_id"])
            if not ad_meta or ad_meta.get("ad_source") != "campaign":
                # Explicitly prevent peer or unknown-source ads from entering client deliveries
                audit.excluded_non_campaign_client_deliveries += 1
                continue
            deliveries.append(row)
            source_ids.append(row["delivery_id"])
        delivery_ids = [d["delivery_id"] for d in deliveries]
        valid_delivery_id_set = set(delivery_ids)

        # 5. Ad limits (enforce reported_on <= as_of AND separate effective_on <= as_of vs > as_of)
        raw_limits = self._db.query_by_ids(
            "ad_limits",
            "ad_limits",
            "scope_id",
            scope_ids,
            order_by='"scope_id", "ad_id", "effective_on", "reported_on", "limit_id"',
        )
        missing_lim_ads = {r["ad_id"] for r in raw_limits} - set(ads_by_id.keys())
        if missing_lim_ads:
            for row in self._db.query_by_ids("ads", "ads", "ad_id", missing_lim_ads, order_by='"ad_id"'):
                ads_by_id[row["ad_id"]] = _enrich_ad_row(row, dataset_dir=dataset_dir)

        active_grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        future_scheduled_limits: List[Dict[str, Any]] = []
        for row in raw_limits:
            if str(row["reported_on"]) > as_of:
                audit.excluded_ad_limits_post_cutoff += 1
                continue
            ad_meta = ads_by_id.get(row["ad_id"])
            if not ad_meta or ad_meta.get("ad_source") != "campaign":
                continue
            source_ids.append(row["limit_id"])
            if str(row["effective_on"]) > as_of:
                future_scheduled_limits.append(row)
                audit.future_scheduled_ad_limits_count += 1
            else:
                active_grouped[(row["scope_id"], row["ad_id"])].append(row)

        active_ad_limits: Dict[Tuple[str, str], Dict[str, Any]] = {}
        superseded_ad_limits: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        for key, group in active_grouped.items():
            ordered = sorted(
                group,
                key=lambda r: (str(r["effective_on"]), str(r["reported_on"]), _id_sort_key(r["limit_id"])),
            )
            active_ad_limits[key] = ordered[-1]
            if len(ordered) > 1:
                superseded_ad_limits[key] = ordered[:-1]
                audit.superseded_ad_limits_count += len(ordered) - 1

        referenced_ad_ids = (
            {d["ad_id"] for d in deliveries}
            | {k[1] for k in active_ad_limits}
            | {r["ad_id"] for r in future_scheduled_limits}
        )
        source_ids.extend(sorted(referenced_ad_ids, key=_id_sort_key))

        # 6. Outcome reports (enforce reported_on <= as_of; resolve latest snapshot per delivery/event)
        raw_outcomes = self._db.query_by_ids(
            "outcome_reports",
            "outcome_reports",
            "delivery_id",
            delivery_ids,
            order_by='"delivery_id", "event", "reported_on", "report_id"',
        )
        outcome_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        funnel_groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        mismatched_outcome_groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        for row in raw_outcomes:
            if str(row["reported_on"]) > as_of:
                audit.excluded_outcome_reports_post_cutoff += 1
                continue
            source_ids.append(row["report_id"])
            if row["stage"] == "outcome":
                if row["event"] == request.success_event:
                    outcome_groups[row["delivery_id"]].append(row)
                else:
                    mismatched_outcome_groups[(row["delivery_id"], row["event"])].append(row)
                    audit.mismatched_outcome_events_count += 1
            else:
                funnel_groups[(row["delivery_id"], row["event"])].append(row)

        outcome_reports_by_delivery: Dict[str, Dict[str, Any]] = {}
        superseded_outcome_reports: Dict[str, List[Dict[str, Any]]] = {}
        for did, rows in outcome_groups.items():
            latest, superseded = _select_latest_snapshot(rows, settled_field="count")
            outcome_reports_by_delivery[did] = latest
            if superseded:
                superseded_outcome_reports[did] = superseded
                audit.superseded_outcome_snapshots_count += len(superseded)

        funnel_reports_by_delivery: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for (did, _event), rows in sorted(funnel_groups.items()):
            latest, _ = _select_latest_snapshot(rows, settled_field="count")
            funnel_reports_by_delivery[did].append(latest)

        mismatched_outcome_reports_by_delivery: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for (did, _event), rows in sorted(mismatched_outcome_groups.items()):
            latest, _ = _select_latest_snapshot(rows, settled_field="count")
            mismatched_outcome_reports_by_delivery[did].append(latest)

        # 7. Secondary reports (enforce reported_on <= as_of; match request.secondary_metric strictly)
        raw_secondary = self._db.query_by_ids(
            "secondary_reports",
            "secondary_reports",
            "delivery_id",
            delivery_ids,
            order_by='"delivery_id", "metric", "reported_on", "report_id"',
        )
        matching_sec_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        other_sec_groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        for row in raw_secondary:
            if str(row["reported_on"]) > as_of:
                audit.excluded_secondary_reports_post_cutoff += 1
                continue
            source_ids.append(row["report_id"])
            if row["metric"] == request.secondary_metric:
                matching_sec_groups[row["delivery_id"]].append(row)
            else:
                other_sec_groups[(row["delivery_id"], row["metric"])].append(row)

        secondary_reports_by_delivery: Dict[str, Dict[str, Any]] = {}
        superseded_secondary_reports: Dict[str, List[Dict[str, Any]]] = {}
        for did, rows in matching_sec_groups.items():
            latest, superseded = _select_latest_snapshot(rows, settled_field="numerator")
            secondary_reports_by_delivery[did] = latest
            if superseded:
                superseded_secondary_reports[did] = superseded
                audit.superseded_secondary_snapshots_count += len(superseded)

        other_secondary_reports_by_delivery: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for (did, _metric), rows in sorted(other_sec_groups.items()):
            latest, _ = _select_latest_snapshot(rows, settled_field="numerator")
            other_secondary_reports_by_delivery[did].append(latest)

        # 8. Completed A/B tests (enforce reported_on <= as_of AND preserve ALL per-delivery metadata)
        raw_ab = self._db.query_by_ids(
            "ab_tests",
            "ab_tests",
            "delivery_id",
            delivery_ids,
            order_by='"comparison_id", "arm_id", "delivery_id"',
        )
        ab_tests: Dict[str, Dict[str, Any]] = {}
        for row in raw_ab:
            if str(row["reported_on"]) > as_of:
                audit.excluded_ab_tests_post_cutoff += 1
                continue
            if row["delivery_id"] not in valid_delivery_id_set:
                continue
            comp_id = row["comparison_id"]
            if comp_id not in ab_tests:
                source_ids.append(comp_id)
                ab_tests[comp_id] = {
                    "comparison_id": comp_id,
                    "reported_on": row["reported_on"],
                    "arms": {},
                }
            elif str(row["reported_on"]) > str(ab_tests[comp_id]["reported_on"]):
                ab_tests[comp_id]["reported_on"] = row["reported_on"]

            arm_id = row["arm_id"]
            if arm_id not in ab_tests[comp_id]["arms"]:
                ab_tests[comp_id]["arms"][arm_id] = {
                    "arm_id": arm_id,
                    "delivery_ids": [],
                    "delivery_records": [],
                    "assignment_methods": [],
                    "changed_elements": [],
                    "held_fixed_descriptions": [],
                    "reported_on_dates": [],
                    # Backwards-compatible summary fields (populated from full lists below)
                    "assignment_method": "",
                    "changed_element": "",
                    "held_fixed": "",
                    "reported_on": row["reported_on"],
                }

            arm_entry = ab_tests[comp_id]["arms"][arm_id]
            arm_entry["delivery_ids"].append(row["delivery_id"])
            arm_entry["delivery_records"].append(
                {
                    "delivery_id": row["delivery_id"],
                    "assignment_method": row["assignment_method"],
                    "changed_element": row["changed_element"],
                    "held_fixed": row["held_fixed"],
                    "reported_on": row["reported_on"],
                }
            )
            if row["assignment_method"] not in arm_entry["assignment_methods"]:
                arm_entry["assignment_methods"].append(row["assignment_method"])
            if row["changed_element"] not in arm_entry["changed_elements"]:
                arm_entry["changed_elements"].append(row["changed_element"])
            if row["held_fixed"] not in arm_entry["held_fixed_descriptions"]:
                arm_entry["held_fixed_descriptions"].append(row["held_fixed"])
            if row["reported_on"] not in arm_entry["reported_on_dates"]:
                arm_entry["reported_on_dates"].append(row["reported_on"])

        # Populate consolidated non-lossy text summaries on each arm
        for comp in ab_tests.values():
            for arm_entry in comp["arms"].values():
                arm_entry["assignment_method"] = " | ".join(arm_entry["assignment_methods"])
                arm_entry["changed_element"] = " | ".join(arm_entry["changed_elements"])
                arm_entry["held_fixed"] = " | ".join(arm_entry["held_fixed_descriptions"])
                arm_entry["reported_on"] = max(arm_entry["reported_on_dates"])

        # 9. Video segment metrics (enforce reported_on <= as_of)
        raw_vseg = self._db.query_by_ids(
            "video_segment_metrics",
            "video_segment_metrics",
            "delivery_id",
            delivery_ids,
            order_by='"delivery_id", "segment_start_ms", "segment_end_ms"',
        )
        video_segments_by_delivery: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for row in raw_vseg:
            if str(row["reported_on"]) > as_of:
                audit.excluded_video_segments_post_cutoff += 1
                continue
            source_ids.append(row["segment_report_id"])
            video_segments_by_delivery[row["delivery_id"]].append(row)

        # 10. Peer ads and peer delivery evidence (linked via campaign_id, case_id IS NULL scopes)
        peer_evidence = self._retrieve_peer_evidence(
            campaign_ads=ads_by_id,
            as_of=as_of,
            audit=audit,
            source_ids=source_ids,
        )

        # Deduplicate source_ids while preserving order
        unique_source_ids = list(dict.fromkeys(source_ids))

        return CaseEvidenceBundle(
            request=request,
            campaign_brief=brief,
            scopes=scopes,
            ads_by_id=ads_by_id,
            deliveries=deliveries,
            outcome_reports_by_delivery=outcome_reports_by_delivery,
            superseded_outcome_reports_by_delivery=superseded_outcome_reports,
            funnel_reports_by_delivery=dict(funnel_reports_by_delivery),
            mismatched_outcome_reports_by_delivery=dict(mismatched_outcome_reports_by_delivery),
            secondary_reports_by_delivery=secondary_reports_by_delivery,
            superseded_secondary_reports_by_delivery=superseded_secondary_reports,
            other_secondary_reports_by_delivery=dict(other_secondary_reports_by_delivery),
            active_ad_limits=active_ad_limits,
            superseded_ad_limits=superseded_ad_limits,
            future_scheduled_ad_limits=future_scheduled_limits,
            ab_tests=ab_tests,
            video_segments_by_delivery=dict(video_segments_by_delivery),
            peer_evidence=peer_evidence,
            temporal_audit=audit,
            retrieved_source_ids=unique_source_ids,
        )

    def _retrieve_peer_evidence(
        self,
        campaign_ads: Dict[str, Dict[str, Any]],
        as_of: str,
        audit: TemporalAudit,
        source_ids: List[str],
    ) -> List[Dict[str, Any]]:
        """Retrieve peer ads and their temporally valid peer deliveries/reports for a campaign.

        Peer ads are strictly read-only benchmark/creative references and can never enter
        client funding candidates. All retrieved peer source IDs (ad, scope, delivery,
        outcome_report, secondary_report) are appended to `source_ids` for traceability.
        """
        peer_ads = [ad for ad in campaign_ads.values() if ad.get("ad_source") == "peer"]
        if not peer_ads:
            return []
        peer_ad_ids = [ad["ad_id"] for ad in peer_ads]
        raw_peer_deliveries = self._db.query_by_ids(
            "delivery_report",
            "delivery_report",
            "ad_id",
            peer_ad_ids,
            order_by='"ad_id", "delivery_date", "delivery_id"',
        )
        peer_deliveries: List[Dict[str, Any]] = []
        for row in raw_peer_deliveries:
            if str(row["delivery_date"]) > as_of:
                audit.excluded_peer_records_post_cutoff += 1
            else:
                peer_deliveries.append(row)

        peer_scope_ids = [d["scope_id"] for d in peer_deliveries]
        peer_scopes = {
            s["scope_id"]: s
            for s in self._db.query_by_ids("case_scopes", "case_scopes", "scope_id", peer_scope_ids)
            if s.get("case_id") is None
        }
        valid_peer_deliveries = [d for d in peer_deliveries if d["scope_id"] in peer_scopes]
        peer_deliv_ids = [d["delivery_id"] for d in valid_peer_deliveries]

        # Peer outcomes filtered by reported_on <= as_of and snapshot-resolved per (delivery, event)
        peer_out_groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        for row in self._db.query_by_ids(
            "outcome_reports", "outcome_reports", "delivery_id", peer_deliv_ids, order_by='"delivery_id", "reported_on", "report_id"'
        ):
            if str(row["reported_on"]) > as_of:
                audit.excluded_peer_records_post_cutoff += 1
            else:
                peer_out_groups[(row["delivery_id"], row["event"])].append(row)

        peer_outcomes_by_d: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for (did, _ev), rows in sorted(peer_out_groups.items()):
            latest, _ = _select_latest_snapshot(rows, settled_field="count")
            peer_outcomes_by_d[did].append(latest)

        # Peer secondary reports filtered by reported_on <= as_of and snapshot-resolved per (delivery, metric)
        peer_sec_groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        for row in self._db.query_by_ids(
            "secondary_reports", "secondary_reports", "delivery_id", peer_deliv_ids, order_by='"delivery_id", "reported_on", "report_id"'
        ):
            if str(row["reported_on"]) > as_of:
                audit.excluded_peer_records_post_cutoff += 1
            else:
                peer_sec_groups[(row["delivery_id"], row["metric"])].append(row)

        peer_sec_by_d: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for (did, _metric), rows in sorted(peer_sec_groups.items()):
            latest, _ = _select_latest_snapshot(rows, settled_field="numerator")
            peer_sec_by_d[did].append(latest)

        results: List[Dict[str, Any]] = []
        for ad in peer_ads:
            aid = ad["ad_id"]
            source_ids.append(aid)
            ad_delivs = []
            for d in valid_peer_deliveries:
                if d["ad_id"] != aid:
                    continue
                did = d["delivery_id"]
                sid = d["scope_id"]
                outs = peer_outcomes_by_d.get(did, [])
                secs = peer_sec_by_d.get(did, [])
                source_ids.append(sid)
                source_ids.append(did)
                source_ids.extend(o["report_id"] for o in outs)
                source_ids.extend(s["report_id"] for s in secs)
                ad_delivs.append(
                    {
                        "delivery": d,
                        "scope": peer_scopes[sid],
                        "outcome_reports": outs,
                        "secondary_reports": secs,
                    }
                )
            results.append({"ad": ad, "fundable": False, "deliveries": ad_delivs})
        return results
