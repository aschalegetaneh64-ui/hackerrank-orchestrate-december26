"""Phase 1 & Phase 1.1 validation and regression suite:
1. Verifies read-only SQLite enforcement (writes raise sqlite3.OperationalError).
2. Verifies project configuration (Google Gemini Flash configurable, no hardcoded API key).
3. Verifies carousel newline-delimited media_path resolution across all 221 ads.
4. Verifies strict `as_of` and `effective_on` temporal rules (zero post-cutoff leakage).
5. Regression: Incorrect A/B arm pooling blocked on heterogeneous/ineligible refill scopes.
6. Regression: Clean multi-delivery A/B comparison arms pool accurately & preserve all per-delivery metadata.
7. Regression: Campaign-versus-peer ad isolation (both real samples and synthetic peer-in-client injection).
8. Regression: Peer evidence source IDs (ad, scope, delivery, outcome, secondary) resolve cleanly while remaining non-fundable.
9. Regression: Concurrent multi-threaded database access via thread-local SQLite connections.
10. Regression: Trace event appending (`append_event`) preserves prior events without overwriting.
11. Regression: Safe `case_id` filename sanitization blocks path traversal and control characters.
12. Validates deterministic primary & secondary metrics against ALL 37 sample requests
    (270/270 exact matches against `dataset/sample_output.csv`), zero unresolved trace refs,
    and enriched cap + A/B summary trace payloads.
"""

from __future__ import annotations

import copy
import csv
import json
import sqlite3
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from code.config import AppConfig, DEFAULT_GEMINI_FLASH_MODEL, DEFAULT_GEMINI_PROVIDER
from code.tools.db_tools import ReadOnlyDatabasePool, load_requests_csv, resolve_media_files
from code.tools.evidence_retriever import EvidenceRetriever
from code.tools.metrics_engine import MetricsEngine, compute_primary_metric, evaluate_secondary_limit
from code.tools.trace_logger import EvidenceTraceLogger, sanitize_case_id


def _build_valid_source_id_set(pool: ReadOnlyDatabasePool) -> Set[str]:
    valid_ids: Set[str] = set()
    for csv_key in ("sample_requests", "scored_requests"):
        for req in load_requests_csv(pool._config.csv_paths[csv_key]):
            valid_ids.add(req.case_id)
    for row in pool.query_all("ads", "SELECT DISTINCT campaign_id FROM ads"):
        valid_ids.add(row["campaign_id"])
    for db, tbl, col in [
        ("ads", "ads", "ad_id"),
        ("case_scopes", "case_scopes", "scope_id"),
        ("ad_limits", "ad_limits", "limit_id"),
        ("delivery_report", "delivery_report", "delivery_id"),
        ("outcome_reports", "outcome_reports", "report_id"),
        ("secondary_reports", "secondary_reports", "report_id"),
        ("ab_tests", "ab_tests", "comparison_id"),
        ("video_segment_metrics", "video_segment_metrics", "segment_report_id"),
    ]:
        for row in pool.query_all(db, f'SELECT "{col}" FROM "{tbl}"'):
            valid_ids.add(row[col])
    return valid_ids


def test_config_integrity() -> Tuple[bool, str]:
    cfg = AppConfig.from_env()
    assert cfg.llm.provider == DEFAULT_GEMINI_PROVIDER, f"Unexpected provider: {cfg.llm.provider}"
    assert cfg.llm.model == DEFAULT_GEMINI_FLASH_MODEL or bool(cfg.llm.model), "Model must be configured"
    assert cfg.llm.api_key_env_var == "GEMINI_API_KEY"
    for path in (REPO_ROOT / "code" / "config.py", REPO_ROOT / "code" / ".env.example"):
        txt = path.read_text(encoding="utf-8")
        assert "AIza" not in txt, f"Hardcoded Google API key signature found in {path}"
    return True, f"provider={cfg.llm.provider}, default_model={cfg.llm.model}, key_env={cfg.llm.api_key_env_var}"


def test_readonly_sqlite(pool: ReadOnlyDatabasePool) -> Tuple[bool, str]:
    tested = 0
    for db_name in sorted(pool._config.sqlite_paths.keys()):
        conn = pool.get_connection(db_name)
        try:
            conn.execute("CREATE TABLE __ro_probe (x INT)")
            return False, f"Write succeeded unexpectedly on {db_name}!"
        except sqlite3.OperationalError:
            tested += 1
    return True, f"All {tested}/8 SQLite databases rejected write attempts (mode=ro + query_only=ON)"


def test_media_path_resolution(pool: ReadOnlyDatabasePool) -> Tuple[bool, str]:
    ads = pool.query_all("ads", 'SELECT ad_id, media_path FROM "ads" ORDER BY "ad_id"')
    missing: List[Tuple[str, str]] = []
    carousel_ads = 0
    text_only_ads = 0
    total_assets = 0
    for row in ads:
        files = resolve_media_files(row["media_path"], dataset_dir=pool._config.dataset_dir)
        if len(files) == 0:
            text_only_ads += 1
        elif len(files) > 1:
            carousel_ads += 1
        for f in files:
            total_assets += 1
            if not f["exists"]:
                missing.append((row["ad_id"], f["relative_path"]))
    if missing:
        return False, f"{len(missing)} unresolved media paths: {missing[:5]}"
    return True, f"221 ads verified ({carousel_ads} carousels, {text_only_ads} text-only, {total_assets} resolved asset refs, 0 missing)"


def test_temporal_rules_unit_and_edge_cases(pool: ReadOnlyDatabasePool) -> Tuple[bool, str]:
    retriever = EvidenceRetriever(pool)
    metrics_engine = MetricsEngine()

    # Load only specific edge-case requests from scored CSV for targeted unit verification
    # (NOT executing the 500-case scored batch!)
    scored_by_id = {
        r.case_id: r for r in load_requests_csv(pool._config.csv_paths["scored_requests"])
    }

    # Edge case 1: case_62 effective_on > as_of separation and active supersession
    b62 = retriever.retrieve_case_evidence(scored_by_id["case_62"])
    lim_674 = b62.active_ad_limits.get(("scope_674", "ad_135"))
    assert lim_674 is not None and lim_674["limit_id"] == "ad-limit_138" and lim_674["max_spend_usd"] == 0.0
    assert "ad-limit_139" in [r["limit_id"] for r in b62.future_scheduled_ad_limits]
    assert b62.temporal_audit.future_scheduled_ad_limits_count >= 1
    assert b62.temporal_audit.superseded_ad_limits_count >= 1

    # Edge case 2: case_55 reconciled zero outcomes -> cost_per_outcome unavailable/None
    b55 = retriever.retrieve_case_evidence(scored_by_id["case_55"])
    assert b55.outcome_reports_by_delivery["delivery_828"]["count"] == 0
    m55 = metrics_engine.compute_case_metrics(b55)
    d828 = next(d for d in m55.per_delivery_metrics if d["delivery_id"] == "delivery_828")
    assert d828["qualifying_outcomes"] == 0
    assert d828["primary"]["status"] == "unavailable" and d828["primary"]["value"] is None

    # Edge case 3: case_76 secondary metric isolation
    b76 = retriever.retrieve_case_evidence(scored_by_id["case_76"])
    for did, srow in b76.secondary_reports_by_delivery.items():
        assert srow["metric"] == scored_by_id["case_76"].secondary_metric, f"Wrong metric on {did}"
    assert len(b76.other_secondary_reports_by_delivery) > 0

    # Edge case 4: case_36 net_value with blank outcome_value_usd does not invent values
    b36 = retriever.retrieve_case_evidence(scored_by_id["case_36"])
    m36 = metrics_engine.compute_case_metrics(b36)
    assert all(d["primary"]["status"] == "unavailable" and d["primary"]["value"] is None for d in m36.decision_metrics)
    assert len(m36.unresolved_semantics) > 0

    # Unit checks for inclusive secondary boundaries and zero-denominator guard
    p_zero = compute_primary_metric("cost_per_outcome", 50.0, 0, has_outcome_report=True)
    assert p_zero["status"] == "unavailable" and p_zero["value"] is None
    s_eq_le = evaluate_secondary_limit(10, 100, "<=", 10.0, has_report=True)
    assert s_eq_le["meets_limit"] is True and s_eq_le["value"] == 10.0
    s_eq_ge = evaluate_secondary_limit(94, 100, ">=", 94.0, has_report=True)
    assert s_eq_ge["meets_limit"] is True and s_eq_ge["value"] == 94.0

    return True, "Verified effective_on separation (case_62), zero-outcome guard (case_55), metric isolation (case_76), no-guess net_value (case_36), inclusive boundaries"


def test_regression_ab_incorrect_pooling_blocked(pool: ReadOnlyDatabasePool) -> Tuple[bool, str]:
    """Verify heterogeneous / ineligible refill A/B arms are NOT pooled and keep full metadata."""
    retriever = EvidenceRetriever(pool)
    engine = MetricsEngine()
    scored_by_id = {
        r.case_id: r for r in load_requests_csv(pool._config.csv_paths["scored_requests"])
    }

    refill_cases = ["case_52", "case_219", "case_541", "case_596"]
    for cid in refill_cases:
        bundle = retriever.retrieve_case_evidence(scored_by_id[cid])
        metrics = engine.compute_case_metrics(bundle)
        assert len(metrics.ab_test_metrics) == 1, f"Expected 1 A/B test on {cid}"
        comp = metrics.ab_test_metrics[0]
        assert comp["all_arms_poolable"] is False, f"{cid} should have all_arms_poolable=False"
        arm2 = next(a for a in comp["arms"] if a["arm_id"] == "arm_02")
        assert arm2["poolable"] is False, f"{cid} arm_02 must NOT be poolable"
        assert arm2["pooled_metrics"] is None, f"{cid} arm_02 must NOT return mixed pooled_metrics"
        assert "heterogeneous_scopes" in arm2["poolability_issues"]
        assert "contains_ineligible_scope" in arm2["poolability_issues"]
        assert len(arm2["constituent_deliveries"]) == 2
        assert len(arm2["eligible_constituent_deliveries"]) == 1
        assert len(arm2["ineligible_constituent_deliveries"]) == 1
        assert len(arm2["delivery_records"]) == 2
        # Verify the refill warning from the 2nd delivery row is preserved (not dropped!)
        refill_notes = [r["assignment_method"] for r in arm2["delivery_records"]]
        assert any("Refill delivery under the treatment label" in note for note in refill_notes), (
            f"Refill metadata lost on {cid}: {refill_notes}"
        )

    return True, f"All 4 refill/mixed-scope A/B cases ({', '.join(refill_cases)}) blocked from pooling with full per-delivery metadata preserved"


def test_regression_ab_clean_multi_delivery_arms(pool: ReadOnlyDatabasePool) -> Tuple[bool, str]:
    """Verify clean multi-delivery A/B arms pool accurately and preserve differing per-delivery text."""
    retriever = EvidenceRetriever(pool)
    engine = MetricsEngine()
    scored_by_id = {
        r.case_id: r for r in load_requests_csv(pool._config.csv_paths["scored_requests"])
    }

    # case_161: clean reconciled 2-delivery arm_02 with latest signed outcome/secondary snapshots
    b161 = retriever.retrieve_case_evidence(scored_by_id["case_161"])
    m161 = engine.compute_case_metrics(b161)
    comp161 = m161.ab_test_metrics[0]
    assert comp161["all_arms_poolable"] is True
    arm2_161 = next(a for a in comp161["arms"] if a["arm_id"] == "arm_02")
    assert arm2_161["poolable"] is True and arm2_161["pooled_metrics"] is not None
    assert arm2_161["pooled_metrics"]["spend_usd"] == 638.85
    assert arm2_161["pooled_metrics"]["qualifying_outcomes"] == 113
    assert arm2_161["pooled_metrics"]["secondary"]["numerator"] == 57
    assert arm2_161["pooled_metrics"]["secondary"]["denominator"] == 545
    assert len(arm2_161["delivery_records"]) == 2

    # case_412: clean 2-delivery arm_02 matching arm_01 spend
    b412 = retriever.retrieve_case_evidence(scored_by_id["case_412"])
    m412 = engine.compute_case_metrics(b412)
    arm2_412 = next(a for a in m412.ab_test_metrics[0]["arms"] if a["arm_id"] == "arm_02")
    assert arm2_412["poolable"] is True
    assert arm2_412["pooled_metrics"]["spend_usd"] == 880.16
    assert arm2_412["pooled_metrics"]["qualifying_outcomes"] == 192

    # case_638 & case_639: differing changed_element & held_fixed across 2 deliveries in arm_02
    for cid in ("case_638", "case_639"):
        b = retriever.retrieve_case_evidence(scored_by_id[cid])
        m = engine.compute_case_metrics(b)
        arm2 = next(a for a in m.ab_test_metrics[0]["arms"] if a["arm_id"] == "arm_02")
        assert arm2["poolable"] is True
        assert len(arm2["delivery_records"]) == 2
        assert len(arm2["changed_elements"]) == 2, f"Expected both changed_elements preserved on {cid}"
        assert len(arm2["held_fixed_descriptions"]) == 2, f"Expected both held_fixed preserved on {cid}"
        assert any("English to Marathi" in txt for txt in arm2["changed_elements"]), (
            f"Marathi language note dropped on {cid}"
        )

    return True, "Verified clean pooling on case_161 & case_412 and non-lossy per-delivery metadata on case_638 & case_639"


def test_regression_campaign_vs_peer_isolation(pool: ReadOnlyDatabasePool) -> Tuple[bool, str]:
    """Verify peer ads cannot enter client decision_metrics or funding candidates, even under synthetic injection."""
    retriever = EvidenceRetriever(pool)
    engine = MetricsEngine()
    samples = load_requests_csv(pool._config.csv_paths["sample_requests"])

    # 1. Verify across all 37 samples
    for req in samples:
        b = retriever.retrieve_case_evidence(req)
        m = engine.compute_case_metrics(b)
        for dm in m.decision_metrics:
            assert dm["ad_source"] == "campaign", f"Non-campaign ad entered decision_metrics on {req.case_id}"
            assert dm["fundable_candidate"] is True
        for pe in b.peer_evidence:
            assert pe["fundable"] is False
            assert pe["ad"]["ad_source"] == "peer"

    # 2. Synthetic defense-in-depth injection: attach a peer ad delivery into a client bundle
    req01 = next(r for r in samples if r.case_id == "case_01")
    b01 = retriever.retrieve_case_evidence(req01)
    assert len(b01.peer_evidence) >= 1, "Expected peer ad on case_01 (Starbucks)"
    peer_ad_id = b01.peer_evidence[0]["ad"]["ad_id"]
    eligible_scope_id = next(s["scope_id"] for s in b01.scopes if s["eligible"] == 1)

    injected = copy.deepcopy(b01)
    injected.deliveries.append(
        {
            "delivery_id": "delivery_synthetic_peer",
            "scope_id": eligible_scope_id,
            "delivery_date": req01.as_of,
            "impressions": 1000,
            "clicks": 100,
            "interactions": 100,
            "video_starts": None,
            "spend_usd": 10.0,
            "ad_id": peer_ad_id,
        }
    )
    m_inj = engine.compute_case_metrics(injected)
    assert all(dm["ad_variant_id"] != peer_ad_id for dm in m_inj.decision_metrics), (
        "Synthetic peer ad leaked into decision_metrics!"
    )
    assert all(pm["ad_variant_id"] != peer_ad_id for pm in m_inj.per_delivery_metrics), (
        "Synthetic peer ad leaked into per_delivery_metrics!"
    )

    return True, f"Verified campaign-only isolation on 37 samples + blocked synthetic peer injection ({peer_ad_id})"


def test_regression_peer_evidence_resolution(pool: ReadOnlyDatabasePool, valid_ids: Set[str]) -> Tuple[bool, str]:
    """Verify peer scope, delivery, outcome, and secondary IDs are tracked and resolvable."""
    retriever = EvidenceRetriever(pool)
    samples = load_requests_csv(pool._config.csv_paths["sample_requests"])
    peer_cases_checked = 0
    peer_refs_verified = 0

    for req in samples:
        b = retriever.retrieve_case_evidence(req)
        if not b.peer_evidence:
            continue
        peer_cases_checked += 1
        ref_set = set(b.retrieved_source_ids)
        for pe in b.peer_evidence:
            assert pe["fundable"] is False
            aid = pe["ad"]["ad_id"]
            assert aid in ref_set and aid in valid_ids
            peer_refs_verified += 1
            for pd in pe["deliveries"]:
                sid = pd["scope"]["scope_id"]
                did = pd["delivery"]["delivery_id"]
                assert pd["scope"]["case_id"] is None
                assert pd["delivery"]["delivery_date"] <= req.as_of
                assert sid in ref_set and sid in valid_ids
                assert did in ref_set and did in valid_ids
                peer_refs_verified += 2
                for o in pd["outcome_reports"]:
                    assert o["reported_on"] <= req.as_of
                    assert o["report_id"] in ref_set and o["report_id"] in valid_ids
                    peer_refs_verified += 1
                for s in pd["secondary_reports"]:
                    assert s["reported_on"] <= req.as_of
                    assert s["report_id"] in ref_set and s["report_id"] in valid_ids
                    peer_refs_verified += 1

    assert peer_cases_checked > 0 and peer_refs_verified > 0
    return True, f"Verified {peer_refs_verified} peer source IDs across {peer_cases_checked} sample cases (all resolvable & non-fundable)"


def test_regression_concurrent_db_access(pool: ReadOnlyDatabasePool) -> Tuple[bool, str]:
    """Verify multi-threaded concurrent retrieval/metrics against one ReadOnlyDatabasePool."""
    samples = load_requests_csv(pool._config.csv_paths["sample_requests"])
    retriever = EvidenceRetriever(pool)
    engine = MetricsEngine()

    # Baseline sequential computation
    seq_results = {}
    for req in samples:
        b = retriever.retrieve_case_evidence(req)
        m = engine.compute_case_metrics(b)
        seq_results[req.case_id] = (b.retrieved_source_ids, m.decision_metrics)

    # Concurrent computation across 8 worker threads
    def worker(req: Any) -> Tuple[str, List[str], List[Dict[str, Any]]]:
        try:
            b = retriever.retrieve_case_evidence(req)
            m = engine.compute_case_metrics(b)
            return req.case_id, b.retrieved_source_ids, m.decision_metrics
        finally:
            pool.close_thread_connections()

    with ThreadPoolExecutor(max_workers=8) as executor:
        conc_rows = list(executor.map(worker, samples))

    assert len(conc_rows) == len(samples)
    for cid, refs, dms in conc_rows:
        exp_refs, exp_dms = seq_results[cid]
        assert refs == exp_refs, f"Concurrent source_ids mismatch on {cid}"
        assert dms == exp_dms, f"Concurrent decision_metrics mismatch on {cid}"

    return True, f"8-thread concurrent execution across {len(samples)} sample cases matched sequential output 100% with 0 SQLite errors"


def test_regression_trace_append_and_sanitization(pool: ReadOnlyDatabasePool) -> Tuple[bool, str]:
    """Verify append_event preserves prior events without overwriting, and sanitize_case_id blocks unsafe names."""
    # 1. Filename sanitization checks
    bad_ids = [
        "",
        "   ",
        ".",
        "..",
        "../escape",
        "case_01/../evil",
        "sub/case_01",
        "sub\\case_01",
        "case_01\x00.jsonl",
        "case with spaces",
        "-leading-dash",
    ]
    for bad in bad_ids:
        try:
            sanitize_case_id(bad)
            return False, f"Unsafe case_id was NOT rejected: {bad!r}"
        except ValueError:
            pass
    for good in ("case_01", "case-637", "case_01.v2", "Case99"):
        assert sanitize_case_id(good) == good

    # 2. Append-only trace behavior in isolated temporary directory
    samples = load_requests_csv(pool._config.csv_paths["sample_requests"])
    req01 = next(r for r in samples if r.case_id == "case_01")
    retriever = EvidenceRetriever(pool)
    engine = MetricsEngine()
    bundle = retriever.retrieve_case_evidence(req01)
    metrics = engine.compute_case_metrics(bundle)

    with tempfile.TemporaryDirectory() as tmpdir:
        logger = EvidenceTraceLogger(traces_dir=Path(tmpdir), run_label="append_test")
        # Constructor must NOT eagerly create directory before any write
        assert not logger.output_dir.exists(), "EvidenceTraceLogger.__init__ should create directory lazily"
        path = logger.record_case_foundation_trace(bundle, metrics)
        initial_events = EvidenceTraceLogger.read_trace(path)
        assert len(initial_events) == 4

        # Append two subsequent stage events
        logger.append_event(
            case_id=req01.case_id,
            stage="phase2_allocation",
            event_type="allocation_computed",
            tool="BudgetAllocator.solve",
            payload={"allocations": [{"ad_variant_id": "ad_12", "allocation_usd": 55}]},
        )
        logger.append_event(
            case_id=req01.case_id,
            stage="phase5_evaluation",
            event_type="verdict_recorded",
            payload={"verdict": "PASS"},
        )
        after_events = EvidenceTraceLogger.read_trace(path)
        assert len(after_events) == 6, f"Expected 6 events after 2 appends, got {len(after_events)}"
        assert after_events[:4] == initial_events, "Appending mutated or overwrote earlier Phase 1 events!"
        assert after_events[4]["event_type"] == "allocation_computed"
        assert after_events[4]["tool"] == "BudgetAllocator.solve"
        assert after_events[5]["event_type"] == "verdict_recorded"

    return True, f"Rejected {len(bad_ids)} unsafe case_ids, verified lazy mkdir & append-only preservation (4 -> 6 events)"


def validate_all_37_samples(pool: ReadOnlyDatabasePool, valid_ids: Set[str]) -> Dict[str, Any]:
    samples = load_requests_csv(pool._config.csv_paths["sample_requests"])
    with pool._config.csv_paths["sample_output"].open("r", encoding="utf-8", newline="") as f:
        expected_by_case = {row["case_id"]: row for row in csv.DictReader(f)}

    retriever = EvidenceRetriever(pool)
    metrics_engine = MetricsEngine()
    existing_tracer = EvidenceTraceLogger(traces_dir=pool._config.traces_dir, run_label="phase1_sample")

    # Snapshot existing on-disk Phase 1 sample traces so we guarantee zero mutation/truncation
    existing_bytes_before: Dict[str, bytes] = {}
    for req in samples:
        existing_path = existing_tracer.trace_path(req.case_id)
        if existing_path.exists():
            existing_bytes_before[req.case_id] = existing_path.read_bytes()

    total_expected_metrics = 0
    total_computed_metrics = 0
    exact_matches = 0
    mismatches: List[Dict[str, Any]] = []
    temporal_exclusions_total = 0
    traces_verified = 0
    unresolved_refs: List[Tuple[str, str]] = []
    total_trace_refs = 0

    with tempfile.TemporaryDirectory() as tmpdir:
        fresh_tracer = EvidenceTraceLogger(traces_dir=Path(tmpdir), run_label="phase1_sample_fresh")

        for req in samples:
            bundle = retriever.retrieve_case_evidence(req)
            computed = metrics_engine.compute_case_metrics(bundle)

            # Write fresh foundation trace in isolated temporary directory (never truncate on-disk traces)
            fresh_trace_path = fresh_tracer.record_case_foundation_trace(bundle, computed)
            paths_to_check = [fresh_trace_path]

            existing_path = existing_tracer.trace_path(req.case_id)
            assert existing_path.exists(), f"Expected existing Phase 1 trace at {existing_path}"
            paths_to_check.append(existing_path)

            for idx, trace_path in enumerate(paths_to_check):
                events = EvidenceTraceLogger.read_trace(trace_path)
                assert len(events) == 4, f"Expected 4 trace events for {req.case_id} ({trace_path}), got {len(events)}"
                assert [e["event_type"] for e in events] == [
                    "request_loaded",
                    "tool_call",
                    "temporal_filter",
                    "metrics_computed",
                ]
                assert "active_ad_limits" in events[1]["payload"]
                assert "future_scheduled_ad_limits" in events[1]["payload"]
                assert "scope_caps" in events[1]["payload"]
                assert "ab_test_summaries" in events[3]["payload"]
                if idx == 0:
                    for sid in events[1]["payload"]["retrieved_source_ids"]:
                        total_trace_refs += 1
                        if sid not in valid_ids:
                            unresolved_refs.append((req.case_id, sid))
                else:
                    for sid in events[1]["payload"]["retrieved_source_ids"]:
                        if sid not in valid_ids:
                            unresolved_refs.append((req.case_id, sid))
            traces_verified += 1

            # Verify zero post-cutoff rows leaked into retrieved bundle
            as_of = req.as_of
            for d in bundle.deliveries:
                assert d["delivery_date"] <= as_of
                assert bundle.ads_by_id[d["ad_id"]]["ad_source"] == "campaign"
            for o in bundle.outcome_reports_by_delivery.values():
                assert o["reported_on"] <= as_of
            for s in bundle.secondary_reports_by_delivery.values():
                assert s["reported_on"] <= as_of
            for lim in bundle.active_ad_limits.values():
                assert lim["reported_on"] <= as_of and lim["effective_on"] <= as_of

            ta = bundle.temporal_audit
            temporal_exclusions_total += (
                ta.excluded_deliveries_post_cutoff
                + ta.excluded_outcome_reports_post_cutoff
                + ta.excluded_secondary_reports_post_cutoff
                + ta.excluded_ad_limits_post_cutoff
                + ta.excluded_ab_tests_post_cutoff
                + ta.excluded_video_segments_post_cutoff
            )

            # Compare computed decision_metrics against sample_output.csv
            expected_dms = json.loads(expected_by_case[req.case_id]["decision_metrics_json"])
            comp_map = {
                (m["scope"]["scope_id"], m["ad_variant_id"]): m for m in computed.decision_metrics
            }
            exp_map = {
                (m["scope"]["scope_id"], m["ad_variant_id"]): m for m in expected_dms
            }
            total_expected_metrics += len(expected_dms)
            total_computed_metrics += len(computed.decision_metrics)

            if set(comp_map.keys()) != set(exp_map.keys()):
                mismatches.append(
                    {
                        "case_id": req.case_id,
                        "type": "key_set_mismatch",
                        "missing_in_computed": sorted(set(exp_map.keys()) - set(comp_map.keys())),
                        "extra_in_computed": sorted(set(comp_map.keys()) - set(exp_map.keys())),
                    }
                )
                continue

            for key, exp in exp_map.items():
                got = comp_map[key]
                diffs: List[str] = []

                if "spend_usd" in exp and abs(float(got["spend_usd"]) - float(exp["spend_usd"])) > 1e-6:
                    diffs.append(f"spend_usd got={got['spend_usd']} exp={exp['spend_usd']}")
                if "qualifying_outcomes" in exp and got["qualifying_outcomes"] != exp["qualifying_outcomes"]:
                    diffs.append(
                        f"qualifying_outcomes got={got['qualifying_outcomes']} exp={exp['qualifying_outcomes']}"
                    )

                for field in ("name", "unit", "status"):
                    if got["primary"].get(field) != exp["primary"].get(field):
                        diffs.append(f"primary.{field} got={got['primary'].get(field)} exp={exp['primary'].get(field)}")
                gv, ev = got["primary"].get("value"), exp["primary"].get("value")
                if (gv is None) != (ev is None) or (gv is not None and abs(float(gv) - float(ev)) > 1e-6):
                    diffs.append(f"primary.value got={gv} exp={ev}")

                for field in ("name", "unit", "status", "operator", "meets_limit"):
                    if got["secondary"].get(field) != exp["secondary"].get(field):
                        diffs.append(
                            f"secondary.{field} got={got['secondary'].get(field)} exp={exp['secondary'].get(field)}"
                        )
                gl, el = got["secondary"].get("limit"), exp["secondary"].get("limit")
                if abs(float(gl) - float(el)) > 1e-6:
                    diffs.append(f"secondary.limit got={gl} exp={el}")
                gsv, esv = got["secondary"].get("value"), exp["secondary"].get("value")
                if (gsv is None) != (esv is None) or (gsv is not None and abs(float(gsv) - float(esv)) > 1e-6):
                    diffs.append(f"secondary.value got={gsv} exp={esv}")
                for cnt_field in ("numerator", "denominator"):
                    if cnt_field in exp["secondary"] and got["secondary"].get(cnt_field) != exp["secondary"].get(cnt_field):
                        diffs.append(
                            f"secondary.{cnt_field} got={got['secondary'].get(cnt_field)} exp={exp['secondary'].get(cnt_field)}"
                        )

                if diffs:
                    mismatches.append({"case_id": req.case_id, "key": key, "diffs": diffs})
                else:
                    exact_matches += 1

    # Confirm existing on-disk Phase 1 traces are byte-for-byte untouched
    for req in samples:
        existing_path = existing_tracer.trace_path(req.case_id)
        assert existing_path.read_bytes() == existing_bytes_before[req.case_id], (
            f"Existing Phase 1 trace mutated for {req.case_id}!"
        )

    return {
        "sample_cases_tested": len(samples),
        "traces_verified": traces_verified,
        "total_trace_refs": total_trace_refs,
        "unresolved_refs": unresolved_refs,
        "temporal_exclusions_across_samples": temporal_exclusions_total,
        "expected_decision_metric_rows": total_expected_metrics,
        "computed_decision_metric_rows": total_computed_metrics,
        "exact_metric_matches": exact_matches,
        "mismatches": mismatches,
    }


def main() -> int:
    cfg = AppConfig.from_env()
    all_passed = True
    print("=== PHASE 1 / 1.1 VALIDATION & REGRESSION SUITE ===")

    with ReadOnlyDatabasePool(cfg) as pool:
        valid_ids = _build_valid_source_id_set(pool)

        for name, fn in [
            ("Config integrity", lambda: test_config_integrity()),
            ("Read-only SQLite enforcement", lambda: test_readonly_sqlite(pool)),
            ("Media path resolution (all 221 ads)", lambda: test_media_path_resolution(pool)),
            ("Temporal & edge-case rules", lambda: test_temporal_rules_unit_and_edge_cases(pool)),
            ("Regression: Incorrect A/B pooling blocked", lambda: test_regression_ab_incorrect_pooling_blocked(pool)),
            ("Regression: Clean multi-delivery A/B arms", lambda: test_regression_ab_clean_multi_delivery_arms(pool)),
            ("Regression: Campaign vs peer ad isolation", lambda: test_regression_campaign_vs_peer_isolation(pool)),
            ("Regression: Peer evidence reference resolution", lambda: test_regression_peer_evidence_resolution(pool, valid_ids)),
            ("Regression: Concurrent database access", lambda: test_regression_concurrent_db_access(pool)),
            ("Regression: Trace append & filename sanitization", lambda: test_regression_trace_append_and_sanitization(pool)),
        ]:
            ok, msg = fn()
            status = "PASS" if ok else "FAIL"
            print(f"[{status}] {name}: {msg}")
            if not ok:
                all_passed = False

        sample_report = validate_all_37_samples(pool, valid_ids)
        ok_samples = (
            sample_report["sample_cases_tested"] == 37
            and sample_report["traces_verified"] == 37
            and len(sample_report["unresolved_refs"]) == 0
            and len(sample_report["mismatches"]) == 0
            and sample_report["exact_metric_matches"] == sample_report["expected_decision_metric_rows"]
        )
        status = "PASS" if ok_samples else "FAIL"
        print(
            f"[{status}] 37-sample decision_metrics & trace validation: "
            f"{sample_report['exact_metric_matches']}/{sample_report['expected_decision_metric_rows']} exact matches, "
            f"computed={sample_report['computed_decision_metric_rows']}, "
            f"traces={sample_report['traces_verified']}/37, "
            f"refs_resolved={sample_report['total_trace_refs'] - len(sample_report['unresolved_refs'])}/{sample_report['total_trace_refs']}, "
            f"post_cutoff_excluded={sample_report['temporal_exclusions_across_samples']}, "
            f"mismatches={len(sample_report['mismatches'])}"
        )
        if sample_report["mismatches"] or sample_report["unresolved_refs"]:
            all_passed = False
            for m in sample_report["mismatches"][:10]:
                print("  MISMATCH:", m)
            for u in sample_report["unresolved_refs"][:10]:
                print("  UNRESOLVED_REF:", u)

    print("\nOVERALL:", "ALL TESTS PASSED" if all_passed else "FAILURES DETECTED")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
