"""Phase 3 Multimodal Creative Evidence Indexing — Validation & Adversarial Suite.

Verifies all 12 mandatory Phase 3 testing requirements:
1. All 88 media assets under `dataset/media/` are discovered.
2. Every media path resolves safely (and traversal/symlink/executable escapes are rejected).
3. Every advertisement-to-asset relationship in `ads.sqlite` (221 ads, 240 links, 6 carousels, 8 text-only) is accounted for.
4. Shared assets (and byte-identical duplicates) are inspected only once (84 unique hashes for 88 paths / 240 links).
5. Image and video records use the correct inspection types, provenance fields, and visual_facts vs interpretations split.
6. Video observations include valid timestamps strictly within `[0, duration_ms]` and never falsely claim audio transcription.
7. OCR uncertainty is represented honestly (`not_detected` != `confirmed_absent`, uncertain OCR -> conservative review).
8. Missing, empty, corrupt, and unsafe media files are explicitly recorded as failures (never silently skipped).
9. Re-indexing with unchanged hashes reuses 100% of cached results (`fresh_inspections_executed == 0`).
10. Changed asset hashes and bumped `inspector_version` invalidate only the affected cache entries.
11. Phase 2 files and sample traces are completely untouched and uncoupled.
12. Zero funding, ranking, or allocation decisions are generated anywhere in the index.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from code.config import AppConfig
from code.tools.creative_compliance import (
    CLASS_HUMAN_REVIEW,
    CLASS_MISSING_EVIDENCE,
    CLASS_PLACEMENT_MISMATCH,
    CLASS_PROHIBITED_ELEMENT,
    CLASS_REQUIRED_TEXT,
    CreativeComplianceEvaluator,
    VALID_CLASSIFICATIONS,
)
from code.tools.creative_indexer import CreativeAssetIndexer, DEFAULT_CREATIVE_INDEX_DIR
from code.tools.db_tools import ReadOnlyDatabasePool
from code.tools.media_inspector import (
    MediaFileNotFoundError,
    MediaInspector,
    MediaPathSecurityError,
    validate_media_path,
)


def _snapshot_tree_hashes(paths: List[Path]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for p in paths:
        if p.is_file():
            out[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file():
                    out[str(child)] = hashlib.sha256(child.read_bytes()).hexdigest()
    return out


def _assert_provenance(prop: Dict[str, Any], label: str) -> None:
    required_keys = (
        "value",
        "source_asset_path",
        "asset_id",
        "inspection_method",
        "evidence",
        "timestamp_ms",
        "confidence",
        "observation_type",
    )
    for k in required_keys:
        assert k in prop, f"Missing provenance key {k!r} in {label}"
    assert prop["observation_type"] in ("directly_observed", "inferred"), (
        f"Invalid observation_type={prop['observation_type']!r} in {label}"
    )
    assert 0.0 <= float(prop["confidence"]) <= 1.0, f"Confidence out of range in {label}"


def test_1_and_3_discovery_and_ad_relationships(manifest: Dict[str, Any]) -> Tuple[bool, str]:
    indexer = CreativeAssetIndexer(index_dir=DEFAULT_CREATIVE_INDEX_DIR)
    discovered = indexer.discover_media_files()
    assert len(discovered) == 88, f"Expected 88 media files on disk, found {len(discovered)}"

    stats = manifest["stats"]
    assert stats["total_paths_discovered_on_disk"] == 88
    assert stats["total_paths_processed"] == 88
    assert stats["images_path_count"] == 60
    assert stats["videos_path_count"] == 28
    assert stats["failed_inspections"] == 0

    # Verify all 221 ads & 240 links accounted for in ad_relationships.json
    rels = json.loads((DEFAULT_CREATIVE_INDEX_DIR / "ad_relationships.json").read_text(encoding="utf-8"))
    assert len(rels) == 221, f"Expected 221 ads in ad_relationships.json, got {len(rels)}"
    media_ads = [r for r in rels if r["has_media"]]
    text_only_ads = [r for r in rels if not r["has_media"]]
    carousel_ads = [r for r in rels if r["is_carousel"]]
    total_links = sum(len(r["assets"]) for r in rels)

    assert len(media_ads) == 213
    assert len(text_only_ads) == 8
    assert len(carousel_ads) == 6
    assert total_links == 240
    for r in media_ads:
        for asset_ref in r["assets"]:
            assert asset_ref["indexed_in_run"] is True
            assert asset_ref["content_hash"] in manifest["hash_to_paths"]
            assert asset_ref["asset_id"] is not None

    return True, "Discovered 88/88 assets (60 jpg, 28 mp4) and accounted for 221/221 ads (213 media, 6 carousels, 8 text-only, 240 links)"


def test_2_safe_media_path_validation(manifest: Dict[str, Any]) -> Tuple[bool, str]:
    # 1. All 88 real paths resolve cleanly
    for rel in sorted(manifest["path_to_hash"].keys()):
        norm, resolved, mtype = validate_media_path(rel)
        assert norm == rel
        assert resolved.is_file()
        assert mtype in ("image", "video")

    # 2. Traversal, absolute paths, null bytes, unsupported executable extensions MUST fail
    unsafe_inputs = [
        "",
        "   ",
        "../ads.sqlite",
        "media/../../AGENTS.md",
        "/etc/passwd",
        "media/amul/nashik-scooping-parlour-1931441694681199.jpg\x00.png",
        "media/../../code/tools/allocator.py",
    ]
    for bad in unsafe_inputs:
        raised = False
        try:
            validate_media_path(bad)
        except MediaPathSecurityError:
            raised = True
        assert raised, f"Unsafe media path was NOT rejected: {bad!r}"

    # 3. Symlink escaping permitted_media_dir & unsupported executable file inside media_dir
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        media_dir = tmp / "dataset" / "media"
        media_dir.mkdir(parents=True)
        outside = tmp / "secret.jpg"
        outside.write_bytes(b"\xff\xd8\xff\xd9")
        link_path = media_dir / "escape.jpg"
        os.symlink(outside, link_path)

        raised_sym = False
        try:
            validate_media_path("media/escape.jpg", dataset_dir=tmp / "dataset", permitted_media_dir=media_dir)
        except MediaPathSecurityError:
            raised_sym = True
        assert raised_sym, "Symlink escaping permitted_media_dir was NOT rejected!"

        exec_file = media_dir / "payload.sh"
        exec_file.write_text("#!/bin/sh\necho nope\n", encoding="utf-8")
        raised_ext = False
        try:
            validate_media_path("media/payload.sh", dataset_dir=tmp / "dataset", permitted_media_dir=media_dir)
        except MediaPathSecurityError:
            raised_ext = True
        assert raised_ext, "Unsupported executable file extension was NOT rejected!"

    return True, "Validated 88/88 safe paths and rejected traversal, absolute, null-byte, symlink-escape, and executable paths"


def test_4_shared_and_duplicate_assets_inspected_once(manifest: Dict[str, Any]) -> Tuple[bool, str]:
    stats = manifest["stats"]
    # 88 paths contain 4 exact byte-identical pairs -> 84 unique SHA-256 content hashes!
    assert stats["unique_content_hashes"] == 84, f"Expected 84 unique hashes, got {stats['unique_content_hashes']}"
    assert stats["successful_unique_inspections"] == 84
    assert stats["images_unique_count"] == 56
    assert stats["videos_unique_count"] == 28
    assert stats["deduplicated_in_run_reuses"] == 4

    # Verify fresh build in isolated temp dir executes EXACTLY 84 inspections for 88 paths / 240 links
    with tempfile.TemporaryDirectory() as tmpdir:
        rep_paths = [
            "media/flipkart/apparel-first-order-2747340085716616.jpg",  # shared by 9 ads!
            "media/ikea/wall-anchoring-dresser-1642332730796213.jpg",
            "media/ikea/wall-anchoring-family-safety-1471885648118788-preview-1642332730796213.jpg",  # byte-identical!
        ]
        idx = CreativeAssetIndexer(index_dir=Path(tmpdir) / "dedup_test", inspection_mode="local")
        m = idx.build_index(subset_paths=rep_paths)
        assert m["stats"]["fresh_inspections_executed"] == 2
        assert m["stats"]["deduplicated_in_run_reuses"] == 1
        flip_rec = idx.load_asset_by_path("media/flipkart/apparel-first-order-2747340085716616.jpg")
        assert len(flip_rec["asset_metadata"]["linked_ad_ids"]) == 9
        assert flip_rec["asset_metadata"]["shared_by_multiple_ads"] is True

    return True, "Verified 84 unique content hashes inspected once across 88 paths & 240 ad links (including 9-ad shared asset & 4 byte-identical pairs)"


def test_5_and_6_inspection_types_provenance_and_video_timestamps(manifest: Dict[str, Any]) -> Tuple[bool, str]:
    indexer = CreativeAssetIndexer(index_dir=DEFAULT_CREATIVE_INDEX_DIR)
    img_checked = 0
    vid_checked = 0
    total_frame_obs = 0
    total_scene_cuts = 0

    for chash in sorted(manifest["hash_to_paths"].keys()):
        rec = indexer.load_asset_by_hash(chash)
        meta = rec["asset_metadata"]
        assert meta["status"] == "success"
        assert "visual_facts" in rec and "interpretations" in rec
        assert "ocr_evidence" in rec and "brand_product_evidence" in rec and "unresolved_observations" in rec

        vf = rec["visual_facts"]
        inter = rec["interpretations"]

        if meta["media_type"] == "image":
            img_checked += 1
            for key in ("dimensions", "format_and_size", "luminance_and_contrast", "dominant_colors", "embedded_metadata_text"):
                _assert_provenance(vf[key], f"{meta['asset_id']}.visual_facts.{key}")
                assert vf[key]["observation_type"] == "directly_observed"
            dims = vf["dimensions"]["value"]
            assert dims["width"] > 0 and dims["height"] > 0 and dims["aspect_ratio"] > 0
            for key in ("composition_and_layout", "cropping_or_obscured_concern", "multi_panel_or_carousel_composition"):
                _assert_provenance(inter[key], f"{meta['asset_id']}.interpretations.{key}")
                assert inter[key]["observation_type"] == "inferred"
            assert "video_stream" not in vf
        elif meta["media_type"] == "video":
            vid_checked += 1
            _assert_provenance(vf["video_stream"], f"{meta['asset_id']}.visual_facts.video_stream")
            _assert_provenance(vf["audio_stream"], f"{meta['asset_id']}.visual_facts.audio_stream")
            vinfo = vf["video_stream"]["value"]
            ainfo = vf["audio_stream"]["value"]
            dur_ms = vinfo["duration_ms"]
            assert vinfo["width"] > 0 and vinfo["height"] > 0 and dur_ms > 0 and vinfo["frame_rate_fps"] > 0
            # Never claim speech/audio transcription when only container/loudness/frames were inspected
            assert ainfo["audio_transcript_inspected"] is False
            assert ainfo["audio_transcript"] is None
            assert len(vf["representative_frames"]) >= 1, f"Video {meta['asset_id']} missing representative frames"
            for fr in vf["representative_frames"]:
                _assert_provenance(fr, f"{meta['asset_id']}.representative_frame")
                ts = fr["timestamp_ms"]
                assert isinstance(ts, int) and 0 <= ts <= dur_ms, f"Invalid frame timestamp {ts} (dur={dur_ms})"
                total_frame_obs += 1
            for sc in vf["scene_changes"]:
                _assert_provenance(sc, f"{meta['asset_id']}.scene_change")
                ts = sc["timestamp_ms"]
                assert isinstance(ts, int) and 0 <= ts <= dur_ms, f"Invalid scene timestamp {ts} (dur={dur_ms})"
                total_scene_cuts += 1
            for key in ("pacing_and_transitions", "mute_autoplay_readiness"):
                _assert_provenance(inter[key], f"{meta['asset_id']}.interpretations.{key}")
                assert inter[key]["observation_type"] == "inferred"
            assert "dimensions" not in vf
        else:
            raise AssertionError(f"Unexpected media_type={meta['media_type']!r}")

    assert img_checked == 56 and vid_checked == 28

    # Also verify Gemini multimodal video enrichment path using deterministic stub transport (no live key needed)
    def stub_gemini_video(_payload: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": json.dumps(
                                    {
                                        "visible_objects": ["purple gift graphic", "search bar"],
                                        "visible_people": [],
                                        "visible_products": ["Cadbury chocolate bar"],
                                        "visible_setting": "purple animated graphic background",
                                        "ocr_text_blocks": [
                                            {"text": "Cadbury Secret Santa", "confidence": 0.94, "legibility": "clear", "timestamp_ms": 500},
                                            {"text": "send a bar secretly", "confidence": 0.55, "legibility": "uncertain", "timestamp_ms": 999999},
                                        ],
                                        "visible_logos_brands": [{"name": "Cadbury", "confidence": 0.92, "timestamp_ms": 500}],
                                        "composition_summary": "Centered bold typography on purple backdrop.",
                                        "cropping_concern": {"flagged": False, "details": None, "confidence": 0.9},
                                        "frame_observations": [
                                            {
                                                "timestamp_ms": 500,
                                                "visual_summary": "Gift promise graphic visible in first second.",
                                                "on_screen_text": ["Cadbury Secret Santa"],
                                                "visible_elements": ["gift graphic"],
                                                "confidence": 0.9,
                                            }
                                        ],
                                        "unresolved_notes": ["Small footer disclaimer text too blurry to verify."],
                                    }
                                )
                            }
                        ]
                    }
                }
            ]
        }

    g_inspector = MediaInspector(inspection_mode="gemini", gemini_transport_fn=stub_gemini_video)
    g_rec = g_inspector.inspect_asset("media/cadbury/secret-santa-shushing-santa-10s-4489686971290814.mp4")
    dur_ms = g_rec["visual_facts"]["video_stream"]["value"]["duration_ms"]
    assert g_rec["visual_facts"]["audio_stream"]["value"]["audio_transcript_inspected"] is False
    # Out-of-bounds stub timestamp 999999 MUST be clamped to duration_ms
    assert all(0 <= b["timestamp_ms"] <= dur_ms for b in g_rec["ocr_evidence"]["text_blocks"])
    assert g_rec["ocr_evidence"]["status"] == "uncertain"  # Because second block has conf=0.55!

    return (
        True,
        f"Verified 56 unique images + 28 unique videos ({total_frame_obs} valid frame timestamps, {total_scene_cuts} scene cuts, 0 false audio transcript claims, Gemini stub clamped timestamps)",
    )


def test_7_ocr_uncertainty_and_compliance_honesty(manifest: Dict[str, Any]) -> Tuple[bool, str]:
    indexer = CreativeAssetIndexer(index_dir=DEFAULT_CREATIVE_INDEX_DIR)
    evaluator = CreativeComplianceEvaluator()

    # 1. Under local_media_probe, OCR MUST be unavailable_offline + not_detected (NEVER confirmed_absent)
    sample_rec = indexer.load_asset_by_path("media/amul/nashik-scooping-parlour-1931441694681199.jpg")
    assert sample_rec["ocr_evidence"]["status"] == "unavailable_offline"
    assert sample_rec["ocr_evidence"]["detection_status"] == "not_detected"
    assert sample_rec["ocr_evidence"]["detection_status"] != "confirmed_absent"
    assert sample_rec["brand_product_evidence"]["detection_status"] == "not_detected"
    assert len(sample_rec["unresolved_observations"]) >= 2

    # 2. Compliance evaluation with offline/missing OCR MUST NOT assume compliance
    ad_row = {
        "ad_id": "ad_test_1",
        "campaign_id": "campaign_test",
        "ad_source": "campaign",
        "ad_copy": "Check out our edition.",
        "cta": "Learn More",
        "media_path": "media/amul/nashik-scooping-parlour-1931441694681199.jpg",
    }
    req_txt = 'The visible cover must be the general edition, with no "for Financial Services" label, and must show "General Edition".'
    crec_offline = evaluator.evaluate_ad_requirement(
        ad_row=ad_row,
        asset_records=[sample_rec],
        requirement_text=req_txt,
        requirement_source_id="lim_test_1",
        scope_id="scope_test",
    )
    assert crec_offline["original_requirement_text"] == req_txt
    assert crec_offline["authorizes_funding"] is False
    assert CLASS_MISSING_EVIDENCE in crec_offline["classifications"]
    assert CLASS_HUMAN_REVIEW in crec_offline["classifications"]
    assert all(f["detection_status"] != "confirmed_absent" for f in crec_offline["findings"])

    # 3. Uncertain low-confidence OCR matching required or prohibited text MUST trigger human_review_required (never silent pass!)
    uncertain_rec = json.loads(json.dumps(sample_rec))
    uncertain_rec["ocr_evidence"] = {
        "status": "uncertain",
        "detection_status": "uncertain",
        "text_blocks": [
            {"text": "General Edition", "confidence": 0.45, "legibility": "uncertain", "timestamp_ms": None},
            {"text": "for Financial Services", "confidence": 0.40, "legibility": "uncertain", "timestamp_ms": None},
        ],
    }
    uncertain_rec["brand_product_evidence"] = {"status": "observed", "detection_status": "detected", "logos_detected": [], "products_detected": [], "visual_elements_detected": []}
    crec_uncertain = evaluator.evaluate_ad_requirement(
        ad_row=ad_row,
        asset_records=[uncertain_rec],
        requirement_text=req_txt,
        requirement_source_id="lim_test_2",
    )
    assert CLASS_HUMAN_REVIEW in crec_uncertain["classifications"]
    assert CLASS_REQUIRED_TEXT not in crec_uncertain["classifications"]
    assert any(f["detection_status"] == "uncertain" for f in crec_uncertain["findings"])

    # 4. High-confidence clear OCR matching prohibited text MUST emit prohibited_text_or_visual_element_present
    clear_prohib_rec = json.loads(json.dumps(uncertain_rec))
    clear_prohib_rec["ocr_evidence"] = {
        "status": "observed",
        "detection_status": "detected",
        "text_blocks": [
            {"text": "for Financial Services", "confidence": 0.96, "legibility": "clear", "timestamp_ms": None},
        ],
    }
    crec_prohib = evaluator.evaluate_ad_requirement(
        ad_row=ad_row,
        asset_records=[clear_prohib_rec],
        requirement_text=req_txt,
        requirement_source_id="lim_test_3",
    )
    assert CLASS_PROHIBITED_ELEMENT in crec_prohib["classifications"]
    assert crec_prohib["authorizes_funding"] is False

    # 5. Verify all generated compliance records in code/creative_index/compliance_evidence.json use valid classifications
    all_comp = json.loads((DEFAULT_CREATIVE_INDEX_DIR / "compliance_evidence.json").read_text(encoding="utf-8"))
    assert len(all_comp) > 0
    for c in all_comp:
        assert c["authorizes_funding"] is False
        assert bool(c["original_requirement_text"])
        for cls_name in c["classifications"]:
            assert cls_name in VALID_CLASSIFICATIONS

    return True, f"Verified honest OCR uncertainty, not_detected!=confirmed_absent, conservative review, and {len(all_comp)} structured compliance records"


def test_8_missing_and_corrupt_media_reported() -> Tuple[bool, str]:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        ds = tmp / "dataset"
        media_dir = ds / "media" / "testbrand"
        media_dir.mkdir(parents=True)

        # Create valid, empty, corrupt jpg, and corrupt mp4
        valid_jpg = media_dir / "valid.jpg"
        shutil.copy2(REPO_ROOT / "dataset/media/amul/nashik-scooping-parlour-1931441694681199.jpg", valid_jpg)
        empty_jpg = media_dir / "empty.jpg"
        empty_jpg.write_bytes(b"")
        corrupt_jpg = media_dir / "corrupt.jpg"
        corrupt_jpg.write_bytes(b"NOT_A_REAL_JPEG_HEADER_000000")
        corrupt_mp4 = media_dir / "corrupt.mp4"
        corrupt_mp4.write_bytes(b"NOT_A_REAL_MP4_CONTAINER_0000")

        idx = CreativeAssetIndexer(
            index_dir=tmp / "idx_failures",
            dataset_dir=ds,
            permitted_media_dir=media_dir.parent,
            inspection_mode="local",
        )
        m = idx.build_index(
            extra_paths_to_validate=[
                "media/testbrand/missing.jpg",
                "../escape.jpg",
            ],
            include_compliance=False,
        )
        assert m["stats"]["successful_unique_inspections"] == 1
        assert m["stats"]["failed_inspections"] == 5
        reasons = {f["asset_metadata"]["failure_reason"] for f in m["failed_inspections"]}
        expected_reasons = {
            "empty_media_file",
            "corrupt_or_unreadable_image",
            "corrupt_or_unreadable_video",
            "missing_media_file",
            "unsafe_media_path",
        }
        assert reasons == expected_reasons, f"Mismatch failure reasons: got={reasons}, expected={expected_reasons}"

    return True, "Recorded all 5 failure modes (empty, corrupt jpg, corrupt mp4, missing file, unsafe traversal) without skipping"


def test_9_and_10_cache_reuse_and_hash_invalidation() -> Tuple[bool, str]:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        ds = tmp / "dataset"
        media_dir = ds / "media" / "brand"
        media_dir.mkdir(parents=True)
        img_a = media_dir / "a.jpg"
        img_b = media_dir / "b.jpg"
        shutil.copy2(REPO_ROOT / "dataset/media/amul/nashik-scooping-parlour-1931441694681199.jpg", img_a)
        shutil.copy2(REPO_ROOT / "dataset/media/amul/parbhani-parlour-1705825387657865.jpg", img_b)

        index_dir = tmp / "cache_test_index"
        idx1 = CreativeAssetIndexer(
            index_dir=index_dir,
            dataset_dir=ds,
            permitted_media_dir=media_dir.parent,
            inspection_mode="local",
            inspector_version="v1_test",
        )
        # Run 1: Cold cache -> 2 fresh inspections
        m1 = idx1.build_index(include_compliance=False)
        assert m1["stats"]["fresh_inspections_executed"] == 2
        assert m1["stats"]["cache_hits_reused"] == 0
        hash_a_before = m1["path_to_hash"]["media/brand/a.jpg"]
        hash_b_before = m1["path_to_hash"]["media/brand/b.jpg"]

        # Run 2: Unchanged hashes -> 0 fresh inspections, 2 cache hits
        m2 = idx1.build_index(include_compliance=False)
        assert m2["stats"]["fresh_inspections_executed"] == 0
        assert m2["stats"]["cache_hits_reused"] == 2

        # Run 3: Mutate ONLY img_a bytes (replace with a different valid jpg) -> 1 fresh inspection, 1 cache hit!
        shutil.copy2(REPO_ROOT / "dataset/media/apple/android-trade-in-1059952120380116.jpg", img_a)
        m3 = idx1.build_index(include_compliance=False)
        assert m3["stats"]["fresh_inspections_executed"] == 1
        assert m3["stats"]["cache_hits_reused"] == 1
        assert m3["path_to_hash"]["media/brand/a.jpg"] != hash_a_before
        assert m3["path_to_hash"]["media/brand/b.jpg"] == hash_b_before

        # Run 4: Bump inspector_version -> invalidates both cached entries and re-indexes cleanly
        idx_v2 = CreativeAssetIndexer(
            index_dir=index_dir,
            dataset_dir=ds,
            permitted_media_dir=media_dir.parent,
            inspection_mode="local",
            inspector_version="v2_test",
        )
        m4 = idx_v2.build_index(include_compliance=False)
        assert m4["stats"]["fresh_inspections_executed"] == 2
        assert m4["stats"]["cache_hits_reused"] == 0

    # Also verify full production index re-run achieves 84/84 cache hits (0 fresh inspections)
    prod_idx = CreativeAssetIndexer(index_dir=DEFAULT_CREATIVE_INDEX_DIR, inspection_mode="auto")
    prod_m2 = prod_idx.build_index()
    assert prod_m2["stats"]["fresh_inspections_executed"] == 0
    assert prod_m2["stats"]["cache_hits_reused"] == 84
    assert prod_m2["stats"]["deduplicated_in_run_reuses"] == 4

    return True, "Verified 84/84 production cache reuse, selective single-asset hash invalidation, and version-bump invalidation"


def test_11_and_12_phase2_isolation_and_no_funding_decisions(
    phase2_hashes_before: Dict[str, str],
) -> Tuple[bool, str]:
    # 11. Verify Phase 2 files and sample traces are byte-for-byte unchanged
    phase2_watch = [
        REPO_ROOT / "code" / "tools" / "allocator.py",
        REPO_ROOT / "code" / "tools" / "metrics_engine.py",
        REPO_ROOT / "code" / "tools" / "evidence_retriever.py",
        REPO_ROOT / "code" / "tools" / "db_tools.py",
        REPO_ROOT / "code" / "tools" / "trace_logger.py",
        REPO_ROOT / "code" / "config.py",
        REPO_ROOT / "code" / "traces" / "phase1_sample",
        REPO_ROOT / "code" / "traces" / "phase2_sample",
    ]
    after = _snapshot_tree_hashes(phase2_watch)
    assert after == phase2_hashes_before, "Phase 1/2 files or traces were modified during Phase 3!"

    # 12. Scan every JSON file in code/creative_index/ for forbidden funding/allocation keys
    forbidden_keys = {
        "allocations",
        "allocations_json",
        "allocation_usd",
        "unallocated_budget_usd",
        "budget_usd",
        "selected_allocations",
        "funding_decision",
        "ranking_score",
    }

    def scan_obj(obj: Any, path_str: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in forbidden_keys:
                    raise AssertionError(f"Forbidden allocation/funding key {k!r} found at {path_str}")
                if k == "authorizes_funding" and v is not False:
                    raise AssertionError(f"authorizes_funding must always be False at {path_str}")
                scan_obj(v, f"{path_str}.{k}")
        elif isinstance(obj, list):
            for i, item in enumerate(obj):
                scan_obj(item, f"{path_str}[{i}]")

    scanned_files = 0
    for jf in sorted(DEFAULT_CREATIVE_INDEX_DIR.rglob("*.json")):
        data = json.loads(jf.read_text(encoding="utf-8"))
        scan_obj(data, jf.name)
        scanned_files += 1
    assert scanned_files == 87, f"Expected 87 JSON files (3 top-level + 84 assets), scanned {scanned_files}"

    return True, f"Verified Phase 1/2 files & 74 traces untouched and 0 funding/allocation keys across all {scanned_files} creative_index JSON files"


def main() -> int:
    print("=== PHASE 3 MULTIMODAL CREATIVE EVIDENCE INDEXING VALIDATION SUITE ===")
    phase2_watch = [
        REPO_ROOT / "code" / "tools" / "allocator.py",
        REPO_ROOT / "code" / "tools" / "metrics_engine.py",
        REPO_ROOT / "code" / "tools" / "evidence_retriever.py",
        REPO_ROOT / "code" / "tools" / "db_tools.py",
        REPO_ROOT / "code" / "tools" / "trace_logger.py",
        REPO_ROOT / "code" / "config.py",
        REPO_ROOT / "code" / "traces" / "phase1_sample",
        REPO_ROOT / "code" / "traces" / "phase2_sample",
    ]
    phase2_hashes_before = _snapshot_tree_hashes(phase2_watch)

    manifest_path = DEFAULT_CREATIVE_INDEX_DIR / "index.json"
    assert manifest_path.is_file(), f"Creative index manifest not found at {manifest_path}; run creative_indexer first."
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    all_passed = True
    for name, fn in [
        ("1 & 3. All 88 assets discovered & 221 ad relationships mapped", lambda: test_1_and_3_discovery_and_ad_relationships(manifest)),
        ("2. Safe media path resolution & traversal/symlink/exec rejection", lambda: test_2_safe_media_path_validation(manifest)),
        ("4. Shared & byte-identical assets inspected once (84 unique hashes)", lambda: test_4_shared_and_duplicate_assets_inspected_once(manifest)),
        ("5 & 6. Image/video types, provenance & valid video timestamps", lambda: test_5_and_6_inspection_types_provenance_and_video_timestamps(manifest)),
        ("7. Honest OCR uncertainty & conservative compliance evidence", lambda: test_7_ocr_uncertainty_and_compliance_honesty(manifest)),
        ("8. Missing, empty, corrupt & unsafe media failures recorded", lambda: test_8_missing_and_corrupt_media_reported()),
        ("9 & 10. Cache hit reuse & hash/version invalidation", lambda: test_9_and_10_cache_reuse_and_hash_invalidation()),
        ("11 & 12. Phase 2 isolation & zero funding/allocation decisions", lambda: test_11_and_12_phase2_isolation_and_no_funding_decisions(phase2_hashes_before)),
    ]:
        ok, msg = fn()
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {msg}")
        if not ok:
            all_passed = False

    print("\nOVERALL:", "ALL TESTS PASSED" if all_passed else "FAILURES DETECTED")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
