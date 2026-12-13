"""Auditable content-hash-keyed multimodal creative asset indexer and cache.

Discovers media assets under `dataset/media/`, links every advertisement in
`dataset/ads.sqlite` (221 ads: single-asset, carousel, and text-only), inspects
each unique SHA-256 content hash exactly once, caches results under
`code/creative_index/`, invalidates cleanly when asset bytes or inspection
version/mode change, and attaches structured compliance evidence from
`ad_limits.sqlite` and `case_scopes.sqlite`.

Strict Phase 3 boundaries:
- Read-only against `dataset/` (never modifies media or SQLite databases).
- Completely separate from Phase 2 (`code/tools/allocator.py` untouched).
- Never produces funding, ranking, or budget-allocation decisions.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from code.config import AppConfig, CODE_DIR
from code.tools.creative_compliance import (
    CreativeComplianceEvaluator,
    is_creative_compliance_reason,
)
from code.tools.db_tools import ReadOnlyDatabasePool, parse_media_paths
from code.tools.media_inspector import (
    INSPECTOR_VERSION,
    MediaFileNotFoundError,
    MediaInspector,
    MediaPathSecurityError,
    compute_file_sha256,
    validate_media_path,
)


DEFAULT_CREATIVE_INDEX_DIR: Path = CODE_DIR / "creative_index"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_json_atomic(path: Path, data: Any) -> None:
    """Write deterministic UTF-8 JSON to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    tmp_path.replace(path)


class CreativeAssetIndexer:
    """Persistent, content-hash-deduplicated creative evidence index builder."""

    def __init__(
        self,
        *,
        config: Optional[AppConfig] = None,
        index_dir: Optional[Path] = None,
        dataset_dir: Optional[Path] = None,
        permitted_media_dir: Optional[Path] = None,
        inspector: Optional[MediaInspector] = None,
        inspection_mode: str = "auto",
        inspector_version: str = INSPECTOR_VERSION,
    ) -> None:
        self._config = config or AppConfig.from_env()
        self._dataset_dir = (dataset_dir or self._config.dataset_dir).resolve()
        self._permitted_media_dir = (permitted_media_dir or (self._dataset_dir / "media")).resolve()
        self._index_dir = (index_dir or DEFAULT_CREATIVE_INDEX_DIR).resolve()
        self._assets_dir = self._index_dir / "assets"
        self._inspector = inspector or MediaInspector(
            config=self._config,
            dataset_dir=self._dataset_dir,
            permitted_media_dir=self._permitted_media_dir,
            inspection_mode=inspection_mode,
            inspector_version=inspector_version,
        )
        self._compliance = CreativeComplianceEvaluator()

    @property
    def index_dir(self) -> Path:
        return self._index_dir

    @property
    def inspector(self) -> MediaInspector:
        return self._inspector

    def discover_media_files(self) -> List[str]:
        """Discover all files under `permitted_media_dir`, returning sorted dataset-relative paths."""
        if not self._permitted_media_dir.is_dir():
            return []
        ds_root = self._dataset_dir
        found: List[str] = []
        for path in sorted(self._permitted_media_dir.rglob("*")):
            if not path.is_file():
                continue
            try:
                rel = path.resolve().relative_to(ds_root).as_posix()
            except ValueError:
                rel = "media/" + path.resolve().relative_to(self._permitted_media_dir).as_posix()
            found.append(rel)
        return found

    def _asset_cache_path(self, content_hash: str) -> Path:
        return self._assets_dir / f"{content_hash}.json"

    def _load_valid_cache_entry(self, content_hash: str) -> Optional[Dict[str, Any]]:
        """Return cached asset record iff content_hash, inspector_version, inspection_mode, and status match."""
        cache_path = self._asset_cache_path(content_hash)
        if not cache_path.is_file():
            return None
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        meta = cached.get("asset_metadata") or {}
        if (
            meta.get("content_hash") == content_hash
            and meta.get("inspector_version") == self._inspector.version
            and meta.get("inspection_mode") == self._inspector.mode
            and meta.get("status") == "success"
        ):
            return cached
        return None

    def _load_db_metadata(
        self, pool: Optional[ReadOnlyDatabasePool]
    ) -> Tuple[
        List[Dict[str, Any]],
        Dict[str, List[Tuple[int, int]]],
        Dict[str, List[str]],
        List[Dict[str, Any]],
    ]:
        """Load read-only ad rows, video segment time windows, ad channels, and creative ad_limits."""
        if pool is None:
            return [], {}, {}, []

        ads = pool.query_all("ads", "SELECT * FROM ads ORDER BY ad_id")

        # Map delivery_id -> (ad_id, scope_id) to link video segments and channels to ads
        deliveries = pool.query_all("delivery_report", "SELECT delivery_id, scope_id, ad_id FROM delivery_report")
        delivery_to_ad: Dict[str, str] = {d["delivery_id"]: d["ad_id"] for d in deliveries}
        scope_rows = pool.query_all("case_scopes", "SELECT scope_id, channel FROM case_scopes")
        scope_to_channel: Dict[str, str] = {s["scope_id"]: s["channel"] for s in scope_rows}

        ad_channels: Dict[str, set[str]] = defaultdict(set)
        for d in deliveries:
            ch = scope_to_channel.get(d["scope_id"])
            if ch:
                ad_channels[d["ad_id"]].add(ch)

        # Map ad_id -> sorted distinct (segment_start_ms, segment_end_ms) windows
        seg_rows = pool.query_all(
            "video_segment_metrics",
            "SELECT delivery_id, segment_start_ms, segment_end_ms FROM video_segment_metrics ORDER BY segment_start_ms",
        )
        ad_seg_windows: Dict[str, set[Tuple[int, int]]] = defaultdict(set)
        for s in seg_rows:
            aid = delivery_to_ad.get(s["delivery_id"])
            if aid:
                ad_seg_windows[aid].add((int(s["segment_start_ms"]), int(s["segment_end_ms"])))

        # Load creative-related ad_limits rows (preserving original reason text verbatim)
        all_limits = pool.query_all(
            "ad_limits",
            "SELECT limit_id, scope_id, ad_id, effective_on, reported_on, reason FROM ad_limits ORDER BY limit_id",
        )
        creative_limits = []
        for lim in all_limits:
            if is_creative_compliance_reason(lim.get("reason")):
                lim_copy = dict(lim)
                lim_copy["channel"] = scope_to_channel.get(lim["scope_id"])
                creative_limits.append(lim_copy)

        return (
            ads,
            {k: sorted(v) for k, v in ad_seg_windows.items()},
            {k: sorted(v) for k, v in ad_channels.items()},
            creative_limits,
        )

    def build_index(
        self,
        *,
        pool: Optional[ReadOnlyDatabasePool] = None,
        subset_paths: Optional[Sequence[str]] = None,
        extra_paths_to_validate: Optional[Sequence[str]] = None,
        force_reindex: bool = False,
        include_compliance: bool = True,
    ) -> Dict[str, Any]:
        """Discover, hash, inspect (with cache reuse), link ads, and persist index artifacts.

        Args:
            pool: Optional open `ReadOnlyDatabasePool`. If omitted and `dataset/ads.sqlite`
                exists under `self._dataset_dir`, opens one temporarily in read-only mode.
            subset_paths: Optional subset of relative media paths for representative validation
                runs prior to full-inventory indexing.
            extra_paths_to_validate: Optional additional paths (e.g. missing/unsafe paths in tests)
                that must be inspected and recorded as failures rather than skipped.
            force_reindex: If True, bypasses cache reuse and re-inspects unique hashes.
            include_compliance: If True, computes structured compliance evidence for creative
                `ad_limits.reason` records and placement orientation diagnostics.
        """
        own_pool = False
        active_pool = pool
        if active_pool is None and (self._dataset_dir / "ads.sqlite").is_file():
            cfg = AppConfig(
                repo_root=self._config.repo_root,
                dataset_dir=self._dataset_dir,
                traces_dir=self._config.traces_dir,
                cache_dir=self._config.cache_dir,
                evaluation_dir=self._config.evaluation_dir,
                sqlite_paths={k: self._dataset_dir / p.name for k, p in self._config.sqlite_paths.items()},
                csv_paths=self._config.csv_paths,
                llm=self._config.llm,
            )
            active_pool = ReadOnlyDatabasePool(cfg)
            own_pool = True

        try:
            ads, ad_seg_windows, ad_channels, creative_limits = self._load_db_metadata(active_pool)
        finally:
            if own_pool and active_pool is not None:
                active_pool.close()

        # 1. Determine target media paths
        discovered_files = self.discover_media_files()
        if subset_paths is not None:
            target_paths = list(dict.fromkeys(subset_paths))
        else:
            target_paths = list(discovered_files)

        # Map path -> linked ad_ids from ads.sqlite
        path_to_ads: Dict[str, List[str]] = defaultdict(list)
        ad_by_id: Dict[str, Dict[str, Any]] = {}
        ad_to_paths: Dict[str, List[str]] = {}
        text_only_ads: List[str] = []
        carousel_ads: List[str] = []

        for ad in ads:
            aid = ad["ad_id"]
            ad_by_id[aid] = ad
            mpaths = parse_media_paths(ad.get("media_path"))
            ad_to_paths[aid] = mpaths
            if not mpaths:
                text_only_ads.append(aid)
            else:
                if len(mpaths) > 1:
                    carousel_ads.append(aid)
                for mp in mpaths:
                    path_to_ads[mp].append(aid)

        # Ensure any DB-referenced path missing from disk is also inspected so failures are recorded
        if subset_paths is None:
            for mp in sorted(path_to_ads.keys()):
                if mp not in target_paths:
                    target_paths.append(mp)
        if extra_paths_to_validate:
            for ep in extra_paths_to_validate:
                if ep not in target_paths:
                    target_paths.append(ep)

        # 2. Hash & inspect each unique content hash ONCE (with persistent cache reuse)
        records_by_hash: Dict[str, Dict[str, Any]] = {}
        path_to_hash: Dict[str, str] = {}
        hash_to_paths: Dict[str, List[str]] = defaultdict(list)
        failed_records: List[Dict[str, Any]] = []

        stats = {
            "total_paths_discovered_on_disk": len(discovered_files),
            "total_paths_processed": len(target_paths),
            "unique_content_hashes": 0,
            "fresh_inspections_executed": 0,
            "cache_hits_reused": 0,
            "deduplicated_in_run_reuses": 0,
            "successful_unique_inspections": 0,
            "failed_inspections": 0,
            "images_unique_count": 0,
            "videos_unique_count": 0,
            "images_path_count": 0,
            "videos_path_count": 0,
        }

        for raw_path in target_paths:
            # First validate path & hash to check cache before running expensive media probes
            try:
                rel_path, abs_path, media_type = validate_media_path(
                    raw_path,
                    dataset_dir=self._dataset_dir,
                    permitted_media_dir=self._permitted_media_dir,
                )
            except (MediaPathSecurityError, MediaFileNotFoundError):
                # Record failure via inspector (never silently skip)
                fail_rec = self._inspector.inspect_asset(raw_path)
                failed_records.append(fail_rec)
                stats["failed_inspections"] += 1
                continue

            if media_type == "image":
                stats["images_path_count"] += 1
            else:
                stats["videos_path_count"] += 1

            content_hash = compute_file_sha256(abs_path)
            path_to_hash[rel_path] = content_hash
            if rel_path not in hash_to_paths[content_hash]:
                hash_to_paths[content_hash].append(rel_path)

            # In-run deduplication for exact byte-identical files across distinct paths
            if content_hash in records_by_hash:
                stats["deduplicated_in_run_reuses"] += 1
                continue

            # Persistent cache lookup
            cached = None if force_reindex else self._load_valid_cache_entry(content_hash)
            if cached is not None:
                records_by_hash[content_hash] = cached
                stats["cache_hits_reused"] += 1
                continue

            # Aggregate video segment windows from all ads sharing this path (if video)
            seg_windows: List[Tuple[int, int]] = []
            if media_type == "video":
                win_set: set[Tuple[int, int]] = set()
                for aid in path_to_ads.get(rel_path, []):
                    for w in ad_seg_windows.get(aid, []):
                        win_set.add(w)
                seg_windows = sorted(win_set)

            rec = self._inspector.inspect_asset(rel_path, video_segment_windows_ms=seg_windows or None)
            stats["fresh_inspections_executed"] += 1
            if rec["asset_metadata"].get("status") == "success":
                records_by_hash[content_hash] = rec
            else:
                failed_records.append(rec)
                stats["failed_inspections"] += 1

        # 3. Attach complete linked_paths & linked_ad_ids to every unique asset record and persist
        self._assets_dir.mkdir(parents=True, exist_ok=True)
        unresolved_summary_by_category: Dict[str, int] = defaultdict(int)

        for content_hash, rec in sorted(records_by_hash.items()):
            linked_paths = sorted(hash_to_paths[content_hash])
            linked_ads = sorted({aid for lp in linked_paths for aid in path_to_ads.get(lp, [])})
            rec["asset_metadata"]["linked_paths"] = linked_paths
            rec["asset_metadata"]["linked_ad_ids"] = linked_ads
            rec["asset_metadata"]["shared_by_multiple_ads"] = len(linked_ads) > 1
            rec["asset_metadata"]["byte_identical_path_count"] = len(linked_paths)
            _write_json_atomic(self._asset_cache_path(content_hash), rec)

            stats["successful_unique_inspections"] += 1
            mtype = rec["asset_metadata"].get("media_type")
            if mtype == "image":
                stats["images_unique_count"] += 1
            elif mtype == "video":
                stats["videos_unique_count"] += 1
            for u in rec.get("unresolved_observations", []):
                unresolved_summary_by_category[str(u.get("category", "unknown"))] += 1

        stats["unique_content_hashes"] = len(records_by_hash)

        # 4. Build complete advertisement-to-asset relationship registry
        ad_relationships: List[Dict[str, Any]] = []
        target_path_set = set(path_to_hash.keys())
        for ad in ads:
            aid = ad["ad_id"]
            mpaths = ad_to_paths[aid]
            asset_refs = []
            for idx, mp in enumerate(mpaths):
                chash = path_to_hash.get(mp)
                rec = records_by_hash.get(chash) if chash else None
                asset_refs.append(
                    {
                        "order_index": idx,
                        "relative_path": mp,
                        "content_hash": chash,
                        "asset_id": rec["asset_metadata"]["asset_id"] if rec else None,
                        "media_type": rec["asset_metadata"]["media_type"] if rec else None,
                        "indexed_in_run": mp in target_path_set,
                    }
                )
            ad_relationships.append(
                {
                    "ad_id": aid,
                    "campaign_id": ad["campaign_id"],
                    "brand": ad["brand"],
                    "ad_source": ad["ad_source"],
                    "cta": ad.get("cta"),
                    "has_media": len(mpaths) > 0,
                    "is_carousel": len(mpaths) > 1,
                    "media_count": len(mpaths),
                    "observed_channels": ad_channels.get(aid, []),
                    "assets": asset_refs,
                }
            )

        # 5. Generate structured compliance evidence records (zero funding authority!)
        compliance_records: List[Dict[str, Any]] = []
        compliance_class_counts: Dict[str, int] = defaultdict(int)
        if include_compliance and ads:
            # Evaluate creative ad_limits requirements for ads whose media were indexed (or text-only ads in full run)
            seen_req_keys: set[Tuple[str, str, str]] = set()
            for lim in creative_limits:
                aid = lim["ad_id"]
                ad_row = ad_by_id.get(aid)
                if not ad_row:
                    continue
                mpaths = ad_to_paths.get(aid, [])
                if subset_paths is not None and mpaths and not any(mp in target_path_set for mp in mpaths):
                    continue
                req_key = (lim["limit_id"], lim["scope_id"], aid)
                if req_key in seen_req_keys:
                    continue
                seen_req_keys.add(req_key)

                linked_recs = [
                    records_by_hash[path_to_hash[mp]]
                    for mp in mpaths
                    if mp in path_to_hash and path_to_hash[mp] in records_by_hash
                ]
                crec = self._compliance.evaluate_ad_requirement(
                    ad_row=ad_row,
                    asset_records=linked_recs,
                    requirement_text=lim["reason"],
                    requirement_source_id=lim["limit_id"],
                    scope_id=lim["scope_id"],
                    channel=lim.get("channel"),
                    effective_on=lim.get("effective_on"),
                    reported_on=lim.get("reported_on"),
                )
                compliance_records.append(crec)
                for cls_name in crec["classifications"]:
                    compliance_class_counts[cls_name] += 1

            # Also emit standalone channel aspect-ratio placement mismatch diagnostics
            for ad in ads:
                aid = ad["ad_id"]
                mpaths = ad_to_paths[aid]
                linked_recs = [
                    records_by_hash[path_to_hash[mp]]
                    for mp in mpaths
                    if mp in path_to_hash and path_to_hash[mp] in records_by_hash
                ]
                if not linked_recs:
                    continue
                p_recs = self._compliance.evaluate_placement_compatibility(
                    ad_row=ad,
                    asset_records=linked_recs,
                    channels=ad_channels.get(aid, []),
                )
                for prec in p_recs:
                    compliance_records.append(prec)
                    for cls_name in prec["classifications"]:
                        compliance_class_counts[cls_name] += 1

        # 6. Persist manifest, relationships, and compliance evidence
        manifest: Dict[str, Any] = {
            "index_schema_version": "phase3_creative_index_v1",
            "inspector_version": self._inspector.version,
            "inspection_mode": self._inspector.mode,
            "generated_at": _utc_now_iso(),
            "capabilities": self._inspector.capabilities.to_dict(),
            "is_subset_run": subset_paths is not None,
            "stats": stats,
            "ad_coverage": {
                "total_ads": len(ads),
                "ads_with_media": len(ads) - len(text_only_ads),
                "text_only_ads_count": len(text_only_ads),
                "carousel_ads_count": len(carousel_ads),
                "total_ad_asset_links": sum(len(v) for v in ad_to_paths.values()),
                "shared_asset_paths_count": sum(1 for v in path_to_ads.values() if len(v) > 1),
            },
            "compliance_summary": {
                "total_compliance_records": len(compliance_records),
                "creative_ad_limit_rows_evaluated": sum(
                    1 for r in compliance_records if not str(r["requirement_source_id"]).startswith("channel_placement:")
                ),
                "placement_mismatch_records": sum(
                    1 for r in compliance_records if str(r["requirement_source_id"]).startswith("channel_placement:")
                ),
                "classification_counts": dict(sorted(compliance_class_counts.items())),
                "records_requiring_review": sum(1 for r in compliance_records if r["requires_human_or_multimodal_review"]),
                "authorizes_funding": False,
            },
            "unresolved_observations_summary": dict(sorted(unresolved_summary_by_category.items())),
            "path_to_hash": dict(sorted(path_to_hash.items())),
            "hash_to_paths": {h: sorted(ps) for h, ps in sorted(hash_to_paths.items())},
            "failed_inspections": failed_records,
        }

        _write_json_atomic(self._index_dir / "index.json", manifest)
        _write_json_atomic(self._index_dir / "ad_relationships.json", ad_relationships)
        _write_json_atomic(self._index_dir / "compliance_evidence.json", compliance_records)

        return manifest

    def load_index_manifest(self) -> Dict[str, Any]:
        return json.loads((self._index_dir / "index.json").read_text(encoding="utf-8"))

    def load_asset_by_hash(self, content_hash: str) -> Dict[str, Any]:
        return json.loads(self._asset_cache_path(content_hash).read_text(encoding="utf-8"))

    def load_asset_by_path(self, relative_path: str) -> Dict[str, Any]:
        manifest = self.load_index_manifest()
        chash = manifest["path_to_hash"][relative_path]
        return self.load_asset_by_hash(chash)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build Phase 3 multimodal creative evidence index.")
    parser.add_argument("--mode", choices=("auto", "local", "gemini"), default="auto")
    parser.add_argument("--force", action="store_true", help="Force re-inspection even if cached.")
    parser.add_argument("--subset", type=int, default=None, help="Inspect only first N discovered files.")
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_CREATIVE_INDEX_DIR)
    args = parser.parse_args(argv)

    indexer = CreativeAssetIndexer(index_dir=args.index_dir, inspection_mode=args.mode)
    subset_paths = indexer.discover_media_files()[: args.subset] if args.subset else None
    manifest = indexer.build_index(subset_paths=subset_paths, force_reindex=args.force)
    print(json.dumps({"stats": manifest["stats"], "ad_coverage": manifest["ad_coverage"], "compliance_summary": manifest["compliance_summary"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
