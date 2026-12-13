"""Auditable multimodal creative media inspector for Phase 3.

Extracts structured, provenance-tagged visual and technical evidence from image
and video assets under `dataset/media/` without modifying source media or making
any funding/allocation decisions.

Inspection backends:
- `local_media_probe`: Deterministic, offline-capable probe using ImageMagick
  (`identify`/`convert`) and FFmpeg (`ffprobe`/`ffmpeg`) with pure-Python stdlib
  header fallbacks. Directly observes exact dimensions, aspect ratio, format,
  file size, embedded metadata, color/luminance statistics, video duration,
  frame rate, codec, audio stream presence/volume (never claiming speech
  transcription), scene-change timestamps, and representative frame metrics.
  Honestly flags pixel-level OCR and semantic object/logo recognition as
  `unavailable_offline` (`not_detected`, never `confirmed_absent`).
- `gemini_multimodal_v1`: Optional Google Gemini multimodal vision backend
  configured via `AppConfig.llm` (`GEMINI_API_KEY` env var, configurable Flash
  model, default `gemini-4-hydrogen`). Sends inline image bytes or
  FFmpeg-extracted timestamped video keyframes to extract directly observed
  objects, people, products, settings, verbatim on-screen OCR text with
  confidence, logos/brands, composition, cropping, and multi-panel indicators.
  Never claims audio transcription when only video frames are analyzed, and
  never fabricates outputs when the API key is missing.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import mimetypes
import re
import shutil
import struct
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from code.config import AppConfig, DATASET_DIR, MEDIA_DIR


INSPECTOR_VERSION = "phase3_media_inspector_v1"

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv"}

_MIME_BY_EXT = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".mkv": "video/x-matroska",
}

_STANDARD_ASPECT_BUCKETS: List[Tuple[str, float]] = [
    ("1:1", 1.0),
    ("4:5", 0.8),
    ("3:4", 0.75),
    ("9:16", 9.0 / 16.0),
    ("16:9", 16.0 / 9.0),
    ("4:3", 4.0 / 3.0),
    ("3:2", 1.5),
    ("2:3", 2.0 / 3.0),
]


class MediaPathSecurityError(ValueError):
    """Raised when a media path attempts directory traversal or escapes permitted_media_dir."""


class MediaFileNotFoundError(FileNotFoundError):
    """Raised when a validated media path does not exist as a regular file."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def compute_file_sha256(file_path: Path) -> str:
    """Compute streaming SHA-256 hex digest without modifying source file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def make_asset_id(content_hash: str) -> str:
    """Derive a stable, content-addressable asset identifier from a SHA-256 hex digest."""
    return f"asset_{content_hash[:16]}"


def classify_aspect_ratio(width: int, height: int) -> Dict[str, Any]:
    """Compute exact numeric aspect ratio, closest standard bucket, and orientation."""
    if width <= 0 or height <= 0:
        return {
            "aspect_ratio": None,
            "aspect_ratio_label": "unknown",
            "orientation": "unknown",
            "bucket_deviation_pct": None,
        }
    ratio = width / float(height)
    if abs(ratio - 1.0) <= 0.03:
        orientation = "square"
    elif ratio < 1.0:
        orientation = "portrait"
    else:
        orientation = "landscape"

    best_label = f"{width}:{height}"
    best_dev = float("inf")
    for label, target in _STANDARD_ASPECT_BUCKETS:
        dev = abs(ratio - target) / target
        if dev < best_dev:
            best_dev = dev
            best_label = label

    label_out = best_label if best_dev <= 0.06 else f"custom_{round(ratio, 3)}"
    return {
        "aspect_ratio": round(ratio, 4),
        "aspect_ratio_label": label_out,
        "orientation": orientation,
        "bucket_deviation_pct": round(best_dev * 100.0, 2),
    }


def make_evidence_property(
    *,
    value: Any,
    source_asset_path: str,
    asset_id: str,
    inspection_method: str,
    evidence: str,
    observation_type: str,
    confidence: float,
    timestamp_ms: Optional[int] = None,
    uncertainty_note: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a provenance-complete creative evidence property record."""
    if observation_type not in ("directly_observed", "inferred"):
        raise ValueError(f"Invalid observation_type={observation_type!r}")
    clamped_conf = round(max(0.0, min(1.0, float(confidence))), 3)
    record: Dict[str, Any] = {
        "value": value,
        "source_asset_path": source_asset_path,
        "asset_id": asset_id,
        "inspection_method": inspection_method,
        "evidence": evidence,
        "timestamp_ms": timestamp_ms,
        "confidence": clamped_conf,
        "observation_type": observation_type,
    }
    if uncertainty_note is not None:
        record["uncertainty_note"] = uncertainty_note
    return record


def validate_media_path(
    raw_path: str,
    *,
    dataset_dir: Path = DATASET_DIR,
    permitted_media_dir: Optional[Path] = None,
) -> Tuple[str, Path, str]:
    """Validate that a media path stays strictly inside `permitted_media_dir`.

    Never executes the file. Rejects null bytes, `..` segments, absolute escapes,
    symlinks resolving outside `permitted_media_dir`, and unsupported file extensions.

    Returns:
        Tuple of `(normalized_relative_path, resolved_absolute_path, media_type)`.
    """
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise MediaPathSecurityError(f"Empty or non-string media path: {raw_path!r}")
    if "\x00" in raw_path:
        raise MediaPathSecurityError(f"Null byte in media path: {raw_path!r}")

    media_root = (permitted_media_dir or (dataset_dir / "media")).resolve()
    ds_root = dataset_dir.resolve()

    cleaned = raw_path.strip().replace("\\", "/")
    if cleaned.startswith("/") or re.match(r"^[A-Za-z]:/", cleaned):
        raise MediaPathSecurityError(f"Absolute path not permitted for media reference: {raw_path!r}")

    raw_parts = [p for p in cleaned.split("/") if p not in ("", ".")]
    if any(p == ".." for p in raw_parts):
        raise MediaPathSecurityError(f"Path traversal ('..') rejected: {raw_path!r}")

    # Allow both "media/brand/file.jpg" (relative to dataset_dir) and "brand/file.jpg" (relative to media_root)
    if raw_parts and raw_parts[0] == "media":
        candidate = ds_root.joinpath(*raw_parts)
    else:
        candidate = media_root.joinpath(*raw_parts)

    resolved = candidate.resolve()
    try:
        resolved.relative_to(media_root)
    except ValueError as exc:
        raise MediaPathSecurityError(
            f"Resolved path {resolved} escapes permitted media directory {media_root}"
        ) from exc

    if not resolved.exists():
        raise MediaFileNotFoundError(f"Media file does not exist: {raw_path!r} -> {resolved}")
    if not resolved.is_file():
        raise MediaPathSecurityError(f"Media path is not a regular file: {resolved}")

    ext = resolved.suffix.lower()
    if ext in SUPPORTED_IMAGE_EXTENSIONS:
        media_type = "image"
    elif ext in SUPPORTED_VIDEO_EXTENSIONS:
        media_type = "video"
    else:
        raise MediaPathSecurityError(f"Unsupported media file extension {ext!r} for {raw_path!r}")

    try:
        rel_str = resolved.relative_to(ds_root).as_posix()
    except ValueError:
        rel_str = "media/" + resolved.relative_to(media_root).as_posix()

    return rel_str, resolved, media_type


def _parse_jpeg_dimensions_stdlib(file_path: Path) -> Optional[Tuple[int, int]]:
    """Pure-Python fallback parser for JPEG SOF markers (used only if ImageMagick unavailable)."""
    data = file_path.read_bytes()
    if len(data) < 4 or data[0:2] != b"\xff\xd8":
        return None
    idx = 2
    n = len(data)
    sof_markers = {
        0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
        0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF,
    }
    while idx + 3 < n:
        if data[idx] != 0xFF:
            idx += 1
            continue
        while idx < n and data[idx] == 0xFF:
            idx += 1
        if idx >= n:
            break
        marker = data[idx]
        idx += 1
        if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
            continue
        if idx + 2 > n:
            break
        seg_len = struct.unpack(">H", data[idx : idx + 2])[0]
        if seg_len < 2 or idx + seg_len > n:
            break
        if marker in sof_markers and seg_len >= 7:
            height, width = struct.unpack(">HH", data[idx + 3 : idx + 7])
            return int(width), int(height)
        idx += seg_len
    return None


def _parse_rational(rate_str: Optional[str]) -> Optional[float]:
    if not rate_str or rate_str in ("0/0", "N/A"):
        return None
    if "/" in rate_str:
        num_s, den_s = rate_str.split("/", 1)
        try:
            num, den = float(num_s), float(den_s)
            return round(num / den, 3) if den > 0 else None
        except ValueError:
            return None
    try:
        return round(float(rate_str), 3)
    except ValueError:
        return None


def _run_tool(cmd: Sequence[str], timeout_sec: int = 25) -> subprocess.CompletedProcess[str]:
    """Execute a safe argument-list CLI probe command (never shell=True)."""
    return subprocess.run(
        list(cmd),
        shell=False,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )


@dataclass(frozen=True)
class InspectionCapabilities:
    """Snapshot of multimodal and local media inspection tools available at runtime."""

    has_identify: bool
    has_convert: bool
    has_ffprobe: bool
    has_ffmpeg: bool
    has_tesseract: bool
    has_gemini_api_key: bool
    gemini_model: str

    @classmethod
    def detect(cls, config: Optional[AppConfig] = None) -> "InspectionCapabilities":
        cfg = config or AppConfig.from_env()
        return cls(
            has_identify=shutil.which("identify") is not None,
            has_convert=shutil.which("convert") is not None,
            has_ffprobe=shutil.which("ffprobe") is not None,
            has_ffmpeg=shutil.which("ffmpeg") is not None,
            has_tesseract=shutil.which("tesseract") is not None,
            has_gemini_api_key=bool(cfg.llm.get_api_key()),
            gemini_model=cfg.llm.model,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "has_identify": self.has_identify,
            "has_convert": self.has_convert,
            "has_ffprobe": self.has_ffprobe,
            "has_ffmpeg": self.has_ffmpeg,
            "has_tesseract": self.has_tesseract,
            "has_gemini_api_key": self.has_gemini_api_key,
            "gemini_model": self.gemini_model,
        }


def _build_failure_record(
    *,
    source_asset_path: str,
    content_hash: Optional[str],
    media_type: str,
    file_size_bytes: Optional[int],
    inspection_mode: str,
    failure_reason: str,
    error_details: str,
    inspector_version: str = INSPECTOR_VERSION,
) -> Dict[str, Any]:
    asset_id = make_asset_id(content_hash) if content_hash else f"asset_failed_{hashlib.sha256(source_asset_path.encode('utf-8')).hexdigest()[:12]}"
    return {
        "asset_metadata": {
            "asset_id": asset_id,
            "content_hash": content_hash,
            "source_asset_path": source_asset_path,
            "linked_paths": [source_asset_path],
            "media_type": media_type,
            "format": None,
            "mime_type": _MIME_BY_EXT.get(Path(source_asset_path).suffix.lower()),
            "file_size_bytes": file_size_bytes,
            "inspector_version": inspector_version,
            "inspection_mode": inspection_mode,
            "inspected_at": _utc_now_iso(),
            "status": "failed",
            "failure_reason": failure_reason,
            "error_details": error_details,
        },
        "visual_facts": {},
        "interpretations": {},
        "ocr_evidence": {
            "status": "failed",
            "detection_status": "not_detected",
            "text_blocks": [],
            "inspection_method": inspection_mode,
            "uncertainty_note": f"Inspection failed ({failure_reason}): {error_details}",
        },
        "brand_product_evidence": {
            "status": "failed",
            "detection_status": "not_detected",
            "logos_detected": [],
            "products_detected": [],
            "visual_elements_detected": [],
            "uncertainty_note": f"Inspection failed ({failure_reason}): {error_details}",
        },
        "unresolved_observations": [
            {
                "category": "inspection_failure",
                "description": f"Asset could not be inspected ({failure_reason}).",
                "reason": error_details,
                "timestamp_ms": None,
                "requires_multimodal_llm_or_human_review": True,
            }
        ],
    }


class MediaInspector:
    """Inspects individual image and video assets with strict provenance and honesty.

    Supports:
    - `inspection_mode="local"`: Always runs deterministic local ImageMagick/FFmpeg probe.
    - `inspection_mode="gemini"`: Runs local probe + Gemini multimodal vision enrichment
      (requires `GEMINI_API_KEY` or an injected `gemini_transport_fn` for tests).
    - `inspection_mode="auto"`: Uses `gemini` when `GEMINI_API_KEY` (or custom transport)
      is configured, otherwise cleanly uses `local_media_probe` with explicit offline
      uncertainty markers (never fabricating OCR or visual semantics).
    """

    def __init__(
        self,
        *,
        config: Optional[AppConfig] = None,
        dataset_dir: Optional[Path] = None,
        permitted_media_dir: Optional[Path] = None,
        inspection_mode: str = "auto",
        inspector_version: str = INSPECTOR_VERSION,
        gemini_transport_fn: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    ) -> None:
        if inspection_mode not in ("auto", "local", "gemini"):
            raise ValueError(f"Invalid inspection_mode={inspection_mode!r}; expected 'auto', 'local', or 'gemini'")
        self._config = config or AppConfig.from_env()
        self._dataset_dir = (dataset_dir or self._config.dataset_dir).resolve()
        self._permitted_media_dir = (permitted_media_dir or (self._dataset_dir / "media")).resolve()
        self._requested_mode = inspection_mode
        self._version = inspector_version
        self._gemini_transport_fn = gemini_transport_fn
        self._capabilities = InspectionCapabilities.detect(self._config)

        if inspection_mode == "local":
            self._effective_mode = "local_media_probe"
        elif inspection_mode == "gemini":
            self._effective_mode = "gemini_multimodal_v1"
        else:
            if self._gemini_transport_fn is not None or self._capabilities.has_gemini_api_key:
                self._effective_mode = "gemini_multimodal_v1"
            else:
                self._effective_mode = "local_media_probe"

    @property
    def version(self) -> str:
        return self._version

    @property
    def mode(self) -> str:
        return self._effective_mode

    @property
    def capabilities(self) -> InspectionCapabilities:
        return self._capabilities

    def inspect_asset(
        self,
        raw_path: str,
        *,
        video_segment_windows_ms: Optional[Sequence[Tuple[int, int]]] = None,
    ) -> Dict[str, Any]:
        """Validate, hash, and inspect one image or video asset, recording any failure cleanly."""
        try:
            rel_path, abs_path, media_type = validate_media_path(
                raw_path,
                dataset_dir=self._dataset_dir,
                permitted_media_dir=self._permitted_media_dir,
            )
        except MediaPathSecurityError as exc:
            return _build_failure_record(
                source_asset_path=str(raw_path),
                content_hash=None,
                media_type="unknown",
                file_size_bytes=None,
                inspection_mode=self._effective_mode,
                failure_reason="unsafe_media_path",
                error_details=str(exc),
                inspector_version=self._version,
            )
        except MediaFileNotFoundError as exc:
            ext = Path(str(raw_path)).suffix.lower()
            guessed = "video" if ext in SUPPORTED_VIDEO_EXTENSIONS else ("image" if ext in SUPPORTED_IMAGE_EXTENSIONS else "unknown")
            return _build_failure_record(
                source_asset_path=str(raw_path),
                content_hash=None,
                media_type=guessed,
                file_size_bytes=None,
                inspection_mode=self._effective_mode,
                failure_reason="missing_media_file",
                error_details=str(exc),
                inspector_version=self._version,
            )

        file_size = abs_path.stat().st_size
        content_hash = compute_file_sha256(abs_path)
        asset_id = make_asset_id(content_hash)

        if file_size == 0:
            return _build_failure_record(
                source_asset_path=rel_path,
                content_hash=content_hash,
                media_type=media_type,
                file_size_bytes=0,
                inspection_mode=self._effective_mode,
                failure_reason="empty_media_file",
                error_details="Media file is 0 bytes.",
                inspector_version=self._version,
            )

        if media_type == "image":
            record = self._inspect_image_local(rel_path, abs_path, content_hash, asset_id, file_size)
        else:
            record = self._inspect_video_local(
                rel_path,
                abs_path,
                content_hash,
                asset_id,
                file_size,
                video_segment_windows_ms=video_segment_windows_ms,
            )

        if record["asset_metadata"]["status"] != "success":
            return record

        # Optional Gemini multimodal enrichment when configured
        if self._effective_mode == "gemini_multimodal_v1":
            self._enrich_with_gemini(record, rel_path, abs_path, media_type, asset_id)

        return record

    # ------------------------------------------------------------------
    # Local Image Inspection
    # ------------------------------------------------------------------
    def _inspect_image_local(
        self,
        rel_path: str,
        abs_path: Path,
        content_hash: str,
        asset_id: str,
        file_size: int,
    ) -> Dict[str, Any]:
        fmt: Optional[str] = None
        width: Optional[int] = None
        height: Optional[int] = None
        colorspace: Optional[str] = None
        bit_depth: Optional[int] = None
        quality: Optional[int] = None
        mean_luma: Optional[float] = None
        stddev_luma: Optional[float] = None
        exif_raw = ""
        method_meta = "imagemagick_identify"

        if self._capabilities.has_identify:
            proc = _run_tool(
                [
                    "identify",
                    "-format",
                    "%m|%w|%h|%[colorspace]|%z|%Q|%[fx:mean*100]|%[fx:standard_deviation*100]|%[comment]|%[exif:*]\n",
                    str(abs_path),
                ]
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                return _build_failure_record(
                    source_asset_path=rel_path,
                    content_hash=content_hash,
                    media_type="image",
                    file_size_bytes=file_size,
                    inspection_mode=self._effective_mode,
                    failure_reason="corrupt_or_unreadable_image",
                    error_details=(proc.stderr or proc.stdout or "identify returned non-zero").strip()[:400],
                    inspector_version=self._version,
                )
            first_line = proc.stdout.splitlines()[0]
            parts = first_line.split("|", 9)
            if len(parts) < 8:
                return _build_failure_record(
                    source_asset_path=rel_path,
                    content_hash=content_hash,
                    media_type="image",
                    file_size_bytes=file_size,
                    inspection_mode=self._effective_mode,
                    failure_reason="corrupt_or_unreadable_image",
                    error_details=f"Unexpected identify output: {first_line[:200]}",
                    inspector_version=self._version,
                )
            try:
                fmt = parts[0].strip()
                width = int(parts[1])
                height = int(parts[2])
                colorspace = parts[3].strip() or None
                bit_depth = int(parts[4]) if parts[4].strip().isdigit() else None
                quality = int(parts[5]) if parts[5].strip().isdigit() else None
                mean_luma = round(float(parts[6]), 2) if parts[6].strip() else None
                stddev_luma = round(float(parts[7]), 2) if parts[7].strip() else None
                comment_txt = parts[8].strip() if len(parts) > 8 else ""
                exif_raw = "\n".join(x for x in (comment_txt, parts[9].strip() if len(parts) > 9 else "") if x)
            except ValueError as exc:
                return _build_failure_record(
                    source_asset_path=rel_path,
                    content_hash=content_hash,
                    media_type="image",
                    file_size_bytes=file_size,
                    inspection_mode=self._effective_mode,
                    failure_reason="corrupt_or_unreadable_image",
                    error_details=f"Failed parsing identify metadata: {exc}",
                    inspector_version=self._version,
                )
        else:
            dims = _parse_jpeg_dimensions_stdlib(abs_path)
            if dims is None:
                return _build_failure_record(
                    source_asset_path=rel_path,
                    content_hash=content_hash,
                    media_type="image",
                    file_size_bytes=file_size,
                    inspection_mode=self._effective_mode,
                    failure_reason="corrupt_or_unreadable_image",
                    error_details="Could not decode image dimensions with stdlib parser.",
                    inspector_version=self._version,
                )
            width, height = dims
            fmt = abs_path.suffix.lstrip(".").upper()
            method_meta = "stdlib_jpeg_header_parser"

        if not width or not height or width <= 0 or height <= 0:
            return _build_failure_record(
                source_asset_path=rel_path,
                content_hash=content_hash,
                media_type="image",
                file_size_bytes=file_size,
                inspection_mode=self._effective_mode,
                failure_reason="invalid_image_dimensions",
                error_details=f"Decoded non-positive dimensions: {width}x{height}",
                inspector_version=self._version,
            )

        aspect_info = classify_aspect_ratio(width, height)
        mime_type = _MIME_BY_EXT.get(abs_path.suffix.lower()) or mimetypes.guess_type(str(abs_path))[0] or "image/jpeg"

        # Dominant colors & lightweight structural edge/panel diagnostics via ImageMagick convert
        dominant_colors = self._probe_image_dominant_colors(abs_path)
        border_diag, panel_diag = self._probe_image_border_and_panel_heuristics(abs_path, width, height)

        visual_facts: Dict[str, Any] = {
            "dimensions": make_evidence_property(
                value={
                    "width": width,
                    "height": height,
                    "aspect_ratio": aspect_info["aspect_ratio"],
                    "aspect_ratio_label": aspect_info["aspect_ratio_label"],
                    "orientation": aspect_info["orientation"],
                },
                source_asset_path=rel_path,
                asset_id=asset_id,
                inspection_method=method_meta,
                evidence=f"Decoded pixel geometry {width}x{height} ({aspect_info['aspect_ratio_label']}, {aspect_info['orientation']}).",
                observation_type="directly_observed",
                confidence=1.0,
            ),
            "format_and_size": make_evidence_property(
                value={
                    "format": fmt,
                    "mime_type": mime_type,
                    "file_size_bytes": file_size,
                    "colorspace": colorspace,
                    "bit_depth": bit_depth,
                    "jpeg_quality_estimate": quality,
                },
                source_asset_path=rel_path,
                asset_id=asset_id,
                inspection_method=method_meta,
                evidence=f"File format={fmt}, size={file_size} bytes, colorspace={colorspace}, depth={bit_depth}-bit.",
                observation_type="directly_observed",
                confidence=1.0,
            ),
            "luminance_and_contrast": make_evidence_property(
                value={"mean_luma_pct": mean_luma, "stddev_luma_pct": stddev_luma},
                source_asset_path=rel_path,
                asset_id=asset_id,
                inspection_method=method_meta,
                evidence=f"Global pixel mean luminance={mean_luma}%, stddev={stddev_luma}%.",
                observation_type="directly_observed",
                confidence=1.0 if mean_luma is not None else 0.0,
            ),
            "dominant_colors": make_evidence_property(
                value=dominant_colors,
                source_asset_path=rel_path,
                asset_id=asset_id,
                inspection_method="imagemagick_convert_histogram" if dominant_colors else "unavailable_offline",
                evidence=(
                    f"Top {len(dominant_colors)} quantized palette clusters from 64x64 downsample."
                    if dominant_colors
                    else "Color histogram probe unavailable."
                ),
                observation_type="directly_observed",
                confidence=0.95 if dominant_colors else 0.0,
            ),
            "embedded_metadata_text": make_evidence_property(
                value=exif_raw or None,
                source_asset_path=rel_path,
                asset_id=asset_id,
                inspection_method=method_meta,
                evidence="EXIF/comment metadata tags extracted from image container." if exif_raw else "No EXIF/comment text tags present in image container.",
                observation_type="directly_observed",
                confidence=1.0,
            ),
            # Semantic visual properties (explicitly unresolved under offline local probe)
            "visible_objects": make_evidence_property(
                value=[],
                source_asset_path=rel_path,
                asset_id=asset_id,
                inspection_method="unavailable_offline",
                evidence="Offline local probe does not perform semantic object recognition.",
                observation_type="inferred",
                confidence=0.0,
                uncertainty_note="Requires multimodal vision backend (GEMINI_API_KEY) or human review; empty list means not_detected, NOT confirmed_absent.",
            ),
            "visible_people": make_evidence_property(
                value=[],
                source_asset_path=rel_path,
                asset_id=asset_id,
                inspection_method="unavailable_offline",
                evidence="Offline local probe does not perform human/face detection.",
                observation_type="inferred",
                confidence=0.0,
                uncertainty_note="Requires multimodal vision backend or human review; not_detected != confirmed_absent.",
            ),
            "visible_products": make_evidence_property(
                value=[],
                source_asset_path=rel_path,
                asset_id=asset_id,
                inspection_method="unavailable_offline",
                evidence="Offline local probe does not perform product identification.",
                observation_type="inferred",
                confidence=0.0,
                uncertainty_note="Requires multimodal vision backend or human review; not_detected != confirmed_absent.",
            ),
            "visible_setting": make_evidence_property(
                value=None,
                source_asset_path=rel_path,
                asset_id=asset_id,
                inspection_method="unavailable_offline",
                evidence="Offline local probe does not classify scene/setting.",
                observation_type="inferred",
                confidence=0.0,
                uncertainty_note="Requires multimodal vision backend or human review.",
            ),
        }

        interpretations: Dict[str, Any] = {
            "composition_and_layout": make_evidence_property(
                value={
                    "orientation": aspect_info["orientation"],
                    "aspect_ratio_label": aspect_info["aspect_ratio_label"],
                    "contrast_profile": (
                        "high_contrast" if (stddev_luma is not None and stddev_luma >= 28.0)
                        else ("moderate_contrast" if (stddev_luma is not None and stddev_luma >= 15.0) else "low_contrast")
                    ),
                    "tone_profile": (
                        "bright" if (mean_luma is not None and mean_luma >= 65.0)
                        else ("dark" if (mean_luma is not None and mean_luma <= 35.0) else "midtone")
                    ),
                },
                source_asset_path=rel_path,
                asset_id=asset_id,
                inspection_method="local_pixel_statistics_heuristic",
                evidence=f"Inferred from orientation={aspect_info['orientation']}, mean_luma={mean_luma}%, stddev={stddev_luma}%.",
                observation_type="inferred",
                confidence=0.75,
                uncertainty_note="Reflects global luminance/geometry only; semantic layout (text hierarchy, focal subject) requires multimodal vision.",
            ),
            "cropping_or_obscured_concern": make_evidence_property(
                value=border_diag,
                source_asset_path=rel_path,
                asset_id=asset_id,
                inspection_method="imagemagick_border_activity_heuristic",
                evidence=border_diag["basis"],
                observation_type="inferred",
                confidence=0.45,
                uncertainty_note="Pixel-border activity heuristic only; cannot confirm whether text, faces, or logos are clipped without multimodal vision or human review.",
            ),
            "multi_panel_or_carousel_composition": make_evidence_property(
                value=panel_diag,
                source_asset_path=rel_path,
                asset_id=asset_id,
                inspection_method="imagemagick_seam_split_heuristic",
                evidence=panel_diag["basis"],
                observation_type="inferred",
                confidence=0.45,
                uncertainty_note="Internal split-panel heuristic based on center-axis seam energy; multi-card carousel membership is tracked separately in ad_relationships.",
            ),
        }

        ocr_evidence: Dict[str, Any] = {
            "status": "unavailable_offline",
            "detection_status": "not_detected",
            "text_blocks": [],
            "inspection_method": "unavailable_offline",
            "source_asset_path": rel_path,
            "asset_id": asset_id,
            "confidence": 0.0,
            "uncertainty_note": (
                "No OCR engine (tesseract) or multimodal vision key (GEMINI_API_KEY) is active in this runtime. "
                "Visible on-screen text was NOT inspected; detection_status='not_detected' must NOT be treated as confirmed_absent."
            ),
        }

        brand_product_evidence: Dict[str, Any] = {
            "status": "unavailable_offline",
            "detection_status": "not_detected",
            "logos_detected": [],
            "products_detected": [],
            "visual_elements_detected": [],
            "inspection_method": "unavailable_offline",
            "source_asset_path": rel_path,
            "asset_id": asset_id,
            "confidence": 0.0,
            "uncertainty_note": (
                "Visual logo and product identification requires a multimodal vision backend or human review; "
                "brand metadata in ads.sqlite is not treated as visual proof."
            ),
        }

        unresolved_observations: List[Dict[str, Any]] = [
            {
                "category": "ocr_uninspected_offline",
                "description": "In-image text wording could not be extracted because neither OCR nor GEMINI_API_KEY is available.",
                "reason": "offline_local_probe_only",
                "timestamp_ms": None,
                "requires_multimodal_llm_or_human_review": True,
            },
            {
                "category": "semantic_vision_uninspected_offline",
                "description": "Visible objects, people, products, logos, settings, and semantic cropping could not be verified visually.",
                "reason": "offline_local_probe_only",
                "timestamp_ms": None,
                "requires_multimodal_llm_or_human_review": True,
            },
        ]

        return {
            "asset_metadata": {
                "asset_id": asset_id,
                "content_hash": content_hash,
                "source_asset_path": rel_path,
                "linked_paths": [rel_path],
                "media_type": "image",
                "format": fmt,
                "mime_type": mime_type,
                "file_size_bytes": file_size,
                "inspector_version": self._version,
                "inspection_mode": self._effective_mode,
                "inspected_at": _utc_now_iso(),
                "status": "success",
                "failure_reason": None,
                "error_details": None,
            },
            "visual_facts": visual_facts,
            "interpretations": interpretations,
            "ocr_evidence": ocr_evidence,
            "brand_product_evidence": brand_product_evidence,
            "unresolved_observations": unresolved_observations,
        }

    def _probe_image_dominant_colors(self, abs_path: Path) -> List[Dict[str, Any]]:
        if not self._capabilities.has_convert:
            return []
        proc = _run_tool(
            ["convert", str(abs_path), "-resize", "64x64!", "-colors", "5", "-format", "%c", "histogram:info:"]
        )
        if proc.returncode != 0:
            return []
        entries: List[Tuple[int, str]] = []
        total_px = 0
        for line in proc.stdout.splitlines():
            m = re.search(r"^\s*(\d+):\s*\([^)]+\)\s*(#[0-9A-Fa-f]{6,8})", line)
            if m:
                cnt = int(m.group(1))
                hx = m.group(2).upper()[:7]
                entries.append((cnt, hx))
                total_px += cnt
        if total_px <= 0:
            return []
        entries.sort(key=lambda x: -x[0])
        return [
            {"hex": hx, "coverage_pct": round((100.0 * cnt) / total_px, 2)}
            for cnt, hx in entries[:5]
        ]

    def _probe_image_border_and_panel_heuristics(
        self, abs_path: Path, width: int, height: int
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Compute lightweight border-activity and split-seam heuristics via ImageMagick."""
        default_border = {
            "concern_flagged": False,
            "severity": "none",
            "border_edge_activity_pct": None,
            "basis": "Border activity probe unavailable.",
        }
        default_panel = {
            "multi_panel_suspected": False,
            "axis": None,
            "seam_contrast_ratio": None,
            "basis": "Panel seam probe unavailable.",
        }
        if not self._capabilities.has_convert:
            return default_border, default_panel

        # Downsample to 64x64 grayscale PGM (P2 ASCII) for fast deterministic pure-Python analysis
        proc = _run_tool(
            ["convert", str(abs_path), "-colorspace", "Gray", "-resize", "64x64!", "-compress", "none", "pgm:-"]
        )
        if proc.returncode != 0 or not proc.stdout.startswith("P2"):
            return default_border, default_panel

        tokens = []
        for line in proc.stdout.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            tokens.extend(line.split())
        if len(tokens) < 4 + 64 * 64:
            return default_border, default_panel
        try:
            maxval = max(1, int(tokens[3]))
            vals = [int(t) / float(maxval) for t in tokens[4 : 4 + 64 * 64]]
        except ValueError:
            return default_border, default_panel

        grid = [vals[r * 64 : (r + 1) * 64] for r in range(64)]

        # 1. Border edge-activity heuristic (detects dense high-contrast detail right against frame edges)
        border_diffs: List[float] = []
        interior_diffs: List[float] = []
        for r in range(64):
            for c in range(64):
                dx = abs(grid[r][c] - grid[r][c - 1]) if c > 0 else 0.0
                dy = abs(grid[r][c] - grid[r - 1][c]) if r > 0 else 0.0
                g = max(dx, dy)
                if r < 3 or r >= 61 or c < 3 or c >= 61:
                    border_diffs.append(g)
                else:
                    interior_diffs.append(g)

        border_act = (sum(border_diffs) / len(border_diffs)) * 100.0 if border_diffs else 0.0
        interior_act = (sum(interior_diffs) / len(interior_diffs)) * 100.0 if interior_diffs else 1.0
        edge_ratio = border_act / max(interior_act, 0.5)
        crop_flag = border_act >= 14.0 and edge_ratio >= 1.35
        border_diag = {
            "concern_flagged": bool(crop_flag),
            "severity": "possible_edge_clipping" if crop_flag else "none_detected_by_pixel_heuristic",
            "border_edge_activity_pct": round(border_act, 2),
            "interior_edge_activity_pct": round(interior_act, 2),
            "border_to_interior_ratio": round(edge_ratio, 3),
            "basis": (
                f"Outer 3px border mean gradient={border_act:.2f}% vs interior={interior_act:.2f}% "
                f"(ratio={edge_ratio:.2f})."
            ),
        }

        # 2. Multi-panel horizontal/vertical center-seam heuristic
        v_seam = sum(abs(grid[r][32] - grid[r][31]) for r in range(64)) / 64.0
        v_avg = sum(abs(grid[r][c] - grid[r][c - 1]) for r in range(64) for c in range(8, 56)) / (64.0 * 48.0)
        h_seam = sum(abs(grid[32][c] - grid[31][c]) for c in range(64)) / 64.0
        h_avg = sum(abs(grid[r][c] - grid[r - 1][c]) for r in range(8, 56) for c in range(64)) / (48.0 * 64.0)

        v_ratio = v_seam / max(v_avg, 0.005)
        h_ratio = h_seam / max(h_avg, 0.005)
        if max(v_ratio, h_ratio) >= 3.2 and max(v_seam, h_seam) >= 0.12:
            axis = "vertical_split" if v_ratio >= h_ratio else "horizontal_split"
            suspected = True
            seam_ratio = round(max(v_ratio, h_ratio), 3)
        else:
            axis = None
            suspected = False
            seam_ratio = round(max(v_ratio, h_ratio), 3)

        panel_diag = {
            "multi_panel_suspected": suspected,
            "axis": axis,
            "seam_contrast_ratio": seam_ratio,
            "basis": (
                f"Center vertical seam ratio={v_ratio:.2f}, horizontal seam ratio={h_ratio:.2f} "
                f"(threshold >= 3.2 with seam delta >= 0.12)."
            ),
        }
        return border_diag, panel_diag

    # ------------------------------------------------------------------
    # Local Video Inspection
    # ------------------------------------------------------------------
    def _inspect_video_local(
        self,
        rel_path: str,
        abs_path: Path,
        content_hash: str,
        asset_id: str,
        file_size: int,
        *,
        video_segment_windows_ms: Optional[Sequence[Tuple[int, int]]] = None,
    ) -> Dict[str, Any]:
        if not self._capabilities.has_ffprobe:
            return _build_failure_record(
                source_asset_path=rel_path,
                content_hash=content_hash,
                media_type="video",
                file_size_bytes=file_size,
                inspection_mode=self._effective_mode,
                failure_reason="ffprobe_unavailable",
                error_details="ffprobe binary not found in PATH.",
                inspector_version=self._version,
            )

        proc = _run_tool(
            [
                "ffprobe",
                "-v",
                "error",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                str(abs_path),
            ]
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return _build_failure_record(
                source_asset_path=rel_path,
                content_hash=content_hash,
                media_type="video",
                file_size_bytes=file_size,
                inspection_mode=self._effective_mode,
                failure_reason="corrupt_or_unreadable_video",
                error_details=(proc.stderr or proc.stdout or "ffprobe returned non-zero").strip()[:400],
                inspector_version=self._version,
            )

        try:
            probe_data = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            return _build_failure_record(
                source_asset_path=rel_path,
                content_hash=content_hash,
                media_type="video",
                file_size_bytes=file_size,
                inspection_mode=self._effective_mode,
                failure_reason="corrupt_or_unreadable_video",
                error_details=f"Invalid ffprobe JSON output: {exc}",
                inspector_version=self._version,
            )

        streams = probe_data.get("streams", [])
        fmt_info = probe_data.get("format", {})
        vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
        astream = next((s for s in streams if s.get("codec_type") == "audio"), None)

        if vstream is None:
            return _build_failure_record(
                source_asset_path=rel_path,
                content_hash=content_hash,
                media_type="video",
                file_size_bytes=file_size,
                inspection_mode=self._effective_mode,
                failure_reason="missing_video_stream",
                error_details="Container has no decodable video stream.",
                inspector_version=self._version,
            )

        width = int(vstream.get("width") or 0)
        height = int(vstream.get("height") or 0)
        if width <= 0 or height <= 0:
            return _build_failure_record(
                source_asset_path=rel_path,
                content_hash=content_hash,
                media_type="video",
                file_size_bytes=file_size,
                inspection_mode=self._effective_mode,
                failure_reason="invalid_video_dimensions",
                error_details=f"Decoded non-positive video dimensions: {width}x{height}",
                inspector_version=self._version,
            )

        duration_raw = fmt_info.get("duration") or vstream.get("duration")
        duration_sec = round(float(duration_raw), 3) if duration_raw is not None else None
        duration_ms = int(round(duration_sec * 1000.0)) if duration_sec is not None else 0
        fps = _parse_rational(vstream.get("avg_frame_rate")) or _parse_rational(vstream.get("r_frame_rate"))
        nb_frames = int(vstream["nb_frames"]) if str(vstream.get("nb_frames", "")).isdigit() else None
        bit_rate = int(fmt_info["bit_rate"]) if str(fmt_info.get("bit_rate", "")).isdigit() else None
        aspect_info = classify_aspect_ratio(width, height)
        mime_type = _MIME_BY_EXT.get(abs_path.suffix.lower()) or "video/mp4"

        # Audio loudness probe (directly observes signal energy; NEVER claims speech transcription!)
        audio_info = self._probe_video_audio_loudness(abs_path, astream)

        # Scene-change timestamps via ffmpeg
        scene_changes = self._probe_video_scene_changes(abs_path, duration_ms, rel_path, asset_id)

        # Representative frame timestamps (clamped strictly to [0, duration_ms])
        sample_timestamps_ms = self._choose_representative_timestamps_ms(
            duration_ms=duration_ms,
            scene_changes=scene_changes,
            segment_windows_ms=video_segment_windows_ms,
        )
        rep_frames = self._probe_representative_video_frames(
            abs_path=abs_path,
            rel_path=rel_path,
            asset_id=asset_id,
            timestamps_ms=sample_timestamps_ms,
            duration_ms=duration_ms,
        )

        visual_facts: Dict[str, Any] = {
            "video_stream": make_evidence_property(
                value={
                    "width": width,
                    "height": height,
                    "aspect_ratio": aspect_info["aspect_ratio"],
                    "aspect_ratio_label": aspect_info["aspect_ratio_label"],
                    "orientation": aspect_info["orientation"],
                    "duration_sec": duration_sec,
                    "duration_ms": duration_ms,
                    "frame_rate_fps": fps,
                    "video_codec": vstream.get("codec_name"),
                    "pixel_format": vstream.get("pix_fmt"),
                    "nb_frames": nb_frames,
                    "bit_rate_bps": bit_rate,
                    "container_format": fmt_info.get("format_name"),
                    "file_size_bytes": file_size,
                },
                source_asset_path=rel_path,
                asset_id=asset_id,
                inspection_method="ffprobe_stream_metadata",
                evidence=(
                    f"ffprobe video stream: {width}x{height} ({aspect_info['aspect_ratio_label']}), "
                    f"duration={duration_sec}s ({duration_ms}ms), fps={fps}, codec={vstream.get('codec_name')}."
                ),
                observation_type="directly_observed",
                confidence=1.0,
            ),
            "audio_stream": make_evidence_property(
                value=audio_info,
                source_asset_path=rel_path,
                asset_id=asset_id,
                inspection_method="ffprobe_stream_metadata+ffmpeg_volumedetect" if astream else "ffprobe_stream_metadata",
                evidence=(
                    f"Audio stream present (codec={audio_info['codec']}, mean_volume={audio_info['mean_volume_db']} dB, "
                    f"max_volume={audio_info['max_volume_db']} dB, effectively_silent={audio_info['is_effectively_silent']}). "
                    "Speech/audio transcript was NOT inspected."
                    if astream
                    else "No audio stream present in container."
                ),
                observation_type="directly_observed",
                confidence=1.0,
                uncertainty_note="Audio energy/silence is directly measured; spoken dialogue or lyrics are NOT transcribed.",
            ),
            "scene_changes": scene_changes,
            "representative_frames": rep_frames,
        }

        cut_count = len(scene_changes)
        cuts_per_10s = round((cut_count / max(duration_sec or 1.0, 0.1)) * 10.0, 2)
        first_second_cuts = [sc for sc in scene_changes if (sc.get("timestamp_ms") or 0) <= 1000]

        interpretations: Dict[str, Any] = {
            "pacing_and_transitions": make_evidence_property(
                value={
                    "detected_scene_cut_count": cut_count,
                    "cuts_per_10_seconds": cuts_per_10s,
                    "has_first_second_transition": len(first_second_cuts) > 0,
                    "pacing_profile": (
                        "fast_cut" if cuts_per_10s >= 4.0 else ("moderate_cut" if cuts_per_10s >= 1.5 else "steady_or_single_shot")
                    ),
                },
                source_asset_path=rel_path,
                asset_id=asset_id,
                inspection_method="ffmpeg_scene_detection_summary",
                evidence=f"Detected {cut_count} scene transitions across {duration_sec}s ({cuts_per_10s} cuts/10s).",
                observation_type="inferred",
                confidence=0.8,
                uncertainty_note="Scene-change threshold (0.25) detects hard cuts cleanly; gradual dissolves or subtle text overlays may not trigger scene cuts.",
            ),
            "mute_autoplay_readiness": make_evidence_property(
                value={
                    "is_effectively_silent_audio_track": audio_info["is_effectively_silent"],
                    "audio_required_check_status": "requires_visual_and_ocr_review",
                },
                source_asset_path=rel_path,
                asset_id=asset_id,
                inspection_method="ffmpeg_volumedetect_heuristic",
                evidence=(
                    f"Audio track effectively_silent={audio_info['is_effectively_silent']} "
                    f"(mean={audio_info['mean_volume_db']} dB, max={audio_info['max_volume_db']} dB)."
                ),
                observation_type="inferred",
                confidence=0.75,
                uncertainty_note="Silence of audio track is directly measured, but confirming whether on-screen captions communicate the message without sound requires OCR/vision.",
            ),
        }

        ocr_evidence: Dict[str, Any] = {
            "status": "unavailable_offline",
            "detection_status": "not_detected",
            "text_blocks": [],
            "inspection_method": "unavailable_offline",
            "source_asset_path": rel_path,
            "asset_id": asset_id,
            "confidence": 0.0,
            "uncertainty_note": (
                "Video frame OCR requires a multimodal vision backend (GEMINI_API_KEY) or OCR binary. "
                "On-screen text was NOT inspected; not_detected does NOT mean confirmed_absent."
            ),
        }

        brand_product_evidence: Dict[str, Any] = {
            "status": "unavailable_offline",
            "detection_status": "not_detected",
            "logos_detected": [],
            "products_detected": [],
            "visual_elements_detected": [],
            "inspection_method": "unavailable_offline",
            "source_asset_path": rel_path,
            "asset_id": asset_id,
            "confidence": 0.0,
            "uncertainty_note": (
                "Visual brand/product/scene recognition across video frames requires a multimodal vision backend or human review."
            ),
        }

        unresolved_observations: List[Dict[str, Any]] = [
            {
                "category": "video_frame_ocr_uninspected_offline",
                "description": "On-screen video text across frames could not be read without multimodal vision or OCR.",
                "reason": "offline_local_probe_only",
                "timestamp_ms": None,
                "requires_multimodal_llm_or_human_review": True,
            },
            {
                "category": "video_semantic_vision_uninspected_offline",
                "description": "Visible actors, products, brand logos, and visual compliance cues across keyframes require multimodal vision.",
                "reason": "offline_local_probe_only",
                "timestamp_ms": None,
                "requires_multimodal_llm_or_human_review": True,
            },
        ]
        if astream is not None and not audio_info["is_effectively_silent"]:
            unresolved_observations.append(
                {
                    "category": "audio_transcript_not_inspected",
                    "description": (
                        f"Video contains non-silent audio (mean={audio_info['mean_volume_db']} dB, max={audio_info['max_volume_db']} dB), "
                        "but speech/audio content was not transcribed."
                    ),
                    "reason": "audio_transcription_not_performed",
                    "timestamp_ms": None,
                    "requires_multimodal_llm_or_human_review": True,
                }
            )

        return {
            "asset_metadata": {
                "asset_id": asset_id,
                "content_hash": content_hash,
                "source_asset_path": rel_path,
                "linked_paths": [rel_path],
                "media_type": "video",
                "format": str(fmt_info.get("format_name") or "mp4"),
                "mime_type": mime_type,
                "file_size_bytes": file_size,
                "inspector_version": self._version,
                "inspection_mode": self._effective_mode,
                "inspected_at": _utc_now_iso(),
                "status": "success",
                "failure_reason": None,
                "error_details": None,
            },
            "visual_facts": visual_facts,
            "interpretations": interpretations,
            "ocr_evidence": ocr_evidence,
            "brand_product_evidence": brand_product_evidence,
            "unresolved_observations": unresolved_observations,
        }

    def _probe_video_audio_loudness(
        self, abs_path: Path, astream: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        if astream is None:
            return {
                "present": False,
                "codec": None,
                "channels": None,
                "sample_rate_hz": None,
                "mean_volume_db": None,
                "max_volume_db": None,
                "is_effectively_silent": True,
                "audio_transcript_inspected": False,
                "audio_transcript": None,
            }

        mean_db: Optional[float] = None
        max_db: Optional[float] = None
        if self._capabilities.has_ffmpeg:
            proc = _run_tool(
                ["ffmpeg", "-hide_banner", "-i", str(abs_path), "-vn", "-af", "volumedetect", "-f", "null", "-"]
            )
            m_mean = re.search(r"mean_volume:\s*(-?[0-9]+(?:\.[0-9]+)?)\s*dB", proc.stderr)
            m_max = re.search(r"max_volume:\s*(-?[0-9]+(?:\.[0-9]+)?)\s*dB", proc.stderr)
            if m_mean:
                mean_db = float(m_mean.group(1))
            if m_max:
                max_db = float(m_max.group(1))

        # Tracks <= -60 dB max volume are functionally silent digital silence (e.g. -91.0 dB)
        is_silent = bool(max_db is not None and max_db <= -60.0)
        return {
            "present": True,
            "codec": astream.get("codec_name"),
            "channels": int(astream["channels"]) if astream.get("channels") is not None else None,
            "sample_rate_hz": int(astream["sample_rate"]) if str(astream.get("sample_rate", "")).isdigit() else None,
            "mean_volume_db": mean_db,
            "max_volume_db": max_db,
            "is_effectively_silent": is_silent,
            "audio_transcript_inspected": False,
            "audio_transcript": None,
        }

    def _probe_video_scene_changes(
        self, abs_path: Path, duration_ms: int, rel_path: str, asset_id: str
    ) -> List[Dict[str, Any]]:
        if not self._capabilities.has_ffmpeg:
            return []
        proc = _run_tool(
            [
                "ffmpeg",
                "-hide_banner",
                "-i",
                str(abs_path),
                "-an",
                "-vf",
                "select='gt(scene,0.25)',showinfo",
                "-vsync",
                "vfr",
                "-f",
                "null",
                "-",
            ]
        )
        transitions: List[Dict[str, Any]] = []
        seen_ts: set[int] = set()
        for match in re.finditer(r"pts_time:([0-9]+(?:\.[0-9]+)?)", proc.stderr):
            pts_sec = float(match.group(1))
            ts_ms = max(0, min(duration_ms, int(round(pts_sec * 1000.0))))
            if ts_ms in seen_ts:
                continue
            seen_ts.add(ts_ms)
            transitions.append(
                make_evidence_property(
                    value={"transition_type": "scene_cut", "timestamp_sec": round(ts_ms / 1000.0, 3)},
                    source_asset_path=rel_path,
                    asset_id=asset_id,
                    inspection_method="ffmpeg_scene_detection",
                    evidence=f"FFmpeg scene score > 0.25 at pts_time={pts_sec:.3f}s.",
                    observation_type="directly_observed",
                    confidence=0.9,
                    timestamp_ms=ts_ms,
                )
            )
            if len(transitions) >= 25:
                break
        return transitions

    @staticmethod
    def _choose_representative_timestamps_ms(
        *,
        duration_ms: int,
        scene_changes: Sequence[Dict[str, Any]],
        segment_windows_ms: Optional[Sequence[Tuple[int, int]]] = None,
    ) -> List[int]:
        if duration_ms <= 0:
            return [0]
        candidates: List[int] = [0]
        # Always include an opening-second probe point (crucial for 1st-second visual compliance checks)
        if duration_ms >= 500:
            candidates.append(min(500, duration_ms))
        if duration_ms >= 1500:
            candidates.append(min(1000, duration_ms))
        candidates.append(duration_ms // 2)
        if duration_ms > 600:
            candidates.append(max(0, duration_ms - 300))

        # Include midpoints of up to 3 observed video_segment_metrics windows if linked
        if segment_windows_ms:
            for start_ms, end_ms in list(segment_windows_ms)[:3]:
                mid = max(0, min(duration_ms, (int(start_ms) + int(end_ms)) // 2))
                candidates.append(mid)

        # Include up to 3 detected scene cuts
        for sc in list(scene_changes)[:3]:
            ts = sc.get("timestamp_ms")
            if isinstance(ts, int):
                candidates.append(max(0, min(duration_ms, ts)))

        # Deduplicate while preserving ascending timestamp order (max 6 representative frames)
        unique_sorted = sorted(set(candidates))
        # Ensure we don't crowd frames within 250ms of each other except t=0 and t=500
        pruned: List[int] = []
        for ts in unique_sorted:
            if not pruned or ts - pruned[-1] >= 250 or (pruned[-1] == 0 and ts == 500):
                pruned.append(ts)
            if len(pruned) >= 6:
                break
        return pruned

    def _probe_representative_video_frames(
        self,
        *,
        abs_path: Path,
        rel_path: str,
        asset_id: str,
        timestamps_ms: Sequence[int],
        duration_ms: int,
    ) -> List[Dict[str, Any]]:
        if not self._capabilities.has_ffmpeg:
            return []
        frames: List[Dict[str, Any]] = []
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            for idx, ts_ms in enumerate(timestamps_ms):
                clamped_ms = max(0, min(duration_ms, int(ts_ms)))
                ts_sec = clamped_ms / 1000.0
                out_jpg = tmp_root / f"frame_{idx:02d}.jpg"
                proc = _run_tool(
                    [
                        "ffmpeg",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-ss",
                        f"{ts_sec:.3f}",
                        "-i",
                        str(abs_path),
                        "-frames:v",
                        "1",
                        "-q:v",
                        "4",
                        "-y",
                        str(out_jpg),
                    ]
                )
                if proc.returncode != 0 or not out_jpg.is_file():
                    continue
                frame_luma: Optional[float] = None
                frame_std: Optional[float] = None
                dom_colors: List[Dict[str, Any]] = []
                if self._capabilities.has_identify:
                    id_proc = _run_tool(
                        ["identify", "-format", "%[fx:mean*100]|%[fx:standard_deviation*100]", str(out_jpg)]
                    )
                    if id_proc.returncode == 0 and "|" in id_proc.stdout:
                        p0, p1 = id_proc.stdout.strip().split("|", 1)
                        try:
                            frame_luma = round(float(p0), 2)
                            frame_std = round(float(p1), 2)
                        except ValueError:
                            pass
                dom_colors = self._probe_image_dominant_colors(out_jpg)[:3]
                frames.append(
                    make_evidence_property(
                        value={
                            "timestamp_sec": round(ts_sec, 3),
                            "mean_luma_pct": frame_luma,
                            "stddev_luma_pct": frame_std,
                            "dominant_colors": dom_colors,
                            "on_screen_text": [],
                            "visible_elements": [],
                            "visual_summary": None,
                        },
                        source_asset_path=rel_path,
                        asset_id=asset_id,
                        inspection_method="ffmpeg_keyframe_probe+imagemagick_stats",
                        evidence=(
                            f"Extracted representative frame at {ts_sec:.3f}s "
                            f"(mean_luma={frame_luma}%, stddev={frame_std}%)."
                        ),
                        observation_type="directly_observed",
                        confidence=0.95,
                        timestamp_ms=clamped_ms,
                        uncertainty_note="Frame pixel stats are directly observed; semantic frame description and on-screen text require multimodal vision.",
                    )
                )
        return frames

    # ------------------------------------------------------------------
    # Optional Gemini Multimodal Vision Enrichment
    # ------------------------------------------------------------------
    def _call_gemini_api(self, request_payload: Dict[str, Any]) -> Dict[str, Any]:
        """Call Gemini REST generateContent endpoint via stdlib urllib (or injected test transport)."""
        if self._gemini_transport_fn is not None:
            return self._gemini_transport_fn(request_payload)

        api_key = self._config.llm.get_api_key()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set; cannot invoke gemini_multimodal_v1 backend.")

        model = self._config.llm.model
        url = f"{self._config.llm.api_base_url.rstrip('/')}/models/{model}:generateContent"
        body = json.dumps(request_payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
            "User-Agent": "aistudio-build",
        }
        last_err: Optional[Exception] = None
        for attempt in range(max(1, self._config.llm.max_retries)):
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self._config.llm.timeout_seconds) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
                last_err = exc
                if attempt + 1 < self._config.llm.max_retries:
                    time.sleep(min(2.0 ** attempt, 4.0))
        raise RuntimeError(f"Gemini multimodal request failed after retries: {last_err}")

    def _enrich_with_gemini(
        self,
        record: Dict[str, Any],
        rel_path: str,
        abs_path: Path,
        media_type: str,
        asset_id: str,
    ) -> None:
        """Enrich a locally probed asset record with Gemini multimodal vision facts.

        For videos, sends FFmpeg-extracted representative JPEG frames tagged with exact
        timestamps and NEVER claims to have inspected audio transcripts.
        """
        prompt_text = (
            "Inspect ONLY what is directly visible in the provided creative media. "
            "Never invent objects, logos, brand names, or text that are not clearly visible. "
            "Preserve exact legible on-screen text wording and report honest confidence (0.0-1.0) and legibility "
            "('clear', 'partially_legible', 'uncertain'). Return strict JSON with keys: "
            "visible_objects (list[str]), visible_people (list[str]), visible_products (list[str]), "
            "visible_setting (str|null), ocr_text_blocks (list[{text, confidence, legibility, timestamp_ms}]), "
            "visible_logos_brands (list[{name, confidence, timestamp_ms}]), composition_summary (str), "
            "cropping_concern ({flagged: bool, details: str|null, confidence: float}), "
            "multi_panel_detected ({detected: bool, panel_count: int|null, details: str|null}), "
            "frame_observations (list[{timestamp_ms, visual_summary, on_screen_text, visible_elements, confidence}]), "
            "unresolved_notes (list[str])."
        )

        parts: List[Dict[str, Any]] = []
        sent_timestamps: List[int] = []
        if media_type == "image":
            b64 = base64.b64encode(abs_path.read_bytes()).decode("ascii")
            mime = record["asset_metadata"]["mime_type"] or "image/jpeg"
            parts.append({"inlineData": {"mimeType": mime, "data": b64}})
            parts.append({"text": prompt_text})
        else:
            # Extract up to 4 representative frames with exact timestamps
            rep_frames = record["visual_facts"].get("representative_frames", [])
            duration_ms = record["visual_facts"]["video_stream"]["value"]["duration_ms"]
            frame_ts = [f["timestamp_ms"] for f in rep_frames if isinstance(f.get("timestamp_ms"), int)][:4]
            if not frame_ts:
                frame_ts = [0]
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_root = Path(tmpdir)
                for idx, ts_ms in enumerate(frame_ts):
                    clamped_ms = max(0, min(duration_ms, ts_ms))
                    out_jpg = tmp_root / f"gframe_{idx:02d}.jpg"
                    proc = _run_tool(
                        [
                            "ffmpeg", "-hide_banner", "-loglevel", "error",
                            "-ss", f"{clamped_ms / 1000.0:.3f}", "-i", str(abs_path),
                            "-frames:v", "1", "-q:v", "4", "-y", str(out_jpg),
                        ]
                    )
                    if proc.returncode == 0 and out_jpg.is_file():
                        b64 = base64.b64encode(out_jpg.read_bytes()).decode("ascii")
                        parts.append({"text": f"Video frame at timestamp_ms={clamped_ms} ({clamped_ms / 1000.0:.2f}s):"})
                        parts.append({"inlineData": {"mimeType": "image/jpeg", "data": b64}})
                        sent_timestamps.append(clamped_ms)
            parts.append(
                {
                    "text": (
                        prompt_text
                        + " NOTE: Only silent video frames are provided; do NOT claim any audio or speech observations."
                    )
                }
            )

        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"responseMimeType": "application/json"},
        }

        try:
            raw_resp = self._call_gemini_api(payload)
            text_out = (
                raw_resp.get("candidates", [{}])[0]
                .get("content", {})
                .get("parts", [{}])[0]
                .get("text", "")
            )
            parsed = json.loads(text_out)
        except Exception as exc:
            record["unresolved_observations"].append(
                {
                    "category": "gemini_multimodal_call_failed",
                    "description": "Gemini multimodal inspection failed; local probe results retained.",
                    "reason": str(exc)[:300],
                    "timestamp_ms": None,
                    "requires_multimodal_llm_or_human_review": True,
                }
            )
            return

        method = f"gemini_multimodal_v1:{self._config.llm.model}"
        duration_ms = (
            record["visual_facts"]["video_stream"]["value"]["duration_ms"]
            if media_type == "video"
            else None
        )

        # Clear offline-only unresolved markers since multimodal vision succeeded
        record["unresolved_observations"] = [
            u for u in record["unresolved_observations"] if u.get("reason") != "offline_local_probe_only"
        ]

        # Populate directly observed visual facts
        record["visual_facts"]["visible_objects"] = make_evidence_property(
            value=list(parsed.get("visible_objects") or []),
            source_asset_path=rel_path,
            asset_id=asset_id,
            inspection_method=method,
            evidence="Objects directly observed in rendered media by Gemini multimodal model.",
            observation_type="directly_observed",
            confidence=0.85,
        )
        record["visual_facts"]["visible_people"] = make_evidence_property(
            value=list(parsed.get("visible_people") or []),
            source_asset_path=rel_path,
            asset_id=asset_id,
            inspection_method=method,
            evidence="People directly observed in rendered media by Gemini multimodal model.",
            observation_type="directly_observed",
            confidence=0.85,
        )
        record["visual_facts"]["visible_products"] = make_evidence_property(
            value=list(parsed.get("visible_products") or []),
            source_asset_path=rel_path,
            asset_id=asset_id,
            inspection_method=method,
            evidence="Products directly observed in rendered media by Gemini multimodal model.",
            observation_type="directly_observed",
            confidence=0.85,
        )
        record["visual_facts"]["visible_setting"] = make_evidence_property(
            value=parsed.get("visible_setting"),
            source_asset_path=rel_path,
            asset_id=asset_id,
            inspection_method=method,
            evidence="Setting/environment observed in rendered media.",
            observation_type="directly_observed",
            confidence=0.85,
        )

        # OCR blocks with honest uncertainty preservation
        raw_ocr = list(parsed.get("ocr_text_blocks") or [])
        norm_ocr: List[Dict[str, Any]] = []
        has_uncertain_ocr = False
        for blk in raw_ocr:
            conf = round(max(0.0, min(1.0, float(blk.get("confidence", 0.5)))), 3)
            leg = str(blk.get("legibility") or ("clear" if conf >= 0.8 else "uncertain"))
            ts = blk.get("timestamp_ms")
            if media_type == "video" and isinstance(ts, (int, float)):
                ts = max(0, min(int(duration_ms or 0), int(ts)))
            else:
                ts = None
            if conf < 0.8 or leg != "clear":
                has_uncertain_ocr = True
            norm_ocr.append(
                {
                    "text": str(blk.get("text", "")),
                    "confidence": conf,
                    "legibility": leg,
                    "timestamp_ms": ts,
                    "source_asset_path": rel_path,
                    "asset_id": asset_id,
                    "inspection_method": method,
                    "observation_type": "directly_observed" if conf >= 0.8 else "inferred",
                }
            )

        record["ocr_evidence"] = {
            "status": "uncertain" if has_uncertain_ocr else ("observed" if norm_ocr else "not_detected"),
            "detection_status": "uncertain" if (has_uncertain_ocr and not any(b["confidence"] >= 0.8 for b in norm_ocr)) else ("detected" if norm_ocr else "not_detected"),
            "text_blocks": norm_ocr,
            "inspection_method": method,
            "source_asset_path": rel_path,
            "asset_id": asset_id,
            "confidence": round(min((b["confidence"] for b in norm_ocr), default=0.8), 3),
            "uncertainty_note": (
                "One or more OCR blocks have confidence < 0.80 or partial legibility; treat conservatively."
                if has_uncertain_ocr
                else ("No on-screen text detected in inspected frames (not_detected != confirmed_absent)." if not norm_ocr else None)
            ),
        }

        logos = []
        for lg in list(parsed.get("visible_logos_brands") or []):
            conf = round(max(0.0, min(1.0, float(lg.get("confidence", 0.5)))), 3)
            ts = lg.get("timestamp_ms")
            if media_type == "video" and isinstance(ts, (int, float)):
                ts = max(0, min(int(duration_ms or 0), int(ts)))
            else:
                ts = None
            logos.append(
                {
                    "name": str(lg.get("name", "")),
                    "confidence": conf,
                    "timestamp_ms": ts,
                    "source_asset_path": rel_path,
                    "asset_id": asset_id,
                    "inspection_method": method,
                    "observation_type": "directly_observed" if conf >= 0.8 else "inferred",
                }
            )

        record["brand_product_evidence"] = {
            "status": "observed" if (logos or parsed.get("visible_products")) else "not_detected",
            "detection_status": "detected" if (logos or parsed.get("visible_products")) else "not_detected",
            "logos_detected": logos,
            "products_detected": list(parsed.get("visible_products") or []),
            "visual_elements_detected": list(parsed.get("visible_objects") or []),
            "inspection_method": method,
            "source_asset_path": rel_path,
            "asset_id": asset_id,
            "confidence": round(min((l["confidence"] for l in logos), default=0.8), 3),
            "uncertainty_note": None if logos else "No brand logo detected in inspected frames (not_detected != confirmed_absent).",
        }

        # Update interpretations with model observations
        if parsed.get("composition_summary"):
            record["interpretations"]["vision_composition_summary"] = make_evidence_property(
                value=str(parsed["composition_summary"]),
                source_asset_path=rel_path,
                asset_id=asset_id,
                inspection_method=method,
                evidence="Visual layout summary from multimodal model.",
                observation_type="inferred",
                confidence=0.8,
            )
        crop_info = parsed.get("cropping_concern")
        if isinstance(crop_info, dict):
            record["interpretations"]["vision_cropping_assessment"] = make_evidence_property(
                value=crop_info,
                source_asset_path=rel_path,
                asset_id=asset_id,
                inspection_method=method,
                evidence=str(crop_info.get("details") or "Visual cropping check."),
                observation_type="inferred",
                confidence=float(crop_info.get("confidence", 0.75)),
            )

        # Merge timestamped frame observations for videos
        if media_type == "video" and parsed.get("frame_observations"):
            by_ts = {f.get("timestamp_ms"): f for f in record["visual_facts"].get("representative_frames", [])}
            for fobs in parsed["frame_observations"]:
                raw_ts = fobs.get("timestamp_ms")
                if not isinstance(raw_ts, (int, float)):
                    continue
                ts_ms = max(0, min(int(duration_ms or 0), int(raw_ts)))
                if ts_ms in by_ts:
                    by_ts[ts_ms]["value"]["visual_summary"] = fobs.get("visual_summary")
                    by_ts[ts_ms]["value"]["on_screen_text"] = list(fobs.get("on_screen_text") or [])
                    by_ts[ts_ms]["value"]["visible_elements"] = list(fobs.get("visible_elements") or [])
                    by_ts[ts_ms]["inspection_method"] = f"ffmpeg_keyframe_probe+{method}"
                    by_ts[ts_ms]["confidence"] = round(float(fobs.get("confidence", 0.8)), 3)

        for note in list(parsed.get("unresolved_notes") or []):
            record["unresolved_observations"].append(
                {
                    "category": "multimodal_unresolved_note",
                    "description": str(note),
                    "reason": "reported_by_multimodal_inspector",
                    "timestamp_ms": None,
                    "requires_multimodal_llm_or_human_review": True,
                }
            )
