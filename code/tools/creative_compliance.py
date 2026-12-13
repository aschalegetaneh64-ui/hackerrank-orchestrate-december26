"""Structured creative compliance evidence evaluator for Phase 3.

Links indexed creative asset observations, ad metadata (`ad_copy`, `cta`,
carousel/single/text-only structure), `case_scopes.channel` placement context,
and verbatim `ad_limits.reason` requirements into auditable compliance evidence.

Strict Phase 3 guardrails:
- NEVER funds, ranks, or selects advertisements (`authorizes_funding` is always `False`).
- NEVER assumes a creative is compliant merely because a required element was not detected.
- Strictly distinguishes `not_detected` from `confirmed_absent`.
- Treats uncertain OCR (`confidence < 0.80` or non-clear legibility) and offline/missing
  visual observations conservatively (`missing_evidence` / `human_review_required`).
- Always preserves verbatim `original_requirement_text` for downstream interpretation.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple


# Canonical Phase 3 compliance classifications
CLASS_REQUIRED_VISUAL = "required_visual_element_present"
CLASS_REQUIRED_TEXT = "required_text_present"
CLASS_PROHIBITED_ELEMENT = "prohibited_text_or_visual_element_present"
CLASS_PLACEMENT_MISMATCH = "placement_or_aspect_ratio_mismatch"
CLASS_RENDERING_CROPPING = "rendering_or_cropping_concern"
CLASS_MISSING_EVIDENCE = "missing_evidence"
CLASS_HUMAN_REVIEW = "human_review_required"

VALID_CLASSIFICATIONS = {
    CLASS_REQUIRED_VISUAL,
    CLASS_REQUIRED_TEXT,
    CLASS_PROHIBITED_ELEMENT,
    CLASS_PLACEMENT_MISMATCH,
    CLASS_RENDERING_CROPPING,
    CLASS_MISSING_EVIDENCE,
    CLASS_HUMAN_REVIEW,
}

# Expected placement aspect-ratio compatibility (inferred guidance, never hard rejection alone)
_CHANNEL_PREFERRED_ORIENTATIONS: Dict[str, Tuple[str, ...]] = {
    "instagram_stories": ("portrait",),
    "facebook_stories": ("portrait",),
    "instagram_reels": ("portrait",),
    "facebook_feed": ("square", "portrait", "landscape"),
    "instagram_feed": ("square", "portrait"),
    "linkedin_feed": ("square", "portrait", "landscape"),
    "youtube_in_feed": ("landscape", "square", "portrait"),
    "google_display": ("landscape", "square", "portrait"),
}

_CREATIVE_REASON_MARKERS = (
    "placement",
    "booking",
    "sign-off",
    "trafficking",
    "artwork",
    "caption",
    "cta",
    "swipe",
    "gallery",
    "carousel",
    "stand-alone tile",
    "single image",
    "exactly one image",
    "silent graphic",
    "mute autoplay",
    "live performer",
    "live postal",
    "footage",
    "still must",
    "cover must",
    "visibly show",
    "visible in",
    "first second",
    "opening shot",
    "caption-only",
    "motion inventory",
    "in-hand",
    "learn more",
    "book now",
    "install now",
    "shop now",
    "sign up",
)

_NON_CREATIVE_FINANCE_MARKERS = (
    "contribution is $",
    "indivisible booking for the next flight",
    "accelerated costs $",
    "updated operations approval for",
    "available per arm in total",
)

_VISUAL_CONTENT_NEED_RE = re.compile(
    r"\b(artwork|visibly show|visible cover|visible in|must show|picture|photo|still must|footage|"
    r"opening shot|presenter|swoosh|logo|colorway|cup|in-hand|cutout|trim in the artwork|"
    r"gift message board|postal service sign|first second|live performer|animated-only|"
    r"cast-led|open laptop|running footage|for financial services|samsung presents|matcha|cocoa-topped)\b",
    re.IGNORECASE,
)

_PROHIBITED_PHRASE_RE = re.compile(
    r"(?:no|without|not|outside this booking|excluded from this placement|not the accepted render|"
    r"cannot use this booking)\s*[\u201c\"]([^\u201d\"]{2,80})[\u201d\"]",
    re.IGNORECASE,
)

_REQUIRED_QUOTED_TEXT_RE = re.compile(
    r"(?:must (?:be visible|show|include)|show the)\s*[\u201c\"]([^\u201d\"]{2,80})[\u201d\"]",
    re.IGNORECASE,
)

_CTA_REQUIREMENT_RE = re.compile(
    r"\b(Learn More|Book Now|Install Now|Shop Now|Sign Up|Get Offer|Download|Order Now)\b"
)


def is_creative_compliance_reason(reason: Optional[str]) -> bool:
    """Return True if an `ad_limits.reason` string contains creative, format, copy, or slot-compliance terms."""
    if not reason or not reason.strip():
        return False
    low = reason.lower()
    if any(m in low for m in _NON_CREATIVE_FINANCE_MARKERS):
        return False
    return any(m in low for m in _CREATIVE_REASON_MARKERS)


def _extract_asset_ocr_blocks(asset_records: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], bool, bool]:
    """Return (all_text_blocks, ocr_was_inspected, has_uncertain_ocr)."""
    blocks: List[Dict[str, Any]] = []
    any_inspected = False
    any_uncertain = False
    for rec in asset_records:
        ocr = rec.get("ocr_evidence", {})
        status = ocr.get("status")
        if status in ("observed", "uncertain", "not_detected"):
            any_inspected = True
        if status == "uncertain":
            any_uncertain = True
        for blk in ocr.get("text_blocks", []):
            blocks.append(blk)
            if float(blk.get("confidence", 0.0)) < 0.8 or blk.get("legibility") != "clear":
                any_uncertain = True
    return blocks, any_inspected, any_uncertain


def _extract_asset_visual_terms(asset_records: Sequence[Dict[str, Any]]) -> Tuple[List[str], bool]:
    """Return (lowered observed visual tokens, vision_was_inspected)."""
    tokens: List[str] = []
    vision_inspected = False
    for rec in asset_records:
        bpe = rec.get("brand_product_evidence", {})
        if bpe.get("status") in ("observed", "not_detected"):
            vision_inspected = True
        for lg in bpe.get("logos_detected", []):
            if float(lg.get("confidence", 0.0)) >= 0.8 and lg.get("name"):
                tokens.append(str(lg["name"]).lower())
        for item in bpe.get("products_detected", []) + bpe.get("visual_elements_detected", []):
            if item:
                tokens.append(str(item).lower())
        vf = rec.get("visual_facts", {})
        for field in ("visible_objects", "visible_people", "visible_products"):
            prop = vf.get(field)
            if isinstance(prop, dict) and prop.get("inspection_method") != "unavailable_offline":
                vision_inspected = True
                for v in prop.get("value") or []:
                    tokens.append(str(v).lower())
        for frame in vf.get("representative_frames", []):
            val = frame.get("value", {}) if isinstance(frame, dict) else {}
            if val.get("visual_summary"):
                vision_inspected = True
                tokens.append(str(val["visual_summary"]).lower())
            for elem in val.get("visible_elements") or []:
                tokens.append(str(elem).lower())
    return tokens, vision_inspected


class CreativeComplianceEvaluator:
    """Produces structured, conservative creative compliance evidence records."""

    def evaluate_ad_requirement(
        self,
        *,
        ad_row: Dict[str, Any],
        asset_records: Sequence[Dict[str, Any]],
        requirement_text: str,
        requirement_source_id: str,
        scope_id: Optional[str] = None,
        channel: Optional[str] = None,
        effective_on: Optional[str] = None,
        reported_on: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Evaluate one requirement text against an ad and its inspected creative assets.

        Returns a structured evidence record that NEVER authorizes funding.
        """
        ad_id = ad_row["ad_id"]
        ad_copy = ad_row.get("ad_copy") or ""
        cta = ad_row.get("cta") or ""
        raw_media_paths = [p.strip() for p in (ad_row.get("media_path") or "").splitlines() if p.strip()]
        asset_ids = [r["asset_metadata"]["asset_id"] for r in asset_records]
        failed_assets = [r for r in asset_records if r["asset_metadata"].get("status") != "success"]

        low_req = requirement_text.lower()
        findings: List[Dict[str, Any]] = []
        classifications: List[str] = []

        def add_finding(
            classification: str,
            *,
            check_name: str,
            detection_status: str,
            observation_type: str,
            confidence: float,
            evidence: str,
            source_asset_path: Optional[str] = None,
            asset_id: Optional[str] = None,
            timestamp_ms: Optional[int] = None,
        ) -> None:
            assert classification in VALID_CLASSIFICATIONS
            assert detection_status in ("detected", "not_detected", "confirmed_absent", "uncertain")
            classifications.append(classification)
            findings.append(
                {
                    "classification": classification,
                    "check_name": check_name,
                    "detection_status": detection_status,
                    "observation_type": observation_type,
                    "confidence": round(max(0.0, min(1.0, float(confidence))), 3),
                    "evidence": evidence,
                    "source_asset_path": source_asset_path,
                    "asset_id": asset_id,
                    "timestamp_ms": timestamp_ms,
                }
            )

        # 0. Failed or missing media inspection immediately raises missing_evidence + human_review_required
        if failed_assets:
            for fr in failed_assets:
                meta = fr["asset_metadata"]
                add_finding(
                    CLASS_MISSING_EVIDENCE,
                    check_name="asset_inspection_failed",
                    detection_status="not_detected",
                    observation_type="directly_observed",
                    confidence=1.0,
                    evidence=f"Asset inspection failed ({meta.get('failure_reason')}): {meta.get('error_details')}",
                    source_asset_path=meta.get("source_asset_path"),
                    asset_id=meta.get("asset_id"),
                )
            add_finding(
                CLASS_HUMAN_REVIEW,
                check_name="failed_media_requires_review",
                detection_status="not_detected",
                observation_type="inferred",
                confidence=1.0,
                evidence="One or more linked assets failed inspection; compliance cannot be verified automatically.",
            )

        # 1. Structural media-format checks (carousel vs single image vs caption-only vs video)
        media_types = [r["asset_metadata"].get("media_type") for r in asset_records if r["asset_metadata"].get("status") == "success"]
        if any(p in low_req for p in ("swipe gallery", "swipe inventory", "full stack leatherette gallery")):
            if len(raw_media_paths) <= 1:
                add_finding(
                    CLASS_PLACEMENT_MISMATCH,
                    check_name="carousel_gallery_required",
                    detection_status="confirmed_absent",
                    observation_type="directly_observed",
                    confidence=1.0,
                    evidence=f"Requirement specifies multi-card swipe gallery, but ad {ad_id} links {len(raw_media_paths)} media asset(s).",
                    source_asset_path=raw_media_paths[0] if raw_media_paths else None,
                    asset_id=asset_ids[0] if asset_ids else None,
                )
            else:
                add_finding(
                    CLASS_REQUIRED_VISUAL,
                    check_name="carousel_gallery_card_count",
                    detection_status="detected",
                    observation_type="directly_observed",
                    confidence=0.95,
                    evidence=f"Ad {ad_id} links a {len(raw_media_paths)}-card carousel sequence.",
                    source_asset_path=raw_media_paths[0],
                    asset_id=asset_ids[0] if asset_ids else None,
                )

        if any(p in low_req for p in ("accepts exactly one image", "single tile", "stand-alone tile is allowed")):
            if len(raw_media_paths) != 1 or (media_types and media_types[0] != "image"):
                add_finding(
                    CLASS_PLACEMENT_MISMATCH,
                    check_name="single_image_required",
                    detection_status="confirmed_absent" if len(raw_media_paths) == 0 else "detected",
                    observation_type="directly_observed",
                    confidence=1.0,
                    evidence=f"Requirement accepts exactly one image, but ad {ad_id} has {len(raw_media_paths)} asset(s) of types {media_types}.",
                    source_asset_path=raw_media_paths[0] if raw_media_paths else None,
                    asset_id=asset_ids[0] if asset_ids else None,
                )

        if "caption-only" in low_req or "temporary text placement" in low_req:
            if len(raw_media_paths) > 0:
                add_finding(
                    CLASS_PLACEMENT_MISMATCH,
                    check_name="caption_only_unit_required",
                    detection_status="detected",
                    observation_type="directly_observed",
                    confidence=0.95,
                    evidence=f"Requirement calls for caption-only/text unit, but ad {ad_id} attaches {len(raw_media_paths)} media asset(s) ({media_types}).",
                    source_asset_path=raw_media_paths[0],
                    asset_id=asset_ids[0] if asset_ids else None,
                )
            else:
                add_finding(
                    CLASS_REQUIRED_TEXT,
                    check_name="caption_only_unit_structure",
                    detection_status="detected",
                    observation_type="directly_observed",
                    confidence=1.0,
                    evidence=f"Ad {ad_id} has no media attachment (caption-only text unit).",
                )

        # 2. Silent cut / mute-autoplay audio-track check (directly observed from ffmpeg volumedetect)
        if "silent graphic cut" in low_req or "mute autoplay" in low_req:
            for rec in asset_records:
                meta = rec["asset_metadata"]
                if meta.get("status") != "success" or meta.get("media_type") != "video":
                    continue
                audio_prop = rec.get("visual_facts", {}).get("audio_stream", {})
                audio_val = audio_prop.get("value", {})
                if audio_val.get("is_effectively_silent") is False:
                    add_finding(
                        CLASS_PLACEMENT_MISMATCH,
                        check_name="silent_cut_audio_check",
                        detection_status="detected",
                        observation_type="directly_observed",
                        confidence=0.95,
                        evidence=(
                            f"Requirement specifies silent graphic cut, but video has active non-silent audio "
                            f"(mean={audio_val.get('mean_volume_db')} dB, max={audio_val.get('max_volume_db')} dB)."
                        ),
                        source_asset_path=meta.get("source_asset_path"),
                        asset_id=meta.get("asset_id"),
                    )
                elif audio_val.get("is_effectively_silent") is True:
                    add_finding(
                        CLASS_REQUIRED_VISUAL,
                        check_name="silent_audio_track_observed",
                        detection_status="detected",
                        observation_type="directly_observed",
                        confidence=0.9,
                        evidence=(
                            f"Video audio track is effectively silent (mean={audio_val.get('mean_volume_db')} dB, "
                            f"max={audio_val.get('max_volume_db')} dB); visual graphic content still requires frame inspection."
                        ),
                        source_asset_path=meta.get("source_asset_path"),
                        asset_id=meta.get("asset_id"),
                    )

        # 3. CTA exact match check against `ads.cta` (when requirement names a specific CTA button)
        cta_matches = _CTA_REQUIREMENT_RE.findall(requirement_text)
        if cta_matches and ("uses " in low_req or "keep the" in low_req or "button" in low_req):
            expected_ctas = list(dict.fromkeys(cta_matches))
            if cta.strip().lower() in {c.lower() for c in expected_ctas}:
                add_finding(
                    CLASS_REQUIRED_TEXT,
                    check_name="cta_label_match",
                    detection_status="detected",
                    observation_type="directly_observed",
                    confidence=1.0,
                    evidence=f"Ad CTA '{cta}' matches required CTA {expected_ctas}.",
                )
            else:
                add_finding(
                    CLASS_PLACEMENT_MISMATCH,
                    check_name="cta_label_mismatch",
                    detection_status="confirmed_absent",
                    observation_type="directly_observed",
                    confidence=0.95,
                    evidence=f"Ad CTA is '{cta}', whereas requirement references CTA {expected_ctas}.",
                )

        # 4. OCR & visual content checks (strictly conservative: NEVER pass on not_detected!)
        ocr_blocks, ocr_inspected, has_uncertain_ocr = _extract_asset_ocr_blocks(asset_records)
        visual_tokens, vision_inspected = _extract_asset_visual_terms(asset_records)
        clear_ocr_text = " ".join(
            b["text"].lower()
            for b in ocr_blocks
            if float(b.get("confidence", 0.0)) >= 0.8 and b.get("legibility") == "clear"
        )
        uncertain_ocr_text = " ".join(
            b["text"].lower()
            for b in ocr_blocks
            if float(b.get("confidence", 0.0)) < 0.8 or b.get("legibility") != "clear"
        )

        # Check explicit prohibited quoted text (e.g., no "for Financial Services" label)
        for prohib in _PROHIBITED_PHRASE_RE.findall(requirement_text):
            prohib_low = prohib.lower()
            if prohib_low in clear_ocr_text:
                add_finding(
                    CLASS_PROHIBITED_ELEMENT,
                    check_name="prohibited_onscreen_text_detected",
                    detection_status="detected",
                    observation_type="directly_observed",
                    confidence=0.9,
                    evidence=f"Prohibited on-screen text '{prohib}' detected in clear OCR output.",
                    source_asset_path=raw_media_paths[0] if raw_media_paths else None,
                    asset_id=asset_ids[0] if asset_ids else None,
                )
            elif prohib_low in uncertain_ocr_text:
                add_finding(
                    CLASS_HUMAN_REVIEW,
                    check_name="prohibited_text_uncertain_ocr",
                    detection_status="uncertain",
                    observation_type="inferred",
                    confidence=0.5,
                    evidence=f"Prohibited text '{prohib}' appeared only in low-confidence/uncertain OCR; human review required.",
                    source_asset_path=raw_media_paths[0] if raw_media_paths else None,
                    asset_id=asset_ids[0] if asset_ids else None,
                )
            elif not ocr_inspected:
                add_finding(
                    CLASS_MISSING_EVIDENCE,
                    check_name="prohibited_text_unverified_offline",
                    detection_status="not_detected",
                    observation_type="inferred",
                    confidence=0.0,
                    evidence=(
                        f"Cannot verify absence of prohibited text '{prohib}' because OCR was not inspected; "
                        "not_detected does NOT imply confirmed_absent."
                    ),
                    source_asset_path=raw_media_paths[0] if raw_media_paths else None,
                    asset_id=asset_ids[0] if asset_ids else None,
                )

        # Check explicit required quoted text (e.g., "Samsung presents")
        for req_txt in _REQUIRED_QUOTED_TEXT_RE.findall(requirement_text):
            req_low = req_txt.lower()
            if req_low in clear_ocr_text:
                add_finding(
                    CLASS_REQUIRED_TEXT,
                    check_name="required_onscreen_text_detected",
                    detection_status="detected",
                    observation_type="directly_observed",
                    confidence=0.9,
                    evidence=f"Required on-screen text '{req_txt}' detected in clear OCR output.",
                    source_asset_path=raw_media_paths[0] if raw_media_paths else None,
                    asset_id=asset_ids[0] if asset_ids else None,
                )
            elif req_low in uncertain_ocr_text:
                add_finding(
                    CLASS_HUMAN_REVIEW,
                    check_name="required_text_uncertain_ocr",
                    detection_status="uncertain",
                    observation_type="inferred",
                    confidence=0.5,
                    evidence=f"Required text '{req_txt}' matched only uncertain OCR; do not assume compliance without review.",
                    source_asset_path=raw_media_paths[0] if raw_media_paths else None,
                    asset_id=asset_ids[0] if asset_ids else None,
                )
            else:
                add_finding(
                    CLASS_MISSING_EVIDENCE if not ocr_inspected else CLASS_HUMAN_REVIEW,
                    check_name="required_onscreen_text_not_detected",
                    detection_status="not_detected",
                    observation_type="inferred",
                    confidence=0.0 if not ocr_inspected else 0.5,
                    evidence=(
                        f"Required on-screen text '{req_txt}' was not detected "
                        f"({'OCR uninspected offline' if not ocr_inspected else 'absent from inspected OCR blocks'}); "
                        "not_detected is not assumed compliant or confirmed_absent."
                    ),
                    source_asset_path=raw_media_paths[0] if raw_media_paths else None,
                    asset_id=asset_ids[0] if asset_ids else None,
                )

        # Check general visual/artwork content requirement when multimodal vision is unavailable or inconclusive
        if _VISUAL_CONTENT_NEED_RE.search(requirement_text):
            if not vision_inspected or not ocr_inspected:
                add_finding(
                    CLASS_MISSING_EVIDENCE,
                    check_name="visual_requirement_unverified_offline",
                    detection_status="not_detected",
                    observation_type="inferred",
                    confidence=0.0,
                    evidence=(
                        "Requirement references rendered visual/artwork elements or on-screen text, "
                        "which cannot be verified without multimodal vision/OCR inspection (caption alone is insufficient)."
                    ),
                    source_asset_path=raw_media_paths[0] if raw_media_paths else None,
                    asset_id=asset_ids[0] if asset_ids else None,
                )
                add_finding(
                    CLASS_HUMAN_REVIEW,
                    check_name="visual_requirement_requires_vision_or_human_review",
                    detection_status="not_detected",
                    observation_type="inferred",
                    confidence=0.9,
                    evidence="Requires multimodal vision inspection (GEMINI_API_KEY) or human creative sign-off.",
                )
            elif has_uncertain_ocr:
                add_finding(
                    CLASS_HUMAN_REVIEW,
                    check_name="uncertain_ocr_requires_review",
                    detection_status="uncertain",
                    observation_type="inferred",
                    confidence=0.6,
                    evidence="OCR returned uncertain/low-confidence text blocks; conservative review required.",
                )

        # 5. Placement aspect-ratio & rendering/cropping checks from inspected assets
        for rec in asset_records:
            meta = rec["asset_metadata"]
            if meta.get("status") != "success":
                continue
            vf = rec.get("visual_facts", {})
            inter = rec.get("interpretations", {})

            # Aspect ratio vs channel orientation check
            if channel and channel in _CHANNEL_PREFERRED_ORIENTATIONS:
                geom = (
                    vf.get("dimensions", {}).get("value")
                    if meta.get("media_type") == "image"
                    else vf.get("video_stream", {}).get("value")
                ) or {}
                orient = geom.get("orientation")
                preferred = _CHANNEL_PREFERRED_ORIENTATIONS[channel]
                if orient and orient != "unknown" and orient not in preferred:
                    add_finding(
                        CLASS_PLACEMENT_MISMATCH,
                        check_name="channel_aspect_ratio_orientation_mismatch",
                        detection_status="detected",
                        observation_type="inferred",
                        confidence=0.8,
                        evidence=(
                            f"Asset orientation is '{orient}' ({geom.get('aspect_ratio_label')}, "
                            f"{geom.get('width')}x{geom.get('height')}), whereas channel '{channel}' "
                            f"prefers {list(preferred)}."
                        ),
                        source_asset_path=meta.get("source_asset_path"),
                        asset_id=meta.get("asset_id"),
                    )

            # Cropping / rendering concern check
            crop_prop = inter.get("vision_cropping_assessment") or inter.get("cropping_or_obscured_concern")
            if isinstance(crop_prop, dict):
                cval = crop_prop.get("value") or {}
                if cval.get("concern_flagged") or cval.get("flagged"):
                    add_finding(
                        CLASS_RENDERING_CROPPING,
                        check_name="cropping_or_edge_clipping_concern",
                        detection_status="uncertain" if crop_prop.get("confidence", 0) < 0.8 else "detected",
                        observation_type="inferred",
                        confidence=float(crop_prop.get("confidence", 0.45)),
                        evidence=str(crop_prop.get("evidence") or cval.get("basis") or "Potential cropping concern."),
                        source_asset_path=meta.get("source_asset_path"),
                        asset_id=meta.get("asset_id"),
                    )

        # Ensure conservative fallback if no deterministic finding resolved the requirement
        if not findings:
            add_finding(
                CLASS_HUMAN_REVIEW,
                check_name="unclassified_requirement_review",
                detection_status="not_detected",
                observation_type="inferred",
                confidence=0.5,
                evidence="Requirement text could not be conclusively verified by deterministic rules; preserved for downstream interpretation.",
            )

        dedup_classes = list(dict.fromkeys(classifications))
        return {
            "ad_id": ad_id,
            "campaign_id": ad_row.get("campaign_id"),
            "ad_source": ad_row.get("ad_source"),
            "scope_id": scope_id,
            "channel": channel,
            "requirement_source_id": requirement_source_id,
            "effective_on": effective_on,
            "reported_on": reported_on,
            "original_requirement_text": requirement_text,
            "linked_asset_ids": asset_ids,
            "linked_media_paths": raw_media_paths,
            "ad_copy_snapshot": ad_copy,
            "cta_snapshot": cta,
            "classifications": dedup_classes,
            "findings": findings,
            "requires_human_or_multimodal_review": (
                CLASS_MISSING_EVIDENCE in dedup_classes or CLASS_HUMAN_REVIEW in dedup_classes
            ),
            # Explicit Phase 3 architectural boundary: compliance evidence NEVER authorizes funding
            "authorizes_funding": False,
        }

    def evaluate_placement_compatibility(
        self,
        *,
        ad_row: Dict[str, Any],
        asset_records: Sequence[Dict[str, Any]],
        channels: Sequence[str],
    ) -> List[Dict[str, Any]]:
        """Generate standalone channel/aspect-ratio & rendering diagnostics for an ad across its observed channels."""
        ad_id = ad_row["ad_id"]
        records: List[Dict[str, Any]] = []
        for ch in sorted(set(c for c in channels if c)):
            preferred = _CHANNEL_PREFERRED_ORIENTATIONS.get(ch)
            if not preferred:
                continue
            for rec in asset_records:
                meta = rec["asset_metadata"]
                if meta.get("status") != "success":
                    continue
                vf = rec.get("visual_facts", {})
                geom = (
                    vf.get("dimensions", {}).get("value")
                    if meta.get("media_type") == "image"
                    else vf.get("video_stream", {}).get("value")
                ) or {}
                orient = geom.get("orientation")
                if orient and orient != "unknown" and orient not in preferred:
                    records.append(
                        {
                            "ad_id": ad_id,
                            "campaign_id": ad_row.get("campaign_id"),
                            "ad_source": ad_row.get("ad_source"),
                            "scope_id": None,
                            "channel": ch,
                            "requirement_source_id": f"channel_placement:{ch}",
                            "effective_on": None,
                            "reported_on": None,
                            "original_requirement_text": f"Placement channel '{ch}' standard orientation guidance: {list(preferred)}.",
                            "linked_asset_ids": [meta["asset_id"]],
                            "linked_media_paths": [meta["source_asset_path"]],
                            "classifications": [CLASS_PLACEMENT_MISMATCH],
                            "findings": [
                                {
                                    "classification": CLASS_PLACEMENT_MISMATCH,
                                    "check_name": "channel_aspect_ratio_orientation_mismatch",
                                    "detection_status": "detected",
                                    "observation_type": "inferred",
                                    "confidence": 0.8,
                                    "evidence": (
                                        f"Asset {meta['source_asset_path']} is {orient} ({geom.get('aspect_ratio_label')}, "
                                        f"{geom.get('width')}x{geom.get('height')}) on channel '{ch}' (preferred: {list(preferred)})."
                                    ),
                                    "source_asset_path": meta["source_asset_path"],
                                    "asset_id": meta["asset_id"],
                                    "timestamp_ms": None,
                                }
                            ],
                            "requires_human_or_multimodal_review": False,
                            "authorizes_funding": False,
                        }
                    )
        return records
