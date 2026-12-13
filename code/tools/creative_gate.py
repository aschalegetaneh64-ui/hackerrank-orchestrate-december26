"""Phase 4 Creative Evidence Gate reading the Phase 3 multimodal creative index.

Strict architectural boundaries:
- Reads `code/creative_index/` (or an explicit `index_dir` fixture) read-only.
- NEVER funds, ranks, or selects advertisements (`authorizes_funding` is always `False`).
- NEVER claims semantic visual, OCR, or audio-transcript inspection occurred when the
  index contains only `local_media_probe` evidence.
- Enforces ALL-card provenance across carousels (every card must be inspected under
  a verified multimodal mode; mixed verified + offline carousels fail closed).
- Preserves negation and uncertainty in visual observations (`"no X"`, `"not X"`,
  `"unclear X"` never positively match required concepts, and explicit negation of
  required concepts triggers fail-closed exclusion).
- Strictly enforces the 6-state evidence taxonomy:
  `directly_observed`, `inferred`, `not_detected`, `confirmed_absent`,
  `not_inspected`, `human_review_required`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from code.tools.creative_compliance import (
    _PROHIBITED_PHRASE_RE,
    _REQUIRED_QUOTED_TEXT_RE,
    _extract_asset_ocr_blocks,
    _extract_asset_visual_terms,
)
from code.tools.creative_indexer import DEFAULT_CREATIVE_INDEX_DIR
from code.tools.db_tools import parse_media_paths
from code.tools.evidence_retriever import CaseEvidenceBundle


EVIDENCE_STATE_DIRECTLY_OBSERVED = "directly_observed"
EVIDENCE_STATE_INFERRED = "inferred"
EVIDENCE_STATE_NOT_DETECTED = "not_detected"
EVIDENCE_STATE_CONFIRMED_ABSENT = "confirmed_absent"
EVIDENCE_STATE_NOT_INSPECTED = "not_inspected"
EVIDENCE_STATE_HUMAN_REVIEW = "human_review_required"

VALID_EVIDENCE_STATES = {
    EVIDENCE_STATE_DIRECTLY_OBSERVED,
    EVIDENCE_STATE_INFERRED,
    EVIDENCE_STATE_NOT_DETECTED,
    EVIDENCE_STATE_CONFIRMED_ABSENT,
    EVIDENCE_STATE_NOT_INSPECTED,
    EVIDENCE_STATE_HUMAN_REVIEW,
}

_VERDICT_COMPLIANT_VERIFIED = "compliant_verified"
_VERDICT_NON_COMPLIANT_CONFIRMED = "non_compliant_confirmed"
_VERDICT_UNRESOLVED_OFFLINE = "unresolved_uninspected_offline"
_VERDICT_UNRESOLVED_REVIEW = "unresolved_human_review_required"

_VERIFIED_VISION_INSPECTION_MODES = {
    "gemini_multimodal_v1",
    "human_verified_multimodal",
}

# IMPORTANT: "no" and "not" are deliberately NOT in stopwords so semantic negation stays intact.
_VISUAL_STOPWORDS = {
    "a", "an", "the", "in", "on", "of", "with", "for", "and", "or", "to", "is",
    "are", "be", "must", "show", "shows", "visibly", "visible", "artwork", "image",
    "still", "frame", "photo", "creative", "asset", "unit", "slot", "that", "only",
    "other", "label", "any", "at", "by", "from", "into", "it", "its", "depict",
    "display", "displays", "include", "feature", "either", "use", "shipped",
}

_COPY_META_STOPWORDS = _VISUAL_STOPWORDS | {
    "wording", "copy", "message", "text", "proof", "walkthrough", "no", "not",
    "without", "visual", "storefront",
}

_QUOTED_SEGMENT_RE = re.compile(r'["\u201c][^"\u201d]{1,120}["\u201d]')
_REQUIRED_VISUAL_PHRASE_RE = re.compile(
    r"(?:must\s+(?:visibly\s+)?show|visibly\s+show|artwork\s+must\s+show|still\s+must\s+show|"
    r"creative\s+that\s+shows|must\s+depict|must\s+display|must\s+include|must\s+feature|"
    r"shipped\s+creative\s+to\s+use)"
    r"\s+(?:(?:a|an|the)\b\s*)?([^.;\n]{2,120})",
    re.IGNORECASE,
)
_PROHIBITED_VISUAL_PHRASE_RE = re.compile(
    r"(?:displays?\s+no\s+other|must\s+not\s+show|must\s+not\s+depict|must\s+not\s+display|"
    r"without\s+(?:(?:any|a|an|the)\b\s*)?)\s*([^.;\"'\u201c\u201d\n]{2,90})",
    re.IGNORECASE,
)

_NEGATED_OBS_RE = re.compile(
    r"\b(?:no|not|never|without|absent|missing|none|neither|nor|lacks|lacking|free\s+of|"
    r"isn['\u2019]t|aren['\u2019]t|doesn['\u2019]t|don['\u2019]t)\b",
    re.IGNORECASE,
)
_UNCERTAIN_OBS_RE = re.compile(
    r"\b(?:maybe|possibly|unclear|unsure|uncertain|blurry|hard\s+to\s+tell|"
    r"might\s+be|could\s+be|appears?\s+to|unreadable|obscured)\b",
    re.IGNORECASE,
)


def _tokenize_visual_terms(text: str) -> List[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if len(t) > 1 and t not in _VISUAL_STOPWORDS]


def _tokenize_copy_terms(text: str) -> List[str]:
    cleaned = re.sub(r"-(?:first|focused|led)\b", "", text.lower())
    tokens = re.findall(r"[a-z0-9]+", cleaned)
    return [t for t in tokens if len(t) > 1 and t not in _COPY_META_STOPWORDS]


def _token_matches_observed(token: str, observed_tokens: set[str]) -> bool:
    if token in observed_tokens:
        return True
    if f"{token}s" in observed_tokens or f"{token}es" in observed_tokens:
        return True
    if token.endswith("s") and len(token) > 2 and token[:-1] in observed_tokens:
        return True
    return False


def _copy_token_matches(token: str, observed_tokens: set[str]) -> bool:
    if _token_matches_observed(token, observed_tokens):
        return True
    for obs in observed_tokens:
        if len(token) >= 5 and len(obs) >= 5:
            if obs.startswith(token[:5]) or token.startswith(obs[:5]):
                return True
        if obs == f"{token}ed" or obs == f"{token}ing":
            return True
        if token.endswith("e") and (obs == f"{token[:-1]}ed" or obs == f"{token[:-1]}ing"):
            return True
    return False


def _split_or_alternatives(pos_part: str) -> List[List[str]]:
    """Split a visual/copy OR-clause into DNF branches, carrying left modifiers onto a bare right noun."""
    raw_branches = [b.strip() for b in re.split(r"\s+(?:and/or|or)\s+", pos_part, flags=re.IGNORECASE) if b.strip()]
    token_branches: List[List[str]] = []
    for rb in raw_branches:
        toks = _tokenize_visual_terms(rb)
        if toks:
            token_branches.append(toks)
    if len(token_branches) >= 2:
        expanded: List[List[str]] = [token_branches[0]]
        left_toks = token_branches[0]
        for right_toks in token_branches[1:]:
            if len(left_toks) >= 2 and len(right_toks) == 1:
                expanded.append(left_toks[:-1] + right_toks)
            else:
                expanded.append(right_toks)
        return expanded
    return token_branches


def _extract_visual_requirement_groups(
    req_text: str,
) -> Tuple[List[List[List[str]]], List[List[str]], bool]:
    """Extract DNF required visual clauses, prohibited groups, and absence-branch flag."""
    unquoted = _QUOTED_SEGMENT_RE.sub(" ", req_text)
    required_clauses_dnf: List[List[List[str]]] = []
    allows_absence_alternative = False

    for raw_phrase in _REQUIRED_VISUAL_PHRASE_RE.findall(unquoted):
        # Split on OR first so "shows the correct location or displays no other store address" preserves both
        raw_or_parts = [
            p.strip()
            for p in re.split(r"\s+(?:and/or|or)\s+", raw_phrase, flags=re.IGNORECASE)
            if p.strip()
        ]
        # Strip trailing negative conjuncts like "and no other ..." inside single parts
        cleaned_branches: List[List[str]] = []
        for idx, part in enumerate(raw_or_parts):
            if re.match(r"^(?:displays?\s+no|shows?\s+no|has\s+no|without\s+no?)\b", part, re.IGNORECASE):
                allows_absence_alternative = True
                continue
            pos_part = re.split(r"\b(?:and\s+no|without|must\s+not)\b", part, maxsplit=1, flags=re.IGNORECASE)[0]
            toks = _tokenize_visual_terms(pos_part)
            toks = [t for t in toks if t not in ("no", "not")]
            if toks:
                if idx > 0 and cleaned_branches and len(cleaned_branches[0]) >= 2 and len(toks) == 1:
                    cleaned_branches.append(cleaned_branches[0][:-1] + toks)
                else:
                    cleaned_branches.append(toks)
        if cleaned_branches:
            required_clauses_dnf.append(cleaned_branches)

    prohibited_groups: List[List[str]] = []
    for raw_prohib in _PROHIBITED_VISUAL_PHRASE_RE.findall(unquoted):
        # Trim trailing sentence conjunctions
        trimmed = re.split(r"\b(?:and\s+keep|and\s+must)\b", raw_prohib, maxsplit=1, flags=re.IGNORECASE)[0]
        for pbranch in re.split(r"\s+(?:and/or|or)\s+", trimmed, flags=re.IGNORECASE):
            toks = [t for t in _tokenize_visual_terms(pbranch) if t not in ("no", "not")]
            if toks:
                prohibited_groups.append(toks)

    return required_clauses_dnf, prohibited_groups, allows_absence_alternative


def _extract_asset_visual_clauses(asset_records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Parse visual observations clause-by-clause, separating positive, negated, and uncertain statements."""
    raw_strings: List[str] = []
    uncertain_strings: List[str] = []

    for rec in asset_records:
        bpe = rec.get("brand_product_evidence", {})
        for lg in bpe.get("logos_detected", []):
            name = str(lg.get("name") or "").strip()
            if not name:
                continue
            if float(lg.get("confidence", 0.0)) >= 0.8:
                raw_strings.append(name)
            else:
                uncertain_strings.append(name)
        for item in (bpe.get("products_detected") or []) + (bpe.get("visual_elements_detected") or []):
            if item and str(item).strip():
                raw_strings.append(str(item).strip())
        vf = rec.get("visual_facts", {})
        for field in ("visible_objects", "visible_people", "visible_products"):
            prop = vf.get(field)
            if isinstance(prop, dict) and prop.get("inspection_method") != "unavailable_offline":
                for v in prop.get("value") or []:
                    if v and str(v).strip():
                        raw_strings.append(str(v).strip())
        for frame in vf.get("representative_frames", []):
            val = frame.get("value", {}) if isinstance(frame, dict) else {}
            if val.get("visual_summary"):
                raw_strings.append(str(val["visual_summary"]).strip())
            for elem in val.get("visible_elements") or []:
                if elem and str(elem).strip():
                    raw_strings.append(str(elem).strip())

    positive_tokens: set[str] = set()
    negated_clause_tokens: List[set[str]] = []
    uncertain_clause_tokens: List[set[str]] = []
    positive_clauses: List[str] = []
    negated_clauses: List[str] = []
    uncertain_clauses: List[str] = []

    for raw in raw_strings:
        for clause in re.split(r"[,;.\n]+", raw):
            c = clause.strip()
            if not c:
                continue
            toks = {t for t in _tokenize_visual_terms(c) if t not in ("no", "not")}
            if _UNCERTAIN_OBS_RE.search(c):
                uncertain_clauses.append(c)
                if toks:
                    uncertain_clause_tokens.append(toks)
            elif _NEGATED_OBS_RE.search(c):
                negated_clauses.append(c)
                if toks:
                    negated_clause_tokens.append(toks)
            else:
                positive_clauses.append(c)
                positive_tokens.update(toks)

    for raw_u in uncertain_strings:
        toks = {t for t in _tokenize_visual_terms(raw_u) if t not in ("no", "not")}
        uncertain_clauses.append(raw_u)
        if toks:
            uncertain_clause_tokens.append(toks)

    return {
        "positive_tokens": positive_tokens,
        "positive_clauses": positive_clauses,
        "negated_clauses": negated_clauses,
        "negated_clause_tokens": negated_clause_tokens,
        "uncertain_clauses": uncertain_clauses,
        "uncertain_clause_tokens": uncertain_clause_tokens,
        "has_any_observation": bool(positive_clauses or negated_clauses or uncertain_clauses),
    }


def _evaluate_ad_copy_requirement(ad_copy: str, required_copy_phrase: str, media_count: int) -> Dict[str, Any]:
    """Deterministically verify ad_copy against a question-level copy/wording requirement."""
    copy_low = (ad_copy or "").lower()
    copy_tokens = set(re.findall(r"[a-z0-9]+", copy_low))

    # Extract prohibited tokens from non-hyphenated "with no <X>" or "without <X>"
    prohib_tokens: List[str] = []
    for pm in re.finditer(r"(?<!-)\b(?:with\s+no|without|no)\b(?!-)\s+([a-z0-9\s-]{2,50})", required_copy_phrase, re.IGNORECASE):
        ptoks = _tokenize_copy_terms(pm.group(1))
        prohib_tokens.extend(ptoks)

    # Strip trailing negative clauses before extracting positive requirements
    pos_text = re.split(r"(?<!-)\b(?:with\s+no|without)\b(?!-)", required_copy_phrase, maxsplit=1, flags=re.IGNORECASE)[0]
    raw_or_parts = [p.strip() for p in re.split(r"\s+(?:and/or|or)\s+", pos_text, flags=re.IGNORECASE) if p.strip()]
    or_branches: List[List[str]] = []
    for idx, part in enumerate(raw_or_parts):
        toks = _tokenize_copy_terms(part)
        if toks:
            if idx > 0 and or_branches and len(or_branches[0]) >= 2 and len(toks) == 1:
                or_branches.append(or_branches[0][:-1] + toks)
            else:
                or_branches.append(toks)

    for ptok in prohib_tokens:
        if _copy_token_matches(ptok, copy_tokens):
            return {
                "verdict": _VERDICT_NON_COMPLIANT_CONFIRMED,
                "evidence_state": EVIDENCE_STATE_DIRECTLY_OBSERVED,
                "exclude_reason_prefix": "creative_copy_prohibited_detected",
                "detail": f"Prohibited copy term '{ptok}' directly observed in ad_copy.",
            }

    if not or_branches:
        return {
            "verdict": _VERDICT_UNRESOLVED_REVIEW,
            "evidence_state": EVIDENCE_STATE_HUMAN_REVIEW,
            "exclude_reason_prefix": "creative_copy_rule_ambiguous",
            "detail": f"Copy requirement '{required_copy_phrase}' could not be deterministically parsed.",
        }

    # Check if ANY OR-branch satisfies all tokens in ad_copy
    best_missing: Optional[List[str]] = None
    best_matched_cnt = -1
    for br in or_branches:
        matched = [t for t in br if _copy_token_matches(t, copy_tokens)]
        missing = [t for t in br if not _copy_token_matches(t, copy_tokens)]
        if not missing:
            return {
                "verdict": _VERDICT_COMPLIANT_VERIFIED,
                "evidence_state": EVIDENCE_STATE_DIRECTLY_OBSERVED,
                "exclude_reason_prefix": None,
                "detail": f"Required copy terms {br} directly observed in ad_copy.",
            }
        if len(matched) > best_matched_cnt:
            best_matched_cnt = len(matched)
            best_missing = missing

    missing_list = best_missing or []
    # For text-only ads (media_count == 0) or unambiguous multi-token absence, ad_copy confirms non-compliance.
    # For media-bearing ads with a strong partial topic overlap (matched > 0 and missing <= 1), fail closed to review.
    if media_count > 0 and best_matched_cnt > 0 and len(missing_list) == 1:
        return {
            "verdict": _VERDICT_UNRESOLVED_REVIEW,
            "evidence_state": EVIDENCE_STATE_NOT_DETECTED,
            "exclude_reason_prefix": "creative_copy_term_not_detected",
            "detail": (
                f"Copy term {missing_list} was not_detected in ad_copy on media ad "
                "(partial topic match; refusing to assume compliance)."
            ),
        }

    return {
        "verdict": _VERDICT_NON_COMPLIANT_CONFIRMED,
        "evidence_state": EVIDENCE_STATE_CONFIRMED_ABSENT,
        "exclude_reason_prefix": "creative_copy_mismatch",
        "detail": f"Required copy term(s) {missing_list} absent in ad_copy.",
    }


class CreativeEvidenceGate:
    """Evaluates active case creative/slot restrictions against the Phase 3 creative index."""

    def __init__(self, index_dir: Optional[Path] = None) -> None:
        self._index_dir: Path = (index_dir or DEFAULT_CREATIVE_INDEX_DIR).resolve()
        self._index_manifest: Optional[Dict[str, Any]] = None
        self._ad_relationships_by_id: Dict[str, Dict[str, Any]] = {}
        self._asset_cache: Dict[str, Dict[str, Any]] = {}
        self._loaded: bool = False

    @property
    def index_dir(self) -> Path:
        return self._index_dir

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True

        manifest_path = self._index_dir / "index.json"
        if manifest_path.is_file():
            self._index_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        else:
            self._index_manifest = None

        rel_path = self._index_dir / "ad_relationships.json"
        if rel_path.is_file():
            rels = json.loads(rel_path.read_text(encoding="utf-8"))
            for row in rels:
                aid = row.get("ad_id")
                if aid:
                    self._ad_relationships_by_id[str(aid)] = row

    def get_index_inspection_mode(self) -> str:
        self._ensure_loaded()
        if not self._index_manifest:
            return "index_missing"
        return str(self._index_manifest.get("inspection_mode") or "unknown")

    def _load_asset_record(self, content_hash: str) -> Optional[Dict[str, Any]]:
        if not content_hash:
            return None
        if content_hash in self._asset_cache:
            return self._asset_cache[content_hash]
        asset_path = self._index_dir / "assets" / f"{content_hash}.json"
        if not asset_path.is_file():
            return None
        rec = json.loads(asset_path.read_text(encoding="utf-8"))
        self._asset_cache[content_hash] = rec
        return rec

    def lookup_ad_creative_evidence(
        self,
        ad_id: str,
        ad_row: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Return a structured, honest creative evidence summary for one ad_id."""
        if ad_row is not None and ad_row.get("ad_id") is not None and str(ad_row["ad_id"]) != str(ad_id):
            raise ValueError(
                f"Ad identity mismatch in creative lookup: ad_id={ad_id!r} != ad_row['ad_id']={ad_row.get('ad_id')!r}"
            )
        self._ensure_loaded()
        rel = self._ad_relationships_by_id.get(ad_id)
        raw_paths = parse_media_paths((ad_row or {}).get("media_path"))
        assets_meta: List[Dict[str, Any]] = []
        asset_records: List[Dict[str, Any]] = []
        card_entries: List[Dict[str, Any]] = []

        if rel is not None:
            sorted_assets = sorted(rel.get("assets", []), key=lambda x: int(x.get("order_index", 0)))
            for idx, item in enumerate(sorted_assets):
                chash = str(item.get("content_hash") or "")
                rec = self._load_asset_record(chash) if chash else None
                assets_meta.append(item)
                if rec is not None:
                    asset_records.append(rec)
                card_entries.append({"order_index": int(item.get("order_index", idx)), "meta": item, "record": rec})
        elif raw_paths and self._index_manifest:
            p2h = self._index_manifest.get("path_to_hash") or {}
            for idx, rel_p in enumerate(raw_paths):
                chash = str(p2h.get(rel_p) or "")
                rec = self._load_asset_record(chash) if chash else None
                item = {"order_index": idx, "relative_path": rel_p, "content_hash": chash}
                assets_meta.append(item)
                if rec is not None:
                    asset_records.append(rec)
                card_entries.append({"order_index": idx, "meta": item, "record": rec})

        media_count = len(assets_meta) if rel is not None else len(raw_paths)
        is_carousel = media_count > 1
        media_types = [
            str(r.get("asset_metadata", {}).get("media_type") or "unknown")
            for r in asset_records
            if r.get("asset_metadata", {}).get("status") == "success"
        ]
        failed_assets = [
            r for r in asset_records if r.get("asset_metadata", {}).get("status") != "success"
        ]
        inspection_modes = sorted(
            set(str(r.get("asset_metadata", {}).get("inspection_mode") or "unknown") for r in asset_records)
        )
        asset_ids = [
            str(r.get("asset_metadata", {}).get("asset_id"))
            for r in asset_records
            if r.get("asset_metadata", {}).get("asset_id")
        ]

        # Per-card provenance tracking for carousels & multi-asset ads (2C)
        unverified_vision_cards: List[str] = []
        unverified_ocr_cards: List[str] = []
        missing_cards: List[str] = []
        for ce in card_entries:
            ord_idx = ce["order_index"]
            rec = ce["record"]
            if rec is None or rec.get("asset_metadata", {}).get("status") != "success":
                missing_cards.append(f"card[{ord_idx}]")
                continue
            meta = rec.get("asset_metadata", {})
            cid = str(meta.get("asset_id") or ce["meta"].get("relative_path") or ord_idx)
            cmode = str(meta.get("inspection_mode") or "unknown")
            _c_ocr_blks, c_ocr_insp, _c_unc = _extract_asset_ocr_blocks([rec])
            _c_vis_toks, c_vis_insp = _extract_asset_visual_terms([rec])
            if cmode not in _VERIFIED_VISION_INSPECTION_MODES or not c_vis_insp:
                unverified_vision_cards.append(f"card[{ord_idx}]:{cid}(mode={cmode},vision={c_vis_insp})")
            if cmode not in _VERIFIED_VISION_INSPECTION_MODES or not c_ocr_insp:
                unverified_ocr_cards.append(f"card[{ord_idx}]:{cid}(mode={cmode},ocr={c_ocr_insp})")

        ocr_blocks, any_ocr_inspected, has_uncertain_ocr = _extract_asset_ocr_blocks(asset_records)
        visual_tokens, any_vision_inspected = _extract_asset_visual_terms(asset_records)
        all_cards_present = media_count > 0 and len(asset_records) == media_count and not missing_cards
        vision_inspected = all_cards_present and not unverified_vision_cards and any_vision_inspected
        ocr_inspected = all_cards_present and not unverified_ocr_cards and any_ocr_inspected

        # Audio silence check across video assets (directly observed via ffmpeg volumedetect)
        audio_silence_states: List[Optional[bool]] = []
        for rec in asset_records:
            meta = rec.get("asset_metadata", {})
            if meta.get("status") == "success" and meta.get("media_type") == "video":
                aval = rec.get("visual_facts", {}).get("audio_stream", {}).get("value") or {}
                audio_silence_states.append(aval.get("is_effectively_silent"))

        unresolved_obs: List[str] = []
        for rec in asset_records:
            for uo in rec.get("unresolved_observations", []):
                cat = uo.get("category")
                if cat:
                    unresolved_obs.append(str(cat))

        return {
            "ad_id": ad_id,
            "indexed": rel is not None or len(asset_records) > 0 or media_count == 0,
            "media_count": media_count,
            "is_carousel": is_carousel,
            "media_types": media_types,
            "asset_ids": asset_ids,
            "inspection_modes": inspection_modes,
            "failed_asset_count": len(failed_assets),
            "missing_cards": missing_cards,
            "unverified_vision_cards": unverified_vision_cards,
            "unverified_ocr_cards": unverified_ocr_cards,
            "all_cards_vision_verified": all_cards_present and not unverified_vision_cards,
            "all_cards_ocr_verified": all_cards_present and not unverified_ocr_cards,
            "ocr_inspected": ocr_inspected,
            "has_uncertain_ocr": has_uncertain_ocr,
            "ocr_block_count": len(ocr_blocks),
            "vision_inspected": vision_inspected,
            "visual_token_count": len(visual_tokens),
            "audio_silence_states": audio_silence_states,
            "unresolved_observation_categories": sorted(set(unresolved_obs)),
            "card_entries": card_entries,
            "asset_records": asset_records,
            "ocr_blocks": ocr_blocks,
            "visual_tokens": visual_tokens,
        }

    def evaluate_case_creative_gates(
        self,
        bundle: CaseEvidenceBundle,
        creative_restrictions: Sequence[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Evaluate all active case creative/slot restrictions against the creative index."""
        self._ensure_loaded()
        index_mode = self.get_index_inspection_mode()

        eligible_scope_ids = {s["scope_id"] for s in bundle.scopes if s.get("eligible") == 1}
        candidate_ad_ids = sorted(
            {
                d["ad_id"]
                for d in bundle.deliveries
                if d["scope_id"] in eligible_scope_ids
                and bundle.ads_by_id.get(d["ad_id"], {}).get("ad_source") == "campaign"
            }
        )
        ad_summaries: Dict[str, Dict[str, Any]] = {}
        for aid in candidate_ad_ids:
            info = self.lookup_ad_creative_evidence(aid, bundle.ads_by_id.get(aid))
            ad_summaries[aid] = {
                "ad_id": aid,
                "indexed": info["indexed"],
                "media_count": info["media_count"],
                "is_carousel": info["is_carousel"],
                "media_types": info["media_types"],
                "asset_ids": info["asset_ids"],
                "inspection_modes": info["inspection_modes"],
                "ocr_inspected": info["ocr_inspected"],
                "vision_inspected": info["vision_inspected"],
                "unresolved_observation_categories": info["unresolved_observation_categories"],
            }

        excluded_candidates: Dict[Tuple[str, str], str] = {}
        evaluations: List[Dict[str, Any]] = []
        unresolved_observations: List[str] = []
        has_unresolved = False

        if not creative_restrictions:
            return {
                "index_inspection_mode": index_mode,
                "active_restriction_count": 0,
                "excluded_candidates": excluded_candidates,
                "evaluations": evaluations,
                "ad_creative_summaries": ad_summaries,
                "has_unresolved_creative_evidence": False,
                "unresolved_observations": [],
                "authorizes_funding": False,
            }

        for restr in creative_restrictions:
            sid = str(restr["scope_id"])
            aid = str(restr["ad_id"])
            lim_id = str(restr.get("limit_id") or "unknown_limit")
            req_text = str(restr.get("original_source_text") or "")
            ad_row = bundle.ads_by_id.get(aid, {})
            info = self.lookup_ad_creative_evidence(aid, ad_row)
            cta = str(ad_row.get("cta") or "").strip()

            checks: List[Dict[str, Any]] = []
            verdict = _VERDICT_COMPLIANT_VERIFIED
            evidence_state = EVIDENCE_STATE_DIRECTLY_OBSERVED
            exclude_reason: Optional[str] = None

            # 0. Copy-mandate deterministic check (for wording/copy/message rules)
            if restr.get("requires_copy_check") and restr.get("required_copy_phrase"):
                copy_res = _evaluate_ad_copy_requirement(
                    str(ad_row.get("ad_copy") or ""),
                    str(restr["required_copy_phrase"]),
                    info["media_count"],
                )
                checks.append(
                    {
                        "check": "requires_copy_check",
                        "state": copy_res["evidence_state"],
                        "detail": copy_res["detail"],
                    }
                )
                if copy_res["verdict"] != _VERDICT_COMPLIANT_VERIFIED:
                    verdict = copy_res["verdict"]
                    evidence_state = copy_res["evidence_state"]
                    exclude_reason = f"{copy_res['exclude_reason_prefix']}:{lim_id}"
                    if verdict == _VERDICT_UNRESOLVED_REVIEW:
                        has_unresolved = True
                        unresolved_observations.append(copy_res["detail"])

            # 1. Missing or failed asset inspection on an ad that has media
            if verdict == _VERDICT_COMPLIANT_VERIFIED and (
                info["failed_asset_count"] > 0
                or info["missing_cards"]
                or (info["media_count"] > 0 and len(info["asset_records"]) != info["media_count"])
            ):
                verdict = _VERDICT_UNRESOLVED_OFFLINE
                evidence_state = EVIDENCE_STATE_NOT_INSPECTED
                exclude_reason = f"creative_asset_not_inspected:{lim_id}"
                has_unresolved = True
                msg = (
                    f"Creative assets for ({sid},{aid}) under {lim_id} are missing or failed inspection "
                    f"(missing_cards={info['missing_cards']})."
                )
                unresolved_observations.append(msg)
                checks.append(
                    {
                        "check": "asset_index_availability",
                        "state": EVIDENCE_STATE_NOT_INSPECTED,
                        "detail": msg,
                    }
                )

            # 2. Structural checks (directly observable even under local_media_probe)
            if verdict == _VERDICT_COMPLIANT_VERIFIED and restr.get("requires_caption_only"):
                if info["media_count"] > 0:
                    verdict = _VERDICT_NON_COMPLIANT_CONFIRMED
                    evidence_state = EVIDENCE_STATE_DIRECTLY_OBSERVED
                    exclude_reason = f"creative_structural_mismatch_caption_only:{lim_id}"
                    checks.append(
                        {
                            "check": "requires_caption_only",
                            "state": EVIDENCE_STATE_DIRECTLY_OBSERVED,
                            "detail": f"Slot requires caption-only unit, but {aid} attaches {info['media_count']} media file(s).",
                        }
                    )
                else:
                    checks.append(
                        {
                            "check": "requires_caption_only",
                            "state": EVIDENCE_STATE_DIRECTLY_OBSERVED,
                            "detail": f"Ad {aid} has 0 media attachments (caption-only verified).",
                        }
                    )

            if verdict == _VERDICT_COMPLIANT_VERIFIED and restr.get("requires_carousel"):
                if info["media_count"] <= 1:
                    verdict = _VERDICT_NON_COMPLIANT_CONFIRMED
                    evidence_state = EVIDENCE_STATE_CONFIRMED_ABSENT
                    exclude_reason = f"creative_structural_mismatch_carousel_required:{lim_id}"
                    checks.append(
                        {
                            "check": "requires_carousel",
                            "state": EVIDENCE_STATE_CONFIRMED_ABSENT,
                            "detail": f"Slot requires multi-card carousel gallery, but {aid} has {info['media_count']} asset(s).",
                        }
                    )
                else:
                    checks.append(
                        {
                            "check": "requires_carousel",
                            "state": EVIDENCE_STATE_DIRECTLY_OBSERVED,
                            "detail": f"Ad {aid} is a {info['media_count']}-card carousel.",
                        }
                    )

            if verdict == _VERDICT_COMPLIANT_VERIFIED and restr.get("requires_single_image"):
                if info["media_count"] != 1 or info["media_types"] != ["image"]:
                    verdict = _VERDICT_NON_COMPLIANT_CONFIRMED
                    evidence_state = EVIDENCE_STATE_DIRECTLY_OBSERVED
                    exclude_reason = f"creative_structural_mismatch_single_image:{lim_id}"
                    checks.append(
                        {
                            "check": "requires_single_image",
                            "state": EVIDENCE_STATE_DIRECTLY_OBSERVED,
                            "detail": f"Slot requires exactly 1 image, but {aid} has {info['media_count']} asset(s) of types {info['media_types']}.",
                        }
                    )
                else:
                    checks.append(
                        {
                            "check": "requires_single_image",
                            "state": EVIDENCE_STATE_DIRECTLY_OBSERVED,
                            "detail": f"Ad {aid} has exactly 1 image asset.",
                        }
                    )

            if verdict == _VERDICT_COMPLIANT_VERIFIED and restr.get("requires_video_frame"):
                if info["media_count"] == 0 or (
                    info["media_types"]
                    and all(mt != "unknown" for mt in info["media_types"])
                    and "video" not in info["media_types"]
                ):
                    verdict = _VERDICT_NON_COMPLIANT_CONFIRMED
                    evidence_state = EVIDENCE_STATE_CONFIRMED_ABSENT
                    exclude_reason = f"creative_video_frame_non_video:{lim_id}"
                    checks.append(
                        {
                            "check": "requires_video_frame_media_type",
                            "state": EVIDENCE_STATE_CONFIRMED_ABSENT,
                            "detail": (
                                f"Slot requires video frame/footage under {lim_id}, but {aid} has non-video "
                                f"media types {info['media_types']} (media_count={info['media_count']})."
                            ),
                        }
                    )

            if verdict == _VERDICT_COMPLIANT_VERIFIED and restr.get("requires_audio_silence"):
                if info["media_count"] == 0 or "video" not in info["media_types"]:
                    verdict = _VERDICT_NON_COMPLIANT_CONFIRMED
                    evidence_state = EVIDENCE_STATE_CONFIRMED_ABSENT
                    exclude_reason = f"creative_audio_silence_non_video:{lim_id}"
                    checks.append(
                        {
                            "check": "requires_audio_silence",
                            "state": EVIDENCE_STATE_CONFIRMED_ABSENT,
                            "detail": (
                                f"Slot requires silent video cut, but {aid} has non-video media types "
                                f"{info['media_types']} (media_count={info['media_count']})."
                            ),
                        }
                    )
                elif not info["audio_silence_states"] or any(s is None for s in info["audio_silence_states"]):
                    verdict = _VERDICT_UNRESOLVED_OFFLINE
                    evidence_state = EVIDENCE_STATE_NOT_INSPECTED
                    exclude_reason = f"creative_audio_stream_unprobed:{lim_id}"
                    has_unresolved = True
                    msg = (
                        f"Slot requires silent video audio under {lim_id}, but video audio stream for "
                        f"({sid},{aid}) is unprobed/unknown (not_inspected != silent)."
                    )
                    unresolved_observations.append(msg)
                    checks.append(
                        {
                            "check": "requires_audio_silence",
                            "state": EVIDENCE_STATE_NOT_INSPECTED,
                            "detail": msg,
                        }
                    )
                elif any(s is False for s in info["audio_silence_states"]):
                    verdict = _VERDICT_NON_COMPLIANT_CONFIRMED
                    evidence_state = EVIDENCE_STATE_DIRECTLY_OBSERVED
                    exclude_reason = f"creative_audio_not_silent:{lim_id}"
                    checks.append(
                        {
                            "check": "requires_audio_silence",
                            "state": EVIDENCE_STATE_DIRECTLY_OBSERVED,
                            "detail": f"Slot requires silent graphic cut, but {aid} has non-silent active audio track.",
                        }
                    )
                else:
                    checks.append(
                        {
                            "check": "requires_audio_silence",
                            "state": EVIDENCE_STATE_DIRECTLY_OBSERVED,
                            "detail": f"Video audio track on {aid} is measured effectively silent.",
                        }
                    )

            if verdict == _VERDICT_COMPLIANT_VERIFIED and restr.get("required_cta"):
                req_cta = str(restr["required_cta"]).strip()
                req_low = req_text.lower()
                if "uses " in req_low or "keep the" in req_low or "button" in req_low:
                    if cta.lower() != req_cta.lower():
                        verdict = _VERDICT_NON_COMPLIANT_CONFIRMED
                        evidence_state = EVIDENCE_STATE_CONFIRMED_ABSENT
                        exclude_reason = f"creative_cta_mismatch:{lim_id}:{cta}!={req_cta}"
                        checks.append(
                            {
                                "check": "required_cta",
                                "state": EVIDENCE_STATE_CONFIRMED_ABSENT,
                                "detail": f"Ad {aid} CTA is '{cta}', expected '{req_cta}'.",
                            }
                        )
                    else:
                        checks.append(
                            {
                                "check": "required_cta",
                                "state": EVIDENCE_STATE_DIRECTLY_OBSERVED,
                                "detail": f"Ad {aid} CTA '{cta}' matches required '{req_cta}'.",
                            }
                        )

            # 3. Visual / OCR / Video-frame semantic gates (strictly all-card verified)
            needs_vision = bool(restr.get("requires_visual_vision"))
            needs_ocr = bool(restr.get("requires_ocr"))
            needs_video_frame = bool(restr.get("requires_video_frame"))
            needs_multimodal = needs_vision or needs_ocr or needs_video_frame

            if verdict == _VERDICT_COMPLIANT_VERIFIED and needs_multimodal:
                if info["media_count"] == 0:
                    verdict = _VERDICT_NON_COMPLIANT_CONFIRMED
                    evidence_state = EVIDENCE_STATE_CONFIRMED_ABSENT
                    exclude_reason = f"creative_missing_required_media:{lim_id}"
                    checks.append(
                        {
                            "check": "multimodal_media_presence",
                            "state": EVIDENCE_STATE_CONFIRMED_ABSENT,
                            "detail": f"Visual/OCR/frame requirement under {lim_id} cannot be met by text-only ad {aid}.",
                        }
                    )
                else:
                    missing_modalities: List[str] = []
                    unverified_cards_detail: List[str] = []
                    if needs_ocr and not info["ocr_inspected"]:
                        missing_modalities.append("ocr")
                        unverified_cards_detail.extend(info["unverified_ocr_cards"])
                    if (needs_vision or needs_video_frame) and not info["vision_inspected"]:
                        missing_modalities.append("semantic_vision")
                        unverified_cards_detail.extend(info["unverified_vision_cards"])

                    if missing_modalities:
                        verdict = _VERDICT_UNRESOLVED_OFFLINE
                        evidence_state = EVIDENCE_STATE_NOT_INSPECTED
                        exclude_reason = f"creative_evidence_uninspected_offline:{lim_id}:{'+'.join(missing_modalities)}"
                        has_unresolved = True
                        cards_str = f" unverified_cards={sorted(set(unverified_cards_detail))}" if unverified_cards_detail else ""
                        msg = (
                            f"Active creative rule {lim_id} for ({sid},{aid}) requires {missing_modalities}, "
                            f"which is NOT verified across all asset cards under mode '{index_mode}'{cards_str} "
                            "(not_inspected != compliant)."
                        )
                        unresolved_observations.append(msg)
                        checks.append(
                            {
                                "check": "multimodal_inspection_availability",
                                "state": EVIDENCE_STATE_NOT_INSPECTED,
                                "detail": msg,
                            }
                        )
                    else:
                        # All cards carry verified multimodal inspection. For video-frame mandates,
                        # evaluate required video observations strictly from verified video asset(s).
                        eval_records = (
                            [
                                r
                                for r in info["asset_records"]
                                if r.get("asset_metadata", {}).get("media_type") == "video"
                            ]
                            if needs_video_frame
                            else list(info["asset_records"])
                        )
                        ocr_blocks = info["ocr_blocks"]
                        clear_ocr = " ".join(
                            str(b.get("text") or "").lower()
                            for b in ocr_blocks
                            if float(b.get("confidence", 0.0)) >= 0.8 and b.get("legibility") == "clear"
                        )
                        uncertain_ocr = " ".join(
                            str(b.get("text") or "").lower()
                            for b in ocr_blocks
                            if float(b.get("confidence", 0.0)) < 0.8 or b.get("legibility") != "clear"
                        )

                        # 3a. Explicit prohibited quoted text across all cards
                        for prohib in _PROHIBITED_PHRASE_RE.findall(req_text):
                            p_low = prohib.lower()
                            if p_low in clear_ocr:
                                verdict = _VERDICT_NON_COMPLIANT_CONFIRMED
                                evidence_state = EVIDENCE_STATE_DIRECTLY_OBSERVED
                                exclude_reason = f"creative_prohibited_text_detected:{lim_id}:{prohib}"
                                checks.append(
                                    {
                                        "check": "prohibited_onscreen_text",
                                        "state": EVIDENCE_STATE_DIRECTLY_OBSERVED,
                                        "detail": f"Prohibited on-screen text '{prohib}' clearly observed in OCR.",
                                    }
                                )
                                break
                            if p_low in uncertain_ocr:
                                verdict = _VERDICT_UNRESOLVED_REVIEW
                                evidence_state = EVIDENCE_STATE_HUMAN_REVIEW
                                exclude_reason = f"creative_prohibited_text_uncertain_ocr:{lim_id}:{prohib}"
                                has_unresolved = True
                                msg = f"Prohibited text '{prohib}' matched uncertain OCR on ({sid},{aid}); human review required."
                                unresolved_observations.append(msg)
                                checks.append(
                                    {
                                        "check": "prohibited_onscreen_text",
                                        "state": EVIDENCE_STATE_HUMAN_REVIEW,
                                        "detail": msg,
                                    }
                                )
                                break

                        # 3b. Explicit required quoted text
                        if verdict == _VERDICT_COMPLIANT_VERIFIED:
                            for req_q in _REQUIRED_QUOTED_TEXT_RE.findall(req_text):
                                rq_low = req_q.lower()
                                if rq_low in clear_ocr:
                                    checks.append(
                                        {
                                            "check": "required_onscreen_text",
                                            "state": EVIDENCE_STATE_DIRECTLY_OBSERVED,
                                            "detail": f"Required on-screen text '{req_q}' clearly observed in OCR.",
                                        }
                                    )
                                elif rq_low in uncertain_ocr:
                                    verdict = _VERDICT_UNRESOLVED_REVIEW
                                    evidence_state = EVIDENCE_STATE_HUMAN_REVIEW
                                    exclude_reason = f"creative_required_text_uncertain_ocr:{lim_id}:{req_q}"
                                    has_unresolved = True
                                    msg = f"Required text '{req_q}' only in uncertain OCR on ({sid},{aid}); cannot assume compliance."
                                    unresolved_observations.append(msg)
                                    checks.append(
                                        {
                                            "check": "required_onscreen_text",
                                            "state": EVIDENCE_STATE_HUMAN_REVIEW,
                                            "detail": msg,
                                        }
                                    )
                                    break
                                else:
                                    verdict = _VERDICT_UNRESOLVED_REVIEW
                                    evidence_state = EVIDENCE_STATE_NOT_DETECTED
                                    exclude_reason = f"creative_required_text_not_detected:{lim_id}:{req_q}"
                                    has_unresolved = True
                                    msg = (
                                        f"Required text '{req_q}' was not_detected in inspected OCR on ({sid},{aid}); "
                                        "refusing to assume compliance."
                                    )
                                    unresolved_observations.append(msg)
                                    checks.append(
                                        {
                                            "check": "required_onscreen_text",
                                            "state": EVIDENCE_STATE_NOT_DETECTED,
                                            "detail": msg,
                                        }
                                    )
                                    break

                        # 3c. Uncertain OCR anywhere on an OCR-gated creative forces conservative review
                        if verdict == _VERDICT_COMPLIANT_VERIFIED and needs_ocr and info["has_uncertain_ocr"]:
                            verdict = _VERDICT_UNRESOLVED_REVIEW
                            evidence_state = EVIDENCE_STATE_HUMAN_REVIEW
                            exclude_reason = f"creative_uncertain_ocr_requires_review:{lim_id}"
                            has_unresolved = True
                            msg = f"Inspected OCR on ({sid},{aid}) contains low-confidence/uncertain text blocks."
                            unresolved_observations.append(msg)
                            checks.append(
                                {
                                    "check": "ocr_legibility_gate",
                                    "state": EVIDENCE_STATE_HUMAN_REVIEW,
                                    "detail": msg,
                                }
                            )

                        # 3d. Semantic vision / video-frame verification (fail-closed + negation + OR + prohibition-only)
                        if verdict == _VERDICT_COMPLIANT_VERIFIED and (needs_vision or needs_video_frame):
                            has_all_verified_vision = info["all_cards_vision_verified"]
                            all_clauses_info = _extract_asset_visual_clauses(info["asset_records"])
                            req_clauses_info = _extract_asset_visual_clauses(eval_records)
                            req_clauses_dnf, prohib_groups, allows_absence_alt = _extract_visual_requirement_groups(
                                req_text
                            )

                            if not has_all_verified_vision:
                                verdict = _VERDICT_UNRESOLVED_OFFLINE
                                evidence_state = EVIDENCE_STATE_NOT_INSPECTED
                                exclude_reason = f"creative_vision_unverified_mode:{lim_id}"
                                has_unresolved = True
                                msg = (
                                    f"Vision inspection on ({sid},{aid}) lacks verified multimodal provenance "
                                    f"across all cards (modes={info['inspection_modes']}, unverified={info['unverified_vision_cards']})."
                                )
                                unresolved_observations.append(msg)
                                checks.append(
                                    {
                                        "check": "semantic_vision_provenance",
                                        "state": EVIDENCE_STATE_NOT_INSPECTED,
                                        "detail": msg,
                                    }
                                )
                            else:
                                # Check prohibited visual concepts ONLY against positive (unnegated, non-uncertain) observations
                                pos_all_tokens = all_clauses_info["positive_tokens"]
                                matched_prohib: Optional[List[str]] = None
                                for pg in prohib_groups:
                                    if all(_token_matches_observed(tok, pos_all_tokens) for tok in pg):
                                        matched_prohib = pg
                                        break

                                if matched_prohib is not None:
                                    verdict = _VERDICT_NON_COMPLIANT_CONFIRMED
                                    evidence_state = EVIDENCE_STATE_DIRECTLY_OBSERVED
                                    exclude_reason = (
                                        f"creative_prohibited_visual_detected:{lim_id}:{'_'.join(matched_prohib)}"
                                    )
                                    checks.append(
                                        {
                                            "check": "semantic_vision_prohibited_concept",
                                            "state": EVIDENCE_STATE_DIRECTLY_OBSERVED,
                                            "detail": (
                                                f"Prohibited visual concept {matched_prohib} observed in positive "
                                                f"multimodal observations on ({sid},{aid})."
                                            ),
                                        }
                                    )
                                elif not req_clauses_dnf and prohib_groups:
                                    # 2E: Pure prohibition-only visual rule with clean verified multimodal inspection
                                    if req_clauses_info["uncertain_clauses"]:
                                        verdict = _VERDICT_UNRESOLVED_REVIEW
                                        evidence_state = EVIDENCE_STATE_HUMAN_REVIEW
                                        exclude_reason = f"creative_visual_uncertain_under_prohibition:{lim_id}"
                                        has_unresolved = True
                                        msg = (
                                            f"Uncertain visual observation {req_clauses_info['uncertain_clauses']} under "
                                            f"prohibition rule {lim_id} on ({sid},{aid}); human review required."
                                        )
                                        unresolved_observations.append(msg)
                                        checks.append(
                                            {
                                                "check": "semantic_vision_prohibition_clean",
                                                "state": EVIDENCE_STATE_HUMAN_REVIEW,
                                                "detail": msg,
                                            }
                                        )
                                    else:
                                        evidence_state = EVIDENCE_STATE_DIRECTLY_OBSERVED
                                        checks.append(
                                            {
                                                "check": "semantic_vision_prohibition_clean",
                                                "state": EVIDENCE_STATE_DIRECTLY_OBSERVED,
                                                "detail": (
                                                    f"Verified multimodal inspection confirmed none of prohibited concepts "
                                                    f"{prohib_groups} are present on ({sid},{aid})."
                                                ),
                                            }
                                        )
                                elif req_clauses_dnf:
                                    pos_req_tokens = req_clauses_info["positive_tokens"]
                                    neg_req_clauses = req_clauses_info["negated_clause_tokens"]
                                    unc_req_clauses = req_clauses_info["uncertain_clause_tokens"]

                                    satisfied_all_dnf = True
                                    negated_match: Optional[List[str]] = None
                                    uncertain_match: Optional[List[str]] = None
                                    unmatched_branches: List[List[str]] = []

                                    for dnf_clause in req_clauses_dnf:
                                        clause_satisfied = False
                                        # First check whether ANY branch in this OR-clause is positively satisfied
                                        # WITHOUT being explicitly negated in another observation.
                                        for branch in dnf_clause:
                                            branch_pos_ok = all(
                                                _token_matches_observed(tok, pos_req_tokens) for tok in branch
                                            )
                                            branch_explicitly_negated = any(
                                                all(_token_matches_observed(tok, ntoks) for tok in branch)
                                                or (len(branch) > 1 and _token_matches_observed(branch[-1], ntoks) and len(ntoks) <= 2)
                                                for ntoks in neg_req_clauses
                                            )
                                            if branch_pos_ok and not branch_explicitly_negated:
                                                clause_satisfied = True
                                                break
                                            if branch_explicitly_negated and negated_match is None:
                                                negated_match = branch
                                        if not clause_satisfied:
                                            for branch in dnf_clause:
                                                if any(
                                                    all(_token_matches_observed(tok, utoks) for tok in branch)
                                                    for utoks in unc_req_clauses
                                                ):
                                                    uncertain_match = branch
                                                    break
                                            if allows_absence_alt and not req_clauses_info["uncertain_clauses"] and not matched_prohib:
                                                # E.g. case_638/639: "shows the correct location or displays no other store address"
                                                # Only satisfied if no prohibited address and verified OCR/vision clean
                                                clause_satisfied = True
                                            else:
                                                satisfied_all_dnf = False
                                                unmatched_branches.extend(dnf_clause)
                                                break

                                    if satisfied_all_dnf:
                                        evidence_state = EVIDENCE_STATE_DIRECTLY_OBSERVED
                                        checks.append(
                                            {
                                                "check": "semantic_vision_verified",
                                                "state": EVIDENCE_STATE_DIRECTLY_OBSERVED,
                                                "detail": (
                                                    f"Required visual concepts {req_clauses_dnf} matched verified "
                                                    f"multimodal observations on ({sid},{aid})."
                                                ),
                                            }
                                        )
                                    elif negated_match is not None:
                                        verdict = _VERDICT_NON_COMPLIANT_CONFIRMED
                                        evidence_state = EVIDENCE_STATE_CONFIRMED_ABSENT
                                        exclude_reason = (
                                            f"creative_required_visual_negated:{lim_id}:{'+'.join(negated_match)}"
                                        )
                                        checks.append(
                                            {
                                                "check": "semantic_vision_negated_concept",
                                                "state": EVIDENCE_STATE_CONFIRMED_ABSENT,
                                                "detail": (
                                                    f"Required visual concept {negated_match} was explicitly negated "
                                                    f"in multimodal observations {req_clauses_info['negated_clauses']} "
                                                    f"on ({sid},{aid}); refusing to pass."
                                                ),
                                            }
                                        )
                                    elif uncertain_match is not None or req_clauses_info["uncertain_clauses"]:
                                        verdict = _VERDICT_UNRESOLVED_REVIEW
                                        evidence_state = EVIDENCE_STATE_HUMAN_REVIEW
                                        exclude_reason = f"creative_required_visual_uncertain:{lim_id}"
                                        has_unresolved = True
                                        msg = (
                                            f"Required visual concept on ({sid},{aid}) was only observed with uncertainty "
                                            f"{req_clauses_info['uncertain_clauses']}; human review required."
                                        )
                                        unresolved_observations.append(msg)
                                        checks.append(
                                            {
                                                "check": "semantic_vision_uncertainty",
                                                "state": EVIDENCE_STATE_HUMAN_REVIEW,
                                                "detail": msg,
                                            }
                                        )
                                    elif not req_clauses_info["has_any_observation"]:
                                        verdict = _VERDICT_UNRESOLVED_REVIEW
                                        evidence_state = EVIDENCE_STATE_NOT_DETECTED
                                        exclude_reason = f"creative_visual_evidence_empty:{lim_id}"
                                        has_unresolved = True
                                        msg = f"Vision inspection on ({sid},{aid}) returned no descriptive visual tokens."
                                        unresolved_observations.append(msg)
                                        checks.append(
                                            {
                                                "check": "semantic_vision_tokens",
                                                "state": EVIDENCE_STATE_NOT_DETECTED,
                                                "detail": msg,
                                            }
                                        )
                                    else:
                                        verdict = _VERDICT_UNRESOLVED_REVIEW
                                        evidence_state = EVIDENCE_STATE_NOT_DETECTED
                                        missing_lbl = "+".join(unmatched_branches[0]) if unmatched_branches else "unknown"
                                        exclude_reason = (
                                            f"creative_required_visual_not_matched:{lim_id}:{missing_lbl}"
                                        )
                                        has_unresolved = True
                                        msg = (
                                            f"Required visual concept alternatives {req_clauses_dnf} from rule {lim_id} "
                                            f"were not matched in positive visual tokens {sorted(pos_req_tokens)} "
                                            f"on ({sid},{aid}); refusing to assume compliance."
                                        )
                                        unresolved_observations.append(msg)
                                        checks.append(
                                            {
                                                "check": "semantic_vision_requirement_match",
                                                "state": EVIDENCE_STATE_NOT_DETECTED,
                                                "detail": msg,
                                            }
                                        )
                                elif needs_ocr and len(_REQUIRED_QUOTED_TEXT_RE.findall(req_text)) > 0:
                                    evidence_state = EVIDENCE_STATE_DIRECTLY_OBSERVED
                                    checks.append(
                                        {
                                            "check": "semantic_vision_verified",
                                            "state": EVIDENCE_STATE_DIRECTLY_OBSERVED,
                                            "detail": (
                                                f"Quoted on-screen text verified under OCR with verified multimodal "
                                                f"vision inspection on ({sid},{aid})."
                                            ),
                                        }
                                    )
                                else:
                                    verdict = _VERDICT_UNRESOLVED_REVIEW
                                    evidence_state = EVIDENCE_STATE_HUMAN_REVIEW
                                    exclude_reason = f"creative_visual_rule_requires_human_review:{lim_id}"
                                    has_unresolved = True
                                    msg = (
                                        f"Visual requirement under {lim_id} on ({sid},{aid}) could not be "
                                        "deterministically matched to explicit visual tokens; human review required."
                                    )
                                    unresolved_observations.append(msg)
                                    checks.append(
                                        {
                                            "check": "semantic_vision_requirement_match",
                                            "state": EVIDENCE_STATE_HUMAN_REVIEW,
                                            "detail": msg,
                                        }
                                    )

            if exclude_reason is not None:
                prev_reason = excluded_candidates.get((sid, aid))
                if prev_reason is None:
                    excluded_candidates[(sid, aid)] = exclude_reason
                elif exclude_reason not in prev_reason:
                    excluded_candidates[(sid, aid)] = f"{prev_reason}; {exclude_reason}"

            assert evidence_state in VALID_EVIDENCE_STATES
            evaluations.append(
                {
                    "limit_id": lim_id,
                    "scope_id": sid,
                    "ad_variant_id": aid,
                    "original_source_text": req_text,
                    "source_location": restr.get("source_location", f"ad_limit:{lim_id}"),
                    "asset_ids": info["asset_ids"],
                    "asset_inspection_modes": info["inspection_modes"],
                    "verdict": verdict,
                    "evidence_state": evidence_state,
                    "excluded_from_funding": exclude_reason is not None,
                    "exclusion_reason": exclude_reason,
                    "checks": checks,
                    "authorizes_funding": False,
                }
            )

        return {
            "index_inspection_mode": index_mode,
            "active_restriction_count": len(creative_restrictions),
            "excluded_candidates": excluded_candidates,
            "evaluations": evaluations,
            "ad_creative_summaries": ad_summaries,
            "has_unresolved_creative_evidence": has_unresolved,
            "unresolved_observations": list(dict.fromkeys(unresolved_observations)),
            "authorizes_funding": False,
        }
