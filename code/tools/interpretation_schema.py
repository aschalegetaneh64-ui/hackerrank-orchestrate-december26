"""Structured interpretation schema, validator, and deterministic prose parsers for Phase 4.

Keeps deterministic constraint parsing and schema validation completely separate from
LLM-generated interpretations and completely separate from the frozen Phase 2 allocator.

Every extracted constraint records:
- `original_source_text`: exact verbatim quote from the request, brief, or active limit
- `source_location`: exact provenance (e.g., `"request.question"`, `"ad_limit:ad-limit_16"`, `"campaign_brief:starbucks.md"`)
- `confidence`: numeric confidence in `[0.0, 1.0]`
- `deterministically_verifiable`: whether deterministic code can verify the constraint against SQLite / creative index
- `extraction_method`: `"deterministic_parser"` or `"llm_structured_interpreter"`
"""

from __future__ import annotations

from datetime import date, timedelta
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from code.tools.allocator import FixedBundleLeg, FixedBundleOption, extract_question_economics
from code.tools.db_tools import MarketingRequest
from code.tools.evidence_retriever import CaseEvidenceBundle


SCHEMA_VERSION = "phase4_interpretation_schema_v1"

VALID_OBJECTIVES = {"cost_per_outcome", "net_value", "max_confirmed_outcomes"}
VALID_OPTIMIZATION_DIRECTIONS = {"minimize", "maximize"}
VALID_CONSTRAINT_CATEGORIES = {
    "objective",
    "outcome_economics",
    "effective_date",
    "reservation_alternative",
    "fixed_bundle_option",
    "pairwise_bundle_conflict",
    "secondary_constraint",
    "per_market_secondary_constraint",
    "worst_case_secondary_bound",
    "dual_safety_check",
    "creative_restriction",
    "placement_restriction",
    "testing_allowance",
    "unresolved_ambiguity",
}

# Known non-creative spend-only ad_limits.reason boilerplate prefixes (never trigger creative visual gates)
_GENERIC_SPEND_LIMIT_PREFIXES = (
    "signed placement clearance for",
    "placement approval for this variant",
    "current signed spend clearance",
    "current approved ceiling for this delivery line",
    "approved local backup capacity",
    "updated operations approval",
    "signed account finance terms",
    "signed indivisible booking",
    "both slots attach to this general pdf",
    "rate-card renewal is still pending",
    "available stock supports",
    "the available stock supports",
    "boston operations cleared",
    "signed northeast rollout clearance",
    "the dealer on this route",
    "the dealer can support",
    "the creative names the other market",
)

# Regexes for deterministic prose-dependent case extraction
# 1. Combinatorial fixed-bundle options (case_293, case_442, and structurally equivalent plans)
_SINGLE_LEG_OPTION_RE = re.compile(
    r"([A-Z][^:.]{2,45}):\s*spend\s+\$([0-9]+(?:\.[0-9]+)?)\s+on\s+(ad_\d+)\s+in\s+([A-Za-z][A-Za-z\s.-]{1,30}?)\s+"
    r"for\s+(\d+)\s+qualifying\s+(?:orders|units|outcomes|installs)\s+from\s+(\d+)\s+\w+\s+with\s+(\d+)\s+expected\s+\w+\.",
    re.IGNORECASE,
)
_TWO_LEG_BUNDLE_RE = re.compile(
    r"([A-Z][^:.]{2,45}bundle[^:.]{0,20}):\s*spend\s+\$([0-9]+(?:\.[0-9]+)?)\s+on\s+([A-Za-z][A-Za-z\s.-]{1,30}?)\s+(ad_\d+)\s+"
    r"for\s+(\d+)\s+qualifying\s+(?:orders|units|outcomes)\s+and\s+\$([0-9]+(?:\.[0-9]+)?)\s+on\s+([A-Za-z][A-Za-z\s.-]{1,30}?)\s+(ad_\d+)\s+for\s+(\d+)\.\s*"
    r"The bundle projects\s+(\d+)\s+\w+\s+from\s+(\d+)\s+([A-Za-z][A-Za-z\s.-]{1,30}?)\s+\w+\s+and\s+(\d+)\s+from\s+(\d+)\s+([A-Za-z][A-Za-z\s.-]{1,30}?)\s+\w+\.",
    re.IGNORECASE,
)
_PER_MARKET_CAP_RE = re.compile(
    r"(?:also\s+a|per[- ]market|every\s+funded\s+market)[^.]{0,50}?([0-9]+(?:\.[0-9]+)?)%\s*(?:\w+\s+)?cap\s+in\s+every\s+funded\s+market|"
    r"([0-9]+(?:\.[0-9]+)?)%\s+(?:\w+\s+)?(?:cap|limit)\s+(?:in\s+every\s+funded\s+market|per\s+funded\s+market)",
    re.IGNORECASE,
)

# 2. Worst-case unresolved-checkout secondary bounds (case_642, case_643, and equivalent audit bounds)
_COHORT_RE = re.compile(
    r"fixed\s+(\d+)[-\s]\w+\s+cohort:\s*(\d+)\s+have\s+been\s+adjudicated\s+and\s+(\w+)\s+(?:are|is)\s+unresolved",
    re.IGNORECASE,
)
_MAX_PER_UNRESOLVED_RE = re.compile(
    r"each\s+unresolved\s+\w+\s+can\s+add\s+at\s+most\s+(\w+)\s+\w+",
    re.IGNORECASE,
)
_OBSERVED_EVENTS_RE = re.compile(
    r"audit\s+handoff\s+records\s+(\d+)\s+\w+\s+among\s+the\s+(\d+)\s+adjudicated",
    re.IGNORECASE,
)

# 3. Dual safety checks (case_382, case_429, and equivalent dual-metric constraints)
_ZERO_MISROUTE_RE = re.compile(
    r"require\s+zero\s+live[- ]mode\s+misroutes?\s+in\s+the\s+separate\s+live[- ]mode\s+routing\s+review",
    re.IGNORECASE,
)

# 4. Extended question-embedded net_value contribution phrasings (beyond allocator.py's primary regex)
_EXT_DATED_TERMS_RE = re.compile(
    r"(?:effective|published(?:\s+and\s+effective)?)\s+on\s+(\d{4}-\d{2}-\d{2})[^.]{0,120}\.",
    re.IGNORECASE,
)
_EXT_AD_DOLLAR_RE = re.compile(
    r"(?:(ad_\d+)\s*(?:is|at|=|:|earns|contributes|pays|worth)\s*\$([0-9]+(?:\.[0-9]+)?)|"
    r"\$([0-9]+(?:\.[0-9]+)?)\s*(?:per\s+[^.,;]{1,35})?\s+for\s+(ad_\d+))",
    re.IGNORECASE,
)

# 5. Proposed test cost, one-time fee, capacity, review window & deadline extraction
_TEST_ARM_COST_RE = re.compile(
    r"\$([0-9]+(?:\.[0-9]+)?)\s*(?:"
    r"-\s*per\s*-\s*arm"
    r"|(?:\s+(?:of\s+|in\s+)?media)?\s+(?:per\s+arm|for\s+each\s+arm)"
    r"|/\s*arm"
    r")\b",
    re.IGNORECASE,
)
_TEST_TOTAL_COST_RE = re.compile(
    r"(?:"
    r"\$([0-9]+(?:\.[0-9]+)?)\s+total\s+(?:test\s+)?(?:media\s+)?(?:cost|spend|price|budget)\b"
    r"|"
    r"(?:\b(?:test|experiment)\s+(?:media\s+)?(?:costs?|priced\s+at|budget\s+(?:is|of))|"
    r"\btotal\s+(?:test\s+|experiment\s+)?(?:media\s+)?(?:cost|spend|price|budget)(?:\s+(?:of|is|at))?)"
    r"\s+\$([0-9]+(?:\.[0-9]+)?)"
    r"(?!\s*(?:(?:of\s+|in\s+)?media\s+)?(?:per\s+arm|for\s+each\s+arm|/\s*arm|-\s*per\s*-\s*arm)\b)"
    r")",
    re.IGNORECASE,
)
_TEST_AMBIGUOUS_COST_RE = re.compile(
    r"(?:"
    r"(?:\bbetween\s+\$[0-9]+(?:\.[0-9]+)?\s+and\s+\$[0-9]+(?:\.[0-9]+)?|"
    r"\$[0-9]+(?:\.[0-9]+)?\s*(?:[-\u2013\u2014]|to|or|vs\.?)\s*\$[0-9]+(?:\.[0-9]+)?)"
    r"[^.\n]{0,45}\b(?:per\s+arm|for\s+each\s+arm|/\s*arm|total\s+(?:test\s+)?(?:media\s+)?(?:cost|budget|spend|price)|setup\s+(?:fee|charge)|media|test|experiment|comparison|slot)\b"
    r"|"
    r"\$[0-9]+(?:\.[0-9]+)?\s*(?:of\s+media\s+)?(?:per\s+arm|for\s+each\s+arm)\s+(?:or|vs\.?|to)\s+\$[0-9]+(?:\.[0-9]+)?(?:\s*(?:of\s+media\s+)?(?:per\s+arm|for\s+each\s+arm))?"
    r")",
    re.IGNORECASE,
)
_TEST_SLOT_CLAUSE_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9_-]{2,25})\s+costs?\s+\$([0-9]+(?:\.[0-9]+)?)\s+total([^.\n]+)\.",
    re.IGNORECASE,
)
_TEST_SETUP_FEE_RE = re.compile(
    r"(?:"
    r"(?:setup\s+(?:fee\s+|charge\s+)?(?:is|of)|setup\s+charge\s+(?:is|of)|one[-\s]time\s+(?:setup\s+)?(?:fee|charge)\s+(?:is|of))\s+\$([0-9]+(?:\.[0-9]+)?)"
    r"|one[-\s]time\s+\$([0-9]+(?:\.[0-9]+)?)\s+(?:setup\s+)?(?:fee|charge)"
    r"|\$([0-9]+(?:\.[0-9]+)?)\s+(?:one[-\s]time\s+)?setup\s+(?:fee|charge)"
    r"|\$([0-9]+(?:\.[0-9]+)?)\s+one[-\s]time\s+(?:fee|charge)"
    r")",
    re.IGNORECASE,
)
_TEST_NO_SETUP_RE = re.compile(r"\bno\s+setup\s+(?:charge|fee)\b", re.IGNORECASE)
_TEST_AMBIGUOUS_ARMS_RE = re.compile(
    r"(?:\b(?:\d+|one|single|two|three|four|five)[-\u2013\u2014]?\s*(?:or|to|/|vs\.?)\s*(?:\d+|one|single|two|three|four|five)\s*[-\s]*arms?\b|"
    r"\bbetween\s+(?:\d+|one|single|two|three|four|five)\s+and\s+(?:\d+|one|single|two|three|four|five)\s*[-\s]*arms?\b|"
    r"\b(?:unknown|unspecified|unclear|omitted|missing|tbd|to\s+be\s+determined)\s+(?:number\s+of\s+)?arms?\b|"
    r"\barm\s+count\s*(?:is\s*)?(?:unknown|unspecified|unclear|omitted|missing|tbd)\b|"
    r"\b(?:without|no)\s+(?:a\s+|an\s+)?(?:specified\s+)?arm\s+count\b)",
    re.IGNORECASE,
)
_TEST_UNQUANTIFIED_MULTI_ARM_RE = re.compile(
    r"\b(?:multi[-\s]?arm|several\s+arms|multiple\s+arms)\b",
    re.IGNORECASE,
)
_TEST_EXPLICIT_ARMS_RE = re.compile(
    r"\b(single|one|two|both|three|four|five|\d+)\s*[-\s]*arms?\b",
    re.IGNORECASE,
)
_TEST_BUDGET_FEASIBILITY_CUE_RE = re.compile(
    r"(?:\bassess\s+a\s+separate\s+test\s+slot\b|"
    r"\ba\s+useful\s+comparison\s+requires\b|"
    r"\bwhether\s+the\s+budget(?:\s+and\s+any\s+stated\s+review\s+date)?\s+supports?\b|"
    r"\bcan\s+the\s+balance\s+buy\b)",
    re.IGNORECASE,
)
_TEST_TARGET_SCOPE_PATTERNS = (
    re.compile(
        r"\bseparate\s+test\s+slot\s+in\s+([A-Za-z][A-Za-z0-9\u2013\u2014\- ]{1,35}?)(?=[.,;?!]|$|\s+(?:using|with|for|at|on|by)\b)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bseparate\s+([A-Za-z][A-Za-z0-9\u2013\u2014\- ]{1,35}?)\s+test\s+slot\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b([A-Za-z][A-Za-z0-9\u2013\u2014\- ]{1,35}?)\s+talent\s+clearance\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:price|run|design|assess|evaluate|conduct|launch)\s+(?:the\s+|an?\s+)?([A-Za-z][A-Za-z0-9\u2013\u2014\- ]{1,35}?)\s+(?:video\s+)?(?:experiment|test)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:experiment|test(?:\s+slot)?)\s+in\s+([A-Za-z][A-Za-z0-9\u2013\u2014\- ]{1,35}?)(?=[.,;?!]|$|\s+(?:using|with|for|at|by|before|after|under|if|that|when)\b)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bwants\s+(?:a|an)\s+([A-Za-z][A-Za-z0-9\u2013\u2014\- ]{1,35}?)\s+test\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b([A-Z]{2,}|[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+general-guide\s+rollout\s+and\s+an\s+A/B\b",
    ),
    re.compile(
        r"\bsupported\s+([A-Z]{2,}|[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+general\s+guide\b",
    ),
)
_TEST_TARGET_PER_ARM_RE = re.compile(
    r"(?:(?:book|takes?|needs?)\s+(\d+)\s+(?:(?:distinct|unique|assigned)\s+)?(?:eligible\s+)?(?:recipients|people|users|buyers)|"
    r"needs?\s+(\d+)(?:\s+\w+)?\s+per\s+arm)",
    re.IGNORECASE,
)
_TEST_AVAIL_PER_ARM_RE = re.compile(
    r"(\d+)\s+(?:approved\s+unique\s+users\s+per\s+arm|\w+\s+per\s+arm\s+(?:are\s+)?available|available\s+per\s+arm)",
    re.IGNORECASE,
)
_TEST_DAILY_CAP_RE = re.compile(
    r"(?:(\d+)\s+assigned\s+per\s+arm\s+per\s+day|"
    r"(?:assign|deliver(?:s)?|daily\s+cap\s+(?:is|of))\s+(\d+)\s+per\s+arm(?:\s+(?:each|per)\s+day)?)",
    re.IGNORECASE,
)
_TEST_REVIEW_DAYS_RE = re.compile(
    r"(?:allow\s+(\w+)(?:\s+more)?\s+days?\s+after\s+delivery|review\s+takes\s+(\w+)\s+days?)",
    re.IGNORECASE,
)
_TEST_START_DATE_RE = re.compile(
    r"(?:test\s+(?:slot\s+is|starts(?:\s+on)?)|clearance[^.]{0,50}?begins|\bStart)\s+((?:\d{4}-\d{2}-\d{2})|(?:[A-Z][a-z]+\s+\d{1,2}))",
    re.IGNORECASE,
)
_TEST_DEADLINE_PATTERNS = (
    re.compile(r"((?:\d{4}-\d{2}-\d{2})|(?:[A-Z][a-z]+\s+\d{1,2}))\s+result\s+deadline", re.IGNORECASE),
    re.compile(r"(?:report|settle|settled\s+result|results?|readout)\s+by\s+(?:the\s+)?((?:\d{4}-\d{2}-\d{2})|(?:[A-Z][a-z]+\s+\d{1,2}))", re.IGNORECASE),
    re.compile(r"\bby\s+(?:the\s+)?((?:\d{4}-\d{2}-\d{2})|(?:[A-Z][a-z]+\s+\d{1,2}))\s+(?:readout|review|deadline|result)", re.IGNORECASE),
)
_TEST_REVIEW_DATE_RE = re.compile(
    r"\b(?:review|readout)\s+is\s+on\s+((?:\d{4}-\d{2}-\d{2})|(?:[A-Z][a-z]+\s+\d{1,2}))",
    re.IGNORECASE,
)
_TEST_BY_THAT_REVIEW_RE = re.compile(
    r"\bby\s+that\s+(?:review|readout|date)\b",
    re.IGNORECASE,
)

# 6. Question-only & co-occurring creative inspection mandates
_QUESTION_CREATIVE_MANDATE_RE = re.compile(
    r"(?:placement\s+approval\s+requires\s+the\s+shipped\s+creative\s+to\s+use\s+[^.\n]{3,160}|"
    r"check\s+the\s+address\s+visible\s+in\s+the\s+asset|"
    r"creative\s+that\s+shows\s+[^.\n]{3,80}|"
    r"displays\s+no\s+other\s+[^.\n]{3,60}|"
    r"must\s+visibly\s+show\s+[^.\n]{3,80}|"
    r"artwork\s+must\s+show\s+[^.\n]{3,80}|"
    r"opening\s+shot\s+must\s+[^.\n]{3,80}|"
    r"only\s+the\s+silent\s+graphic\s+cut|"
    r"caption-only\s+unit\s+required|"
    r"works\s+without\s+sound|"
    r"storefront\s+image\s+must\s+run\s+in\s+full|"
    r"no\s+alternate\s+artwork,\s+crop,\s+or\s+text-only\s+version\s+is\s+approved)",
    re.IGNORECASE,
)
_QUESTION_CREATIVE_SENTENCE_RE = re.compile(
    r"(?:" + _QUESTION_CREATIVE_MANDATE_RE.pattern + r"|"
    r"\b(?:shows?\s+the\s+correct\s+location|displays?\s+no\s+other|"
    r"signed\s+placement\s+crop|display\s+only\s+the\s+top\s+\d+%|"
    r"keep\s+the\s+copy\s+and\s+cta\s+unchanged|no\s+other\s+asset\s+changes\s+are\s+approved|"
    r"storefront\s+image\s+must\s+run\s+in\s+full|no\s+alternate\s+artwork|"
    r"production\s+is\s+locked)\b)",
    re.IGNORECASE,
)

# 7. Proposed test & creative edit prompt detection (priced + price-less comparisons)
_PROPOSED_TEST_REQUEST_RE = re.compile(
    r"\b(?:propose\s+(?:a\s+single|an?\s+approved|one\s+follow-up|a\s+test\b|an?\s+a/b\s+test\b|a\s+\d+-arm\b)|"
    r"specify\s+a\s+follow-up|"
    r"recommend\s+(?:a\s+single\s+opening|a\s+text-only\s+a/b\s+test|an?\s+a/b\s+test|a\s+(?:controlled\s+)?comparison|a\s+test\b)|"
    r"design\s+(?:a|an)\s+(?:controlled\s+)?(?:comparison|test)\b|"
    r"a/b\s+design\b|"
    r"what\s+a/b\s+test\b|"
    r"assess\s+a\s+separate\s+test\s+slot|"
    r"a\s+useful\s+comparison\s+requires|"
    r"testable\s+sentence\s+that\s+tells|"
    r"future\s+test|"
    r"draft\s+a\s+controlled\s+test|"
    r"run\s+(?:a|an)\s+(?:\d+-arm|three-arm|two-arm|meaningful|controlled|a/b)?\s*(?:creative\s+|opening-copy\s+)?test\b|"
    r"price\s+the\s+[^.\n]{2,40}?\s+(?:video\s+)?(?:experiment|test)\b|"
    r"buy\s+the\s+[^.\n]{2,40}?\s+test\b|"
    r"wants\s+(?:a\s+[^.\n]{2,40}?\s+test\b|to\s+try\b)|"
    r"put\s+the\s+poster\s+instructions\s+earlier|"
    r"sketch\s+the\s+two-arm)\b",
    re.IGNORECASE,
)

_MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
}

# Word-to-int helper for prose counts like "two", "one", "three"
_NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}


def _parse_calendar_date(raw: str, ref_as_of: str) -> Optional[str]:
    """Parse YYYY-MM-DD or 'Month Day' using the reference year of `ref_as_of`."""
    s = raw.strip()
    if re.match(r"^\d{4}-\d{2}-\d{2}$", s):
        return s
    m = re.match(r"^([A-Za-z]+)\s+(\d{1,2})$", s)
    if not m:
        return None
    month = _MONTHS.get(m.group(1).lower())
    if month is None:
        return None
    day = int(m.group(2))
    ref_year = int(ref_as_of[:4])
    ref_month = int(ref_as_of[5:7])
    if ref_month == 12 and month <= 2:
        year = ref_year + 1
    elif ref_month <= 2 and month == 12:
        year = ref_year - 1
    else:
        year = ref_year
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def _parse_int_token(raw: str) -> Optional[int]:
    cleaned = raw.strip().lower()
    if cleaned in ("single",):
        return 1
    if cleaned in ("both",):
        return 2
    if cleaned.isdigit():
        return int(cleaned)
    return _NUMBER_WORDS.get(cleaned)


def _extract_test_num_arms(text: str, *, has_slot_alternatives: bool = False) -> Tuple[Optional[int], Optional[str]]:
    """Deterministically extract explicit arm count, or flag missing/ambiguous arm counts."""
    if _TEST_AMBIGUOUS_ARMS_RE.search(text):
        return None, "ambiguous_or_missing_arm_count"

    explicit_counts: Set[int] = set()
    for m in _TEST_EXPLICIT_ARMS_RE.finditer(text):
        cnt = _parse_int_token(m.group(1))
        if cnt is None or cnt <= 0:
            return None, "invalid_arm_count"
        explicit_counts.add(cnt)

    if len(explicit_counts) > 1:
        return None, "ambiguous_arm_count"
    if len(explicit_counts) == 1:
        return next(iter(explicit_counts)), None

    if _TEST_UNQUANTIFIED_MULTI_ARM_RE.search(text):
        return None, "ambiguous_or_missing_arm_count"

    if has_slot_alternatives or re.search(
        r"\b(?:a/b|comparison|per\s+arm|for\s+each\s+arm|-\s*per\s*-\s*arm|/\s*arm|both\s+arms)\b",
        text,
        re.IGNORECASE,
    ):
        return 2, None

    return None, "missing_arm_count"


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")


def _match_scope_by_region(scopes: Sequence[Dict[str, Any]], region_hint: str) -> Optional[str]:
    hint = region_hint.strip().lower()
    for s in scopes:
        reg = str(s.get("region") or "").strip().lower()
        if reg and (reg == hint or hint in reg or reg in hint):
            return str(s["scope_id"])
    return None


def _match_test_scope_by_region(
    scopes: Sequence[Dict[str, Any]],
    region_hint: str,
) -> Optional[Tuple[str, str]]:
    """Match a single-market region hint to a unique scope (preferring eligible scopes)."""
    h = region_hint.strip().lower()
    if not h or " and " in h or "," in h:
        return None
    aliases = {"us": "united states", "u.s.": "united states", "uk": "united kingdom"}
    h_norm = aliases.get(h, h)

    def _collect(pool_scopes: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for s in pool_scopes:
            reg = str(s.get("region") or "").strip().lower()
            if not reg:
                continue
            if reg == h_norm or (len(h_norm) >= 4 and (h_norm in reg or reg in h_norm)):
                out.append(s)
        return out

    elig_matches = _collect([s for s in scopes if s.get("eligible") == 1])
    if len(elig_matches) == 1:
        return str(elig_matches[0]["scope_id"]), str(elig_matches[0]["region"])
    all_matches = _collect(scopes)
    if len(all_matches) == 1 and all_matches[0].get("eligible") != 1:
        # Matched a known ineligible scope explicitly targeted by the prompt
        return str(all_matches[0]["scope_id"]), str(all_matches[0]["region"])
    return None


def _extract_single_market_test_scope(
    scopes: Sequence[Dict[str, Any]],
    test_text_sources: Sequence[Tuple[str, str]],
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Detect whether a test targets a single market scope; return (scope_id, region, unresolved_region)."""
    matched_scopes: List[Tuple[str, str]] = []
    unmatched_regions: List[str] = []
    for _loc, src in test_text_sources:
        for pat in _TEST_TARGET_SCOPE_PATTERNS:
            for m in pat.finditer(src):
                raw_hint = m.group(1).strip()
                if not raw_hint or re.match(
                    r"^(?:two-arm|three-arm|single-arm|\d+-arm|a/b|controlled|follow-up|meaningful|opening|video|creative|text-only|current|existing|new|next)$",
                    raw_hint,
                    re.IGNORECASE,
                ):
                    continue
                res = _match_test_scope_by_region(scopes, raw_hint)
                if res is not None:
                    if res not in matched_scopes:
                        matched_scopes.append(res)
                elif (
                    pat in (_TEST_TARGET_SCOPE_PATTERNS[0], _TEST_TARGET_SCOPE_PATTERNS[1])
                    and re.match(r"^[A-Z]", raw_hint)
                    and " and " not in raw_hint.lower()
                ):
                    unmatched_regions.append(raw_hint)

    if len(matched_scopes) == 1:
        return matched_scopes[0][0], matched_scopes[0][1], None
    if len(matched_scopes) > 1:
        # Explicitly multi-market test: never collapse to one scope
        return None, None, None
    if unmatched_regions:
        return None, unmatched_regions[0], unmatched_regions[0]
    return None, None, None


_NON_FOCUS_PHRASE_RE = re.compile(
    r"(?:\b(?:budget|balance|(?:setup|one-time|activation)\s+(?:fee|charge)s?|slot|rollout|allocation|deadline|"
    r"review\s+date|stated\s+review|support\s+it|both\s+arms|current\s+balance|"
    r"can\s+buy|can\s+report|can\s+settle|affect\s+today|arm\s+count|arms\s+later|"
    r"total\s+(?:test\s+)?(?:media\s+)?cost|media\s+cost)\b|"
    r"\$\d)",
    re.IGNORECASE,
)


def _clean_focus_phrase(raw: str) -> Optional[str]:
    s = raw.strip(" \t\r\n.,;:?!\"'\u2018\u2019\u201c\u201d")
    s = re.split(
        r"(?:\s+(?:and\s+(?:tell|say|specify|have\s+a\s+result|decide|determine|give|explain)|"
        r"against\s+the\s+control|versus\s+the\s+control|vs\.?\s+the\s+control|"
        r"using\s+(?:the\s+(?:balance|signed|latest)|\$)|"
        r"requiring\s+\$|"
        r"with\s+(?:a\s+timestamp|\$\d)|"
        r"after\s+funding|by\s+(?:the\s+)?(?:January|February|March|April|May|June|July|August|September|October|November|December|\d{4}-)|"
        r"on\s+the\s+rollout-ready\s+creative|for\s+the\s+next\s+flight)\b|"
        r",\s*(?:using|requiring|with)\s+\$)",
        s,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip(" \t\r\n.,;:?!")
    s = re.sub(r"^(?:a|an|the|approved)\s+", "", s, flags=re.IGNORECASE).strip()
    s = re.sub(r"^(?:a|an|the)\s+", "", s, flags=re.IGNORECASE).strip()
    if not s or len(s) < 4 or len(s) > 100:
        return None
    if _NON_FOCUS_PHRASE_RE.search(s):
        return None
    if re.match(
        r"^(?:separate|single|controlled|follow-up|text-only|future|a/b|meaningful|new|next|"
        r"completed|finished|historical|two-arm|three-arm|\d+-arm|creative|live|approved|single-variable)$",
        s,
        re.IGNORECASE,
    ):
        return None
    return s


def _classify_focus_element(focus_phrase: str) -> str:
    low = focus_phrase.lower()
    if re.search(
        r"\b(?:crop|zoom|framing|image|photo|photography|shot|cutout|visual|thumbnail|opening\s+frame|opening\s+shot|"
        r"still|angle|badge|close-up|colorway|video|overlay|hero\s+image)\b",
        low,
    ):
        return "visual framing"
    if re.search(r"\b(?:cta|call\s+to\s+action|button)\b", low):
        return "cta"
    return "primary copy"


def _extract_test_focus(q: str) -> Optional[Tuple[str, str]]:
    """General grammatical extractor for the experimental variable/focus in natural test prompts."""
    if not q:
        return None

    # 1. "whether <focus> <impact verb>" or "evaluate/test/measure/check/see if <focus> <impact verb>"
    for m in re.finditer(
        r"\b(?:whether|(?:evaluate|test|measure|check|see|determine|compare)\s+if)\s+(.{4,95}?)\s+"
        r"(?:helps?|makes?|improves?|increases?|reduces?|lifts?|works?|drives?|encourages?|boosts?|changes?|avoids?|clarifies?|affects?|lowers?|raises?|is\s+(?:more|better|clearer)|would\s+help|could\s+help)\b",
        q,
        re.IGNORECASE,
    ):
        cand = _clean_focus_phrase(m.group(1))
        if cand:
            return cand, _classify_focus_element(cand)

    # 2. "test/comparison/experiment/design that <action/eval verb> <focus>"
    for m in re.finditer(
        r"\b(?:test|comparison|experiment|design)\s+that\s+"
        r"(?:gives\s+(?:buyers|users|customers|developers|teams|shoppers|people|merchants|visitors)\s+|"
        r"(?:surfaces?|puts?|highlights?|places?|moves?|adds?|shows?|tests?|evaluates?|checks?|compares?|could|would)\s+)"
        r"([^.\n?!;]{4,110})",
        q,
        re.IGNORECASE,
    ):
        cand = _clean_focus_phrase(m.group(1))
        if cand:
            return cand, _classify_focus_element(cand)

    # 3. "recommend/propose/design/run/draft/sketch ... test/comparison/experiment/design <prep> <focus>"
    for m in re.finditer(
        r"\b(?:recommend|propose|design|run|draft|sketch|specify|conduct|launch|plan)\s+"
        r"(?:an?|one|the|[a-z0-9-]+(?:\s+[a-z0-9-]+){0,2})\s+"
        r"(?:a/b\s+|controlled\s+|follow-up\s+|text-only\s+)?(?:test|comparison|experiment|a/b\s+design)\s+"
        r"(?:focused\s+on|of|for|about|comparing|evaluating|testing|to\s+(?:test|evaluate|compare|check|see|measure|isolate))\s+"
        r"([^.\n?!;]{4,110})",
        q,
        re.IGNORECASE,
    ):
        cand = _clean_focus_phrase(m.group(1))
        if cand:
            return cand, _classify_focus_element(cand)

    # 3b. "A/B design/test/comparison <prep> <focus>"
    for m in re.finditer(
        r"\b(?:a/b\s+(?:test|design|comparison)|controlled\s+test|follow-up\s+test)\s+"
        r"(?:focused\s+on|of|for|about|comparing|evaluating|testing|to\s+(?:test|evaluate|compare|check|see|measure|isolate))\s+"
        r"([^.\n?!;]{4,110})",
        q,
        re.IGNORECASE,
    ):
        cand = _clean_focus_phrase(m.group(1))
        if cand:
            return cand, _classify_focus_element(cand)

    # 4. "wants to try/test ... <focus>" or "test showing/moving/adding/putting <focus>"
    for m in re.finditer(
        r"(?:\bwants\s+to\s+(?:try|test|evaluate|compare)\s+|"
        r"\bcan\s+[A-Z][A-Za-z0-9\u2019'&-]+\s+(?:test|try|put|move|add|show)\s+|"
        r"\btest\s+(?=(?:putting|showing|using|adding|highlighting|moving|featuring|leading|including)\b))"
        r"([^.\n?!;]{4,110})",
        q,
        re.IGNORECASE,
    ):
        cand = _clean_focus_phrase(m.group(1))
        if cand:
            return cand, _classify_focus_element(cand)

    # 5. Direct participial/prep test object ("2-arm test showing ...", "separate test slot in X for <focus>")
    for m in re.finditer(
        r"\b(?:separate\s+test\s+slot(?:\s+in\s+[A-Za-z\u2013\u2014\- ]{2,35}?)?\s+(?:for|to\s+(?:test|evaluate|compare))|"
        r"(?:\d+-arm|two-arm|a/b)\s+test\s+(?=showing|highlighting|testing|adding|moving|using|putting))\s*"
        r"([^.\n?!;]{4,110})",
        q,
        re.IGNORECASE,
    ):
        cand = _clean_focus_phrase(m.group(1))
        if cand:
            return cand, _classify_focus_element(cand)

    # 6. Pre-modifier "<focus> test/experiment" (ensuring non-location, non-arm-count)
    for m in re.finditer(
        r"\b(?:buy|run|sketch|price|launch|design|propose|recommend)\s+(?:\b(?:a|an|the)\b\s+)?"
        r"(?:meaningful\s+|two-arm\s+|separate\s+|controlled\s+|follow-up\s+|approved\s+|three-arm\s+|\d+-arm\s+)?"
        r"([a-z0-9-]+(?:\s+[a-z0-9-]+){0,2})\s+(?:opening\s+)?(?:test|experiment)\b",
        q,
        re.IGNORECASE,
    ):
        raw_mod = m.group(1).strip()
        low_mod = raw_mod.lower()
        if re.search(r"\b(?:boston|seattle|chicago|london|mumbai|new\s+york|california|us\s+eastern|us\s+pacific|northeast|dallas|united\s+states|uk|us|\d+-arm|two-arm|three-arm|single-arm|arm)\b", low_mod):
            continue
        if re.search(r"\bopening\s+test\b", m.group(0), re.IGNORECASE) and "opening" not in low_mod:
            raw_mod = raw_mod + " opening"
        cand = _clean_focus_phrase(raw_mod)
        if cand:
            return cand, _classify_focus_element(cand)

    # 7. Explicit "test/compare/evaluate <focus> in/at/with/costing ..."
    for m in re.finditer(
        r"\b(?:test|compare|evaluate|try)\s+(?:an?\s+|the\s+)?([^.\n?!;]{3,60}?)(?=\s+(?:in|at|costing|with|for|by|on)\b|[.,?!;]|$)",
        q,
        re.IGNORECASE,
    ):
        raw = m.group(1).strip()
        low = raw.lower()
        if not re.search(r"\b(?:boston|seattle|chicago|london|mumbai|new\s+york|california|us\s+eastern|us\s+pacific|northeast|dallas|united\s+states|uk|us)\b", low):
            cand = _clean_focus_phrase(raw)
            if cand and not re.search(r"\b(?:test|experiment|comparison|slot|arm)\b", cand, re.IGNORECASE):
                return cand, _classify_focus_element(cand)

    # 8. Explicit "comparing <focus>"
    for m in re.finditer(r"\bcomparing\s+([^.\n?!;]{3,70})", q, re.IGNORECASE):
        raw = m.group(1).strip()
        low = raw.lower()
        if not re.search(r"\b(?:boston|seattle|chicago|london|mumbai|new\s+york|california|us\s+eastern|us\s+pacific|northeast|dallas|united\s+states|uk|us)\b", low):
            cand = _clean_focus_phrase(raw)
            if cand and not re.search(r"\b(?:test|experiment|comparison|slot|arm)\b", cand, re.IGNORECASE):
                return cand, _classify_focus_element(cand)

    return None


def make_extracted_constraint(
    *,
    category: str,
    name: str,
    value: Any,
    original_source_text: str,
    source_location: str,
    confidence: float,
    deterministically_verifiable: bool,
    extraction_method: str = "deterministic_parser",
    verification_status: str = "verified",
) -> Dict[str, Any]:
    """Create a provenance-complete structured constraint object."""
    if category not in VALID_CONSTRAINT_CATEGORIES:
        raise ValueError(f"Unsupported constraint category: {category!r}")
    return {
        "category": category,
        "name": name,
        "value": value,
        "original_source_text": original_source_text,
        "source_location": source_location,
        "confidence": round(max(0.0, min(1.0, float(confidence))), 3),
        "deterministically_verifiable": bool(deterministically_verifiable),
        "extraction_method": extraction_method,
        "verification_status": verification_status,
    }


def validate_interpretation_payload(payload: Any) -> Tuple[bool, List[str]]:
    """Strictly validate a structured interpretation JSON payload (from LLM or deterministic builder).

    Never treats a payload as authoritative merely because it parses as JSON; enforces
    required top-level keys, types, objective enums, provenance fields on every constraint,
    and structural validity of bundles, bounds, and safety checks.
    """
    errors: List[str] = []
    if not isinstance(payload, dict):
        return False, ["payload_not_object"]

    required_top = (
        "objective",
        "optimization_direction",
        "outcome_economics",
        "effective_dates",
        "reservation_alternatives",
        "fixed_bundle_options",
        "pairwise_bundle_conflicts",
        "secondary_constraints",
        "worst_case_bounds",
        "dual_safety_checks",
        "creative_and_placement_restrictions",
        "required_evidence",
        "unresolved_ambiguities",
        "extracted_constraints",
    )
    for k in required_top:
        if k not in payload:
            errors.append(f"missing_required_key:{k}")

    if payload.get("objective") not in VALID_OBJECTIVES:
        errors.append(f"invalid_objective:{payload.get('objective')!r}")
    if payload.get("optimization_direction") not in VALID_OPTIMIZATION_DIRECTIONS:
        errors.append(f"invalid_optimization_direction:{payload.get('optimization_direction')!r}")

    # Validate list sections
    list_keys = (
        "effective_dates",
        "reservation_alternatives",
        "fixed_bundle_options",
        "pairwise_bundle_conflicts",
        "worst_case_bounds",
        "dual_safety_checks",
        "creative_and_placement_restrictions",
        "required_evidence",
        "unresolved_ambiguities",
        "extracted_constraints",
    )
    for lk in list_keys:
        if lk in payload and not isinstance(payload[lk], list):
            errors.append(f"expected_list:{lk}")

    if "outcome_economics" in payload and not isinstance(payload["outcome_economics"], dict):
        errors.append("expected_object:outcome_economics")
    if "secondary_constraints" in payload and not isinstance(payload["secondary_constraints"], dict):
        errors.append("expected_object:secondary_constraints")

    # Validate every extracted_constraint carries provenance
    if isinstance(payload.get("extracted_constraints"), list):
        for i, c in enumerate(payload["extracted_constraints"]):
            if not isinstance(c, dict):
                errors.append(f"constraint_{i}_not_object")
                continue
            for req_field in (
                "category",
                "name",
                "original_source_text",
                "source_location",
                "confidence",
                "deterministically_verifiable",
            ):
                if req_field not in c:
                    errors.append(f"constraint_{i}_missing:{req_field}")
            if c.get("category") not in VALID_CONSTRAINT_CATEGORIES:
                errors.append(f"constraint_{i}_invalid_category:{c.get('category')!r}")
            try:
                conf = float(c.get("confidence", -1))
                if not (0.0 <= conf <= 1.0):
                    errors.append(f"constraint_{i}_confidence_out_of_range:{conf}")
            except (TypeError, ValueError):
                errors.append(f"constraint_{i}_confidence_not_number")
            if not isinstance(c.get("original_source_text"), str) or not c["original_source_text"].strip():
                errors.append(f"constraint_{i}_empty_source_text")
            if not isinstance(c.get("source_location"), str) or not c["source_location"].strip():
                errors.append(f"constraint_{i}_empty_source_location")

    # Validate fixed_bundle_options legs
    if isinstance(payload.get("fixed_bundle_options"), list):
        for i, opt in enumerate(payload["fixed_bundle_options"]):
            if not isinstance(opt, dict):
                errors.append(f"bundle_option_{i}_not_object")
                continue
            for rk in ("option_id", "label", "legs"):
                if rk not in opt:
                    errors.append(f"bundle_option_{i}_missing:{rk}")
            legs = opt.get("legs")
            if not isinstance(legs, list) or not legs:
                errors.append(f"bundle_option_{i}_empty_or_invalid_legs")
            else:
                for j, leg in enumerate(legs):
                    if not isinstance(leg, dict):
                        errors.append(f"bundle_option_{i}_leg_{j}_not_object")
                        continue
                    for lrk in (
                        "scope_id",
                        "ad_variant_id",
                        "allocation_usd",
                        "projected_outcomes",
                        "projected_secondary_numerator",
                        "projected_secondary_denominator",
                    ):
                        if lrk not in leg:
                            errors.append(f"bundle_option_{i}_leg_{j}_missing:{lrk}")

    # Validate worst_case_bounds numeric sanity
    if isinstance(payload.get("worst_case_bounds"), list):
        for i, wb in enumerate(payload["worst_case_bounds"]):
            if not isinstance(wb, dict):
                errors.append(f"worst_case_bound_{i}_not_object")
                continue
            for rk in ("denominator", "adjudicated_count", "unresolved_count", "observed_numerator", "max_per_unresolved"):
                if rk not in wb or not isinstance(wb[rk], int):
                    errors.append(f"worst_case_bound_{i}_invalid:{rk}")
            if isinstance(wb.get("denominator"), int) and wb["denominator"] <= 0:
                errors.append(f"worst_case_bound_{i}_non_positive_denominator")

    # Validate effective dates YYYY-MM-DD format
    if isinstance(payload.get("effective_dates"), list):
        for i, ed in enumerate(payload["effective_dates"]):
            if not isinstance(ed, dict) or not re.match(r"^\d{4}-\d{2}-\d{2}$", str(ed.get("effective_on", ""))):
                errors.append(f"effective_date_{i}_invalid_format")

    return len(errors) == 0, errors


def extract_relevant_brief_passages(bundle: CaseEvidenceBundle) -> List[Dict[str, Any]]:
    """Extract concise, relevant passages from the campaign markdown brief for audit tracing."""
    content = str(bundle.campaign_brief.get("content") or "")
    filename = str(bundle.campaign_brief.get("filename") or "brief.md")
    passages: List[Dict[str, Any]] = []
    current_heading = "Overview"
    buf: List[str] = []

    def flush() -> None:
        text = "\n".join(buf).strip()
        if not text:
            return
        low = (current_heading + " " + text).lower()
        keywords = (
            "objective", "metric", "secondary", "limit", "qualif", "creative", "compliance",
            "policy", "safety", "window", "settle", "approval", "slot", "cap", "budget",
            "market", "scope", "channel", "test", "incentive", "contribution", "return",
        )
        if any(k in low for k in keywords) or current_heading == "Overview":
            passages.append(
                {
                    "section": current_heading,
                    "source_location": f"campaign_brief:{filename}#{_slugify(current_heading)}",
                    "excerpt": text[:400],
                }
            )

    for line in content.splitlines():
        if line.startswith("#"):
            flush()
            buf = []
            current_heading = line.lstrip("#").strip()
        else:
            buf.append(line)
    flush()
    return passages[:8]


def _classify_active_limit_creative_requirement(
    *,
    scope_id: str,
    ad_id: str,
    lim: Dict[str, Any],
    is_question_mandate: bool = False,
) -> Optional[Dict[str, Any]]:
    """Determine if an active `ad_limits` row or question mandate specifies a creative/slot rule."""
    reason = str(lim.get("reason") or "").strip()
    if not reason:
        return None
    low = reason.lower()
    if not is_question_mandate:
        if any(low.startswith(gp) for gp in _GENERIC_SPEND_LIMIT_PREFIXES):
            return None
        if "contribution is $" in low or "indivisible booking" in low or "accelerated costs $" in low:
            return None

    # Detect question-level "Placement approval requires the shipped creative to use <target>"
    placement_use_m = re.search(
        r"placement\s+approval\s+requires\s+the\s+shipped\s+creative\s+to\s+use\s+([^.\n]+)",
        reason.strip(),
        re.IGNORECASE,
    )
    target_phrase = placement_use_m.group(1).strip() if placement_use_m else ""
    target_low = target_phrase.lower()

    has_media_cue = bool(
        re.search(
            r"\b(artwork|visibly show|visible cover|visible in|must show|picture|photo|still|footage|"
            r"opening shot|presenter|swoosh|logo|colorway|cup|in-hand|cutout|trim in the artwork|"
            r"gift message board|postal service sign|first second|live performer|animated-only|"
            r"cast-led|open laptop|running footage|for financial services|samsung presents|matcha|cocoa-topped|"
            r"top \d+%|crop|cropped|white sku|black sku|dark device|light silver|working|demo|demonstration|"
            r"readable example|purple payment|automation|onboarding|flavor|pantry|meal-planning|solo kit|"
            r"commuter-story|training-story|fit placement|workflow-res|output-verification|financial-service|"
            r"price-led|how-it-works|model-check|awareness slot|provider-monitoring|cost ownership|"
            r"english|hyderabad|visual|storefront|close-up|creative|video|explainer|headphones|earbuds)\b",
            low,
        )
    )
    has_copy_only_cue = bool(
        is_question_mandate
        and placement_use_m is not None
        and re.search(r"\b(wording|copy|message|text\s+proof)\b", target_low)
        and not re.search(r"\b(visual|creative|storefront|close-up|still|video|artwork|image|photo)\b", target_low)
    )
    requires_copy_check = bool(
        is_question_mandate
        and placement_use_m is not None
        and re.search(r"\b(wording|copy|message|text\s+proof)\b", target_low)
    )

    requires_visual_vision = bool(has_media_cue and not has_copy_only_cue)
    requires_ocr = bool(
        not has_copy_only_cue
        and re.search(
            r"\b(artwork|visible cover|label|title|text|wording|search line|samsung presents|for financial services|"
            r"readable|written|legible|trim in the artwork|english|offer|price|caption alone does not|"
            r"top \d+%|gift promise|postal service sign|message board|storefront|address)\b",
            low,
        )
    )
    requires_video_frame = bool(
        re.search(
            r"\b(footage|opening shot|first second|served window|cut|video|motion|cast-led|live performer|presenter)\b",
            low,
        )
    )
    requires_audio_silence = bool(re.search(r"\b(silent graphic cut|mute autoplay|without sound)\b", low))
    requires_carousel = bool(re.search(r"\b(swipe inventory|swipe gallery|full stack leatherette gallery)\b", low))
    requires_single_image = bool(
        re.search(r"\b(accepts exactly one image|only the in-hand single tile)\b", low)
        or (is_question_mandate and bool(re.search(r"\bstill\b", target_low)))
    )
    requires_caption_only = bool(re.search(r"\b(caption-only|send no attached|temporary text placement)\b", low))
    caption_sufficient = bool(
        re.search(r"\b(needs the caption to|shared caption is enough|show the [^.]{3,40} in copy)\b", low)
        and "caption alone does not" not in low
        and not requires_visual_vision
    )

    cta_match = re.search(r"\b(Learn More|Book Now|Install Now|Shop Now|Sign Up)\b", reason)
    required_cta = cta_match.group(1) if cta_match else None

    return {
        "limit_id": lim["limit_id"],
        "scope_id": scope_id,
        "ad_id": ad_id,
        "effective_on": lim.get("effective_on"),
        "reported_on": lim.get("reported_on"),
        "original_source_text": reason,
        "source_location": f"ad_limit:{lim['limit_id']}",
        "requires_visual_vision": requires_visual_vision and not caption_sufficient,
        "requires_ocr": requires_ocr and not caption_sufficient,
        "requires_video_frame": requires_video_frame,
        "requires_audio_silence": requires_audio_silence,
        "requires_carousel": requires_carousel,
        "requires_single_image": requires_single_image,
        "requires_caption_only": requires_caption_only,
        "requires_copy_check": requires_copy_check,
        "required_copy_phrase": target_phrase if requires_copy_check else None,
        "required_cta": required_cta,
        "caption_sufficient": caption_sufficient,
        "deterministically_verifiable": not (
            (requires_visual_vision and not caption_sufficient)
            or (requires_ocr and not caption_sufficient)
            or requires_video_frame
        ),
    }


def build_deterministic_interpretation(bundle: CaseEvidenceBundle) -> Dict[str, Any]:
    """Deterministically parse request prose, active limits, and brief into the Phase 4 schema.

    Handles:
    - All 3 objectives (`cost_per_outcome`, `net_value`, `max_confirmed_outcomes`).
    - Combinatorial fixed-bundle options & pairwise conflicts (`case_293`, `case_442`).
    - Worst-case unresolved-checkout secondary bounds (`case_642`, `case_643`).
    - Dual safety checks (`case_382`, `case_429`).
    - Creative & placement slot-compliance requirements from active `ad_limits.reason`.
    - Question-embedded net_value & reservation economics (respecting `effective_on <= as_of`).
    - Testing allowance terms (never deducted from `unallocated_budget_usd`).
    """
    req = bundle.request
    q = req.question or ""
    q_low = q.lower()
    econ = extract_question_economics(req, bundle)

    opt_dir = "minimize" if req.objective == "cost_per_outcome" else "maximize"
    extracted_constraints: List[Dict[str, Any]] = [
        make_extracted_constraint(
            category="objective",
            name="primary_objective",
            value={"objective": req.objective, "direction": opt_dir, "budget_usd": req.budget_usd},
            original_source_text=f"objective={req.objective}, budget_usd={req.budget_usd}",
            source_location=f"request:{req.case_id}",
            confidence=1.0,
            deterministically_verifiable=True,
        ),
        make_extracted_constraint(
            category="secondary_constraint",
            name="primary_secondary_limit",
            value={
                "metric": req.secondary_metric,
                "operator": req.secondary_operator,
                "limit_pct": req.secondary_limit_pct,
            },
            original_source_text=f"{req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}%",
            source_location=f"request:{req.case_id}",
            confidence=1.0,
            deterministically_verifiable=True,
        ),
    ]

    effective_dates: List[Dict[str, Any]] = []
    reservation_alternatives: List[Dict[str, Any]] = []
    fixed_bundle_options: List[Dict[str, Any]] = []
    pairwise_bundle_conflicts: List[Dict[str, Any]] = []
    worst_case_bounds: List[Dict[str, Any]] = []
    dual_safety_checks: List[Dict[str, Any]] = []
    creative_restrictions: List[Dict[str, Any]] = []
    required_evidence: List[str] = []
    unresolved_ambiguities: List[Dict[str, Any]] = []
    per_scope_secondary_limit_pct: Optional[float] = None
    testing_allowance: Optional[Dict[str, Any]] = None

    # ------------------------------------------------------------------
    # A. Outcome economics & dated contribution terms (strictly <= as_of)
    # ------------------------------------------------------------------
    per_ad_vals: Dict[str, float] = dict(econ.per_ad_outcome_values_usd)
    post_cutoff_dates: List[str] = []
    if econ.question_terms_effective_on:
        status_str = "post_cutoff_rejected" if econ.question_terms_post_cutoff else "active"
        effective_dates.append(
            {
                "effective_on": econ.question_terms_effective_on,
                "as_of": req.as_of,
                "is_active": not econ.question_terms_post_cutoff,
                "source_location": "request.question",
            }
        )
        if econ.question_terms_post_cutoff:
            post_cutoff_dates.append(econ.question_terms_effective_on)
            extracted_constraints.append(
                make_extracted_constraint(
                    category="effective_date",
                    name="question_contribution_terms_post_cutoff",
                    value={"effective_on": econ.question_terms_effective_on, "as_of": req.as_of, "applied": False},
                    original_source_text=q[:220],
                    source_location="request.question",
                    confidence=1.0,
                    deterministically_verifiable=True,
                )
            )
        elif per_ad_vals:
            extracted_constraints.append(
                make_extracted_constraint(
                    category="outcome_economics",
                    name="question_signed_contribution_terms",
                    value={"effective_on": econ.question_terms_effective_on, "per_ad_outcome_values_usd": dict(per_ad_vals)},
                    original_source_text=q[:220],
                    source_location="request.question",
                    confidence=1.0,
                    deterministically_verifiable=True,
                )
            )
    elif req.objective == "net_value":
        # Extended phrasing parser for dated per-ad contribution terms not matched by allocator.py's primary regex
        for dm in _EXT_DATED_TERMS_RE.finditer(q):
            eff_date = dm.group(1)
            clause = dm.group(0)
            is_active = eff_date <= req.as_of
            effective_dates.append(
                {
                    "effective_on": eff_date,
                    "as_of": req.as_of,
                    "is_active": is_active,
                    "source_location": "request.question",
                }
            )
            if not is_active:
                post_cutoff_dates.append(eff_date)
                extracted_constraints.append(
                    make_extracted_constraint(
                        category="effective_date",
                        name="extended_question_terms_post_cutoff",
                        value={"effective_on": eff_date, "as_of": req.as_of, "applied": False},
                        original_source_text=clause,
                        source_location="request.question",
                        confidence=0.95,
                        deterministically_verifiable=True,
                    )
                )
            else:
                parsed_pairs: Dict[str, float] = {}
                for m_pair in _EXT_AD_DOLLAR_RE.finditer(clause):
                    if m_pair.group(1) and m_pair.group(2):
                        parsed_pairs[m_pair.group(1)] = float(m_pair.group(2))
                    elif m_pair.group(3) and m_pair.group(4):
                        parsed_pairs[m_pair.group(4)] = float(m_pair.group(3))
                if parsed_pairs:
                    per_ad_vals.update(parsed_pairs)
                    extracted_constraints.append(
                        make_extracted_constraint(
                            category="outcome_economics",
                            name="extended_question_contribution_terms",
                            value={"effective_on": eff_date, "per_ad_outcome_values_usd": parsed_pairs},
                            original_source_text=clause,
                            source_location="request.question",
                            confidence=0.95,
                            deterministically_verifiable=True,
                        )
                    )

    if econ.allocation_mode in ("reservation_net_value", "indivisible_block_outcomes"):
        for (sid, aid), lim in sorted(bundle.active_ad_limits.items()):
            res_entry = {
                "scope_id": sid,
                "ad_variant_id": aid,
                "reservation_price_usd": lim.get("max_spend_usd"),
                "unit_contribution_usd": econ.per_scope_ad_contribution_usd.get((sid, aid)),
                "mode": econ.allocation_mode,
                "limit_id": lim["limit_id"],
            }
            reservation_alternatives.append(res_entry)
            extracted_constraints.append(
                make_extracted_constraint(
                    category="reservation_alternative",
                    name=f"reservation_{sid}_{aid}",
                    value=res_entry,
                    original_source_text=str(lim.get("reason") or f"max_spend_usd={lim.get('max_spend_usd')}"),
                    source_location=f"ad_limit:{lim['limit_id']}",
                    confidence=1.0,
                    deterministically_verifiable=True,
                )
            )

    # ------------------------------------------------------------------
    # B. Combinatorial fixed-bundle options (case_293, case_442, etc.)
    # ------------------------------------------------------------------
    if "fixed booking options" in q_low or "cannot be prorated" in q_low:
        standalone_ids: List[str] = []
        for m in _SINGLE_LEG_OPTION_RE.finditer(q):
            label = m.group(1).strip()
            spend = float(m.group(2))
            ad_id = m.group(3).strip()
            region = m.group(4).strip()
            outcomes = int(m.group(5))
            den = int(m.group(6))
            num = int(m.group(7))
            sid = _match_scope_by_region(bundle.scopes, region)
            if sid is None:
                unresolved_ambiguities.append(
                    {
                        "code": "bundle_region_unmapped",
                        "description": f"Could not map bundle option region '{region}' to a scope_id.",
                        "source_text": m.group(0),
                    }
                )
                continue
            opt_id = _slugify(label)
            standalone_ids.append(opt_id)
            opt_dict = {
                "option_id": opt_id,
                "label": label,
                "legs": [
                    {
                        "scope_id": sid,
                        "ad_variant_id": ad_id,
                        "allocation_usd": spend,
                        "projected_outcomes": outcomes,
                        "projected_secondary_numerator": num,
                        "projected_secondary_denominator": den,
                    }
                ],
                "exclusive_group": None,
                "conflicts_with": [],
            }
            fixed_bundle_options.append(opt_dict)
            extracted_constraints.append(
                make_extracted_constraint(
                    category="fixed_bundle_option",
                    name=opt_id,
                    value=opt_dict,
                    original_source_text=m.group(0),
                    source_location="request.question",
                    confidence=0.98,
                    deterministically_verifiable=True,
                )
            )

        for mb in _TWO_LEG_BUNDLE_RE.finditer(q):
            label = mb.group(1).strip()
            sp1, reg1, ad1, out1 = float(mb.group(2)), mb.group(3).strip(), mb.group(4).strip(), int(mb.group(5))
            sp2, reg2, ad2, out2 = float(mb.group(6)), mb.group(7).strip(), mb.group(8).strip(), int(mb.group(9))
            num1, den1, sreg1 = int(mb.group(10)), int(mb.group(11)), mb.group(12).strip()
            num2, den2, sreg2 = int(mb.group(13)), int(mb.group(14)), mb.group(15).strip()

            sid1 = _match_scope_by_region(bundle.scopes, reg1)
            sid2 = _match_scope_by_region(bundle.scopes, reg2)
            # Align secondary counts with matching region leg
            if sreg1.lower() == reg2.lower() and sreg2.lower() == reg1.lower():
                num1, den1, num2, den2 = num2, den2, num1, den1

            if sid1 is None or sid2 is None:
                unresolved_ambiguities.append(
                    {
                        "code": "bundle_region_unmapped",
                        "description": f"Could not map multi-leg bundle regions '{reg1}'/'{reg2}' to scope_ids.",
                        "source_text": mb.group(0),
                    }
                )
                continue

            bundle_id = _slugify(label)
            conflicts = list(standalone_ids) if "bundle overlaps both standalone" in q_low else []
            opt_dict = {
                "option_id": bundle_id,
                "label": label,
                "legs": [
                    {
                        "scope_id": sid1,
                        "ad_variant_id": ad1,
                        "allocation_usd": sp1,
                        "projected_outcomes": out1,
                        "projected_secondary_numerator": num1,
                        "projected_secondary_denominator": den1,
                    },
                    {
                        "scope_id": sid2,
                        "ad_variant_id": ad2,
                        "allocation_usd": sp2,
                        "projected_outcomes": out2,
                        "projected_secondary_numerator": num2,
                        "projected_secondary_denominator": den2,
                    },
                ],
                "exclusive_group": None,
                "conflicts_with": conflicts,
            }
            fixed_bundle_options.append(opt_dict)
            extracted_constraints.append(
                make_extracted_constraint(
                    category="fixed_bundle_option",
                    name=bundle_id,
                    value=opt_dict,
                    original_source_text=mb.group(0),
                    source_location="request.question",
                    confidence=0.98,
                    deterministically_verifiable=True,
                )
            )
            if conflicts:
                for opt_existing in fixed_bundle_options:
                    if opt_existing["option_id"] in conflicts and bundle_id not in opt_existing["conflicts_with"]:
                        opt_existing["conflicts_with"].append(bundle_id)
                for other_id in conflicts:
                    pairwise_bundle_conflicts.append({"option_a": bundle_id, "option_b": other_id})
                extracted_constraints.append(
                    make_extracted_constraint(
                        category="pairwise_bundle_conflict",
                        name=f"{bundle_id}_overlaps_standalones",
                        value={"option_id": bundle_id, "conflicts_with": conflicts},
                        original_source_text="The bundle overlaps both standalone buys.",
                        source_location="request.question",
                        confidence=1.0,
                        deterministically_verifiable=True,
                    )
                )

        # Optional per-market secondary ceiling (e.g., case_442: "12% uninstall cap in every funded market")
        m_pm = _PER_MARKET_CAP_RE.search(q)
        if m_pm:
            raw_pct = m_pm.group(1) or m_pm.group(2)
            per_scope_secondary_limit_pct = float(raw_pct)
            extracted_constraints.append(
                make_extracted_constraint(
                    category="per_market_secondary_constraint",
                    name="per_funded_market_secondary_cap",
                    value={"operator": req.secondary_operator, "limit_pct": per_scope_secondary_limit_pct},
                    original_source_text=m_pm.group(0),
                    source_location="request.question",
                    confidence=1.0,
                    deterministically_verifiable=True,
                )
            )

    # ------------------------------------------------------------------
    # C. Worst-case unresolved-checkout secondary bounds (case_642, case_643)
    # ------------------------------------------------------------------
    m_coh = _COHORT_RE.search(q)
    m_obs = _OBSERVED_EVENTS_RE.search(q)
    if m_coh and m_obs and "worst-case" in q_low:
        denom = int(m_coh.group(1))
        adjudicated = int(m_coh.group(2))
        unresolved_cnt = _parse_int_token(m_coh.group(3))
        obs_num = int(m_obs.group(1))
        obs_adj = int(m_obs.group(2))
        m_max = _MAX_PER_UNRESOLVED_RE.search(q)
        max_per_unres = _parse_int_token(m_max.group(1)) if m_max else 1

        if unresolved_cnt is not None and max_per_unres is not None and denom > 0 and obs_adj == adjudicated:
            eligible_scope_ids = {s["scope_id"] for s in bundle.scopes if s.get("eligible") == 1}
            scope_by_id = {s["scope_id"]: s for s in bundle.scopes}

            # Collect ALL eligible campaign placements with pending secondary matching denom
            matching_placements: Dict[Tuple[str, str], Dict[str, Any]] = {}
            for d in bundle.deliveries:
                sid = d["scope_id"]
                aid = d["ad_id"]
                if sid not in eligible_scope_ids:
                    continue
                ad_meta = bundle.ads_by_id.get(aid, {})
                if ad_meta.get("ad_source") != "campaign":
                    continue
                srep = bundle.secondary_reports_by_delivery.get(d["delivery_id"])
                if srep and srep.get("numerator") is None and srep.get("denominator") == denom:
                    slot = matching_placements.setdefault(
                        (sid, aid), {"delivery_ids": [], "secondary_report_ids": []}
                    )
                    slot["delivery_ids"].append(str(d["delivery_id"]))
                    slot["secondary_report_ids"].append(str(srep["report_id"]))

            # Disambiguate by explicit ad_id or language hint in question when multiple pending placements exist
            candidates = list(matching_placements.keys())
            if len(candidates) > 1:
                explicit_ads = set(re.findall(r"\bad_\d+\b", q))
                if explicit_ads:
                    narrowed = [k for k in candidates if k[1] in explicit_ads]
                    if narrowed:
                        candidates = narrowed
            if len(candidates) > 1:
                lang_hints = [
                    lang for lang in ("spanish", "english", "french", "hindi", "german")
                    if re.search(rf"\b{lang}\b", q_low)
                ]
                if lang_hints:
                    narrowed = []
                    for sid, aid in candidates:
                        ad_lang = str(bundle.ads_by_id.get(aid, {}).get("language") or "").lower()
                        sc_lang = str(scope_by_id.get(sid, {}).get("language") or "").lower()
                        ad_copy = str(bundle.ads_by_id.get(aid, {}).get("ad_copy") or "").lower()
                        if any(lh in ad_lang or lh in sc_lang or (lh == "spanish" and any(w in ad_copy for w in ("cobra", "enlace", "pago", "clientes"))) for lh in lang_hints):
                            narrowed.append((sid, aid))
                    if narrowed:
                        candidates = narrowed

            if len(candidates) > 1:
                unresolved_ambiguities.append(
                    {
                        "code": "worst_case_target_ambiguous",
                        "description": f"Multiple pending placements match denominator={denom}: {candidates}.",
                        "source_text": f"{m_coh.group(0)}. {m_obs.group(0)}.",
                    }
                )
                target_scope_id = None
                target_ad_id = None
                target_deliv_ids: List[str] = []
                target_rep_ids: List[str] = []
            elif len(candidates) == 1:
                target_scope_id, target_ad_id = candidates[0]
                target_deliv_ids = matching_placements[candidates[0]]["delivery_ids"]
                target_rep_ids = matching_placements[candidates[0]]["secondary_report_ids"]
            else:
                target_scope_id = None
                target_ad_id = None
                target_deliv_ids = []
                target_rep_ids = []

            best_num = obs_num
            worst_num = obs_num + unresolved_cnt * max_per_unres
            best_pct = round((100.0 * best_num) / denom, 4)
            worst_pct = round((100.0 * worst_num) / denom, 4)

            # Exact cross-multiplied arithmetic (avoids 4-decimal rounding boundary errors)
            if req.secondary_operator == "<=":
                max_total_allowed = math.floor((req.secondary_limit_pct / 100.0) * denom + 1e-9)
                max_additional_tolerated = max(0, max_total_allowed - obs_num)
                worst_case_passes = (worst_num * 100.0) <= (req.secondary_limit_pct * denom + 1e-9)
                margin_above_floor = None
            else:
                min_required = math.ceil((req.secondary_limit_pct / 100.0) * denom - 1e-9)
                margin_above_floor = obs_num - min_required
                max_additional_tolerated = max(0, min_required - obs_num)
                worst_case_passes = (best_num * 100.0) >= (req.secondary_limit_pct * denom - 1e-9)

            bound_obj = {
                "scope_id": target_scope_id,
                "ad_variant_id": target_ad_id,
                "delivery_ids": target_deliv_ids,
                "secondary_report_ids": target_rep_ids,
                "metric": req.secondary_metric,
                "operator": req.secondary_operator,
                "limit_pct": req.secondary_limit_pct,
                "denominator": denom,
                "adjudicated_count": adjudicated,
                "unresolved_count": unresolved_cnt,
                "observed_numerator": obs_num,
                "max_per_unresolved": max_per_unres,
                "best_case_numerator": best_num,
                "best_case_pct": best_pct,
                "worst_case_numerator": worst_num,
                "worst_case_pct": worst_pct,
                "max_additional_events_tolerated": max_additional_tolerated,
                "margin_above_floor": margin_above_floor,
                "worst_case_meets_limit": worst_case_passes,
            }
            if target_scope_id is not None and target_ad_id is not None:
                worst_case_bounds.append(bound_obj)
                extracted_constraints.append(
                    make_extracted_constraint(
                        category="worst_case_secondary_bound",
                        name=f"worst_case_{target_ad_id}",
                        value=bound_obj,
                        original_source_text=f"{m_coh.group(0)}. {m_obs.group(0)}.",
                        source_location="request.question",
                        confidence=1.0,
                        deterministically_verifiable=True,
                    )
                )

    # ------------------------------------------------------------------
    # D. Dual safety checks (case_382, case_429)
    # ------------------------------------------------------------------
    m_zero = _ZERO_MISROUTE_RE.search(q)
    if m_zero:
        dual_obj = {
            "metric": "live_mode_misrouting_rate",
            "operator": "<=",
            "limit_pct": 0.0,
            "max_numerator": 0,
            "applies_separately": True,
            "original_source_text": m_zero.group(0),
            "source_location": "request.question",
        }
        dual_safety_checks.append(dual_obj)
        extracted_constraints.append(
            make_extracted_constraint(
                category="dual_safety_check",
                name="separate_zero_live_mode_misroutes",
                value=dual_obj,
                original_source_text=m_zero.group(0),
                source_location="request.question",
                confidence=1.0,
                deterministically_verifiable=True,
            )
        )

    # ------------------------------------------------------------------
    # E. Active creative / placement slot-compliance limits (ad_limits + question-level)
    # ------------------------------------------------------------------
    for (sid, aid), lim in sorted(bundle.active_ad_limits.items()):
        creq = _classify_active_limit_creative_requirement(
            scope_id=sid, ad_id=aid, lim=lim, is_question_mandate=False
        )
        if creq is not None:
            creative_restrictions.append(creq)
            if creq["requires_visual_vision"]:
                required_evidence.append(f"semantic_vision:({sid},{aid})")
            if creq["requires_ocr"]:
                required_evidence.append(f"on_screen_ocr:({sid},{aid})")
            if creq["requires_video_frame"]:
                required_evidence.append(f"video_frame_inspection:({sid},{aid})")
            if creq["requires_audio_silence"]:
                required_evidence.append(f"audio_silence_measurement:({sid},{aid})")
            if creq.get("requires_copy_check"):
                required_evidence.append(f"copy_check:({sid},{aid})")
            extracted_constraints.append(
                make_extracted_constraint(
                    category="creative_restriction",
                    name=f"creative_limit_{lim['limit_id']}_{sid}_{aid}",
                    value=creq,
                    original_source_text=creq["original_source_text"],
                    source_location=creq["source_location"],
                    confidence=0.95,
                    deterministically_verifiable=creq["deterministically_verifiable"],
                )
            )

    # 2A: Question-level creative inspection mandates (co-occur cleanly with ad_limits; never skipped)
    q_creative_match = _QUESTION_CREATIVE_MANDATE_RE.search(q)
    if q_creative_match:
        eligible_scopes = [s for s in bundle.scopes if s.get("eligible") == 1]
        eligible_scope_ids = {s["scope_id"] for s in eligible_scopes}
        eligible_pairs = sorted(
            {
                (d["scope_id"], d["ad_id"])
                for d in bundle.deliveries
                if d["scope_id"] in eligible_scope_ids
                and bundle.ads_by_id.get(d["ad_id"], {}).get("ad_source") == "campaign"
            }
        )
        # Preserve the complete creative mandate passage across all creative-rule/conditional sentences in original order
        raw_q_sentences = [
            sent.strip()
            for sent in re.split(r"(?<=[.!?])\s+|\n+", q.strip())
            if sent.strip()
        ]
        creative_sentences = [
            sent for sent in raw_q_sentences if _QUESTION_CREATIVE_SENTENCE_RE.search(sent)
        ]
        mandate_passage = " ".join(creative_sentences).strip()
        if not mandate_passage:
            mandate_sentence = q_creative_match.group(0)
            for sent in re.split(r"(?:\.(?!\d)|[\n]+)", q):
                if q_creative_match.group(0) in sent:
                    mandate_sentence = sent.strip()
                    break
            mandate_passage = mandate_sentence

        target_pairs = list(eligible_pairs)
        explicit_mandate_ads = set(re.findall(r"\bad_\d+\b", mandate_passage))
        if explicit_mandate_ads:
            narrowed_ads = [(sid, aid) for sid, aid in target_pairs if aid in explicit_mandate_ads]
            if not narrowed_ads:
                unresolved_ambiguities.append(
                    {
                        "code": "question_creative_target_unmapped",
                        "description": (
                            f"Question creative mandate referenced ad ID(s) {sorted(explicit_mandate_ads)} "
                            "which do not match any eligible campaign placement."
                        ),
                        "source_text": mandate_passage,
                    }
                )
                target_pairs = []
            else:
                target_pairs = narrowed_ads

        q_creq_template = _classify_active_limit_creative_requirement(
            scope_id="",
            ad_id="",
            lim={
                "limit_id": f"question_creative_rule:{req.case_id}",
                "effective_on": req.as_of,
                "reported_on": req.as_of,
                "reason": q,
            },
            is_question_mandate=True,
        )
        if q_creq_template is not None:
            if "address visible in the asset" in q_low or "displays no other" in q_low or "shows the correct location" in q_low:
                q_creq_template["requires_visual_vision"] = True
                q_creq_template["requires_ocr"] = True
                q_creq_template["deterministically_verifiable"] = False
            for sid, aid in target_pairs:
                q_creq = dict(q_creq_template)
                q_creq["scope_id"] = sid
                q_creq["ad_id"] = aid
                q_creq["source_location"] = "request.question"
                q_creq["original_source_text"] = mandate_passage
                creative_restrictions.append(q_creq)
                if q_creq["requires_visual_vision"]:
                    required_evidence.append(f"semantic_vision:({sid},{aid})")
                if q_creq["requires_ocr"]:
                    required_evidence.append(f"on_screen_ocr:({sid},{aid})")
                if q_creq["requires_video_frame"]:
                    required_evidence.append(f"video_frame_inspection:({sid},{aid})")
                if q_creq["requires_audio_silence"]:
                    required_evidence.append(f"audio_silence_measurement:({sid},{aid})")
                if q_creq.get("requires_copy_check"):
                    required_evidence.append(f"copy_check:({sid},{aid})")
                extracted_constraints.append(
                    make_extracted_constraint(
                        category="creative_restriction",
                        name=f"question_creative_rule_{sid}_{aid}",
                        value=q_creq,
                        original_source_text=mandate_passage,
                        source_location="request.question",
                        confidence=0.95,
                        deterministically_verifiable=q_creq["deterministically_verifiable"],
                    )
                )

    # ------------------------------------------------------------------
    # F. Testing allowance, setup fee, capacity, deadline & multi-slot extraction
    # ------------------------------------------------------------------
    test_text_sources: List[Tuple[str, str]] = [("request.question", q)]
    for (_sid, _aid), lim in sorted(bundle.active_ad_limits.items()):
        rsn = str(lim.get("reason") or "").strip()
        if rsn:
            test_text_sources.append((f"ad_limit:{lim['limit_id']}", rsn))
    combined_test_text = "\n".join(txt for _loc, txt in test_text_sources)

    # Shared setup fee (with ambiguity detection), target region, start date, review days, and deadline extraction
    one_time_fee = 0.0
    has_explicit_setup_fee = False
    setup_fee_vals: Set[float] = set()
    setup_fee_matches: List[Tuple[str, str]] = []
    for loc, txt in test_text_sources:
        for msf in _TEST_SETUP_FEE_RE.finditer(txt):
            val = float(msf.group(1) or msf.group(2) or msf.group(3) or msf.group(4))
            setup_fee_vals.add(val)
            setup_fee_matches.append((loc, msf.group(0)))
    has_no_setup = bool(_TEST_NO_SETUP_RE.search(combined_test_text))
    setup_fee_conflict = len(setup_fee_vals) > 1 or (bool(setup_fee_vals) and has_no_setup)
    if len(setup_fee_vals) == 1 and not setup_fee_conflict:
        one_time_fee = next(iter(setup_fee_vals))
        has_explicit_setup_fee = True
    elif setup_fee_vals:
        has_explicit_setup_fee = True

    target_test_scope_id, target_test_region, unresolved_target_region = _extract_single_market_test_scope(
        bundle.scopes, test_text_sources
    )

    m_rev = _TEST_REVIEW_DAYS_RE.search(combined_test_text)
    m_start = _TEST_START_DATE_RE.search(combined_test_text)
    review_days = _parse_int_token(m_rev.group(1) or m_rev.group(2)) if m_rev else None
    start_date_iso = _parse_calendar_date(m_start.group(1), req.as_of) if m_start else None

    deadline_raw: Optional[str] = None
    for dpat in _TEST_DEADLINE_PATTERNS:
        dm = dpat.search(combined_test_text)
        if dm:
            deadline_raw = dm.group(1)
            break
    if deadline_raw is None and _TEST_BY_THAT_REVIEW_RE.search(combined_test_text):
        m_rev_dt = _TEST_REVIEW_DATE_RE.search(combined_test_text)
        if m_rev_dt:
            deadline_raw = m_rev_dt.group(1)
    result_deadline_iso = _parse_calendar_date(deadline_raw, req.as_of) if deadline_raw else None

    def _compute_slot_schedule(
        *,
        target_per_arm: Optional[int],
        available_per_arm: Optional[int],
        daily_cap_per_arm: Optional[int],
    ) -> Tuple[Optional[int], Optional[str], Optional[bool], Optional[bool]]:
        d_days: Optional[int] = None
        earliest_iso: Optional[str] = None
        f_cap: Optional[bool] = None
        f_dead: Optional[bool] = None
        if target_per_arm is not None and available_per_arm is not None:
            f_cap = available_per_arm >= target_per_arm
        if target_per_arm is not None and daily_cap_per_arm is not None and daily_cap_per_arm > 0:
            d_days = math.ceil(target_per_arm / daily_cap_per_arm)
        if start_date_iso is not None and d_days is not None and review_days is not None:
            start_dt = date.fromisoformat(start_date_iso)
            earliest_dt = start_dt + timedelta(days=d_days + review_days)
            earliest_iso = earliest_dt.isoformat()
            if result_deadline_iso is not None:
                f_dead = earliest_iso <= result_deadline_iso
        return d_days, earliest_iso, f_cap, f_dead

    # Check multi-slot inventory alternatives first (e.g., Standard vs Accelerated in case_433, case_459)
    slot_alternatives: List[Dict[str, Any]] = []
    for loc, txt in test_text_sources:
        matches = list(_TEST_SLOT_CLAUSE_RE.finditer(txt))
        if len(matches) >= 2:
            for ms in matches:
                slot_name = ms.group(1).strip()
                total_cost = float(ms.group(2))
                slot_clause = ms.group(3)
                m_tgt_s = _TEST_TARGET_PER_ARM_RE.search(slot_clause)
                m_avl_s = _TEST_AVAIL_PER_ARM_RE.search(slot_clause)
                m_day_s = _TEST_DAILY_CAP_RE.search(slot_clause)
                tgt_s = int(m_tgt_s.group(1) or m_tgt_s.group(2)) if m_tgt_s else None
                avl_s = int(m_avl_s.group(1)) if m_avl_s else None
                day_s = int(m_day_s.group(1) or m_day_s.group(2)) if m_day_s else None
                d_days, earliest_iso, f_cap, f_dead = _compute_slot_schedule(
                    target_per_arm=tgt_s,
                    available_per_arm=avl_s,
                    daily_cap_per_arm=day_s,
                )
                slot_alternatives.append(
                    {
                        "slot_name": slot_name,
                        "arm_cost_usd": total_cost / 2.0,
                        "num_arms": 2,
                        "one_time_fee_usd": one_time_fee,
                        "estimated_cost_usd": total_cost + one_time_fee,
                        "target_per_arm": tgt_s,
                        "available_per_arm": avl_s,
                        "daily_cap_per_arm": day_s,
                        "delivery_days": d_days,
                        "review_days": review_days,
                        "start_date": start_date_iso,
                        "result_deadline": result_deadline_iso,
                        "earliest_result_date": earliest_iso,
                        "fits_capacity": f_cap,
                        "fits_deadline": f_dead,
                        "source_location": loc,
                        "original_source_text": ms.group(0),
                    }
                )
            break

    if slot_alternatives:
        first_slot = slot_alternatives[0]
        testing_allowance = {
            "multi_slot": True,
            "slot_alternatives": slot_alternatives,
            "arm_cost_usd": first_slot["arm_cost_usd"],
            "num_arms": 2,
            "one_time_fee_usd": one_time_fee,
            "target_per_arm": first_slot["target_per_arm"],
            "available_per_arm": first_slot["available_per_arm"],
            "daily_cap_per_arm": first_slot["daily_cap_per_arm"],
            "delivery_days": first_slot["delivery_days"],
            "review_days": review_days,
            "start_date": start_date_iso,
            "result_deadline": result_deadline_iso,
            "earliest_result_date": first_slot["earliest_result_date"],
            "fits_capacity": first_slot["fits_capacity"],
            "fits_deadline": first_slot["fits_deadline"],
            "target_scope_id": target_test_scope_id,
            "target_region": target_test_region,
            "unresolved": False,
            "unresolved_reason": None,
            "source_location": first_slot["source_location"],
            "deduct_from_unallocated_budget": False,
        }
        extracted_constraints.append(
            make_extracted_constraint(
                category="testing_allowance",
                name="proposed_test_multi_slot_terms",
                value=testing_allowance,
                original_source_text=" | ".join(s["original_source_text"] for s in slot_alternatives),
                source_location=first_slot["source_location"],
                confidence=0.95,
                deterministically_verifiable=True,
            )
        )
    else:
        num_arms, arm_count_issue = _extract_test_num_arms(combined_test_text)
        arm_costs_found: Dict[float, Tuple[str, str]] = {}
        total_costs_found: Dict[float, Tuple[str, str]] = {}
        ambiguous_cost_match: Optional[Tuple[str, str]] = None

        for loc, txt in test_text_sources:
            if ambiguous_cost_match is None:
                m_amb = _TEST_AMBIGUOUS_COST_RE.search(txt)
                if m_amb:
                    ambiguous_cost_match = (loc, m_amb.group(0))
            for ma in _TEST_ARM_COST_RE.finditer(txt):
                val = float(ma.group(1))
                arm_costs_found.setdefault(val, (loc, ma.group(0)))
            for mt in _TEST_TOTAL_COST_RE.finditer(txt):
                val = float(mt.group(1) or mt.group(2))
                total_costs_found.setdefault(val, (loc, mt.group(0)))

        arm_cost: Optional[float] = None
        total_test_cost: Optional[float] = None
        cost_source_loc = "request.question"
        cost_source_txt = ""
        cost_conflict_reason: Optional[str] = None

        if ambiguous_cost_match is not None:
            cost_conflict_reason = "ambiguous_or_ranged_media_cost"
            cost_source_loc, cost_source_txt = ambiguous_cost_match
        elif len(arm_costs_found) > 1 or len(total_costs_found) > 1:
            cost_conflict_reason = "conflicting_media_cost_values"
            if len(arm_costs_found) > 1:
                first_pair = next(iter(arm_costs_found.values()))
                cost_source_loc = first_pair[0]
                cost_source_txt = " | ".join(v[1] for v in arm_costs_found.values())
            else:
                first_pair = next(iter(total_costs_found.values()))
                cost_source_loc = first_pair[0]
                cost_source_txt = " | ".join(v[1] for v in total_costs_found.values())
        elif setup_fee_conflict:
            cost_conflict_reason = "conflicting_setup_fee_values"
            if setup_fee_matches:
                cost_source_loc = setup_fee_matches[0][0]
                cost_source_txt = " | ".join(m[1] for m in setup_fee_matches)
        elif arm_costs_found and total_costs_found:
            a_val = next(iter(arm_costs_found.keys()))
            t_val = next(iter(total_costs_found.keys()))
            if num_arms is not None and (
                abs(a_val * float(num_arms) - t_val) <= 1e-6
                or (has_explicit_setup_fee and abs(a_val * float(num_arms) + one_time_fee - t_val) <= 1e-6)
            ):
                arm_cost = a_val
                total_test_cost = a_val * float(num_arms)
                cost_source_loc, cost_source_txt = arm_costs_found[a_val]
            else:
                cost_conflict_reason = "conflicting_per_arm_and_total_media_cost"
                cost_source_loc = arm_costs_found[a_val][0]
                cost_source_txt = f"{arm_costs_found[a_val][1]} vs {total_costs_found[t_val][1]}"
        elif len(arm_costs_found) == 1:
            a_val = next(iter(arm_costs_found.keys()))
            arm_cost = a_val
            cost_source_loc, cost_source_txt = arm_costs_found[a_val]
        elif len(total_costs_found) == 1:
            t_val = next(iter(total_costs_found.keys()))
            total_test_cost = t_val
            cost_source_loc, cost_source_txt = total_costs_found[t_val]
            if num_arms is not None and num_arms > 0:
                arm_cost = total_test_cost / float(num_arms)

        has_budget_test_request = bool(
            arm_cost is not None
            or total_test_cost is not None
            or cost_conflict_reason is not None
            or has_explicit_setup_fee
            or _TEST_BUDGET_FEASIBILITY_CUE_RE.search(q)
        )
        if has_budget_test_request:
            m_tgt = _TEST_TARGET_PER_ARM_RE.search(combined_test_text)
            m_avl = _TEST_AVAIL_PER_ARM_RE.search(combined_test_text)
            m_day = _TEST_DAILY_CAP_RE.search(combined_test_text)
            target_per_arm = int(m_tgt.group(1) or m_tgt.group(2)) if m_tgt else None
            available_per_arm = int(m_avl.group(1)) if m_avl else None
            daily_cap_per_arm = int(m_day.group(1) or m_day.group(2)) if m_day else None

            delivery_days, earliest_result_date, fits_capacity, fits_deadline = _compute_slot_schedule(
                target_per_arm=target_per_arm,
                available_per_arm=available_per_arm,
                daily_cap_per_arm=daily_cap_per_arm,
            )
            unresolved_reason: Optional[str] = None
            if cost_conflict_reason is not None:
                unresolved_reason = cost_conflict_reason
            elif arm_cost is None and total_test_cost is None:
                unresolved_reason = "missing_per_arm_media_cost"
            elif num_arms is None:
                unresolved_reason = arm_count_issue or "ambiguous_or_missing_arm_count"

            if unresolved_reason is not None:
                if cost_conflict_reason is not None:
                    amb_code = "testing_allowance_ambiguous_media_cost"
                elif unresolved_reason == "missing_per_arm_media_cost":
                    amb_code = "testing_allowance_missing_media_cost"
                else:
                    amb_code = "testing_allowance_ambiguous_arm_count"
                unresolved_ambiguities.append(
                    {
                        "code": amb_code,
                        "description": f"Proposed test budget cannot be computed deterministically ({unresolved_reason}).",
                        "source_text": cost_source_txt or (setup_fee_matches[0][1] if setup_fee_matches else q[:200]),
                    }
                )

            testing_allowance = {
                "multi_slot": False,
                "arm_cost_usd": arm_cost if cost_conflict_reason is None else None,
                "num_arms": num_arms,
                "one_time_fee_usd": one_time_fee if not setup_fee_conflict else None,
                "total_test_cost_usd": total_test_cost if cost_conflict_reason is None else None,
                "target_per_arm": target_per_arm,
                "available_per_arm": available_per_arm,
                "daily_cap_per_arm": daily_cap_per_arm,
                "delivery_days": delivery_days,
                "review_days": review_days,
                "start_date": start_date_iso,
                "result_deadline": result_deadline_iso,
                "earliest_result_date": earliest_result_date,
                "fits_capacity": fits_capacity,
                "fits_deadline": fits_deadline,
                "target_scope_id": target_test_scope_id,
                "target_region": target_test_region,
                "unresolved_target_region": unresolved_target_region,
                "unresolved": unresolved_reason is not None,
                "unresolved_reason": unresolved_reason,
                "source_location": cost_source_loc,
                "deduct_from_unallocated_budget": False,
            }
            extracted_constraints.append(
                make_extracted_constraint(
                    category="testing_allowance",
                    name="proposed_test_terms",
                    value=testing_allowance,
                    original_source_text=cost_source_txt or (setup_fee_matches[0][1] if setup_fee_matches else q[:200]),
                    source_location=cost_source_loc,
                    confidence=0.95 if unresolved_reason is None else 0.75,
                    deterministically_verifiable=unresolved_reason is None,
                    verification_status="verified" if unresolved_reason is None else "unresolved",
                )
            )

    # Proposed follow-up / opening-shot / creative-edit requests
    proposed_test_request: Optional[Dict[str, Any]] = None
    m_prop_test = _PROPOSED_TEST_REQUEST_RE.search(q)
    if m_prop_test:
        extracted_focus = _extract_test_focus(q)
        test_focus_phrase = extracted_focus[0] if extracted_focus else None
        focus_element_type = extracted_focus[1] if extracted_focus else None
        wants_video_ts = bool(re.search(r"\b(timestamp|opening[- ]shot|opening\s+edit)\b", q_low))
        wants_framing_iso = bool(re.search(r"\b(isolate\s+the\s+framing|cup|framing)\b", q_low))
        wants_copy_ed = bool(
            re.search(r"\b(starter\s+tests|delivery[- ]message|copy|verification|expected[- ]output)\b", q_low)
        )
        wants_visual_crop = bool(
            focus_element_type == "visual framing"
            or re.search(r"\b(?:larger\s+)?product\s+crop\b", q_low)
        )
        proposed_test_request = {
            "wants_video_timestamp": wants_video_ts,
            "wants_framing_isolation": wants_framing_iso,
            "wants_copy_edit": wants_copy_ed,
            "wants_peer_reference": bool(
                re.search(r"\b(peer\s+creative|borrow\s+that\s+angle|read\s+the\s+actual\s+peer)\b", q_low)
            ),
            "wants_visual_crop_test": wants_visual_crop,
            "wants_prompt_or_copy_test": bool(
                test_focus_phrase is not None
                and not wants_visual_crop
                and not wants_video_ts
                and not wants_framing_iso
            ),
            "test_focus_phrase": test_focus_phrase,
            "focus_element_type": focus_element_type,
            "target_scope_id": target_test_scope_id,
            "target_region": target_test_region,
            "source_text": m_prop_test.group(0),
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "case_id": req.case_id,
        "objective": req.objective,
        "optimization_direction": opt_dir,
        "outcome_economics": {
            "allocation_mode": "fixed_bundles" if fixed_bundle_options else econ.allocation_mode,
            "csv_outcome_value_usd": req.outcome_value_usd,
            "csv_incentive_cost_usd": req.incentive_cost_usd,
            "per_ad_outcome_values_usd": per_ad_vals,
            "per_scope_ad_contribution_usd": {
                f"{sid}|{aid}": val for (sid, aid), val in sorted(econ.per_scope_ad_contribution_usd.items())
            },
            "post_cutoff_dates_rejected": post_cutoff_dates,
        },
        "effective_dates": effective_dates,
        "reservation_alternatives": reservation_alternatives,
        "fixed_bundle_options": fixed_bundle_options,
        "pairwise_bundle_conflicts": pairwise_bundle_conflicts,
        "secondary_constraints": {
            "metric": req.secondary_metric,
            "operator": req.secondary_operator,
            "account_wide_limit_pct": req.secondary_limit_pct,
            "per_scope_limit_pct": per_scope_secondary_limit_pct,
        },
        "worst_case_bounds": worst_case_bounds,
        "dual_safety_checks": dual_safety_checks,
        "creative_and_placement_restrictions": creative_restrictions,
        "testing_allowance": testing_allowance,
        "proposed_test_request": proposed_test_request,
        "required_evidence": sorted(set(required_evidence)),
        "unresolved_ambiguities": unresolved_ambiguities,
        "extracted_constraints": extracted_constraints,
    }


def to_fixed_bundle_options(option_dicts: Sequence[Dict[str, Any]]) -> List[FixedBundleOption]:
    """Convert validated schema bundle dicts into frozen Phase 2 `FixedBundleOption` dataclasses."""
    options: List[FixedBundleOption] = []
    for opt in option_dicts:
        legs = tuple(
            FixedBundleLeg(
                scope_id=str(leg["scope_id"]),
                ad_variant_id=str(leg["ad_variant_id"]),
                allocation_usd=float(leg["allocation_usd"]),
                projected_outcomes=int(leg["projected_outcomes"]),
                projected_secondary_numerator=int(leg["projected_secondary_numerator"]),
                projected_secondary_denominator=int(leg["projected_secondary_denominator"]),
            )
            for leg in opt["legs"]
        )
        options.append(
            FixedBundleOption(
                option_id=str(opt["option_id"]),
                label=str(opt["label"]),
                legs=legs,
                exclusive_group=opt.get("exclusive_group"),
                conflicts_with=tuple(str(c) for c in (opt.get("conflicts_with") or ())),
            )
        )
    return options
