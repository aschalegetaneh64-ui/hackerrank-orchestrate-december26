"""Gemini-backed structured interpretation client with bounded retries and safe fallback.

Strict reliability & honesty guarantees:
- Uses `AppConfig.llm` (`GEMINI_API_KEY` env var, configurable model, default `gemini-4-hydrogen`).
- Never hardcodes API keys or passes deprecated sampling parameters (`temperature`, `topP`, `topK`).
- Validates every model JSON response against `validate_interpretation_payload()`.
- Bounded retries on transport failures, malformed JSON, or schema validation failures.
- Records exact `model_id`, `prompt_version`, `attempt_count`, `parse_status`, `token_usage`,
  and all validation/parse errors for full auditability.
- NEVER invents interpretations when the model/API key is unavailable:
  - Cases fully resolvable by deterministic parsers cleanly use `deterministic_fallback`.
  - Cases requiring semantic model interpretation when no API key is available are explicitly
    marked `model_unavailable_unresolved` instead of guessing.
- Never treats LLM output as authoritative without deterministic verification by the orchestrator.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from code.config import AppConfig
from code.tools.evidence_retriever import CaseEvidenceBundle
from code.tools.interpretation_schema import (
    SCHEMA_VERSION,
    extract_relevant_brief_passages,
    validate_interpretation_payload,
)


INTERPRETER_PROMPT_VERSION = "phase4_structured_interpreter_v1"

_SECRET_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z_\-]{10,}"),
    re.compile(r"(x-goog-api-key\s*[:=]\s*)([^\s,;\"']+)", re.IGNORECASE),
    re.compile(r"(authorization\s*[:=]\s*bearer\s+)([^\s,;\"']+)", re.IGNORECASE),
    re.compile(r"([?&]key=)([^&\s\"']+)", re.IGNORECASE),
)


def _sanitize_secret_text(text: str, api_key: Optional[str] = None) -> str:
    """Scrub API keys, authorization headers, and key query parameters from audit/error strings."""
    cleaned = str(text)
    if api_key:
        cleaned = cleaned.replace(api_key, "[REDACTED_KEY]")
    cleaned = _SECRET_PATTERNS[0].sub("[REDACTED_GOOGLE_KEY]", cleaned)
    cleaned = _SECRET_PATTERNS[1].sub(r"\1[REDACTED]", cleaned)
    cleaned = _SECRET_PATTERNS[2].sub(r"\1[REDACTED]", cleaned)
    cleaned = _SECRET_PATTERNS[3].sub(r"\1[REDACTED]", cleaned)
    return cleaned


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class ModelInterpretationResult:
    """Auditable result of attempting structured LLM interpretation for one case."""

    status: str  # "parsed_and_valid", "deterministic_fallback", "model_unavailable_unresolved", "failed_invalid_output"
    model_id: str
    prompt_version: str
    schema_version: str
    api_configured: bool
    used_model: bool
    attempt_count: int
    interpretation: Optional[Dict[str, Any]] = None
    validation_errors: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    token_usage: Dict[str, int] = field(default_factory=lambda: {"prompt_tokens": 0, "output_tokens": 0, "total_tokens": 0})
    prompt_sha256: Optional[str] = None
    prompt_summary: Optional[Dict[str, Any]] = None
    response_sha256: Optional[str] = None
    redacted_response_excerpt: Optional[str] = None

    def to_audit_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "model_id": self.model_id,
            "prompt_version": self.prompt_version,
            "schema_version": self.schema_version,
            "api_configured": self.api_configured,
            "used_model": self.used_model,
            "attempt_count": self.attempt_count,
            "validation_errors": list(self.validation_errors),
            "errors": list(self.errors),
            "token_usage": dict(self.token_usage),
            "prompt_sha256": self.prompt_sha256,
            "prompt_summary": dict(self.prompt_summary) if self.prompt_summary else None,
            "response_sha256": self.response_sha256,
            "redacted_response_excerpt": self.redacted_response_excerpt,
        }


class GeminiStructuredInterpreter:
    """Calls Gemini Flash (via stdlib urllib or injectable test transport) for structured interpretation."""

    def __init__(
        self,
        *,
        config: Optional[AppConfig] = None,
        transport_fn: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        max_retries: Optional[int] = None,
        retry_backoff_sec: float = 0.25,
    ) -> None:
        self._config = config or AppConfig.from_env()
        self._transport_fn = transport_fn
        self._max_retries = max(1, int(max_retries if max_retries is not None else self._config.llm.max_retries))
        self._retry_backoff_sec = float(retry_backoff_sec)

    @property
    def model_id(self) -> str:
        return self._config.llm.model

    @property
    def is_available(self) -> bool:
        return self._transport_fn is not None or bool(self._config.llm.get_api_key())

    def _build_prompt(
        self,
        bundle: CaseEvidenceBundle,
        deterministic_draft: Dict[str, Any],
        prior_errors: Optional[List[str]] = None,
    ) -> str:
        req = bundle.request
        brief_passages = extract_relevant_brief_passages(bundle)
        active_limits = [
            {
                "limit_id": lim["limit_id"],
                "scope_id": lim["scope_id"],
                "ad_id": lim["ad_id"],
                "max_spend_usd": lim.get("max_spend_usd"),
                "remaining_capacity": lim.get("remaining_capacity"),
                "effective_on": lim["effective_on"],
                "reason": lim.get("reason"),
            }
            for _k, lim in sorted(bundle.active_ad_limits.items())
        ]
        context = {
            "case_id": req.case_id,
            "campaign_id": req.campaign_id,
            "as_of": req.as_of,
            "decision_deadline": req.decision_deadline,
            "budget_usd": req.budget_usd,
            "objective": req.objective,
            "outcome_value_usd": req.outcome_value_usd,
            "incentive_cost_usd": req.incentive_cost_usd,
            "secondary_metric": req.secondary_metric,
            "secondary_operator": req.secondary_operator,
            "secondary_limit_pct": req.secondary_limit_pct,
            "question": req.question,
            "scopes": [
                {"scope_id": s["scope_id"], "region": s.get("region"), "eligible": s.get("eligible"), "max_spend_usd": s.get("max_spend_usd")}
                for s in bundle.scopes
            ],
            "active_ad_limits": active_limits,
            "brief_passages": brief_passages,
            "deterministic_draft_summary": {
                "allocation_mode": deterministic_draft["outcome_economics"]["allocation_mode"],
                "fixed_bundle_count": len(deterministic_draft["fixed_bundle_options"]),
                "worst_case_bounds_count": len(deterministic_draft["worst_case_bounds"]),
                "dual_safety_checks_count": len(deterministic_draft["dual_safety_checks"]),
                "creative_restrictions_count": len(deterministic_draft["creative_and_placement_restrictions"]),
            },
        }
        instruction = (
            "Extract structured marketing decision constraints strictly grounded in the provided JSON context. "
            "Never invent numbers, dates, or creative properties not present in the context. "
            "Respect as_of strictly: mark any effective_on > as_of as is_active=false. "
            "Return ONLY a valid JSON object matching schema_version='phase4_interpretation_schema_v1' with keys: "
            "objective, optimization_direction, outcome_economics, effective_dates, reservation_alternatives, "
            "fixed_bundle_options, pairwise_bundle_conflicts, secondary_constraints, worst_case_bounds, "
            "dual_safety_checks, creative_and_placement_restrictions, required_evidence, unresolved_ambiguities, "
            "extracted_constraints (each item must have category, name, value, original_source_text, "
            "source_location, confidence, deterministically_verifiable)."
        )
        if prior_errors:
            instruction += f" Previous response failed validation with errors: {prior_errors}. Fix all schema errors."
        return instruction + "\n\nCONTEXT:\n" + json.dumps(context, ensure_ascii=False)

    def _call_api(self, prompt: str) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json"},
        }
        if self._transport_fn is not None:
            return self._transport_fn(payload)

        api_key = self._config.llm.get_api_key()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured.")

        url = f"{self._config.llm.api_base_url.rstrip('/')}/models/{self._config.llm.model}:generateContent"
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
            "User-Agent": "aistudio-build",
        }
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self._config.llm.timeout_seconds) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def interpret(
        self,
        bundle: CaseEvidenceBundle,
        deterministic_draft: Dict[str, Any],
        *,
        requires_semantic_interpretation: bool,
        allow_deterministic_fallback: bool = True,
    ) -> ModelInterpretationResult:
        """Invoke model with bounded retries when needed, or return honest fallback/unresolved status."""
        if not requires_semantic_interpretation and allow_deterministic_fallback and not self.is_available:
            return ModelInterpretationResult(
                status="deterministic_fallback",
                model_id=self.model_id,
                prompt_version=INTERPRETER_PROMPT_VERSION,
                schema_version=SCHEMA_VERSION,
                api_configured=False,
                used_model=False,
                attempt_count=0,
                interpretation=None,
            )

        if not self.is_available:
            return ModelInterpretationResult(
                status="model_unavailable_unresolved" if requires_semantic_interpretation else "deterministic_fallback",
                model_id=self.model_id,
                prompt_version=INTERPRETER_PROMPT_VERSION,
                schema_version=SCHEMA_VERSION,
                api_configured=False,
                used_model=False,
                attempt_count=0,
                interpretation=None,
                errors=["GEMINI_API_KEY is not configured; cannot execute semantic model interpretation."],
            )

        # If deterministic parsing already resolved everything and caller allows skipping redundant LLM call
        if not requires_semantic_interpretation and allow_deterministic_fallback and self._transport_fn is None:
            return ModelInterpretationResult(
                status="deterministic_fallback",
                model_id=self.model_id,
                prompt_version=INTERPRETER_PROMPT_VERSION,
                schema_version=SCHEMA_VERSION,
                api_configured=True,
                used_model=False,
                attempt_count=0,
                interpretation=None,
            )

        errors: List[str] = []
        last_val_errors: List[str] = []
        total_prompt_toks = 0
        total_out_toks = 0
        attempts = 0
        last_prompt_sha256: Optional[str] = None
        last_prompt_summary: Optional[Dict[str, Any]] = None
        last_response_sha256: Optional[str] = None
        last_response_excerpt: Optional[str] = None
        configured_key = self._config.llm.get_api_key()

        for attempt in range(1, self._max_retries + 1):
            attempts = attempt
            prompt = self._build_prompt(bundle, deterministic_draft, prior_errors=last_val_errors or None)
            last_prompt_sha256 = _sha256_text(prompt)
            last_prompt_summary = {
                "case_id": bundle.request.case_id,
                "campaign_id": bundle.request.campaign_id,
                "as_of": bundle.request.as_of,
                "objective": bundle.request.objective,
                "prompt_char_len": len(prompt),
                "had_prior_validation_errors": bool(last_val_errors),
            }
            try:
                raw_resp = self._call_api(prompt)
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, RuntimeError, OSError) as exc:
                safe_exc = _sanitize_secret_text(str(exc), configured_key)
                errors.append(f"attempt_{attempt}_transport_error:{safe_exc}")
                if attempt < self._max_retries and self._retry_backoff_sec > 0:
                    time.sleep(self._retry_backoff_sec * attempt)
                continue

            usage = raw_resp.get("usageMetadata") or {}
            total_prompt_toks += int(usage.get("promptTokenCount") or 0)
            total_out_toks += int(usage.get("candidatesTokenCount") or 0)

            try:
                text = (
                    raw_resp.get("candidates", [{}])[0]
                    .get("content", {})
                    .get("parts", [{}])[0]
                    .get("text", "")
                )
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("empty_model_text")
                last_response_sha256 = _sha256_text(text)
                last_response_excerpt = _sanitize_secret_text(text[:400], configured_key)
                parsed = json.loads(text)
            except (ValueError, json.JSONDecodeError, IndexError, TypeError) as exc:
                msg = f"attempt_{attempt}_invalid_json:{_sanitize_secret_text(str(exc), configured_key)}"
                errors.append(msg)
                last_val_errors = [msg]
                continue

            ok, val_errs = validate_interpretation_payload(parsed)
            if ok:
                # Tag every LLM-provided constraint clearly as llm_structured_interpreter
                for c in parsed.get("extracted_constraints", []):
                    c.setdefault("extraction_method", "llm_structured_interpreter")
                    c.setdefault("verification_status", "unverified_llm_output")
                return ModelInterpretationResult(
                    status="parsed_and_valid",
                    model_id=self.model_id,
                    prompt_version=INTERPRETER_PROMPT_VERSION,
                    schema_version=SCHEMA_VERSION,
                    api_configured=True,
                    used_model=True,
                    attempt_count=attempts,
                    interpretation=parsed,
                    validation_errors=[],
                    errors=errors,
                    token_usage={
                        "prompt_tokens": total_prompt_toks,
                        "output_tokens": total_out_toks,
                        "total_tokens": total_prompt_toks + total_out_toks,
                    },
                    prompt_sha256=last_prompt_sha256,
                    prompt_summary=last_prompt_summary,
                    response_sha256=last_response_sha256,
                    redacted_response_excerpt=last_response_excerpt,
                )

            last_val_errors = val_errs
            errors.append(f"attempt_{attempt}_schema_errors:{val_errs}")

        return ModelInterpretationResult(
            status="failed_invalid_output",
            model_id=self.model_id,
            prompt_version=INTERPRETER_PROMPT_VERSION,
            schema_version=SCHEMA_VERSION,
            api_configured=True,
            used_model=True,
            attempt_count=attempts,
            interpretation=None,
            validation_errors=last_val_errors,
            errors=errors,
            token_usage={
                "prompt_tokens": total_prompt_toks,
                "output_tokens": total_out_toks,
                "total_tokens": total_prompt_toks + total_out_toks,
            },
            prompt_sha256=last_prompt_sha256,
            prompt_summary=last_prompt_summary,
            response_sha256=last_response_sha256,
            redacted_response_excerpt=last_response_excerpt,
        )
