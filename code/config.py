"""Central configuration for the HackerRank Orchestrate marketing decision agent.

Reads runtime configuration from environment variables (and optionally a local
non-committed `.env` file if present). Never hardcodes API keys or credentials.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict


REPO_ROOT: Path = Path(__file__).resolve().parent.parent
CODE_DIR: Path = REPO_ROOT / "code"
DATASET_DIR: Path = REPO_ROOT / "dataset"
CAMPAIGN_BRIEFS_DIR: Path = DATASET_DIR / "campaign_briefs"
MEDIA_DIR: Path = DATASET_DIR / "media"

SQLITE_DB_PATHS: Dict[str, Path] = {
    "ads": DATASET_DIR / "ads.sqlite",
    "case_scopes": DATASET_DIR / "case_scopes.sqlite",
    "ad_limits": DATASET_DIR / "ad_limits.sqlite",
    "delivery_report": DATASET_DIR / "delivery_report.sqlite",
    "outcome_reports": DATASET_DIR / "outcome_reports.sqlite",
    "secondary_reports": DATASET_DIR / "secondary_reports.sqlite",
    "ab_tests": DATASET_DIR / "ab_tests.sqlite",
    "video_segment_metrics": DATASET_DIR / "video_segment_metrics.sqlite",
}

CSV_PATHS: Dict[str, Path] = {
    "scored_requests": DATASET_DIR / "marketing_requests.csv",
    "sample_requests": DATASET_DIR / "sample_marketing_requests.csv",
    "sample_output": DATASET_DIR / "sample_output.csv",
    "output_template": DATASET_DIR / "output.csv",
    "submission_output": REPO_ROOT / "output.csv",
}

TRACES_DIR: Path = CODE_DIR / "traces"
CACHE_DIR: Path = CODE_DIR / "cache"
EVALUATION_DIR: Path = CODE_DIR / "evaluation"

# Default Gemini Flash model (configurable via GEMINI_MODEL env var)
DEFAULT_GEMINI_PROVIDER: str = "google_gemini"
DEFAULT_GEMINI_FLASH_MODEL: str = "gemini-4-hydrogen"
DEFAULT_GEMINI_API_BASE_URL: str = "https://generativelanguage.googleapis.com/v1beta"


def _load_dotenv_into_map(dotenv_path: Path) -> Dict[str, str]:
    """Parse KEY=VALUE pairs from an optional .env file without mutating os.environ."""
    values: Dict[str, str] = {}
    if not dotenv_path.is_file():
        return values
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            values[key] = val
    return values


@dataclass(frozen=True)
class LLMConfig:
    """Google Gemini API configuration (env-driven, zero hardcoded keys)."""

    provider: str = DEFAULT_GEMINI_PROVIDER
    model: str = DEFAULT_GEMINI_FLASH_MODEL
    api_base_url: str = DEFAULT_GEMINI_API_BASE_URL
    api_key_env_var: str = "GEMINI_API_KEY"
    timeout_seconds: int = 60
    max_retries: int = 3
    concurrency: int = 4
    # Configurable per-1M-token USD pricing overrides for usage_report.md
    input_cost_per_1m_usd: float = 0.0
    output_cost_per_1m_usd: float = 0.0

    def get_api_key(self) -> str | None:
        """Return API key from environment or optional local .env file (never logged)."""
        env_val = os.environ.get(self.api_key_env_var)
        if env_val:
            return env_val
        for candidate in (REPO_ROOT / ".env", CODE_DIR / ".env"):
            dotenv_vals = _load_dotenv_into_map(candidate)
            if dotenv_vals.get(self.api_key_env_var):
                return dotenv_vals[self.api_key_env_var]
        return None


@dataclass(frozen=True)
class AppConfig:
    """Top-level configuration bundle for paths, database access, and Gemini settings."""

    repo_root: Path = REPO_ROOT
    dataset_dir: Path = DATASET_DIR
    traces_dir: Path = TRACES_DIR
    cache_dir: Path = CACHE_DIR
    evaluation_dir: Path = EVALUATION_DIR
    sqlite_paths: Dict[str, Path] = field(default_factory=lambda: dict(SQLITE_DB_PATHS))
    csv_paths: Dict[str, Path] = field(default_factory=lambda: dict(CSV_PATHS))
    llm: LLMConfig = field(default_factory=LLMConfig)

    @classmethod
    def from_env(cls) -> "AppConfig":
        """Construct AppConfig using environment variables with optional .env fallback.

        Precedence (highest to lowest): os.environ > REPO_ROOT/.env > CODE_DIR/.env > defaults.
        """
        dotenv_vals: Dict[str, str] = {}
        for candidate in (CODE_DIR / ".env", REPO_ROOT / ".env"):
            dotenv_vals.update(_load_dotenv_into_map(candidate))

        def env_str(name: str, default: str) -> str:
            return os.environ.get(name) or dotenv_vals.get(name) or default

        def env_int(name: str, default: int) -> int:
            raw = os.environ.get(name) or dotenv_vals.get(name)
            return int(raw) if raw is not None and raw.strip() != "" else default

        def env_float(name: str, default: float) -> float:
            raw = os.environ.get(name) or dotenv_vals.get(name)
            return float(raw) if raw is not None and raw.strip() != "" else default

        llm_cfg = LLMConfig(
            provider=env_str("LLM_PROVIDER", DEFAULT_GEMINI_PROVIDER),
            model=env_str("GEMINI_MODEL", DEFAULT_GEMINI_FLASH_MODEL),
            api_base_url=env_str("GEMINI_API_BASE_URL", DEFAULT_GEMINI_API_BASE_URL),
            api_key_env_var="GEMINI_API_KEY",
            timeout_seconds=env_int("GEMINI_TIMEOUT_SECONDS", 60),
            max_retries=env_int("GEMINI_MAX_RETRIES", 3),
            concurrency=env_int("AGENT_CONCURRENCY", 4),
            input_cost_per_1m_usd=env_float("GEMINI_INPUT_COST_PER_1M_USD", 0.0),
            output_cost_per_1m_usd=env_float("GEMINI_OUTPUT_COST_PER_1M_USD", 0.0),
        )
        return cls(llm=llm_cfg)
