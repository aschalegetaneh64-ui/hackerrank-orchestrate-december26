"""Read-only SQLite access layer, CSV request loaders, and campaign brief loader.

All SQLite connections are opened strictly with `mode=ro` URI semantics and
`PRAGMA query_only = ON` so dataset files can never be modified or locked for write.
"""

from __future__ import annotations

import csv
import re
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from code.config import AppConfig, CAMPAIGN_BRIEFS_DIR, DATASET_DIR


@dataclass(frozen=True)
class MarketingRequest:
    """Typed representation of a row in marketing_requests.csv or sample_marketing_requests.csv."""

    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_usd: float
    objective: str
    success_event: str
    outcome_value_usd: Optional[float]
    incentive_cost_usd: Optional[float]
    secondary_metric: str
    secondary_operator: str
    secondary_limit_pct: float

    @classmethod
    def from_csv_row(cls, row: Dict[str, str]) -> "MarketingRequest":
        def opt_float(val: Optional[str]) -> Optional[float]:
            if val is None or val.strip() == "":
                return None
            return float(val)

        return cls(
            case_id=row["case_id"].strip(),
            campaign_id=row["campaign_id"].strip(),
            question=row["question"],
            as_of=row["as_of"].strip(),
            decision_deadline=row["decision_deadline"].strip(),
            budget_usd=float(row["budget_usd"]),
            objective=row["objective"].strip(),
            success_event=row["success_event"].strip(),
            outcome_value_usd=opt_float(row.get("outcome_value_usd")),
            incentive_cost_usd=opt_float(row.get("incentive_cost_usd")),
            secondary_metric=row["secondary_metric"].strip(),
            secondary_operator=row["secondary_operator"].strip(),
            secondary_limit_pct=float(row["secondary_limit_pct"]),
        )


def parse_media_paths(raw_media_path: Optional[str]) -> List[str]:
    """Parse single or newline-delimited carousel media_path values into normalized relative paths."""
    if not raw_media_path:
        return []
    paths: List[str] = []
    for part in raw_media_path.splitlines():
        cleaned = part.strip()
        if cleaned:
            paths.append(cleaned)
    return paths


def resolve_media_files(raw_media_path: Optional[str], dataset_dir: Path = DATASET_DIR) -> List[Dict[str, Any]]:
    """Return relative paths, resolved filesystem paths, and existence flags for an ad's media."""
    results: List[Dict[str, Any]] = []
    for rel in parse_media_paths(raw_media_path):
        full = dataset_dir / rel
        results.append(
            {
                "relative_path": rel,
                "absolute_path": str(full),
                "exists": full.is_file(),
                "media_type": "video" if full.suffix.lower() == ".mp4" else "image",
            }
        )
    return results


def load_requests_csv(csv_path: Path) -> List[MarketingRequest]:
    """Load marketing requests from a CSV file in row order."""
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return [MarketingRequest.from_csv_row(row) for row in reader]


def load_campaign_briefs_index(briefs_dir: Path = CAMPAIGN_BRIEFS_DIR) -> Dict[str, Dict[str, str]]:
    """Index all campaign markdown briefs by their declared `campaign_id`."""
    index: Dict[str, Dict[str, str]] = {}
    id_pattern = re.compile(r"\*\*Campaign ID\*\*\s*`([^`]+)`")
    for md_path in sorted(briefs_dir.glob("*.md")):
        content = md_path.read_text(encoding="utf-8")
        match = id_pattern.search(content)
        if not match:
            raise ValueError(f"Campaign brief missing Campaign ID declaration: {md_path}")
        campaign_id = match.group(1).strip()
        title = content.splitlines()[0].lstrip("# ").strip() if content else md_path.stem
        index[campaign_id] = {
            "campaign_id": campaign_id,
            "filename": md_path.name,
            "path": str(md_path),
            "title": title,
            "content": content,
        }
    return index


class ReadOnlyDatabasePool:
    """Thread-safe manager for strictly read-only SQLite connections across all 8 challenge DBs.

    Uses thread-local connections so concurrent worker threads never share a single
    `sqlite3.Connection` object, while tracking opened connections under a lock so
    `close()` can cleanly release every connection.
    """

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self._config = config or AppConfig.from_env()
        self._local = threading.local()
        self._lock = threading.Lock()
        self._all_connections: List[sqlite3.Connection] = []
        self._briefs_index: Optional[Dict[str, Dict[str, str]]] = None

    def _thread_connections(self) -> Dict[str, sqlite3.Connection]:
        conns = getattr(self._local, "connections", None)
        if conns is None:
            conns = {}
            self._local.connections = conns
        return conns

    def get_connection(self, db_name: str) -> sqlite3.Connection:
        """Open (or return thread-local cached) strictly read-only SQLite connection."""
        if db_name not in self._config.sqlite_paths:
            raise KeyError(f"Unknown database '{db_name}'. Valid keys: {sorted(self._config.sqlite_paths)}")
        conns = self._thread_connections()
        if db_name not in conns:
            db_path = self._config.sqlite_paths[db_name]
            if not db_path.is_file():
                raise FileNotFoundError(f"SQLite database not found: {db_path}")
            uri = f"file:{db_path.as_posix()}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, check_same_thread=True)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA query_only = ON;")
            conns[db_name] = conn
            with self._lock:
                self._all_connections.append(conn)
        return conns[db_name]

    def query_all(self, db_name: str, sql: str, params: Sequence[Any] = ()) -> List[Dict[str, Any]]:
        """Execute a parameterized SELECT query and return rows as plain dicts."""
        conn = self.get_connection(db_name)
        cursor = conn.execute(sql, tuple(params))
        return [dict(row) for row in cursor.fetchall()]

    def query_by_ids(
        self,
        db_name: str,
        table: str,
        id_column: str,
        ids: Iterable[str],
        order_by: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Fetch rows matching an iterable of IDs using safe parameterized placeholders."""
        id_list = sorted({str(i) for i in ids if i is not None})
        if not id_list:
            return []
        placeholders = ",".join("?" for _ in id_list)
        sql = f'SELECT * FROM "{table}" WHERE "{id_column}" IN ({placeholders})'
        if order_by:
            sql += f" ORDER BY {order_by}"
        return self.query_all(db_name, sql, id_list)

    def get_campaign_brief(self, campaign_id: str) -> Dict[str, str]:
        """Return the parsed brief metadata and markdown body for a campaign_id."""
        with self._lock:
            if self._briefs_index is None:
                self._briefs_index = load_campaign_briefs_index(self._config.dataset_dir / "campaign_briefs")
            index = self._briefs_index
        if campaign_id not in index:
            raise KeyError(f"Campaign brief not found for campaign_id={campaign_id}")
        return dict(index[campaign_id])

    def close(self) -> None:
        """Close all thread-local connections opened in the calling thread and release registry."""
        conns = self._thread_connections()
        with self._lock:
            for conn in list(conns.values()):
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
                if conn in self._all_connections:
                    self._all_connections.remove(conn)
            conns.clear()

    def close_thread_connections(self) -> None:
        """Explicitly close connections owned by the current worker thread."""
        self.close()

    def __enter__(self) -> "ReadOnlyDatabasePool":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
