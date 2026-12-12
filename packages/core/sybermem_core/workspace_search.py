from __future__ import annotations

from collections.abc import Iterable
from contextlib import closing
from itertools import groupby
from pathlib import Path
from typing import TypeAlias
import sqlite3

from .index import current_head, index_db_path
from .registry import load_registry
from .retrieval import apply_successor_guidance, derive_continuity_metadata
from .search_query import QueryTerms, score_row, query_terms
from .workspace_query import (
    WorkspaceFilters,
    apply_workspace_filters,
    workspace_fts_query,
    workspace_guidance_query,
    workspace_like_query,
)


SearchValue: TypeAlias = str | float
SearchRow: TypeAlias = dict[str, SearchValue]
WorkspaceRecord: TypeAlias = tuple[SearchValue | None, ...]
_PROJECT_BATCH_SIZE = 500  # Stay below SQLite's 999-parameter limit on older builds.
WORKSPACE_REBUILD_MESSAGE = "workspace index schema is stale or incompatible; run `sybermem index build`"
REQUIRED_WORKSPACE_RECORD_COLUMNS = frozenset(
    {"project_id", "slug", "record_id", "type", "title", "content", "topics", "path", "created_at", "status", "superseded_by", "fixes", "implements", "related"}
)
REQUIRED_WORKSPACE_PROJECT_COLUMNS = frozenset({"project_id", "slug", "status"})


class WorkspaceIndexIncompatibleError(RuntimeError):
    def __init__(self) -> None:
        super().__init__(WORKSPACE_REBUILD_MESSAGE)


def search_workspace(query: str, *, project: str | None = None, type_: str | None = None, project_status: str | None = None) -> list[SearchRow]:
    db = index_db_path()
    if not db.is_file():
        raise FileNotFoundError("workspace index not built; run `sybermem index build`")
    results: list[SearchRow] = []
    with closing(sqlite3.connect(db)) as conn:
        _ensure_workspace_schema(conn)
        terms = query_terms(query)
        if not terms.all:
            return []
        filters = WorkspaceFilters(project=project, type_=type_, project_status=project_status)
        for record in _workspace_candidates(conn, terms, filters):
            row = _workspace_row(record)
            overlap = score_row(_score_input(row), terms)
            if overlap is None:
                continue
            row["score"] = overlap.score
            row["matched_fields"] = str(overlap.matched_fields)
            enriched = _with_retrieval_metadata(row, match_reason=overlap.match)
            enriched["match"] = overlap.match
            results.append(enriched)
        _apply_workspace_guidance(conn, results)
    results.sort(key=_relevance_sort_key)
    return results


def _workspace_candidates(
    conn: sqlite3.Connection, terms: QueryTerms, filters: WorkspaceFilters
) -> Iterable[WorkspaceRecord]:
    # SQLite's default FTS tokenizer keeps contiguous Chinese text together.
    # Substring candidates let the scorer see embedded terms and mixed prompts.
    if not terms.cjk:
        sql, params = apply_workspace_filters(*workspace_fts_query(terms), filters)
        try:
            return conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError:
            # Missing or incompatible FTS table. Fall back to canonical records.
            pass
    sql, params = apply_workspace_filters(*workspace_like_query(terms), filters)
    return conn.execute(sql, params)


def _apply_workspace_guidance(conn: sqlite3.Connection, results: list[SearchRow]) -> None:
    # Legacy IDs recur across projects. Keep each project's graph separate
    # and only read the graphs of projects that actually produced a hit.
    hits: dict[str, list[SearchRow]] = {}
    for row in results:
        hits.setdefault(_text(row, "project_id"), []).append(row)
    project_ids = list(hits)
    for start in range(0, len(project_ids), _PROJECT_BATCH_SIZE):
        sql, params = workspace_guidance_query(project_ids[start:start + _PROJECT_BATCH_SIZE])
        for project_id, records in groupby(conn.execute(sql, params), key=lambda record: record[0]):
            apply_successor_guidance(hits[project_id], [_workspace_row(record) for record in records])


_MATCH_SPECIFICITY: dict[str, int] = {"record-id": 0, "relation": 1, "topic": 2, "keyword": 3}


def _relevance_sort_key(row: SearchRow) -> tuple[float, int, str]:
    """Rank workspace results by relevance: raw score, then match specificity, then recency.

    Mirrors project explicit search so cross-project results are relevance-ordered
    instead of returned in SQL row order (slug, created_at DESC).
    """
    score_rank = -float(row.get("score", 0.0) or 0.0)
    specificity_rank = _MATCH_SPECIFICITY.get(_text(row, "match"), 4)
    created_rank = _text(row, "created_at")
    return (score_rank, specificity_rank, _negated_date(created_rank))


def _negated_date(created_at: str) -> str:
    """Invert a YYYY-MM-DD string for descending sort as the final tiebreak."""
    digits = created_at.replace("-", "")
    if not digits.isdigit():
        return "\uffff"  # undated records sort last
    complement = 10 ** len(digits) - 1 - int(digits)
    return str(complement).zfill(len(digits))


def _with_retrieval_metadata(row: SearchRow, *, match_reason: str) -> SearchRow:
    enriched = dict(row)
    metadata = derive_continuity_metadata(row, match_reason=match_reason)
    enriched["source_kind"] = metadata["source_kind"]
    enriched["authority"] = metadata["authority"]
    enriched["lifecycle"] = metadata["lifecycle"]
    enriched["freshness"] = metadata["freshness"]
    enriched["match_reason"] = metadata["match_reason"]
    enriched["related_digest"] = metadata["related_digest"]
    enriched["conflict_note"] = metadata["conflict_note"]
    enriched["summary"] = metadata["summary"]
    return enriched


def _ensure_workspace_schema(conn: sqlite3.Connection) -> None:
    record_cols = {row[1] for row in conn.execute("PRAGMA table_info(records)").fetchall()}
    project_cols = {row[1] for row in conn.execute("PRAGMA table_info(projects)").fetchall()}
    if not REQUIRED_WORKSPACE_RECORD_COLUMNS.issubset(record_cols) or not REQUIRED_WORKSPACE_PROJECT_COLUMNS.issubset(project_cols):
        raise WorkspaceIndexIncompatibleError


def _workspace_row(record: WorkspaceRecord) -> SearchRow:
    return {
        "project_id": record[0] or "",
        "slug": record[1] or "",
        "record_id": record[2] or "",
        "type": record[3] or "",
        "title": record[4] or "",
        "path": record[5] or "",
        "created_at": record[6] or "",
        "content": record[7] or "",
        "topics": record[8] or "",
        "status": record[9] or "",
        "superseded_by": record[10] or "",
        "fixes": record[11] or "",
        "implements": record[12] or "",
        "related": record[13] or "",
    }


def _text(row: SearchRow, key: str) -> str:
    value = row.get(key, "")
    return value if isinstance(value, str) else str(value)


def _score_input(row: SearchRow) -> dict[str, str]:
    return {key: _text(row, key) for key in ("record_id", "title", "content", "topics", "fixes", "implements", "related")}


def workspace_index_staleness() -> list[dict]:  # noqa: DICT_OK
    """Return registered projects whose indexed HEAD differs from their current HEAD.

    Read-only and fail-open: projects without a resolvable path or current HEAD
    are skipped. Only entries that are genuinely stale (indexed commit present,
    current commit present, and the two differ) are returned. This lets callers
    warn that workspace search may be serving results from an out-of-date index
    without mutating anything or auto-rebuilding.
    """
    stale: list[dict] = []
    for entry in load_registry():
        path_str = entry.get("path", "")
        if not path_str:
            continue
        indexed = entry.get("last_seen_commit", "") or ""
        try:
            root = Path(path_str)
        except Exception:
            continue
        if not root.is_dir():
            continue
        current = current_head(root)
        if not current or not indexed:
            continue
        if indexed != current:
            stale.append({
                "slug": entry.get("slug", root.name),
                "project_id": entry.get("project_id", ""),
                "indexed_commit": indexed,
                "current_commit": current,
                "stale": True,
            })
    return stale
