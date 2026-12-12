from __future__ import annotations

from dataclasses import dataclass

from .search_query import QueryTerms, fts_query, like_patterns


@dataclass(frozen=True, slots=True)
class WorkspaceFilters:
    project: str | None
    type_: str | None
    project_status: str | None


_SELECT_RECORDS = """
    SELECT r.project_id, r.slug, r.record_id, r.type, r.title, r.path, r.created_at,
           r.content, r.topics, r.status, r.superseded_by, r.fixes, r.implements, r.related
    FROM records r
    JOIN projects p ON p.project_id = r.project_id
"""


def workspace_like_query(terms: QueryTerms) -> tuple[str, list[str]]:
    patterns = like_patterns(terms)
    if not patterns:
        return _SELECT_RECORDS + " WHERE 0", []
    # Long prompts (especially CJK n-grams) can exceed SQLite's expression
    # depth or variable limit. Let the scorer check all terms on filtered rows.
    if len(patterns) > 100:
        return _SELECT_RECORDS + " WHERE 1", []
    fields = ("title", "content", "record_id", "topics", "fixes", "implements", "related")
    clauses = " OR ".join(f"r.{field} LIKE ?" for field in fields)
    where = " OR ".join(f"({clauses})" for _ in patterns)
    # All OR branches must be scoped by the AND filters appended below.
    return _SELECT_RECORDS + f" WHERE ({where})", [pattern for pattern in patterns for _ in fields]


def workspace_fts_query(terms: QueryTerms) -> tuple[str, list[str]]:
    return (
        _SELECT_RECORDS + """
            JOIN records_fts f ON f.rowid = r.rowid AND f.record_id = r.record_id AND f.slug = r.slug
            WHERE records_fts MATCH ?
        """,
        [fts_query(terms)],
    )


def workspace_guidance_query(project_ids: list[str]) -> tuple[str, list[str]]:
    placeholders = ", ".join("?" for _ in project_ids)
    return (
        _SELECT_RECORDS + f" WHERE r.project_id IN ({placeholders}) ORDER BY r.project_id, r.created_at DESC",
        project_ids,
    )


def apply_workspace_filters(
    sql: str,
    params: list[str],
    filters: WorkspaceFilters,
) -> tuple[str, list[str]]:
    if filters.project:
        sql += " AND r.slug = ?"
        params.append(filters.project)
    if filters.type_:
        sql += " AND r.type = ?"
        params.append(filters.type_)
    if filters.project_status:
        sql += " AND p.status = ?"
        params.append(filters.project_status)
    sql += " ORDER BY r.slug, r.created_at DESC"
    return sql, params
