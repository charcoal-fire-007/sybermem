from __future__ import annotations

import re
from typing import AbstractSet, Mapping, MutableMapping, Sequence, TypeAlias, TypedDict

from .records import RECORD_ID_SUFFIX


RetrievalValue: TypeAlias = str | float
RetrievalRow: TypeAlias = Mapping[str, RetrievalValue]


AUTO_TRAIL_MARKERS = (
    'Auto-record workspace file changes on stop',
    'Auto-recorded workspace file changes at session stop',
    'Auto-generated from workspace changes detected at session stop.',
)


class ContinuityMetadata(TypedDict):
    source_kind: str
    authority: str
    lifecycle: str
    freshness: str
    match_reason: str
    related_digest: str
    conflict_note: str
    summary: str


RECORD_ID_RE = re.compile(rf"(?:change|decision|requirement|bug|norm|digest)-{RECORD_ID_SUFFIX}")


def is_auto_trail(title: str, content: str) -> bool:
    text = f'{title}\n{content}'
    return any(marker in text for marker in AUTO_TRAIL_MARKERS)


# E4: source-aware trust may be *declared* in record frontmatter and only *inferred*
# from paths/markers/status as a legacy fallback. A declaration wins over inference,
# but only when it is a recognized value — an unknown/typo'd field is ignored so a
# malformed record cannot corrupt trust classification (parse, don't trust blindly).
VALID_SOURCE_KINDS: frozenset[str] = frozenset({'digest', 'auto-trail', 'manual'})
VALID_AUTHORITIES: frozenset[str] = frozenset({'summarized', 'evidence', 'authoritative'})
VALID_LIFECYCLES: frozenset[str] = frozenset({'active', 'resolved', 'superseded', 'archived', 'conflicted'})


def _declared(value: str, allowed: frozenset[str]) -> str:
    normalized = (value or '').strip().lower()
    return normalized if normalized in allowed else ''


def classify_source_kind(path: str, title: str = '', content: str = '', declared: str = '') -> str:
    explicit = _declared(declared, VALID_SOURCE_KINDS)
    if explicit:
        return explicit
    normalized = path.replace('\\', '/')
    if '/digests/' in normalized or '/theme-digests/' in normalized:
        return 'digest'
    if is_auto_trail(title, content):
        return 'auto-trail'
    return 'manual'


def classify_authority(source_kind: str, title: str, content: str, declared: str = '') -> str:
    explicit = _declared(declared, VALID_AUTHORITIES)
    if explicit:
        return explicit
    if source_kind == 'digest':
        return 'summarized'
    if source_kind == 'auto-trail' or is_auto_trail(title, content):
        return 'evidence'
    return 'authoritative'


# Terminal (no-longer-open) record statuses. Bugs use `fixed`/`resolved`,
# requirements/decisions use `completed`/`done`/`closed` — all mean "not open".
# Single source so status open-detection and lifecycle classification agree.
TERMINAL_STATUSES: frozenset[str] = frozenset({'resolved', 'fixed', 'completed', 'done', 'closed'})


def is_open_status(status: str) -> bool:
    return (status or '').strip().lower() not in TERMINAL_STATUSES


def classify_lifecycle(status: str, superseded_by: str, archived: bool, declared: str = '') -> str:
    explicit = _declared(declared, VALID_LIFECYCLES)
    if explicit:
        return explicit
    normalized = (status or '').strip().lower()
    if superseded_by:
        return 'superseded'
    if archived:
        return 'archived'
    if normalized in TERMINAL_STATUSES:
        return 'resolved'
    return 'active'


def classify_freshness(lifecycle: str) -> str:
    if lifecycle == 'active':
        return 'current'
    if lifecycle == 'conflicted':
        return 'conflicted'
    if lifecycle in {'resolved', 'superseded', 'archived'}:
        return 'historical'
    return 'stale'


def derive_continuity_metadata(
    row: Mapping[str, RetrievalValue],
    *,
    match_reason: str = '',
    related_digest: str = '',
    conflict_note: str = '',
    archived: bool = False,
) -> ContinuityMetadata:
    title = _row_text(row, 'title')
    content = _row_text(row, 'content')
    source_kind = classify_source_kind(_row_text(row, 'path'), title, content, declared=_row_text(row, 'source_kind'))
    authority = classify_authority(source_kind, title, content, declared=_row_text(row, 'authority'))
    is_archived = archived or '[archived]' in content
    lifecycle = classify_lifecycle(_row_text(row, 'status'), _row_text(row, 'superseded_by'), is_archived, declared=_row_text(row, 'lifecycle'))
    return {
        'source_kind': source_kind,
        'authority': authority,
        'lifecycle': lifecycle,
        'freshness': classify_freshness(lifecycle),
        'match_reason': match_reason,
        'related_digest': related_digest,
        'conflict_note': conflict_note,
        'summary': derive_summary(content, title),
    }


def apply_successor_guidance(
    rows: Sequence[MutableMapping[str, RetrievalValue]],
    all_rows: Sequence[RetrievalRow],
    *,
    archived_ids: AbstractSet[str] = frozenset(),
) -> None:
    if not rows:
        return
    index = _SuccessorIndex(all_rows, archived_ids)
    for row in rows:
        successor_id = index.successor_id(row)
        if successor_id:
            row['successor_record'] = successor_id
            row['successor_title'] = _row_text(index.by_id[successor_id], 'title')
            row['current_record'] = successor_id
            row['current_guidance'] = f'Prefer successor {successor_id} for current guidance.'
            continue
        fixed_id = _first_record_id(_row_text(row, 'fixes'))
        if fixed_id and _is_current_target(row):
            row['current_record'] = _row_text(row, 'record_id')
            row['current_guidance'] = f'This record resolves {fixed_id}.'


def compact_abstention_row(query: str, candidates: Sequence[Mapping[str, RetrievalValue]]) -> dict[str, RetrievalValue]:
    if all(_row_text(row, 'authority') == 'evidence' for row in candidates):
        reason = 'only auto-trail evidence matches were found'
    elif all(_row_text(row, 'freshness') not in {'current', 'conflicted'} for row in candidates):
        reason = 'only historical or stale matches were found'
    else:
        reason = 'matches did not cross compact recall reliability threshold'
    return {'result': 'no_reliable_recall', 'reason': reason, 'query': query}


def _derive_superseded_by_from_supersedes(
    all_rows: Sequence[Mapping[str, RetrievalValue]],
    by_id: Mapping[str, Mapping[str, RetrievalValue]],
) -> None:
    """Derive the inverse edge so `supersedes` and `superseded_by` are interchangeable.

    A record A declaring `supersedes: B` means B is `superseded_by: A`. The successor /
    lifecycle machinery is built on `superseded_by`, and the decision template offers the
    forward `supersedes` field, so without this a decision authored with `supersedes` would
    silently break "what led to this / what is the current truth" traversal. We back-fill
    the inverse in memory only (never written to Markdown), and never overwrite a `superseded_by`
    the target already declares.
    """
    for row in all_rows:
        source_id = _row_text(row, 'record_id')
        for target_id in _record_ids(_row_text(row, 'supersedes')):
            if not target_id or target_id == source_id:
                continue
            target = by_id.get(target_id)
            if target is None or _row_text(target, 'superseded_by'):
                continue
            if isinstance(target, MutableMapping):
                target['superseded_by'] = source_id


class _SuccessorIndex:
    """Index reverse fix links once per project, even for a query matching every row."""

    def __init__(self, rows: Sequence[RetrievalRow], archived_ids: AbstractSet[str]) -> None:
        self.by_id = {_row_text(row, 'record_id'): row for row in rows if _row_text(row, 'record_id')}
        _derive_superseded_by_from_supersedes(rows, self.by_id)
        self.fixes: dict[str, list[RetrievalRow]] = {}
        for row in self.by_id.values():
            for target in _record_ids(_row_text(row, 'fixes')):
                self.fixes.setdefault(target, []).append(row)
        self.archived_ids = archived_ids
        self.current: dict[str, bool] = {}

    def _is_current(self, row: RetrievalRow) -> bool:
        # Search supplies raw rows. Only linked targets need trust/lifecycle checks.
        record_id = _row_text(row, 'record_id')
        if record_id not in self.current:
            metadata = row if 'freshness' in row else derive_continuity_metadata(
                row, archived=record_id in self.archived_ids
            )
            self.current[record_id] = _is_current_target(metadata)
        return self.current[record_id]

    def successor_id(self, row: RetrievalRow) -> str:
        record_id = _row_text(row, 'record_id')
        # Only the canonical row carries the inverse derived from supersedes.
        canonical = self.by_id.get(record_id, row)
        direct = _first_record_id(_row_text(canonical, 'superseded_by') or _row_text(row, 'superseded_by'))
        if direct:
            return self._resolve_current_id(direct, {record_id})
        return self._fix_successor_id(record_id, {record_id})

    def _resolve_current_id(self, record_id: str, visited: set[str]) -> str:
        if not record_id or record_id in visited:
            return ''
        row = self.by_id.get(record_id)
        if row is None:
            return ''
        if self._is_current(row):
            return record_id
        next_visited = {*visited, record_id}
        direct = _first_record_id(_row_text(row, 'superseded_by'))
        if direct:
            return self._resolve_current_id(direct, next_visited)
        return self._fix_successor_id(record_id, next_visited)

    def _fix_successor_id(self, record_id: str, visited: set[str]) -> str:
        candidates = self.fixes.get(record_id)
        if not candidates:
            return ''
        current = [row for row in candidates if self._is_current(row)]
        if current:
            newest = max(current, key=lambda candidate: _row_text(candidate, 'created_at'))
            return _row_text(newest, 'record_id')
        for row in sorted(candidates, key=lambda candidate: _row_text(candidate, 'created_at'), reverse=True):
            resolved = self._resolve_current_id(_row_text(row, 'record_id'), visited)
            if resolved:
                return resolved
        return ''


def _is_current_target(row: Mapping[str, RetrievalValue]) -> bool:
    return _row_text(row, 'authority') != 'evidence' and _row_text(row, 'lifecycle') == 'active' and _row_text(row, 'freshness') == 'current'


def _record_ids(value: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(RECORD_ID_RE.findall(value)))


def _first_record_id(value: str) -> str:
    ids = _record_ids(value)
    return ids[0] if ids else ''


def _row_text(row: Mapping[str, RetrievalValue], key: str) -> str:
    value = row.get(key, '')
    return value if isinstance(value, str) else str(value)


def derive_summary(content: str, title: str) -> str:
    in_frontmatter = False
    in_summary = False
    for line in content.splitlines():
        stripped = line.strip()
        if stripped == '---':
            in_frontmatter = not in_frontmatter
            continue
        if in_frontmatter:
            continue
        if stripped.startswith('## '):
            in_summary = stripped.lower() in {'## summary', '## change content', '## core conclusions'}
            continue
        if stripped.startswith('#'):
            continue
        if in_summary and stripped:
            return _clean_summary(stripped)
    for line in content.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith(('#', '---')) and ':' not in stripped[:24]:
            return _clean_summary(stripped)
    return _clean_summary(title)


def _clean_summary(value: str) -> str:
    cleaned = re.sub(r'^[\-*\d.\s]+', '', value).strip()
    cleaned = re.sub(r'\s+', ' ', cleaned)
    return cleaned[:180]
