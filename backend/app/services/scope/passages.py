"""Passage post-processing after ranked retrieval.

Ported from the Manthan platform's RAVEN node (backend/app/agents/raven_node.py, 12 Nov 2026).
Passages here are plain dicts with at least:
    document_id, document_name, chunk_text, store_type, page_number
All database reads stay inside the document ids they are given; callers pass ids that are
already inside the API key's scope.

- full_document_passages(): a short named document read whole, in page order.
- repair_table_passages(): table JSON cut off by chunking is replaced with the complete table.
- companion_tables(): tables the found passages refer to but the search did not return.
- insert_after_callers(): puts each added table right after the passage that asked for it.
"""
from __future__ import annotations

import json
import logging
import re

from app.config import settings
from app.db.connection import get_db

logger = logging.getLogger(__name__)

FULL_DOC_MAX_DOCS = settings.RETRIEVE_FULL_DOC_MAX_DOCS
FULL_DOC_MAX_CHARS = settings.RETRIEVE_FULL_DOC_MAX_CHARS
COMPANION_MAX_TABLES = settings.RETRIEVE_COMPANION_MAX_TABLES
COMPANION_MAX_CHARS = settings.RETRIEVE_COMPANION_MAX_CHARS

_SECTION_RE = re.compile(r"^\s*Context:\s*([^\n]+)")
_TITLE_IN_JSON = re.compile(r'"title"\s*:\s*"([^"]+)"')


# ── table text ─────────────────────────────────────────────────────────────

def table_passage(structured, table_title) -> str:
    """A table as JSON with the real section heading as its title."""
    if isinstance(structured, str):
        try:
            structured = json.loads(structured)
        except Exception:
            return (f"{table_title}\n" if table_title else "") + structured
    # Some tables are stored wrapped: {"detected_store": …, "structured_content": {title, headers, rows}}.
    if isinstance(structured, dict) and isinstance(structured.get("structured_content"), dict) \
            and "rows" not in structured:
        structured = structured["structured_content"]
    if isinstance(structured, dict):
        if table_title and structured.get("title") and structured.get("title") != table_title:
            structured = {**structured, "summary_title": structured.get("title"), "title": table_title}
        elif table_title and not structured.get("title"):
            structured = {**structured, "title": table_title}
        return json.dumps(structured, ensure_ascii=False)
    return ""


def unwrap_table_text(text):
    """Engine table passages can carry the stored wrapper too — unwrap them the same way."""
    s = (text or "").strip() if isinstance(text, str) else text
    if not isinstance(s, str) or '"structured_content"' not in s[:200]:
        return text
    head, _, rest = s.partition("{")
    try:
        obj = json.loads("{" + rest)
    except Exception:
        return text
    return table_passage(obj, head.strip() or None)


def _parses(text: str) -> bool:
    s = (text or "").strip()
    if "\n{" in s[:300] and not s.startswith("{"):
        s = s[s.index("\n{") + 1:]
    if not s.startswith("{"):
        return True
    try:
        json.loads(s)
        return True
    except Exception:
        return False


def _base_title(title: str) -> str:
    return re.split(r"\s+[-–—]\s+", (title or "").strip().lower())[0].strip()


# ── whole document ─────────────────────────────────────────────────────────

def full_document_passages(doc_ids: list) -> list | None:
    """Every text passage, clause, research chunk and table of the documents, by page.
    None when there are too many documents, the text is too long, or on error."""
    if not doc_ids or len(doc_ids) > FULL_DOC_MAX_DOCS:
        return None
    try:
        with get_db() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT d.id::text, d.original_filename, v.page_number, coalesce(v.chunk_index, 0), 0,
                           v.chunk_text, NULL, NULL
                    FROM vector_store v JOIN document_registry d ON d.id = v.document_id
                    WHERE d.id = ANY(CAST(%s AS uuid[])) AND d.is_active AND d.status = 'completed'
                    UNION ALL
                    SELECT d.id::text, d.original_filename, t.page_number, coalesce(t.table_index, 0), 1, NULL,
                           coalesce(t.json_data::text, t.structured_content::text), t.table_title
                    FROM table_store t JOIN document_registry d ON d.id = t.document_id
                    WHERE d.id = ANY(CAST(%s AS uuid[])) AND d.is_active AND d.status = 'completed'
                      AND coalesce(t.is_active, true)
                    UNION ALL
                    SELECT d.id::text, d.original_filename, c.page_number, coalesce(c.clause_index, 0), 2,
                           concat_ws(E'\\n', nullif(concat_ws(' ', c.clause_number, c.clause_title), ''), c.clause_text),
                           NULL, NULL
                    FROM clause_store c JOIN document_registry d ON d.id = c.document_id
                    WHERE d.id = ANY(CAST(%s AS uuid[])) AND d.is_active AND d.status = 'completed'
                      AND coalesce(c.is_active, true)
                    UNION ALL
                    SELECT d.id::text, d.original_filename, s.page_number, coalesce(s.chunk_index, 0), 3,
                           s.chunk_text, NULL, NULL
                    FROM document_store s JOIN document_registry d ON d.id = s.document_id
                    WHERE d.id = ANY(CAST(%s AS uuid[])) AND d.is_active AND d.status = 'completed'
                      AND coalesce(s.is_active, true)""", (list(doc_ids),) * 4)
                rows = cur.fetchall()
    except Exception as e:
        logger.warning("full-document read failed (%s) — ranked retrieval instead", e)
        return None
    rows.sort(key=lambda r: (r[1] or "", r[2] if r[2] is not None else 10_000, r[4], r[3]))
    out, total = [], 0
    for did, name, page, _idx, kind, text, structured, title in rows:
        body = table_passage(structured, title) if kind == 1 else (text or "")
        if not body.strip():
            continue
        total += len(body)
        if total > FULL_DOC_MAX_CHARS:
            return None
        out.append({"document_id": did, "document_name": name, "page_number": page, "chunk_text": body,
                    "score": None, "section_title": title if kind == 1 else None,
                    "store_type": {1: "table", 2: "clause", 3: "research"}.get(kind, "vector")})
    return out or None


# ── repair cut-off tables ──────────────────────────────────────────────────

def repair_table_passages(passages: list) -> int:
    """Replace cut-off table JSON with the complete table of the same document and title.
    Changes passages in place; returns how many were replaced."""
    broken = []
    for i, p in enumerate(passages):
        txt = str(p.get("chunk_text") or "")
        if (txt.lstrip().startswith("{") or "\n{" in txt[:300]) and not _parses(txt):
            m = re.match(r"([^\n{]+)\n\{", txt) or _TITLE_IN_JSON.search(txt)
            if m and p.get("document_id"):
                broken.append((i, p["document_id"], m.group(1).strip().lower()))
    if not broken:
        return 0
    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT t.document_id::text, t.table_title, t.json_data::text
                FROM table_store t
                WHERE t.document_id = ANY(CAST(%s AS uuid[])) AND t.json_data IS NOT NULL
                  AND coalesce(t.is_active, true)""", (list({b[1] for b in broken}),))
            rows = cur.fetchall()
    by_key, titles = {}, {}
    for did, title, jd in rows:
        key = (did, (title or "").strip().lower())
        by_key.setdefault(key, jd)
        titles.setdefault(key, title)
    n = 0
    for i, did, low in broken:
        jd = by_key.get((did, low))
        if jd:
            passages[i]["chunk_text"] = table_passage(jd, titles.get((did, low)) or low)
            n += 1
    return n


# ── companion tables ───────────────────────────────────────────────────────

def companion_tables(passages: list) -> list:
    """Tables the found passages need that the search did not return, from the same documents only:
    the table of a section whose TEXT was found ('Context: Product detail - Q2 2026'), and other
    tables with the same name as a table that was found."""
    want: dict = {}
    for rank, p in enumerate(passages):
        did = p.get("document_id")
        if not did or p.get("store_type") == "graph":
            continue
        txt = str(p.get("chunk_text") or "")
        if p.get("store_type") == "table":
            m = re.match(r"([^\n{]+)\n\{", txt) or _TITLE_IN_JSON.search(txt)
            if m:
                want.setdefault((did, "base:" + _base_title(m.group(1))), rank)
            continue
        m = _SECTION_RE.match(txt)
        if m:
            want.setdefault((did, m.group(1).strip().lower()), rank)
    if not want:
        return []
    # Tables already returned, PER DOCUMENT (23 Nov 2026: one shared string let a same-titled table of
    # another report block this report's table — Q19 lost its "Variance against plan" figures).
    have: dict = {}
    for p in passages:
        if p.get("store_type") == "table" or str(p.get("chunk_text") or "").lstrip().startswith("{"):
            have[p.get("document_id")] = have.get(p.get("document_id"), "") + " " + \
                str(p.get("chunk_text") or "")[:300].lower()
    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT d.original_filename, t.page_number, t.table_title,
                       coalesce(t.json_data::text, t.structured_content::text), t.document_id::text
                FROM table_store t JOIN document_registry d ON d.id = t.document_id
                WHERE t.document_id = ANY(CAST(%s AS uuid[])) AND d.is_active AND d.status = 'completed'
                  AND coalesce(t.is_active, true)
                ORDER BY t.page_number NULLS LAST, t.table_index""", (list({k[0] for k in want}),))
            rows = cur.fetchall()
    picks = []
    for name, page, title, structured, did in rows:
        t = (title or "").strip().lower()
        if not t or t in have.get(did, ""):
            continue
        rank = want.get((did, t))
        if rank is None:
            rank = want.get((did, "base:" + _base_title(t)))
        if rank is None:
            continue
        picks.append((rank, page if page is not None else 10_000, did, name, page, title, structured))
    picks.sort(key=lambda x: (x[0], x[1]))
    out, total = [], 0
    for rank, _p, did, name, page, title, structured in picks:
        body = table_passage(structured, title)
        if not body or total + len(body) > COMPANION_MAX_CHARS:
            continue
        total += len(body)
        out.append({"document_id": did, "document_name": name, "page_number": page, "chunk_text": body,
                    "score": None, "store_type": "table", "section_title": title,
                    "added": "companion_table", "_after": rank})
        if len(out) >= COMPANION_MAX_TABLES:
            break
    return out


# ── figure tables ──────────────────────────────────────────────────────────

FIGURE_TABLES_MAX = settings.RETRIEVE_FIGURE_TABLES_MAX
_FIGURE_CUE = re.compile(
    r"\b(actual|plan|target|variance|prior[- ]period|prior[- ]year|kpi|indicator|ratio|book-to-bill|share|"
    r"percentage|percent|margin|revenue|bookings?|backlog|asp|selling price|on-time|inventory weeks|weeks of|"
    r"credit (?:limit|terms)|how many|what (?:was|were|is|are) the)\b", re.I)
_STOP = set("the and for with what which was were are its this that from into than over under each per "
            "report reported state stated show shows include including compare their there have has".split())


def _qwords(text: str) -> set:
    words = re.findall(r"[a-z][a-z0-9\-]{2,}", (text or "").lower())
    return {w for w in words if w not in _STOP and not re.fullmatch(r"(q[1-4]|fy\d+|h[12]|\d+)", w)}


def _table_words(title: str, structured) -> set:
    """Words of a table's title, column headers and first-column row labels."""
    words = _qwords(title or "")
    try:
        obj = json.loads(structured) if isinstance(structured, str) else structured
        if isinstance(obj, dict) and isinstance(obj.get("structured_content"), dict) and "rows" not in obj:
            obj = obj["structured_content"]
        if isinstance(obj, dict):
            for h in obj.get("headers") or []:
                words |= _qwords(str(h))
            for r in obj.get("rows") or []:
                if isinstance(r, list) and r:
                    words |= _qwords(str(r[0]))
    except Exception:
        pass
    return words


def figure_tables(prompt: str, passages: list) -> list:
    """23 Nov 2026 (fix 4): a figure question ("Q2 2025 gross margin actual, plan, variance") often gets
    the right report's TEXT but not the table holding the numbers. For the top documents of the hits,
    add the table whose title, headers and row labels share the most words with the question — when it
    is not returned yet. Same documents only."""
    if FIGURE_TABLES_MAX <= 0 or not _FIGURE_CUE.search(prompt or ""):
        return []
    q = _qwords(prompt)
    if len(q) < 2:
        return []
    top_docs, first_rank = [], {}
    for rank, p in enumerate(passages):
        did = p.get("document_id")
        if did and p.get("store_type") != "graph" and did not in first_rank:
            first_rank[did] = rank
            top_docs.append(did)
        if len(top_docs) >= 2:
            break
    if not top_docs:
        return []
    have = {(p.get("document_id"), (str(p.get("section_title") or "")).strip().lower()) for p in passages}
    have_text: dict = {}
    for p in passages:
        have_text[p.get("document_id")] = have_text.get(p.get("document_id"), "") + " " + \
            str(p.get("chunk_text") or "")[:300].lower()
    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT d.original_filename, t.page_number, t.table_title,
                       coalesce(t.json_data::text, t.structured_content::text), t.document_id::text
                FROM table_store t JOIN document_registry d ON d.id = t.document_id
                WHERE t.document_id = ANY(CAST(%s AS uuid[])) AND d.is_active AND d.status = 'completed'
                  AND coalesce(t.is_active, true)""", (top_docs,))
            rows = cur.fetchall()
    best: dict = {}
    for name, page, title, structured, did in rows:
        t = (title or "").strip().lower()
        if not structured or (did, t) in have or (t and t in have_text.get(did, "")):
            continue
        score = len(q & _table_words(title, structured))
        if score >= 2 and score > best.get(did, (0,))[0]:
            best[did] = (score, name, page, title, structured)
    out, total = [], 0
    for did in top_docs:
        if did not in best or len(out) >= FIGURE_TABLES_MAX:
            continue
        _s, name, page, title, structured = best[did]
        body = table_passage(structured, title)
        if not body or total + len(body) > COMPANION_MAX_CHARS:
            continue
        total += len(body)
        out.append({"document_id": did, "document_name": name, "page_number": page, "chunk_text": body,
                    "score": None, "store_type": "table", "section_title": title,
                    "added": "figure_table", "_after": first_rank[did]})
    return out


def insert_after_callers(passages: list, extra: list) -> list:
    """Each added table goes right after the passage that called for it."""
    out = list(passages)
    for e in sorted(extra, key=lambda x: x.get("_after", len(out)), reverse=True):
        pos = min(int(e.pop("_after", len(out))) + 1, len(out))
        out.insert(pos, e)
    return out


# ── exact ids (fix 5, 23 Nov 2026) ─────────────────────────────────────────
# Keyword and vector search treat "PRD-PC-7240" as ordinary words: in look-alike log chunks the passage
# holding the id often ranks below the cut, and the picker can choose another report of the same month
# that mentions the id only in passing. The id itself is the strongest signal the question gives.
EXACT_ID_MAX_DOCS = settings.RETRIEVE_EXACT_ID_MAX_DOCS
EXACT_ID_MAX_PASSAGES = settings.RETRIEVE_EXACT_ID_MAX_PASSAGES


def _id_like(ids: list) -> list:
    # ids are letters, digits and hyphens only (doc_scope._ID_RE): no LIKE wildcards to escape
    return ["%" + i + "%" for i in ids if re.fullmatch(r"[A-Za-z0-9-]+", i)]


def exact_id_documents(ids: list, allowed: list, periods: list) -> list:
    """Allowed documents whose name or passages hold one of the ids; with a period in the question,
    only documents tagged with it. [] when none, or when more than EXACT_ID_MAX_DOCS (the id is too
    common to point at a document)."""
    if not ids or not allowed or EXACT_ID_MAX_DOCS <= 0:
        return []
    pats = _id_like(ids)
    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT d.id::text, coalesce(d.doc_metadata -> 'periods', '[]'::jsonb), d.original_filename
                FROM document_registry d
                WHERE d.id = ANY(CAST(%s AS uuid[])) AND d.is_active AND d.status = 'completed'
                  AND (d.original_filename ILIKE ANY(%s)
                       OR EXISTS (SELECT 1 FROM vector_store v WHERE v.document_id = d.id
                                  AND v.chunk_text ILIKE ANY(%s))
                       OR EXISTS (SELECT 1 FROM table_chunk_store t WHERE t.document_id = d.id
                                  AND (t.serialized_text ILIKE ANY(%s) OR t.structured_content ILIKE ANY(%s))))""",
                (list(allowed), pats, pats, pats, pats))
            rows = cur.fetchall()
    if periods:
        from app.services.scope.doc_picker import _name_periods
        want = set(periods)
        rows = [r for r in rows if want & (set(r[1] or []) | _name_periods(r[2] or ""))]
    if len(rows) > EXACT_ID_MAX_DOCS:
        return []
    return [r[0] for r in rows]


def exact_id_passages(ids: list, doc_ids: list, prefer: list, have: list) -> list:
    """Text passages and tables of the documents that hold one of the ids, preferred documents first.
    Passages already returned (same document, same text) are skipped."""
    if not ids or not doc_ids or EXACT_ID_MAX_PASSAGES <= 0:
        return []
    pats = _id_like(ids)
    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT d.id::text, d.original_filename, v.page_number, v.chunk_text, NULL, NULL, 0,
                       coalesce(v.chunk_index, 0)
                FROM vector_store v JOIN document_registry d ON d.id = v.document_id
                WHERE v.document_id = ANY(CAST(%s AS uuid[])) AND d.is_active AND d.status = 'completed'
                  AND v.chunk_text ILIKE ANY(%s)
                UNION ALL
                SELECT DISTINCT ON (t.id) d.id::text, d.original_filename, t.page_number, NULL,
                       coalesce(t.json_data::text, t.structured_content::text), t.table_title, 1,
                       coalesce(t.table_index, 0)
                FROM table_chunk_store c JOIN table_store t ON t.id = c.table_id
                     JOIN document_registry d ON d.id = c.document_id
                WHERE c.document_id = ANY(CAST(%s AS uuid[])) AND d.is_active AND d.status = 'completed'
                  AND coalesce(t.is_active, true)
                  AND (c.serialized_text ILIKE ANY(%s) OR c.structured_content ILIKE ANY(%s))""",
                (list(doc_ids), pats, list(doc_ids), pats, pats))
            rows = cur.fetchall()
    pref = {d: i for i, d in enumerate(prefer or [])}
    rows.sort(key=lambda r: (pref.get(r[0], len(pref)), r[6], r[2] if r[2] is not None else 10_000, r[7]))
    seen = {(p.get("document_id"), str(p.get("chunk_text") or "")[:200]) for p in have}
    seen_tables = {(p.get("document_id"), (p.get("section_title") or "").strip().lower())
                   for p in have if p.get("store_type") == "table"}
    out, total = [], 0
    for did, name, page, text, structured, title, kind, _idx in rows:
        if kind == 1:
            if (did, (title or "").strip().lower()) in seen_tables:
                continue
            body = table_passage(structured, title)
        else:
            body = text or ""
        if not body.strip() or (did, body[:200]) in seen:
            continue
        if total + len(body) > COMPANION_MAX_CHARS:
            continue
        total += len(body)
        seen.add((did, body[:200]))
        out.append({"document_id": did, "document_name": name, "page_number": page, "chunk_text": body,
                    "score": None, "store_type": "table" if kind == 1 else "vector",
                    "section_title": title if kind == 1 else None, "added": "exact_id"})
        if len(out) >= EXACT_ID_MAX_PASSAGES:
            break
    return out
