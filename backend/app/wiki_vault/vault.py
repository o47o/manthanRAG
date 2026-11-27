"""
wiki_vault/vault.py — the file-based Enterprise Wiki ("LLM Wiki").

The vault is a folder of markdown pages — the source of truth for the glossary when
WIKI_SOURCE=files (the default). Layout:

    wiki/
      INDEX.md                       # generated table of contents
      glossary/<Domain>/<slug>.v<N>.md   # one file per term-VERSION (v1 draft and
      glossary/_global/...               # v2 approved legitimately coexist)
      raw/<Domain>/  raw/_inbox/     # ingestion drop folders (Phase 2 consumes these)
      .cache/embeddings.json         # sidecar vector cache (gitignored)

Standalone RAG: same file format and matching as the Manthan platform's vault.py. A page's
"domains" are collection NAMES here (no domains = global, every collection), and folder names
are made safe (_folder). See docs/PARITY.md.

Each page: YAML frontmatter (term, slug, glossary_id, version, status, domains,
synonyms, abbreviations, related edges, audit fields) + body (definition paragraph,
optional "## Business rules" section).

Guarantees preserved from the DB implementation:
  - only status='approved' pages steer answers (callers filter on status)
  - domain security fail-closed: pages carry domain names; loader maps to domain_ids
    via the `domain` table (cached); no domains on a page = global
  - matching parity: stem matching delegates the text math to Postgres
    (to_tsvector/phraseto_tsquery over LITERALS — no wiki data stored in the DB),
    plus the same BGE vector fallback, cached in .cache/embeddings.json
  - every mutation is committed to a git repo rooted at wiki/ (best-effort: a
    missing git binary degrades tracking, never functionality)

Rollback: set WIKI_SOURCE=db — the wiki_glossary tables are left untouched.
"""
import hashlib
import json
import logging
import os
import re
import subprocess
import threading
import time
import uuid
from datetime import datetime, timezone

import yaml

logger = logging.getLogger("wiki_vault")

# repo root = three levels up from backend/app/wiki_vault/
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
VAULT_DIR = os.getenv("WIKI_VAULT_DIR") or os.path.join(_ROOT, "wiki")
GLOSSARY_DIR = os.path.join(VAULT_DIR, "glossary")
RAW_DIR = os.path.join(VAULT_DIR, "raw")
CACHE_DIR = os.path.join(VAULT_DIR, ".cache")
EMB_CACHE_FILE = os.path.join(CACHE_DIR, "embeddings.json")

_GLOBAL_FOLDER = "_global"
# <slug>.v<N>-<8 hex of glossary_id>.md — the uid suffix disambiguates rows that share
# a version number (the DB legitimately holds e.g. v1 approved AND v1 review at once)
# and stays stable across status changes so approve/reject never renames the file.
_FILE_RE = re.compile(r"^(?P<slug>[a-z0-9-]+)\.v(?P<version>\d+)(?:-(?P<uid>[0-9a-f]{8}))?\.md$")


def wiki_source() -> str:
    """Always 'files'. The DB-backed wiki era is removed by design — the vault is the
    single store for glossary + ontology (CoT remains a separate DB feature)."""
    return "files"


def slugify(term: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (term or "").lower()).strip("-")
    return s or "untitled"


def _folder(name: str) -> str:
    """Folder for a collection name: no separators or leading dots, so a name can never point
    outside the vault."""
    s = re.sub(r"[^A-Za-z0-9 ._-]+", "_", name or "").strip(" .")
    return s or "unnamed"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ── page read/write ────────────────────────────────────────────────────────────

def parse_page(path: str) -> dict | None:
    """Frontmatter + body → one version-record dict. None on unparseable page
    (logged, skipped — one bad page must not take the vault down)."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        if not text.startswith("---"):
            raise ValueError("missing frontmatter")
        _, fm_text, body = text.split("---", 2)
        fm = yaml.safe_load(fm_text) or {}
        body = body.strip()

        # Body: first paragraph after the H1 = definition; "## Business rules" section;
        # "## Source details" = where an imported term came from (shown to reviewers,
        # never sent to agents — e.g. the Power BI DAX formula).
        definition, business_rules = "", ""
        lines, section = body.splitlines(), "definition"
        def_lines, rule_lines, src_lines = [], [], []
        for ln in lines:
            if ln.startswith("# "):
                continue
            if re.match(r"^##\s+business rules", ln.strip(), re.IGNORECASE):
                section = "rules"
                continue
            if re.match(r"^##\s+source details", ln.strip(), re.IGNORECASE):
                section = "source"
                continue
            if ln.startswith("## "):
                section = "other"
                continue
            {"definition": def_lines, "rules": rule_lines, "source": src_lines}.get(section, []).append(ln)
        definition = "\n".join(def_lines).strip()
        business_rules = "\n".join(rule_lines).strip()
        source_notes = "\n".join(src_lines).strip("\n").rstrip()

        return {
            "path":           path,
            "glossary_id":    str(fm.get("glossary_id") or ""),
            "term":           fm.get("term") or "",
            "slug":           fm.get("slug") or slugify(fm.get("term") or ""),
            "version_no":     int(fm.get("version") or 1),
            "status":         (fm.get("status") or "draft").lower(),
            "domains":        [str(d) for d in (fm.get("domains") or [])],
            "domain_id":      fm.get("domain_id"),
            "sub_domain_id":  fm.get("sub_domain_id"),
            "synonyms":       [str(s) for s in (fm.get("synonyms") or [])],
            "abbreviations":  [str(a) for a in (fm.get("abbreviations") or [])],
            "related":        fm.get("related") or [],
            "source":         fm.get("source") or "vault",
            "confidence":     fm.get("confidence"),
            "created_date":   fm.get("created_date"),
            "created_by":     fm.get("created_by"),
            "approved_by":    fm.get("approved_by"),
            "approved_date":  fm.get("approved_date"),
            "definition":     definition,
            "business_rules": business_rules,
            "source_notes":   source_notes,
        }
    except Exception as e:
        logger.error("wiki_vault: unparseable page %s: %s", path, e)
        return None


def write_page(rec: dict) -> str:
    """Version-record dict → markdown file. Returns the path written."""
    first = (rec.get("domains") or [None])[0]
    folder = _folder(first) if first else _GLOBAL_FOLDER
    dirpath = os.path.join(GLOSSARY_DIR, folder)
    os.makedirs(dirpath, exist_ok=True)
    gid = rec.get("glossary_id") or str(uuid.uuid4())
    rec["glossary_id"] = gid
    uid = gid.replace("-", "")[:8].lower()
    path = os.path.join(dirpath, f"{rec['slug']}.v{rec['version_no']}-{uid}.md")

    fm = {
        "term":          rec["term"],
        "slug":          rec["slug"],
        "glossary_id":   rec.get("glossary_id") or str(uuid.uuid4()),
        "version":       rec["version_no"],
        "status":        rec.get("status", "draft"),
        "domains":       rec.get("domains") or [],
        "domain_id":     rec.get("domain_id"),
        "sub_domain_id": rec.get("sub_domain_id"),
        "synonyms":      rec.get("synonyms") or [],
        "abbreviations": rec.get("abbreviations") or [],
        "related":       rec.get("related") or [],
        "source":        rec.get("source") or "vault",
        "confidence":    rec.get("confidence"),
        "created_date":  rec.get("created_date") or _now_iso(),
        "created_by":    rec.get("created_by"),
        "approved_by":   rec.get("approved_by"),
        "approved_date": rec.get("approved_date"),
    }
    body_lines = [f"# {rec['term']}", "", rec.get("definition") or ""]
    if rec.get("business_rules"):
        body_lines += ["", "## Business rules", "", rec["business_rules"]]
    if rec.get("source_notes"):
        body_lines += ["", "## Source details", "", rec["source_notes"]]
    related = rec.get("related") or []
    if related:
        body_lines += ["", "## Related", ""]
        body_lines += [f"- [[{r.get('term')}]] — {r.get('rel_type')}" for r in related]

    content = "---\n" + yaml.safe_dump(fm, sort_keys=False, allow_unicode=True) + "---\n\n" \
              + "\n".join(body_lines).rstrip() + "\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return path


# ── git tracking (best-effort) ─────────────────────────────────────────────────

def _git(*args, check: bool = False) -> bool:
    try:
        r = subprocess.run(["git", "-C", VAULT_DIR, *args],
                           capture_output=True, text=True, timeout=30)
        if check and r.returncode != 0:
            logger.warning("wiki_vault git %s failed: %s", args[0], (r.stderr or "").strip()[:200])
        return r.returncode == 0
    except Exception as e:
        logger.warning("wiki_vault: git unavailable (%s) — change tracking degraded", e)
        return False


def ensure_git() -> None:
    if not os.path.isdir(os.path.join(VAULT_DIR, ".git")):
        if _git("init"):
            gi = os.path.join(VAULT_DIR, ".gitignore")
            if not os.path.exists(gi):
                with open(gi, "w", encoding="utf-8") as f:
                    f.write(".cache/\n")
            _git("add", "-A")
            _git("-c", "user.name=wiki-vault", "-c", "user.email=wiki@local",
                 "commit", "-m", "vault: initial import", check=True)


_batch_local = threading.local()
_batch_lock = threading.RLock()


def _in_batch() -> bool:
    return bool(getattr(_batch_local, "active", False))


class batch:
    """Group many vault changes into ONE index rebuild and ONE git commit (10 Nov 2026).
    Bulk approve / reject / delete used to rebuild INDEX.md and commit once per row — slow for
    large selections (the browser gave up) and, when deletes ran in parallel, git commits
    collided and rows failed. Inside `with vault.batch(msg, user):` the per-change
    regenerate_index()/commit() calls are skipped (this thread only); both run once on exit.
    Batches are serialised so two bulk requests never interleave."""

    def __init__(self, message: str, user_id=None):
        self.message, self.user_id = message, user_id

    def __enter__(self):
        _batch_lock.acquire()
        _batch_local.active = True
        return self

    def __exit__(self, *exc):
        _batch_local.active = False
        try:
            regenerate_index()
            commit(self.message, str(self.user_id or ""))
            load_vault(force=True)
        finally:
            _batch_lock.release()
        return False


def commit(message: str, author_name: str = "", author_email: str = "") -> None:
    """One commit per mutation — the audit trail. Best-effort by design."""
    if _in_batch():
        return          # the batch commits once on exit
    ensure_git()
    _git("add", "-A")
    name = author_name or "wiki-vault"
    email = author_email or "wiki@local"
    _git("-c", f"user.name={name}", "-c", f"user.email={email}",
         "commit", "-m", message, check=True)


# ── vault loading (cached, mtime-invalidated) ─────────────────────────────────

_cache_lock = threading.Lock()
_cache: dict = {"stamp": None, "checked": 0.0, "pages": [], "terms": {}}
_CACHE_TTL = 5.0  # seconds between mtime scans


def _vault_stamp() -> tuple:
    """Cheap change detector: (file count, max mtime) across glossary pages."""
    count, latest = 0, 0.0
    for dirpath, _dirs, files in os.walk(GLOSSARY_DIR):
        for fn in files:
            if fn.endswith(".md"):
                count += 1
                try:
                    latest = max(latest, os.path.getmtime(os.path.join(dirpath, fn)))
                except OSError:
                    pass
    return (count, latest)


def load_vault(force: bool = False) -> dict:
    """{'pages': [version-records], 'terms': {slug: {term, aliases, domains, versions[],
    related[]}}} — versions newest-first, related deduped across versions."""
    now = time.time()
    with _cache_lock:
        if not force and _cache["stamp"] is not None and now - _cache["checked"] < _CACHE_TTL:
            return _cache
        stamp = _vault_stamp() if os.path.isdir(GLOSSARY_DIR) else (0, 0.0)
        if not force and stamp == _cache["stamp"]:
            _cache["checked"] = now
            return _cache

        pages = []
        for dirpath, _dirs, files in os.walk(GLOSSARY_DIR):
            for fn in sorted(files):
                if _FILE_RE.match(fn):
                    rec = parse_page(os.path.join(dirpath, fn))
                    if rec:
                        pages.append(rec)

        terms: dict = {}
        for p in pages:
            t = terms.setdefault(p["slug"], {
                "slug": p["slug"], "term": p["term"], "domains": set(),
                "synonyms": set(), "abbreviations": set(),
                "versions": [], "related": [], "_rel_seen": set(),
            })
            t["term"] = p["term"] or t["term"]
            t["domains"].update(p["domains"])
            t["synonyms"].update(p["synonyms"])
            t["abbreviations"].update(p["abbreviations"])
            t["versions"].append(p)
            # Edges are stored ONCE (outgoing, on the source term). Stored "incoming"
            # entries are legacy export artifacts — ignored; the reverse view is
            # derived below so both directions always agree.
            for r in p.get("related") or []:
                if r.get("direction", "outgoing") != "outgoing":
                    continue
                key = (r.get("term"), r.get("rel_type"))
                if key not in t["_rel_seen"]:
                    t["_rel_seen"].add(key)
                    t["related"].append({
                        "term": r.get("term"), "rel_type": r.get("rel_type"),
                        "direction": "outgoing",
                        "status": r.get("status", "approved"),
                        "description": r.get("description", ""),
                        **({"cardinality": r.get("cardinality")} if r.get("cardinality") else {}),
                    })

        # Derive incoming edges: A -rel-> B also shows on B as incoming from A.
        by_term_name = {t["term"].lower(): t for t in terms.values()}
        for t in terms.values():
            for r in list(t["related"]):
                if r["direction"] != "outgoing":
                    continue
                target = by_term_name.get((r.get("term") or "").lower())
                if target is None or target is t:
                    continue
                key = (t["term"], r["rel_type"])
                if key not in target["_rel_seen"]:
                    target["_rel_seen"].add(key)
                    target["related"].append({
                        "term": t["term"], "rel_type": r["rel_type"],
                        "direction": "incoming", "status": r["status"],
                        "description": r.get("description", ""),
                    })
        for t in terms.values():
            t["versions"].sort(key=lambda v: -(v["version_no"]))
            t["domains"] = sorted(t["domains"])
            t["synonyms"] = sorted(t["synonyms"])
            t["abbreviations"] = sorted(t["abbreviations"])
            t.pop("_rel_seen", None)

        _cache.update({"stamp": stamp, "checked": now, "pages": pages, "terms": terms})
        logger.info("wiki_vault: loaded %d page(s), %d term(s)", len(pages), len(terms))
        return _cache


def regenerate_index() -> None:
    """INDEX.md — the vault's generated table of contents."""
    if _in_batch():
        return          # rebuilt once when the batch ends
    data = load_vault(force=True)
    lines = ["# Enterprise Wiki — Glossary Index", "",
             f"_Generated {_now_iso()}. {len(data['terms'])} term(s)._", ""]
    by_domain: dict = {}
    for t in data["terms"].values():
        for d in (t["domains"] or [_GLOBAL_FOLDER]):
            by_domain.setdefault(d, []).append(t)
    for d in sorted(by_domain):
        lines.append(f"## {d}")
        lines.append("")
        for t in sorted(by_domain[d], key=lambda x: x["term"].lower()):
            if not t["versions"]:
                continue
            newest = t["versions"][0]
            approved = next((v for v in t["versions"] if v["status"] == "approved"), None)
            # 10 Nov 2026: an EMPTY definition gave [].splitlines()[0] → "list index out of range" —
            # the production librarian failed every hour from 14 Oct on a term drafted without a
            # definition, and every later vault change (approve, edit, delete) failed the same way.
            text = ((approved or newest).get("definition") or "").strip()
            first_line = (text.splitlines()[0] if text else "(no definition yet)")[:120]
            statuses = ", ".join(f"v{v['version_no']} {v['status']}" for v in t["versions"])
            lines.append(f"- [[{t['term']}]] ({statuses}) — {first_line}")
        lines.append("")
    with open(os.path.join(VAULT_DIR, "INDEX.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ── domain security ────────────────────────────────────────────────────────────

def _domain_name_to_id(db=None) -> dict:
    """{collection name (lower case): collection id}. Not cached: one small query, and a rename
    must take effect at once."""
    from app.db.connection import get_db
    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT name, id FROM collections")
            return {str(n).lower(): i for n, i in cur.fetchall()}


def rename_domain(old: str, new: str, user_id=None) -> int:
    """A collection was renamed: move its pages. Returns the number of pages changed."""
    changed = 0
    with batch(f"collection renamed: {old} -> {new}", user_id):
        for p in list(load_vault(force=True)["pages"]):
            if not any(d.lower() == old.lower() for d in p["domains"]):
                continue
            old_path = p["path"]
            p["domains"] = [new if d.lower() == old.lower() else d for d in p["domains"]]
            if write_page(p) != old_path:
                os.remove(old_path)
            changed += 1
    return changed


# ── matching: stem (Postgres as text calculator) + vector fallback ────────────

_stemmer = None
# Small stopword set mirroring what an English text-search config drops, so a
# multi-word alias still matches across articles ("rate of cancellation").
_STOPWORDS = {"the", "a", "an", "of", "for", "to", "and", "or", "in", "on", "by",
              "at", "as", "is", "are", "was", "were", "be", "our", "their", "its"}


def _stem_tokens(text: str) -> list:
    """Lowercase word tokens → snowball stems, stopwords dropped. Pure Python —
    the same Snowball 'english' algorithm Postgres's text search uses, so matching
    behavior is preserved without any database involvement."""
    global _stemmer
    if _stemmer is None:
        import snowballstemmer
        _stemmer = snowballstemmer.stemmer("english")
    words = [w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if w not in _STOPWORDS]
    return _stemmer.stemWords(words)


def stem_match(prompt: str, candidates: list) -> list:
    """candidates: [(slug, alias)] → [(slug, alias, word_count)] for aliases whose
    stemmed word sequence occurs contiguously in the stemmed prompt."""
    if not candidates:
        return []
    p = _stem_tokens(prompt)
    out = []
    for slug, alias in candidates:
        if len((alias or "").strip()) < 3:
            continue
        a = _stem_tokens(alias)
        if not a or len(a) > len(p):
            continue
        n = len(a)
        if any(p[i:i + n] == a for i in range(len(p) - n + 1)):
            out.append((slug, alias, n))
    return out


def _load_emb_cache() -> dict:
    try:
        with open(EMB_CACHE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_emb_cache(cache: dict) -> None:
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        tmp = EMB_CACHE_FILE + ".tmp"       # replaced in one step: a request may be reading it
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(cache, f)
        os.replace(tmp, EMB_CACHE_FILE)
    except Exception as e:
        logger.warning("wiki_vault: embedding cache write failed: %s", e)


def _term_semantic_text(t: dict) -> str:
    approved = next((v for v in t["versions"] if v["status"] == "approved"), None)
    newest = t["versions"][0] if t["versions"] else {}
    definition = (approved or newest).get("definition", "")
    text = f"{t['term']} — {definition}"
    if t.get("synonyms"):
        text += " (also known as: " + ", ".join(t["synonyms"]) + ")"
    return text


def _vec_key(model: str, text: str) -> str:
    """Content key: the same term has different text per API key scope (its visible aliases), and
    a model swap can never reuse old-model vectors."""
    return hashlib.sha1(f"{model}\n{text}".encode("utf-8")).hexdigest()


_warm_lock = threading.Lock()


def warm_term_vectors(texts: list, wait: bool = False) -> None:
    """Embed term texts that have no vector yet, in the background.
    One run at a time; "query: " prefix on both sides, as on the platform."""
    def run():
        if not _warm_lock.acquire(blocking=wait):
            return
        try:
            from app.services.embedding_service import embed_query, model_name
            cache, model = _load_emb_cache(), model_name()
            new = [tx for tx in dict.fromkeys(texts) if _vec_key(model, tx) not in cache]
            for i, tx in enumerate(new, start=1):
                cache[_vec_key(model, tx)] = [float(x) for x in embed_query(tx)]
                if i % 25 == 0:
                    _save_emb_cache(cache)
            if new:
                _save_emb_cache(cache)
                logger.info("wiki_vault: embedded %d term(s)", len(new))
        except Exception as e:
            logger.warning("wiki_vault: term embedding failed (ignored): %s", e)
        finally:
            _warm_lock.release()

    if wait:
        run()
    else:
        threading.Thread(target=run, name="wiki-term-vectors", daemon=True).start()


def semantic_match(prompt: str, terms: dict, threshold: float, top_k: int = 2) -> list:
    """[(slug, similarity)] via the engine's embedder. Term vectors are cached on disk by content
    and model name, so restarts don't re-embed."""
    try:
        from app.services.embedding_service import embed_query, model_name
        import math

        # A question never waits for term vectors: terms without one are embedded in the
        # background (minutes for a large glossary) and join the next questions.
        cache = _load_emb_cache()
        model = model_name()
        keyed = {slug: _term_semantic_text(t) for slug, t in terms.items()}
        missing = [tx for tx in keyed.values() if _vec_key(model, tx) not in cache]
        if missing:
            warm_term_vectors(missing)
        if len(missing) == len(keyed):
            return []
        pvec = [float(x) for x in embed_query(prompt)]
        scored = []
        for slug, text in keyed.items():
            tvec = cache.get(_vec_key(model, text))
            if tvec is None:
                continue
            dot = sum(a * b for a, b in zip(pvec, tvec))
            na = math.sqrt(sum(a * a for a in pvec)) or 1.0
            nb = math.sqrt(sum(b * b for b in tvec)) or 1.0
            sim = dot / (na * nb)
            if sim >= threshold:
                scored.append((slug, round(float(sim), 4)))
        scored.sort(key=lambda x: -x[1])
        return scored[:top_k]
    except Exception as e:
        logger.warning("wiki_vault: semantic fallback failed (ignored): %s", e)
        return []


# ── ontology edges (stored ONCE, on the source term's pages) ──────────────────
# An edge lives in the `related:` frontmatter of every active version of its SOURCE
# term, direction "outgoing". The loader derives the incoming view, so the two
# directions can never disagree. Edge ids are deterministic — sha1 of
# (source_slug, target term, rel_type) — stable across restarts, no id storage.

import hashlib as _hashlib


def edge_id_for(source_slug: str, target_term: str, rel_type: str) -> str:
    key = f"{source_slug}|{(target_term or '').strip().lower()}|{(rel_type or '').strip().lower()}"
    return _hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]


def list_edges() -> list:
    """Every outgoing edge across the vault, UI-shaped."""
    data = load_vault()
    out = []
    for slug, t in data["terms"].items():
        newest = t["versions"][0] if t["versions"] else {}
        seen = set()
        for r in t["related"]:
            if r.get("direction") != "outgoing":
                continue
            eid = edge_id_for(slug, r.get("term"), r.get("rel_type"))
            if eid in seen:
                continue
            seen.add(eid)
            out.append({
                "edge_id":     eid,
                "source_slug": slug,
                "source_term": t["term"],
                "target_term": r.get("term"),
                "rel_type":    r.get("rel_type"),
                "cardinality": r.get("cardinality"),
                "description": r.get("description", ""),
                "status":      r.get("status", "draft"),
                "domain_id":   newest.get("domain_id"),
                "domains":     t["domains"],
            })
    return out


def _mutate_source_pages(slug: str, mutate) -> int:
    """Run mutate(related_list) -> bool over every version page of `slug`;
    rewrite the pages it changed. Returns number of pages written."""
    data = load_vault(force=True)
    t = data["terms"].get(slug)
    if not t:
        return 0
    changed = 0
    for v in t["versions"]:
        rec = parse_page(v["path"])
        if not rec:
            continue
        rel = list(rec.get("related") or [])
        if mutate(rel):
            rec["related"] = rel
            write_page(rec)
            changed += 1
    return changed


def add_edge(source_slug: str, target_term: str, rel_type: str, description: str = "",
             cardinality=None, status: str = "draft", user_id=None) -> dict | None:
    """Insert an outgoing edge on the source term's pages (skips duplicates)."""
    eid = edge_id_for(source_slug, target_term, rel_type)
    if any(e["edge_id"] == eid for e in list_edges()):
        return None

    def _mut(rel: list) -> bool:
        rel[:] = [r for r in rel if not (
            r.get("direction") == "outgoing"
            and edge_id_for(source_slug, r.get("term"), r.get("rel_type")) == eid)]
        rel.append({"term": target_term, "rel_type": rel_type, "direction": "outgoing",
                    "status": status, "description": description or "",
                    **({"cardinality": cardinality} if cardinality else {})})
        return True

    if not _mutate_source_pages(source_slug, _mut):
        return None
    regenerate_index()
    commit(f"ontology: draft {source_slug} -{rel_type}-> {target_term}", str(user_id or ""))
    load_vault(force=True)
    return {"edge_id": eid}


def _find_edge(eid: str) -> dict | None:
    return next((e for e in list_edges() if e["edge_id"] == eid), None)


def set_edge_status(eid: str, status: str, user_id=None) -> bool:
    e = _find_edge(eid)
    if not e:
        return False

    def _mut(rel: list) -> bool:
        hit = False
        for r in rel:
            if (r.get("direction") == "outgoing"
                    and edge_id_for(e["source_slug"], r.get("term"), r.get("rel_type")) == eid):
                r["status"] = status
                hit = True
        return hit

    if not _mutate_source_pages(e["source_slug"], _mut):
        return False
    regenerate_index()
    commit(f"ontology: {status} {e['source_slug']} -{e['rel_type']}-> {e['target_term']}", str(user_id or ""))
    load_vault(force=True)
    return True


def update_edge_fields(eid: str, rel_type=None, description=None, cardinality=None, user_id=None) -> dict | None:
    """Edit an edge. A rel_type change changes its identity → new deterministic id."""
    e = _find_edge(eid)
    if not e:
        return None
    new_rel = (rel_type or e["rel_type"]).strip().lower()

    def _mut(rel: list) -> bool:
        hit = False
        for r in rel:
            if (r.get("direction") == "outgoing"
                    and edge_id_for(e["source_slug"], r.get("term"), r.get("rel_type")) == eid):
                r["rel_type"] = new_rel
                if description is not None:
                    r["description"] = description
                if cardinality is not None:
                    r["cardinality"] = cardinality
                hit = True
        return hit

    if not _mutate_source_pages(e["source_slug"], _mut):
        return None
    regenerate_index()
    commit(f"ontology: edit {e['source_slug']} -{new_rel}-> {e['target_term']}", str(user_id or ""))
    load_vault(force=True)
    return _find_edge(edge_id_for(e["source_slug"], e["target_term"], new_rel))


def delete_edge_entry(eid: str, user_id=None) -> bool:
    e = _find_edge(eid)
    if not e:
        return False

    def _mut(rel: list) -> bool:
        before = len(rel)
        rel[:] = [r for r in rel if not (
            r.get("direction") == "outgoing"
            and edge_id_for(e["source_slug"], r.get("term"), r.get("rel_type")) == eid)]
        return len(rel) != before

    if not _mutate_source_pages(e["source_slug"], _mut):
        return False
    regenerate_index()
    commit(f"ontology: delete {e['source_slug']} -{e['rel_type']}-> {e['target_term']}", str(user_id or ""))
    load_vault(force=True)
    return True


# ── writer operations (the UI's approve/edit/create verbs) ────────────────────

def find_version(gid: str) -> dict | None:
    """Locate a version-record by its glossary_id (the UI's row key)."""
    for p in load_vault(force=True)["pages"]:
        if p["glossary_id"] == gid:
            return p
    return None


def set_status(gid: str, status: str, user_id=None) -> dict | None:
    rec = find_version(gid)
    if not rec:
        return None
    rec["status"] = status
    if status == "approved":
        rec["approved_by"] = user_id
        rec["approved_date"] = _now_iso()
    write_page(rec)
    regenerate_index()
    commit(f"glossary: {status} {rec['term']} v{rec['version_no']}", str(user_id or ""))
    load_vault(force=True)
    return rec


def create_term(rec: dict, user_id=None) -> dict:
    rec.setdefault("glossary_id", str(uuid.uuid4()))
    rec.setdefault("slug", slugify(rec["term"]))
    rec.setdefault("version_no", 1)
    rec.setdefault("status", "draft")
    rec["created_by"] = user_id
    write_page(rec)
    regenerate_index()
    commit(f"glossary: draft {rec['term']} v{rec['version_no']}", str(user_id or ""))
    load_vault(force=True)
    return rec


def update_term(gid: str, updates: dict, user_id=None) -> dict | None:
    """An edit writes a NEW version file (draft/review), preserving the old one —
    matching the DB flow where editing an approved row bumps version and re-opens
    review. Related edges are carried forward."""
    rec = find_version(gid)
    if not rec:
        return None
    terms = load_vault()["terms"]
    slug = rec["slug"]
    max_v = max((v["version_no"] for v in terms.get(slug, {}).get("versions", [rec])), default=rec["version_no"])
    new_rec = {**rec, **updates}
    new_rec["glossary_id"] = str(uuid.uuid4())
    new_rec["version_no"] = max_v + 1
    new_rec["status"] = "review" if rec["status"] == "approved" else rec["status"]
    new_rec["approved_by"] = None
    new_rec["approved_date"] = None
    new_rec["created_by"] = user_id
    new_rec["created_date"] = _now_iso()
    write_page(new_rec)
    regenerate_index()
    commit(f"glossary: edit {new_rec['term']} v{new_rec['version_no']}", str(user_id or ""))
    load_vault(force=True)
    return new_rec


def delete_version(gid: str, user_id=None) -> bool:
    rec = find_version(gid)
    if not rec:
        return False
    try:
        os.remove(rec["path"])
    except OSError:
        return False
    regenerate_index()
    commit(f"glossary: delete {rec['term']} v{rec['version_no']}", str(user_id or ""))
    load_vault(force=True)
    return True
