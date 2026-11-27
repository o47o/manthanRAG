"""Glossary and ontology lookup for /retrieve (no LLM call).

Port of the Manthan platform's agents/glossary_node.py: the question is matched against the
wiki vault (app/wiki_vault), and APPROVED terms with their one-hop APPROVED relationships are
returned. Departments on the platform are collections here.

Stricter than the platform on purpose, because the answer leaves the service:
  - drafts never match, never appear and never lend an alias;
  - aliases and relationships come only from pages the API key may see, and a relationship is
    used only when both terms are visible to it.
"""
from __future__ import annotations

import logging
from typing import Optional

from app.config import settings

logger = logging.getLogger(__name__)

_EXPAND_RELS = ("is_a", "part_of", "related_to", "depends_on", "derived_from")
_RULE_RELS = ("derived_from", "depends_on")


def collection_names(collection_ids: Optional[list]) -> Optional[set]:
    """Lower-case names of the collections; None = no restriction (admin key, no filter)."""
    if collection_ids is None:
        return None
    from app.wiki_vault import vault as wv
    want = set(collection_ids)
    return {n for n, i in wv._domain_name_to_id().items() if i in want}


def _department_entries(t: dict, scope: Optional[set]) -> list:
    """Approved meanings of one term that apply to this key: each collection's own definition,
    plus the global one when no own definition covers every collection. A collection never
    borrows another collection's definition. Equal meanings are merged."""
    by_dept: dict = {}
    global_v = []
    for v in t["versions"]:                                   # newest first
        if v["status"] != "approved" or not v.get("definition"):
            continue
        if not v.get("domains"):
            global_v.append(v)
            continue
        for d in v["domains"]:
            if scope is None or d.lower() in scope:
                by_dept.setdefault(d.lower(), (d, []))[1].append(v)
    entries = [{"departments": [disp], "version": vs[0]} for _k, (disp, vs) in sorted(by_dept.items())]
    if global_v and (scope is None or not entries or (scope - set(by_dept))):
        entries.append({"departments": [], "version": global_v[0]})

    def meaning(e):
        return tuple(" ".join((e["version"].get(k) or "").lower().split())
                     for k in ("definition", "business_rules"))

    merged: list = []
    for e in entries:
        twin = next((m for m in merged if meaning(m) == meaning(e)
                     and bool(m["departments"]) == bool(e["departments"])), None)
        if twin:
            twin["departments"] += e["departments"]
        else:
            merged.append(e)
    for e in merged:
        e["label"] = (", ".join(e["departments"]) or "General") if len(merged) > 1 else ""
    return merged


def _aliases(term: dict, entries: list) -> list:
    out = [term["term"]]
    for e in entries:
        out += list(e["version"].get("synonyms") or []) + list(e["version"].get("abbreviations") or [])
    return [a for a in dict.fromkeys(x.strip() for x in out if x) if len(a) >= 3]


def _related(visible: dict, entries: dict) -> dict:
    """{slug: [{term, rel_type, direction, description}]}: approved edges written on visible
    approved pages, between two visible terms, seen from both ends."""
    by_name = {t["term"].lower(): s for s, t in visible.items()}
    out: dict = {s: [] for s in visible}
    seen = set()
    for slug, es in entries.items():
        for e in es:
            for r in e["version"].get("related") or []:
                rel = (r.get("rel_type") or "").strip().lower()
                target = by_name.get((r.get("term") or "").lower())
                if (r.get("direction", "outgoing") != "outgoing" or r.get("status") != "approved"
                        or not rel or target is None or target == slug or (slug, rel, target) in seen):
                    continue
                seen.add((slug, rel, target))
                desc = r.get("description") or ""
                out[slug].append({"term": visible[target]["term"], "rel_type": rel,
                                  "direction": "outgoing", "description": desc})
                out[target].append({"term": visible[slug]["term"], "rel_type": rel,
                                    "direction": "incoming", "description": desc})
    return out


def approved_relations(terms: list) -> dict:
    """Relationships of the matched terms, grouped by use: expands (search vocabulary),
    derived_from (how a metric is built), contradicts, used (all of them)."""
    out: dict = {"expands": [], "derived_from": [], "contradicts": [], "used": []}
    matched = {t["term"].lower() for t in terms}
    seen_expand: set = set()
    seen_contra: set = set()
    seen_terms: set = set()

    def _use(source, rel, target, kind):
        out["used"].append({"source": source, "rel_type": rel, "target": target, "kind": kind})

    for t in terms:   # most specific match first, so the caps favour it
        name = t["term"]
        if name.lower() in seen_terms:
            continue
        seen_terms.add(name.lower())
        bases, notes = [], []
        for r in t["related"]:
            other, rel = r["term"], r["rel_type"]
            outgoing = r["direction"] == "outgoing"
            src, tgt = (name, other) if outgoing else (other, name)
            if rel == "contradicts":
                key = frozenset({src.lower(), tgt.lower()})
                if key not in seen_contra and len(out["contradicts"]) < settings.ONTOLOGY_MAX_CONTRA:
                    seen_contra.add(key)
                    out["contradicts"].append({"a": src, "b": tgt, "description": r["description"]})
                    _use(src, rel, tgt, "contradicts")
                continue
            if rel in _RULE_RELS and outgoing:
                bases.append(other)
                if r["description"]:
                    notes.append(r["description"])
            if (rel in _EXPAND_RELS and other.lower() not in matched and other.lower() not in seen_expand
                    and len(out["expands"]) < settings.ONTOLOGY_MAX_EXPAND):
                seen_expand.add(other.lower())
                out["expands"].append({"term": other, "via": name, "rel_type": rel})
                _use(src, rel, tgt, "expands")
        if bases and len(out["derived_from"]) < settings.ONTOLOGY_MAX_RULES:
            out["derived_from"].append({"metric": name, "bases": bases[:4], "notes": notes[:4]})
            for b in bases[:4]:
                if not any(u["source"] == name and u["target"] == b for u in out["used"]):
                    _use(name, "built_from", b, "derived_from")
    return out


def _visible(all_terms: dict, scope: Optional[set]) -> tuple[dict, dict, dict]:
    """Terms with an approved meaning for this scope: ({slug: term}, {slug: meanings}, {slug: aliases})."""
    entries = {s: _department_entries(t, scope) for s, t in all_terms.items()}
    visible = {s: t for s, t in all_terms.items() if entries[s]}
    entries = {s: entries[s] for s in visible}
    return visible, entries, {s: _aliases(t, entries[s]) for s, t in visible.items()}


def _texts(visible: dict, entries: dict, aliases: dict) -> dict:
    """What the semantic match compares: only the visible approved text."""
    return {s: {**visible[s], "versions": [e["version"] for e in entries[s]], "synonyms": aliases[s][1:]}
            for s in visible}


def warm() -> None:
    """Embed the approved terms in the background (at start-up and after an approval)."""
    if not settings.GLOSSARY_ENABLED:
        return
    try:
        from app.wiki_vault import vault as wv
        all_terms = wv.load_vault()["terms"]
        if not all_terms:
            return
        todo = []
        for scope in [None] + [{n} for n in wv._domain_name_to_id()]:
            todo += [wv._term_semantic_text(t) for t in _texts(*_visible(all_terms, scope)).values()]
        wv.warm_term_vectors(todo)
    except Exception as exc:
        logger.warning("glossary warm-up failed (non-fatal): %s", exc)


def lookup(query: str, collection_ids: Optional[list]) -> Optional[dict]:
    """{"terms": [...], "relations": {...}, "name_aliases": [...]} or None (no match, off, error)."""
    if not settings.GLOSSARY_ENABLED or not (query or "").strip():
        return None
    try:
        return _lookup(query, collection_ids)
    except Exception as exc:              # an aid only: retrieval continues without it
        logger.warning("glossary lookup failed: %s", exc)
        return None


def _lookup(query: str, collection_ids: Optional[list]) -> Optional[dict]:
    from app.wiki_vault import vault as wv

    all_terms = wv.load_vault()["terms"]
    if not all_terms:
        return None
    visible, entries, aliases = _visible(all_terms, collection_names(collection_ids))
    if not visible:
        return None

    best: dict = {}
    for slug, alias, words in wv.stem_match(query, [(s, a) for s in visible for a in aliases[s]]):
        cur = best.get(slug)
        if not cur or words > cur[1] or (words == cur[1] and len(alias) > len(cur[0])):
            best[slug] = (alias, words)
    ranked = sorted(best.items(), key=lambda kv: (-kv[1][1], -len(kv[1][0])))
    matches = [(s, {"method": "stem", "alias": a}) for s, (a, _w) in ranked[:settings.GLOSSARY_MAX_TERMS]]
    # Document names (doc_scope): every term the question spells out, not just the capped ones
    name_aliases = list(dict.fromkeys(a for s, _m in ranked for a in aliases[s]))

    if not matches:
        sem = wv.semantic_match(query, _texts(visible, entries, aliases), settings.GLOSSARY_VEC_THRESHOLD)
        if sem:
            top = sem[0][1]
            matches = [(s, {"method": "semantic", "similarity": sim}) for s, sim in sem
                       if top - sim <= settings.GLOSSARY_VEC_BAND]
    if not matches:
        return None

    related = _related(visible, entries)
    terms = [{"term": visible[s]["term"], "match": m, "collections": e["departments"], "label": e["label"],
              "version_no": e["version"]["version_no"], "definition": e["version"]["definition"],
              "business_rules": e["version"].get("business_rules") or "", "related": related[s]}
             for s, m in matches for e in entries[s]]
    relations = approved_relations(terms)
    logger.info("glossary: matched %s via %s; expands=%d", [t["term"] for t in terms],
                [t["match"]["method"] for t in terms], len(relations["expands"]))
    return {"terms": terms, "relations": relations, "name_aliases": name_aliases}


def expand_query(query: str, found: Optional[dict]) -> str:
    """The search text with the official and related terms the question does not already say."""
    if not found:
        return query
    words = [t["term"] for t in found["terms"]] + [e["term"] for e in found["relations"]["expands"]]
    extra = [w for w in dict.fromkeys(words) if w.lower() not in query.lower()]
    if not extra:
        return query
    text = f"{query} ({', '.join(extra)})"
    return text if len(text) <= 2000 else query      # QueryRequest.query limit
