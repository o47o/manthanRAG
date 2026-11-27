"""Glossary lookup and its use in document matching (no model, no database)."""
import pytest

from app.services.scope import doc_scope, glossary
from app.wiki_vault import vault as wv

REAL_SEMANTIC_MATCH = wv.semantic_match
NAMES = {"manufacturing": 10, "sales": 9}


@pytest.fixture
def vault(tmp_path, monkeypatch):
    for attr, sub in (("VAULT_DIR", ""), ("GLOSSARY_DIR", "glossary"), ("CACHE_DIR", ".cache"),
                      ("EMB_CACHE_FILE", ".cache/embeddings.json")):
        monkeypatch.setattr(wv, attr, str(tmp_path / sub) if sub else str(tmp_path))
    monkeypatch.setattr(wv, "commit", lambda *a, **k: None)
    monkeypatch.setattr(wv, "_domain_name_to_id", lambda db=None: dict(NAMES))
    monkeypatch.setattr(wv, "semantic_match", lambda *a, **k: [])
    monkeypatch.setattr(wv, "_cache", {"stamp": None, "checked": 0.0, "pages": [], "terms": {}})
    (tmp_path / "glossary").mkdir()
    return tmp_path


def add(term, status="approved", domains=("Manufacturing",), **kw):
    return wv.create_term({"term": term, "status": status, "domains": list(domains),
                           "definition": kw.pop("definition", f"{term} definition"), **kw}, user_id="t")


def edge(target, rel="related_to", status="approved"):
    return {"term": target, "rel_type": rel, "direction": "outgoing", "status": status}


def test_alias_of_an_approved_term_matches(vault):
    add("Overall Equipment Effectiveness", synonyms=["OEE"])
    r = glossary.lookup("What was the OEE at Suzhou?", [10])
    assert [t["term"] for t in r["terms"]] == ["Overall Equipment Effectiveness"]
    assert "Overall Equipment Effectiveness" in r["name_aliases"]


def test_draft_never_matches_and_never_lends_an_alias(vault):
    add("Overall Equipment Effectiveness", status="draft", synonyms=["OEE"])
    assert glossary.lookup("the OEE", [10]) is None
    add("Overall Equipment Effectiveness", synonyms=[], version_no=2)
    assert glossary.lookup("the OEE", [10]) is None


def test_other_collection_is_invisible(vault):
    add("Die Bank", domains=("Manufacturing",))
    assert glossary.lookup("the die bank", [9]) is None
    assert glossary.lookup("the die bank", [10])
    assert glossary.lookup("the die bank", None)          # admin key, no restriction


def test_empty_collection_list_sees_only_global_terms(vault):
    add("Die Bank")
    add("Backlog", domains=())
    assert glossary.lookup("die bank", []) is None
    assert glossary.lookup("backlog", [])["terms"][0]["term"] == "Backlog"


def test_own_definition_replaces_the_global_one(vault):
    add("Yield", domains=(), definition="global")
    add("Yield", domains=("Manufacturing",), definition="own")
    assert [t["definition"] for t in glossary.lookup("yield", [10])["terms"]] == ["own"]
    assert [t["definition"] for t in glossary.lookup("yield", [9])["terms"]] == ["global"]


def test_only_approved_relationships_between_visible_terms_expand(vault):
    add("Final Test Yield", related=[edge("Final Test"), edge("Scrap", status="draft"), edge("Secret"),
                                     edge("Nowhere")])
    add("Final Test")
    add("Scrap")
    add("Secret", domains=("Sales",))
    r = glossary.lookup("final test yield", [10])
    assert [e["term"] for e in r["relations"]["expands"] if e["term"] != "Final Test Yield"] in ([], ["Final Test"])
    names = {u["target"] for u in r["relations"]["used"]} | {u["source"] for u in r["relations"]["used"]}
    assert not names & {"Scrap", "Secret", "Nowhere"}


def test_expansion_cap(vault, monkeypatch):
    monkeypatch.setattr(glossary.settings, "ONTOLOGY_MAX_EXPAND", 2)
    add("Alpha Rate", related=[edge(f"Beta{i}") for i in range(5)])
    for i in range(5):
        add(f"Beta{i}")
    assert len(glossary.lookup("alpha rate", [10])["relations"]["expands"]) == 2


def test_term_cap(vault, monkeypatch):
    monkeypatch.setattr(glossary.settings, "GLOSSARY_MAX_TERMS", 2)
    for t in ("Wafer", "Package", "Burn-in"):
        add(t)
    r = glossary.lookup("wafer package burn-in", [10])
    assert len(r["terms"]) == 2


def test_expand_query_adds_only_missing_words(vault):
    add("Overall Equipment Effectiveness", synonyms=["OEE"], related=[edge("Availability")])
    add("Availability")
    r = glossary.lookup("OEE and availability", [10])
    assert glossary.expand_query("OEE and availability", r) == \
        "OEE and availability (Overall Equipment Effectiveness)"
    assert glossary.expand_query("x", None) == "x"


def test_switch_off(vault, monkeypatch):
    add("Die Bank")
    monkeypatch.setattr(glossary.settings, "GLOSSARY_ENABLED", False)
    assert glossary.lookup("die bank", [10]) is None


def test_error_is_ignored(vault, monkeypatch):
    add("Die Bank")

    def boom(*a, **k):
        raise RuntimeError("x")
    monkeypatch.setattr(wv, "load_vault", boom)
    assert glossary.lookup("die bank", [10]) is None


def test_collection_name_cannot_leave_the_vault(vault):
    rec = add("Die Bank", domains=("../../etc",))
    assert wv.find_version(rec["glossary_id"])["path"].startswith(str(vault / "glossary"))


def test_rename_moves_pages(vault):
    add("Die Bank")
    assert wv.rename_domain("Manufacturing", "Fab") == 1
    pages = wv.load_vault(force=True)["pages"]
    assert [p["domains"] for p in pages] == [["Fab"]]


DOCS = [{"id": str(i), "original_filename": n, "title": "", "periods": p} for i, (n, p) in enumerate([
    ("Manufacturing_Overall_Equipment_Effectiveness_Report_Kumamoto_July_2026.pdf", ["2026-07"]),
    ("Manufacturing_Overall_Equipment_Effectiveness_Report_Suzhou_August_2026.pdf", ["2026-08"]),
    ("Manufacturing_Equipment_Reliability_Report_Suzhou_Q1_2026.pdf", ["2026-Q1"]),
])]
Q26 = "Compare the Kumamoto July 2026 OEE Report versus the Suzhou August 2026 OEE Report."


def _match(q, aliases=None):
    s = doc_scope.parse_question(q)
    s["name_aliases"] = aliases or []
    return doc_scope.match(s, DOCS)


def test_glossary_alias_names_both_reports():
    res = _match(Q26, ["Overall Equipment Effectiveness", "OEE"])
    assert sorted(res["doc_ids"]) == ["0", "1"]
    assert any(a.startswith("document ") for a in res["applied"])


def test_without_alias_no_document_is_named():
    assert not any(a.startswith("document ") for a in _match(Q26)["applied"])


def test_alias_is_only_a_fallback():
    q = "What does the Equipment Reliability Report Suzhou for manufacturing say about OEE?"
    assert _match(q)["doc_ids"] == _match(q, ["Overall Equipment Effectiveness"])["doc_ids"] == ["2"]


def test_semantic_match_never_waits_for_missing_vectors(vault, monkeypatch):
    import app.services.embedding_service as es
    add("Die Bank")
    asked = []
    monkeypatch.setattr(es, "embed_query", lambda q: (_ for _ in ()).throw(AssertionError("embedded in the request")))
    monkeypatch.setattr(wv, "warm_term_vectors", lambda texts, wait=False: asked.extend(texts))
    visible, entries, aliases = glossary._visible(wv.load_vault()["terms"], None)
    assert REAL_SEMANTIC_MATCH("where is stock kept", glossary._texts(visible, entries, aliases), 0.8) == []
    assert len(asked) == 1
