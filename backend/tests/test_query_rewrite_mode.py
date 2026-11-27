"""N60 (20 Nov 2026): the user's own question is always searched and the final pick is judged against it;
each search keeps its own share of the rerank pool. Run from Agents/RAG/backend:
    python -m pytest tests/test_query_rewrite_mode.py -q
"""
from app.services.agents import agentic_pipeline as ap
from app.services.retriever_service import RetrievedChunk


def _c(cid, dist, store="vector"):
    return RetrievedChunk(chunk_id=cid, document_id="d-" + cid, text="t " + cid, store_type=store, distance=dist)


def test_search_queries_by_mode():
    q, rw, subs = "user question", "rewritten question", ["sub a", "sub b"]
    assert ap.search_queries("original", q, rw, subs) == [q]
    assert ap.search_queries("both", q, rw, subs) == [q, rw, "sub a", "sub b"]
    assert ap.search_queries("rewrite", q, rw, subs) == [rw, "sub a", "sub b"]       # old behaviour
    assert ap.search_queries("both", q, q, []) == [q]                                 # no duplicates


def test_rewrite_mode_defaults_to_original(monkeypatch):
    monkeypatch.setattr(ap.settings, "QUERY_REWRITE_MODE", "nonsense", raising=False)
    assert ap.rewrite_mode() == "original"
    monkeypatch.setattr(ap.settings, "QUERY_REWRITE_MODE", "Both", raising=False)
    assert ap.rewrite_mode() == "both"


def test_fair_pool_keeps_the_users_question_results(monkeypatch):
    """The rewrite's passages are all 'closer' (smaller distance) — one shared cut used to drop the user's
    question's passages; each search now keeps its own share and the reranker sees all of them."""
    seen = {}

    def _rerank(query, pool, top_k=5, max_candidates=None):
        seen["query"], seen["pool"] = query, [c.chunk_id for c in pool]
        return pool[:top_k]

    from app.services import reranker_service
    monkeypatch.setattr(reranker_service, "rerank", _rerank)
    original = [_c(f"o{i}", 0.30 + i / 100) for i in range(8)]
    rewrite = [_c(f"r{i}", 0.10 + i / 100) for i in range(8)]
    graph = [_c("g1", 0.9)]
    out, n = ap.fair_rank("user question", [original, rewrite], graph, top_k=5, use_reranker=True, per_store_cap=4)
    assert seen["query"] == "user question"                       # judged against the user's question
    assert {"o0", "o1", "o2", "o3"} <= set(seen["pool"])          # the user's question's best 4 are in
    assert {"r0", "r1", "r2", "r3"} <= set(seen["pool"])          # and the rewrite's best 4
    assert "g1" in seen["pool"] and n == 9                        # graph passages join uncut
