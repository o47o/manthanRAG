from app.services.retriever_service import _select_stores, ALL_STORE_KEYS


def test_select_stores_explicit_doc_types_override():
    flags = _select_stores(["legal"], use_intent=True, intent={"stores": ["table"]})
    # explicit document_types win over intent
    assert flags["clause"] is True
    assert flags["vector"] is False
    assert flags["table"] is False


def test_select_stores_from_intent():
    # A confident intent narrows to its store set. image_store is not a searchable
    # store (migration 008) — visual content routes to table/vector instead.
    flags = _select_stores(None, use_intent=True,
                           intent={"stores": ["table"], "confidence": 0.9})
    assert flags["table"] is True
    # Routing adds stores and always keeps both text stores (vector + research)
    assert flags["vector"] is True and flags["research"] is True and flags["clause"] is False
    assert "image" not in flags


def test_select_stores_all_when_intent_disabled():
    flags = _select_stores(None, use_intent=False, intent=None)
    assert all(flags[s] for s in ALL_STORE_KEYS)


def test_select_stores_all_when_no_intent_available():
    flags = _select_stores(None, use_intent=True, intent=None)
    assert all(flags[s] for s in ALL_STORE_KEYS)


def test_select_stores_text_hint_also_searches_research():
    flags = _select_stores(None, use_intent=True,
                           intent={"stores": ["table", "vector"], "confidence": 0.9})
    assert flags["vector"] is True and flags["research"] is True and flags["table"] is True
    assert flags["clause"] is False


def test_select_stores_research_hint_also_searches_text():
    flags = _select_stores(None, use_intent=True,
                           intent={"stores": ["research"], "confidence": 0.9})
    assert flags["vector"] is True and flags["research"] is True
    assert flags["table"] is False and flags["clause"] is False


def test_select_stores_text_stores_together_can_be_switched_off(monkeypatch):
    from app.services import retriever_service
    monkeypatch.setattr(retriever_service.settings, "RETRIEVE_TEXT_STORES_TOGETHER", False)
    flags = _select_stores(None, use_intent=True,
                           intent={"stores": ["vector"], "confidence": 0.9})
    assert flags["vector"] is True and flags["research"] is False
