# Differences from the Manthan platform

The retrieval architecture is meant to be the same in both products. `python3 scripts/parity_check.py <platform path>`
lists every file that differs. This page says why.

## By design (stay different)

| Area | Platform | Standalone |
|---|---|---|
| Access fence | Domains and geographies of the signed-in user | Collections of the API key |
| Answer writing | SPYDER | None: passages only |
| Chats (`chats.py`) | Present | Removed |
| Settings, database, routes | Platform `.env`, `tracopp_v2` | Own `.env`, schema `manthan_rag`, API keys |
| Glossary departments | Domains | Collections (a page's `domains` are collection names) |
| Glossary approval | Data Owner | Admin API key |
| Glossary aliases and relationships | From every version of a term | From approved pages the key may see. Both ends of a relationship must be visible |
| Term vectors | Embedded during the question | Embedded in the background; a question never waits |

## To port back to the platform

1. A document the question names wins over the model's pick (`RETRIEVE_NAMED_DOC_WINS`), with acronyms and company words.
2. Exact ids join a narrowed scope and their passages come first (`RETRIEVE_EXACT_ID_*`).
3. Routing always keeps the research store beside the text store (`RETRIEVE_TEXT_STORES_TOGETHER`). The platform
   keeps only the text store, so documents the loader filed as research can still be missed there.
4. Glossary aliases help recognise a named document (`GLOSSARY_NAME_MATCH`).
5. Background term vectors.
6. Graph expansion stays inside the caller's documents (`allowed_doc_ids`). Dormant on the platform while
   `MULTI_HOP_MAX_RELATED_DOCS=0`, a cross-domain leak if that is raised.

## Platform changes after the import (platform 7fdc70a, 18 Nov 2026)

Ported (round 1, 27 Nov 2026): question searched as asked (`QUERY_REWRITE_MODE=original`, fair rerank pool),
record dates never guessed (`RECORD_DATE_ORDER`), whole-word store and graph routing, one currency list,
one model calculation at a time (`MODEL_SERIALIZE`).

Not yet ported (round 2): document cards (`document_card_service.py`), newer `doc_scope` name matching (library
prefixes, kind words, period fit, fiscal years), matched documents ranked first instead of excluding the rest.

Not ported (platform-only): stage 7 escape search, stage 8 rule search, `RAG_STRICT_RULES` and the "Which
report?" card, ARIA domain ids.

## Glossary: not in standalone

Graph view, librarian ingest, Power BI import, schedules, crawl sources, department conflict report, golden examples.
