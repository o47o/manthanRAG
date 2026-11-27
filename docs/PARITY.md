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
3. A store hint naming the text or the research store searches both (`RETRIEVE_TEXT_STORES_TOGETHER`).
4. Glossary aliases help recognise a named document (`GLOSSARY_NAME_MATCH`).
5. Background term vectors.

## Glossary: not in standalone

Graph view, librarian ingest, Power BI import, schedules, crawl sources, department conflict report, golden examples.
