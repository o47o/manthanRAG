# Manthan RAG (standalone)

A self-hosted **document retrieval service**. You load documents into it, and any application or AI agent
can ask it a question over HTTP. It answers with the best-matching **passages**: text, tables, contract
clauses, pictures and knowledge-graph facts, each with its document, page and score.

**It never writes the answer.** The calling application gives the passages to its own LLM, which writes
the answer and cites the sources. This keeps the customer in control of the answer-writing model, the
prompt and the conversation.

The service was taken out of the Manthan platform's RAG engine (`Agents/RAG`) between 18 and 27 Nov 2026,
and then improved and measured on two real test corpora (Sales and Manufacturing).

> **Handover status (1 Dec 2026):** active development has stopped. This file describes what was built,
> how to run and use it in its current state, how other applications and agents connect to it, and what
> is still open. Repository: `git@github.com:o47o/manthanRAG.git`, branch `main`.

---

## Contents

1. [What it does, in one picture](#1-what-it-does-in-one-picture)
2. [Main ideas: collections, API keys, documents](#2-main-ideas-collections-api-keys-documents)
3. [How documents are loaded (ingestion)](#3-how-documents-are-loaded-ingestion)
4. [How a question is answered (retrieval)](#4-how-a-question-is-answered-retrieval)
5. [Using it from another application or agent](#5-using-it-from-another-application-or-agent)
6. [Admin console](#6-admin-console)
7. [Install and run](#7-install-and-run)
8. [Configuration](#8-configuration)
9. [Current deployment on the shared Manthan server](#9-current-deployment-on-the-shared-manthan-server)
10. [Measured quality](#10-measured-quality)
11. [Open items and known limits](#11-open-items-and-known-limits)
12. [Repository layout and tests](#12-repository-layout-and-tests)

---

## 1. What it does, in one picture

```mermaid
flowchart LR
    subgraph Customer["Customer side"]
        APP["Customer app / AI agent"]
        CLLM["Customer's own LLM<br/>(writes the answer)"]
    end

    subgraph RAG["Manthan RAG (this repo)"]
        API["API<br/>FastAPI :8000"]
        W["Ingestion worker<br/>Celery"]
        UI["Admin console<br/>Next.js :3000"]
        R[("Redis<br/>job queue")]
        N[("Neo4j<br/>knowledge graph<br/>(optional)")]
        WV[("Glossary pages<br/>/data/wiki")]
    end

    subgraph Ext["Shared services"]
        PG[("Postgres + pgvector<br/>schema manthan_rag")]
        ST[("File storage<br/>Supabase bucket or local disk")]
        LLM["OpenAI-compatible LLM<br/>(used by the service itself)"]
    end

    APP -- "POST /api/v1/retrieve<br/>(API key)" --> API
    API -- "passages + sources" --> APP
    APP -- "question + passages" --> CLLM
    UI --> API
    API --> PG
    API --> N
    API --> WV
    API -- "upload" --> ST
    API -- "queue job" --> R
    R --> W
    W --> PG
    W --> ST
    W --> N
    W --> LLM
    API --> LLM
```

The service uses an LLM of its own for its **internal** steps: reading pictures and tables during loading,
choosing the right document for a question, and routing a question to the right stores. That LLM is
configured with `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL` and can be any OpenAI-compatible endpoint. On the
dev server it is Gemma 4 on the C-DAC AIRAWAT endpoint.

---

## 2. Main ideas: collections, API keys, documents

```mermaid
flowchart TB
    AK["Admin key<br/>(is_admin = true)"] -->|manages| C1
    AK -->|manages| C2
    AK -->|manages| K1
    AK -->|manages| K2

    K1["Scoped key: 'sales-bot'<br/>collection_ids = [9]"] -->|can read and upload| C1
    K2["Scoped key: 'plant-agent'<br/>collection_ids = [10]"] -->|can read and upload| C2

    C1["Collection 9<br/>Sales Data"] --> D1["118 documents"]
    C2["Collection 10<br/>Manufacturing"] --> D2["103 documents"]

    K1 -. "403 / 404: never sees" .-> C2
```

- **Collection**: a named group of documents. It is the access boundary.
- **API key**: either an **admin key** (manages collections and keys and sees everything) or a **scoped key**
  that sees only the collections it lists. Give the customer application a scoped key.
  Keys are stored only as a SHA-256 hash, so a key is shown **once**, when it is created.
- **Document**: one uploaded file. Identity = file name + collection. Uploading the same bytes again is
  skipped (`already_current`). Changed bytes become a new **version**, and the new version replaces the old
  one only when it finishes loading.

Security rule: every search is limited to the key's documents **before** ranking. A final check also drops any
passage that falls outside the key's scope. This rule covers the knowledge-graph expansion too (a leak there was found and
fixed on 23 Nov).

---

## 3. How documents are loaded (ingestion)

```mermaid
flowchart LR
    U["Upload<br/>POST /ingest/pipeline<br/>or admin console"] --> H{"Same name +<br/>same bytes?"}
    H -- yes --> SKIP["already_current<br/>(nothing stored)"]
    H -- no --> S["Store original file<br/>(bucket / disk)"]
    S --> Q["Queue job<br/>(Redis)"]
    Q --> P["Parse<br/>Docling layout + tables<br/>Tesseract OCR for scans"]
    P --> E["Enrich (LLM)<br/>picture reading, table re-read,<br/>document type, periods"]
    E --> C["Chunk + embed<br/>e5-large-v2, 1024 dims"]
    C --> DB["Write stores<br/>text, tables, rows, cells,<br/>clauses, research, images"]
    DB --> REC["Records<br/>ids, dates, amounts"]
    DB --> G["Graph (optional)<br/>entities + relationships<br/>into Neo4j"]
    REC --> DONE["completed<br/>(new version becomes active)"]
    G --> DONE
```

- Supported files: PDF, DOCX, PPTX, XLSX, CSV, TXT, MD, JPG/PNG (up to `MAX_UPLOAD_SIZE_MB`, default 100).
  `.doc` (old Word) is **not** supported.
- Speed on the dev server (one document at a time, CPU only): about **9 minutes per document** on average.
  Large scanned PDFs take 10–25 minutes. 118 Sales files took 18 h 20 min.
- Progress: `GET /api/v1/ingest/status/{job_id}`, or the **Pipelines** page of the admin console.
- An admin key can load a document again with `POST /api/v1/ingest/documents/{id}/reprocess`.
- An admin key can rebuild the knowledge graph of one document with `POST /api/v1/graph/rebuild/{id}`.

---

## 4. How a question is answered (retrieval)

```mermaid
flowchart TB
    Q["POST /api/v1/retrieve<br/>query, top_k, ..."] --> A["Check API key<br/>allowed documents = key's collections"]
    A --> GL["Glossary (optional)<br/>approved terms add synonyms<br/>and related words"]
    GL --> SC["Question scope<br/>1. report / document id<br/>2. document name or acronym<br/>3. period (Q2 2026, FY2025...)<br/>4. document type"]
    SC --> PK{"Model document picker<br/>(LLM, unless an id was given)"}
    PK -- "picks document(s)" --> NAR["Narrowed scope"]
    PK -- "two kinds fit" --> CH["scope.choices<br/>(app may ask the user)"]
    PK -- "general question" --> ALL["All allowed documents"]
    CH --> NAR
    NAR --> M{"Short named document?<br/>(≤ 2 docs, ≤ 22,000 chars)"}
    ALL --> M
    M -- yes --> FD["mode = full_document<br/>every passage and table,<br/>in page order"]
    M -- no --> HY["mode = ranked<br/>keyword + vector search<br/>over text, research, table,<br/>clause, image stores + graph"]
    HY --> RR["Rerank<br/>cross-encoder"]
    RR --> ADD["Add what the search missed<br/>complete tables (companion),<br/>figure tables, exact-id passages"]
    ADD --> GUARD["Final guard<br/>drop anything outside scope"]
    FD --> GUARD
    GUARD --> OUT["Response<br/>hits[], mode, scope, glossary, timings"]
```

What each step does:

| Step | What it does | Setting |
|---|---|---|
| Glossary | Matches the question against approved business terms in the key's collections. Synonyms and related terms are added to the search text, and the matched terms come back in `glossary` | `GLOSSARY_ENABLED`, per call `use_glossary` |
| Question scope | Narrows the search when the question names a report id, a document (also by acronym, e.g. "POSC report"), a period, or a document type | per call `auto_scope` |
| Document picker | The LLM sees short cards of up to 20 likely documents and picks one or more, asks back (`scope.choices`), or searches everything. If the LLM is slow or down, the rules decide | `DOC_PICKER_ENABLED`, per call `use_doc_picker` |
| Period questions | When only a period is named and several kinds of report share it, all of them are searched (not one guessed) | `DOC_PICKER_PERIOD_SEARCH_ALL` |
| Exact ids | Documents holding an id the question writes (e.g. `INV-2025-54982`) join the scope, and their passages come first | `RETRIEVE_EXACT_ID_*` |
| Whole document | A short document the question names comes back whole | per call `full_document` |
| Ranked search | Keyword + vector search, merged and reranked. The text and research stores are always searched together | `RETRIEVE_TEXT_STORES_TOGETHER` |
| Query rewriting | `original` searches the question as asked (fastest). `rewrite` lets the LLM rewrite it first (best scores on our tests, see section 10). `both` searches both | `QUERY_REWRITE_MODE` |
| Extra tables | A table cut by chunking is replaced by the whole table, a table a passage refers to is added next to it, and for figure questions the best-matching table of the top documents is added | per call `add_related_tables` |

`top_k` is **not a hard limit**. Whole-document mode returns every passage of the document, and added tables
come on top of the ranked hits.

---

## 5. Using it from another application or agent

Anything that can make an HTTPS call can use the service. There is no SDK; the API is plain JSON.

### 5.1 Steps for a new consumer

1. An admin creates a **collection** and loads the documents (admin console → Upload).
2. An admin creates a **scoped API key** for that collection (admin console → API keys) and gives it to the
   consumer's owner. The key is shown once.
3. The consumer calls `POST /api/v1/retrieve` with the header `X-API-Key: mrag_...`.
4. The consumer passes the returned passages to its own LLM, with an instruction to answer only from them
   and cite document and page.

### 5.2 How an agent uses it

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Agent as Customer agent / app
    participant RAG as Manthan RAG /retrieve
    participant LLM as Customer's LLM

    User->>Agent: "What was the Q2 2026 revenue variance for EMEA?"
    Agent->>RAG: POST /api/v1/retrieve {query, top_k: 10,<br/>previous_report_family}
    RAG-->>Agent: hits[] (text, table_markdown, document, page),<br/>mode, scope (choices, report_family)
    alt scope.choices is not empty
        Agent->>User: "Which report do you mean: A or B?"
        User->>Agent: "B"
        Agent->>RAG: same query + report_family = "B"
        RAG-->>Agent: hits[] from report B
    end
    Agent->>LLM: system: answer only from these passages, cite [document, page]<br/>user: question + passages
    LLM-->>Agent: answer with citations
    Agent->>User: answer + sources
    Note over Agent: keep scope.report_family and send it as<br/>previous_report_family on the next question
```

### 5.3 Minimal call (curl)

```bash
curl -s https://<host>/api/v1/retrieve \
  -H "X-API-Key: $MANTHAN_RAG_KEY" \
  -H "Content-Type: application/json" \
  -d '{"query": "What was the book-to-bill ratio in February 2026?", "top_k": 8}'
```

### 5.4 Python: retrieve, then answer with your own LLM

```python
import os, requests
from openai import OpenAI   # any OpenAI-compatible client

RAG_URL = os.environ["MANTHAN_RAG_URL"]          # e.g. https://rag.example.com
RAG_KEY = os.environ["MANTHAN_RAG_KEY"]          # scoped key, never an admin key
llm = OpenAI()                                   # the customer's own model

def retrieve(question, previous_family=None, report_family=None, top_k=8):
    r = requests.post(
        f"{RAG_URL}/api/v1/retrieve",
        headers={"X-API-Key": RAG_KEY},
        json={"query": question, "top_k": top_k,
              "previous_report_family": previous_family,
              "report_family": report_family},
        timeout=90,                              # ranked search takes ~5-20 s
    )
    r.raise_for_status()
    return r.json()

def as_context(hits):
    parts = []
    for h in hits:
        doc = (h["document"] or {}).get("name") or "knowledge graph"
        body = h.get("table_markdown") or h["text"]
        parts.append(f"[{doc}, page {h.get('page')}]\n{body}")
    return "\n\n---\n\n".join(parts)

def answer(question, state):
    res = retrieve(question, previous_family=state.get("family"))
    if res["scope"]["choices"]:
        # Ask the user which report they mean, then call retrieve(question, report_family=<label>)
        return {"ask": [c["label"] for c in res["scope"]["choices"]]}
    state["family"] = res["scope"].get("report_family")
    msg = llm.chat.completions.create(
        model="your-model",
        messages=[
            {"role": "system", "content": "Answer only from the passages. Cite [document, page]. "
                                          "If the passages do not contain the answer, say so."},
            {"role": "user", "content": f"Question: {question}\n\nPassages:\n{as_context(res['hits'])}"},
        ],
    )
    return {"answer": msg.choices[0].message.content,
            "sources": [(h["document"] or {}).get("name") for h in res["hits"]]}
```

### 5.5 As a tool for an LLM agent (function calling)

Expose `/retrieve` as one tool. The agent decides when to search. Your code makes the HTTP call and returns
the hits as the tool result.

```json
{
  "type": "function",
  "function": {
    "name": "search_company_documents",
    "description": "Search the company's documents (reports, policies, contracts, logs). Returns passages with document name and page. Use it for any question about company figures, rules or records. Quote ids, periods and report names exactly as the user wrote them.",
    "parameters": {
      "type": "object",
      "properties": {
        "query": {"type": "string", "description": "The question, in full sentences, with any id, period or report name."},
        "top_k": {"type": "integer", "default": 8, "minimum": 1, "maximum": 50},
        "report_family": {"type": "string", "description": "Only when the user chose a report after a 'which report?' question."}
      },
      "required": ["query"]
    }
  }
}
```

This works the same way in LangChain, LlamaIndex, Semantic Kernel, the OpenAI / Anthropic SDKs or any other agent
framework. Each of them needs only a small wrapper that makes the HTTP call above. For LangChain, subclass
`BaseRetriever` and return one `Document(page_content=hit["text"], metadata=hit["document"] | {"page": hit["page"]})`
per hit.

### 5.6 MCP and A2A

These are **not built**. We discussed them on 25 Nov and recommended REST now, MCP when an agent customer
asks for it, and A2A only on demand. An MCP server would be a small separate process (about 50 lines with the
official MCP Python SDK) that exposes one tool, `search_company_documents`, and calls `/retrieve` with a scoped key.
No change to this service is needed.

### 5.7 Rules for consumers

- **Use a scoped key** per application, never the admin key. Revoke a key with `POST /api/v1/admin/keys/{id}/revoke`.
  A revoke takes effect within 30 seconds.
- **Set a long timeout** (60–90 s). Typical calls take 2–20 s: whole-document answers about 2 s, ranked
  searches 5–20 s. The time depends mostly on the internal LLM.
- **Keep citations.** Every hit carries `document.name`, `page` and `store`. Graph hits (`store = "graph"`)
  have no document.
- **Use `table_markdown` when present.** It is the clean table, and `text` is the same table as rows.
- **Handle `scope.choices`.** Ask the user, or ignore it: the hits still come from all candidate reports.
- **Send `previous_report_family`** in a conversation, so that follow-up questions stay on the same report.
- **Read `scope.note`.** It holds one sentence for the user, for example when a period filter matched nothing and was dropped.

### 5.8 Endpoint summary

Full reference with every field: [`docs/API.md`](docs/API.md). Interactive Swagger: `/api/docs`.

| Who | Method and path | Purpose |
|---|---|---|
| anyone | `GET /api/v1/health` | Health check (no key) |
| any key | `POST /api/v1/retrieve` | **The consumer endpoint** |
| any key | `POST /api/v1/ingest/pipeline` | Upload files into a collection (multipart: `name`, `collection_id`, `files`) |
| any key | `GET /api/v1/ingest/status/{job_id}` | Loading progress |
| any key | `GET /api/v1/documents`, `GET/DELETE /api/v1/documents/{id}`, `GET /api/v1/documents/{id}/chunks` | Documents within the key's scope |
| admin | `GET/POST/PATCH /api/v1/admin/collections` | Collections |
| admin | `GET/POST /api/v1/admin/keys`, `POST /api/v1/admin/keys/{id}/revoke` | API keys |
| admin | `POST /api/v1/ingest/documents/{id}/reprocess` | Load one document again |
| admin | `POST /api/v1/graph/rebuild/{document_id}` | Rebuild one document's graph |

---

## 6. Admin console

A Next.js web app (`admin-ui/`). You sign in with an **admin key**.

| Page | Use |
|---|---|
| Collections | Create, rename, deactivate; see document counts |
| API keys | Create admin or scoped keys (the key is shown once), revoke |
| Upload | Pick a collection, drop files **or whole folders** (subfolders included) |
| Pipelines | Upload runs and per-document progress, cancel a run |
| Documents | Status, type, periods, version, passages per store |
| Retrieve | Try a question as a given key and see the exact hits an application would get |

**Glossary.** The admin console has no glossary page yet. Terms are markdown files in the `wiki` volume
(`/data/wiki/glossary/<Collection>/<slug>.v<N>.md`, with YAML front matter: `term`, `definition`,
`synonyms`, `abbreviations`, `domains` = collection names, `status`, `related`). Only pages with
`status: approved` are used. The Manufacturing collection holds 72 approved terms, which were copied from the
platform's "Semiconductor Operations" glossary.

---

## 7. Install and run

### 7.1 Customer install (fresh server)

Requirements: Docker with Compose, about 16 GB RAM, Postgres with the `vector` and `pg_trgm` extensions, and an
OpenAI-compatible LLM endpoint. The model download needs internet once.

```bash
cp backend/.env.example backend/.env       # fill DATABASE_URL, LLM_*, storage (see section 8)
docker compose build
docker compose --profile tools run --rm models     # one-time model download
docker compose --profile tools run --rm migrate    # create the database schema
docker compose up -d                               # api 127.0.0.1:8000, worker, redis, admin-ui 127.0.0.1:3000
docker compose exec api python scripts/create_api_key.py --name "Install admin" --admin
```

Then sign in to the admin console with the printed key, create a collection, upload documents, and create a
scoped key for each application.

Optional knowledge graph: put `NEO4J_ENABLED=true` and `NEO4J_PASSWORD=...` in the `.env` **next to
`docker-compose.yml`** (not in `backend/.env`), then start with `docker compose --profile graph up -d`.

Both ports listen on **localhost only**. To serve other machines, put a reverse proxy with HTTPS in front
of port 8000 (and port 3000 for the console), or use an SSH tunnel.

### 7.2 Developer stack on the shared Manthan server

```bash
cd ~/manthanRAG_v1
sudo docker compose -f docker-compose.yml -f docker-compose.dev.yml --profile graph up -d --build redis neo4j api worker admin-ui
curl 127.0.0.1:8100/api/v1/health
```

- API on `127.0.0.1:8100` (Swagger `/api/docs`), console on `127.0.0.1:3100`. From a PC, use an SSH tunnel (PuTTY:
  Connection → SSH → Tunnels, Local `8100 → 127.0.0.1:8100` and `3100 → 127.0.0.1:3100`).
- Code is **baked into the image**. After a code change, rebuild the image (`up -d --build --no-deps api` / `worker`). A restart alone does not pick up the change.
  A change to `backend/.env` needs the container to be **recreated** (`up -d --no-deps api`).
- Stop the worker gently so that the current document finishes: `sudo docker stop -t 1800 manthan-rag-worker-1`.

---

## 8. Configuration

`backend/.env` (template `backend/.env.example`). Environment variables override the file.

| Key | Purpose |
|---|---|
| `DATABASE_URL`, `DB_SCHEMA` | Postgres with pgvector; this service's own schema (default `manthan_rag`). The service **refuses to start** on `tracopp`, `tracopp_v2` or `public` |
| `SUPABASE_URL`, `SUPABASE_SERVICE_KEY`, `STORAGE_BUCKET` | File storage. Leave the URL and key empty to store files on local disk (`storage` volume) |
| `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` | The service's internal LLM (OpenAI-compatible; base URL only, `/chat/completions` is added) |
| `EMBEDDING_MODEL`, `RERANKER_NAME`, `HF_HUB_OFFLINE` | `intfloat/e5-large-v2`, `cross-encoder/ms-marco-MiniLM-L-6-v2`; offline after the one-time download |
| `QUERY_REWRITE_MODE` | `original` (code default), `rewrite` or `both`. See section 10 |
| `DOC_PICKER_ENABLED`, `DOC_PICKER_TIMEOUT_SECONDS` | Model document picker (on, 45 s) |
| `RETRIEVE_MAX_TOP_K`, `RETRIEVE_FULL_DOC_MAX_DOCS`, `RETRIEVE_FULL_DOC_MAX_CHARS` | 50, 2, 22000 |
| `GLOSSARY_ENABLED`, `GLOSSARY_MAX_TERMS`, `WIKI_VAULT_DIR` | Glossary on, 3 terms per question, pages in `/data/wiki` |
| `MULTI_HOP_MAX_RELATED_DOCS` | Graph related-document expansion (default 0 = off) |
| `AGENTIC_RAG_ENABLED`, `AGENTIC_MAX_LOOPS` | The engine re-checks weak results with the LLM (on, 2 loops) |
| `MAX_UPLOAD_SIZE_MB`, `WORKER_CONCURRENCY` (compose) | 100 MB; documents loaded in parallel (dev = 1) |
| `NEO4J_ENABLED`, `NEO4J_PASSWORD` (compose `.env`) | Optional knowledge graph |

---

## 9. Current deployment on the shared Manthan server

The dev install runs on the Manthan AWS server, next to the **production** Manthan platform (`datamind-*`
containers). Never stop or change the production containers.

| Container | Port | Memory cap | Role |
|---|---|---|---|
| `manthan-rag-api-1` | 127.0.0.1:8100 | 2.5 GB | API |
| `manthan-rag-worker-1` | — | 3.5 GB | Ingestion, one document at a time |
| `manthan-rag-admin-ui-1` | 127.0.0.1:3100 | 512 MB | Admin console |
| `manthan-rag-redis-1` | — | — | Job queue |
| `manthan-rag-neo4j-1` | — | 1.5 GB | Own knowledge graph (the platform's Neo4j is never shared) |

- Image `manthan-rag:dev` = this repo's code on top of the platform's RAG image (same Python packages). Model
  files come from the platform's volumes, mounted **read-only**.
- Database: the shared Supabase project, **own schema `manthan_rag`**, own bucket `manthan-rag-docs`. Never
  point this service at `tracopp_v2` or the bucket `rag-documents`.
- Secrets are in `backend/.env` and the root `.env` (both root-owned, mode 600, not in git).
- Internal LLM: Gemma 4 (`Gemma4-26B-A4B-AWQ`) on C-DAC AIRAWAT, the same endpoint as the platform.
- **`QUERY_REWRITE_MODE=rewrite`** is set in the dev `backend/.env` (line 44) since 30 Nov. The code default is still `original`.

Data loaded:

| Collection | Id | Documents | Notes |
|---|---|---|---|
| Sales Data | 9 | 118 | All completed; graph built |
| Manufacturing | 10 | 103 | All completed; graph built; 72 approved glossary terms |
| E2E Compliance / E2E Other | 5 / 6 | 4 | End-to-end test data, can be deleted |

Test keys still active: `retrieval-test-sales` (collection 9), `retrieval-test-manufacturing` (collection 10, id 13),
`e2e-admin`, `e2e-A`, `e2e-B`, `tunnel test`. Revoke them when testing is over. The test kit (question sets,
expected facts and scripts) is kept outside the repo in `~/manthanRAG_eval/`.

---

## 10. Measured quality

Each question in the two sets has a list of expected facts. A question counts as **fully answered** when
every expected fact appears in the returned passages, with `top_k = 5` for Manufacturing and the default for Sales.

| Run (date) | Code | Rewrite mode | Manufacturing 40<br/>facts / 339, fully answered | Sales 40<br/>facts / 144, fully answered | Median time (Mfg) |
|---|---|---|---|---|---|
| First run (25 Nov) | 678ca2d | rewrite | 264, 25 | 137, 36 (23 Nov) | 8.3 s |
| Fix 1: text + research together (25 Nov) | before round 1 port | rewrite | 285, 29 | 132, 35 | 8.8 s |
| Round 1 port (27 Nov) | 3bc2242 | original | 274, 27 | 134, 35 | 4.3 s |
| Option "both" (30 Nov, two runs) | 3bc2242 | both | 276, 26 (both runs) | 134, 35 | 8–12 s |
| **Option "rewrite" (30 Nov)** | **3bc2242** | **rewrite** | **287, 28** | **137, 36** | 9.4 s |

What the runs show:

- On the current code, `rewrite` gave the best result on both sets. `original` is about twice as fast but
  loses facts on two-part questions (Manufacturing Q4 and Q28). `both` gives the same result every run and does not help.
- On the platform's own documents, `rewrite` measured **worst** (right document in the top 10 for 17 of 26
  questions, against 21 for `original`). The best mode depends on the documents, so measure on each customer's documents.
- Still failing on Manufacturing: wrong passage of the right document (Q30, Q38, Q39), facts only in scanned
  pictures (Q5, Q15, Q32, Q37), and a comparison question that loses one side (Q35).
- Sales Q33's expected answer in the test sheet is wrong. Its figures belong to the Shipment Performance May 2026
  report, not the POSC report.

Decision left open: make `rewrite` the code default, or keep it as an `.env` setting per install.

---

## 11. Open items and known limits

| Area | Item |
|---|---|
| Release blocker | **PyMuPDF is AGPL-3.0.** It must be replaced or licensed before the service ships to a customer |
| Access | No public HTTPS route; the service listens on localhost only. A proxy (for example a `/rag/` route) is still to be set up |
| Glossary | No API routes or admin page for glossary terms yet; terms are edited as files |
| Latency | Ranked searches take 5–20 s, mostly because of the engine's LLM steps (agentic re-check, routing, picker). A "fast mode" without them was planned and not built |
| LLM dependency | Loading needs the LLM. During an LLM outage, retrieval still answers but its quality drops (the picker falls back to rules, and the agentic and routing steps fail), so measure only when the LLM is up |
| `top_k` | Not a hard limit (whole documents and added tables come on top) |
| Research store | 14 Manufacturing documents sit only in the "research" store. Exact-id lookup and record extraction read only the text and table stores |
| Tables | 13 tables logged `ON CONFLICT DO UPDATE command cannot affect row a second time` in `table_cell_store` (non-fatal) |
| Settings | `TABLE_VLM_RECONSTRUCT` is defined but never read, so the LLM table re-read always runs |
| Uploads | The folder path is not stored. The same file name in two folders of one collection shares one identity. `.doc` is not supported |
| Memory | One large scanned PDF was OOM-killed at the worker's 3.5 GB cap (reprocessed fine). Keep worker concurrency at 1 on a shared 16 GB host |
| Platform parity | Round 2 port not done (document cards, newer name matching, rank matched documents first instead of excluding). Fixes made here that the platform should take back are listed in [`docs/PARITY.md`](docs/PARITY.md). The same graph-extraction cut-off bug (`max_tokens=768`) still exists in the platform |
| Later phases | Licence check, signed image links, opt-in telemetry, support access |
| Clean-up | Revoke test keys; delete E2E collections 5 and 6 |

---

## 12. Repository layout and tests

```
backend/
  app/api/auth.py                 API keys, collection scope
  app/api/routes/retrieve.py      POST /api/v1/retrieve (the consumer endpoint)
  app/api/routes/admin.py         collections and keys (admin key only)
  app/api/routes/ingestion.py     uploads, job status, pipelines, reprocess
  app/api/routes/documents.py     documents and their passages
  app/services/scope/             question scope, document picker, whole-document read,
                                  extra tables, exact ids, glossary lookup
  app/services/                   engine: parsing, chunking, embedding, hybrid search,
                                  rerank, agentic loop, graph, records
  app/wiki_vault/vault.py         glossary page store (copy of the platform's)
  db/schema/                      install SQL (scripts/migrate.py applies it)
  scripts/create_api_key.py       create a key from the server shell
  scripts/download_models.py      one-time model download
admin-ui/                         Next.js admin console
docker-compose.yml                customer install
docker-compose.dev.yml            overlay for the shared dev server
docs/API.md                       API reference
docs/PARITY.md                    differences from the platform, port-back list
docs/manthan_standalone_rag_plan.md   original build plan
scripts/parity_check.py           list files that differ from the platform engine
```

Tests (from `backend/`):

```bash
python -m pytest tests/test_doc_scope.py tests/test_doc_picker.py tests/test_passages.py tests/test_glossary.py -q   # no database
RUN_DB_TESTS=1 python -m pytest tests/test_auth_scope.py -q    # writes to DB_SCHEMA and cleans up
```

On the dev server, run the tests inside the image with no network:
`sudo docker run --rm --network none --entrypoint python -v $PWD:/srv/manthan-rag -w /srv/manthan-rag manthan-rag:dev -m pytest tests -q`.
The chunker, embedding and migration tests fail there because the run has no models and no database.
