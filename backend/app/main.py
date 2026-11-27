import asyncio
import concurrent.futures
import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.core.logging import setup_logging
from app.core.tracing import setup_tracing
from app.api.auth import require_admin
from app.api.routes import admin, documents, health, ingestion, query, retrieve, graph as graph_routes

setup_logging()
logger = logging.getLogger(__name__)

# Workers for asyncio.to_thread() calls (DB retrieval + reranker).
# Sized small: each blocked thread holds memory; 6 covers burst concurrency
# without exhausting a development machine.
_QUERY_THREAD_POOL_SIZE = 6


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Pre-create the thread pool and warm all threads NOW — before any model
    # loads into this process.
    #
    # On Windows, each thread reserves ~1 MB of stack space from the page file.
    # If we defer thread creation until the first request (by which point the
    # BGE model has loaded 1.3 GB), there may not be enough page-file space left
    # → OS error 1455 "paging file too small".  Creating threads first (costs
    # ~6 MB total) while virtual memory is still plentiful avoids this entirely.
    #
    # BGE / reranker still load lazily on the first real query — we deliberately
    # do NOT pre-warm them here because PyTorch model loading holds the GIL and
    # would starve the event loop during the 30-60 s load window.
    loop = asyncio.get_running_loop()
    pool = concurrent.futures.ThreadPoolExecutor(
        max_workers=_QUERY_THREAD_POOL_SIZE,
        thread_name_prefix="manthan-query",
    )
    # Submit trivial tasks to every worker slot so all threads are spawned now.
    futures = [pool.submit(lambda: None) for _ in range(_QUERY_THREAD_POOL_SIZE)]
    concurrent.futures.wait(futures, timeout=10)
    loop.set_default_executor(pool)
    logger.info("Query thread pool ready (%d threads pre-created)", _QUERY_THREAD_POOL_SIZE)

    # Warm BGE embedder + cross-encoder reranker ON THE MAIN THREAD now.
    # torch/OpenMP must initialize on the main thread; lazy-loading these inside
    # an asyncio.to_thread() worker on the first query segfaults the process on
    # CPU. Loading here (blocking startup ~30-60s) makes query-time calls reuse
    # the already-initialized models. Non-fatal: a failure logs and continues.
    try:
        from app.services import embedding_service
        embedding_service._get_model()
        logger.info("BGE embedder warmed (main thread)")
    except Exception as _emb_exc:
        logger.warning("Embedder warmup failed (non-fatal): %s", _emb_exc)
    try:
        from app.services import reranker_service
        reranker_service.warmup()
        logger.info("Reranker warmed (main thread)")
    except Exception as _rr_exc:
        logger.warning("Reranker warmup failed (non-fatal): %s", _rr_exc)

    # Glossary term vectors (background; a question never waits for them).
    from app.services.scope import glossary
    glossary.warm()

    # Ensure Neo4j GraphRAG schema (constraints + indexes) on startup.
    # Idempotent: no-op when graph is disabled or unavailable.
    if settings.NEO4J_ENABLED:
        try:
            from app.services import graph_service
            graph_service.ensure_schema()
            logger.info("Neo4j GraphRAG schema initialization attempted")
        except Exception as _schema_exc:
            logger.warning("Neo4j schema init failed (non-fatal): %s", _schema_exc)

    # Verify the full-text (tsvector) columns the keyword half of hybrid search
    # depends on. Without migration 011, keyword_search() silently no-ops and
    # hybrid retrieval quietly degrades to semantic-only — surface that loudly.
    # Only checked when keyword search can actually run on the query path.
    _keyword_active = settings.HYBRID_SEARCH_ENABLED and (
        settings.HYBRID_IN_CLASSIC_PATH or settings.AGENTIC_RAG_ENABLED
    )
    if _keyword_active:
        try:
            from app.services import hybrid_search_service
            missing = hybrid_search_service.verify_fulltext_columns()
            if missing:
                logger.warning(
                    "HYBRID SEARCH DEGRADED: full-text tsvector columns missing (%s). "
                    "Keyword retrieval is INACTIVE — hybrid search is running "
                    "semantic-only. Apply migration 011_fulltext_search.sql in "
                    "Supabase to enable the keyword half.",
                    ", ".join(missing),
                )
            else:
                logger.info("Hybrid keyword search: all tsvector columns present.")
        except Exception as _tsv_exc:
            logger.warning("tsvector column verification failed (non-fatal): %s", _tsv_exc)

    yield

    pool.shutdown(wait=False)

    # Close Neo4j driver on shutdown
    try:
        from app.services import graph_service
        graph_service.close()
    except Exception:
        pass


app = FastAPI(
    title="Manthan RAG API",
    description=(
        "Self-hosted retrieval service. Ingest documents into collections, then call "
        "POST /api/v1/retrieve to get the top-N passages for a question. Authenticate "
        "with an API key in the X-API-Key header."
    ),
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    lifespan=lifespan,
)

setup_tracing(app)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Public (no key): health only.
app.include_router(health.router, prefix="/api/v1")
# Customer API (any valid key, scoped to the key's collections inside each route).
app.include_router(retrieve.router, prefix="/api/v1", tags=["retrieve"])
app.include_router(ingestion.router, prefix="/api/v1/ingest", tags=["ingestion"])
app.include_router(documents.router, prefix="/api/v1/documents", tags=["documents"])
# Admin key only: key/collection management, raw engine query (admin UI), graph tools.
app.include_router(admin.router, prefix="/api/v1/admin", tags=["admin"])
app.include_router(query.router, prefix="/api/v1/admin", tags=["admin"],
                   dependencies=[Depends(require_admin)])
app.include_router(graph_routes.router, prefix="/api/v1/graph", tags=["admin"],
                   dependencies=[Depends(require_admin)])


@app.get("/", include_in_schema=False)
def root():
    return {"service": "Manthan RAG API", "version": "1.0.0", "docs": "/api/docs"}
