"""
Desk API — FastAPI application with search, indexing, and metrics endpoints.
"""

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Query, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel, Field

from desk.config import settings
from desk.indexer import DeskIndexer
from desk.search import DeskSearch
from desk.watcher import DeskWatcher

logger = logging.getLogger(__name__)

# ── Global state ──────────────────────────────────────────────────────────
indexer: DeskIndexer | None = None
search_engine: DeskSearch | None = None
watcher: DeskWatcher | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize components on startup, clean up on shutdown."""
    global indexer, search_engine, watcher

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    logger.info("Starting Desk...")
    logger.info(f"Watch directories: {settings.watch_directories}")
    logger.info(f"Embedding model: {settings.embedding_model}")

    indexer = DeskIndexer()
    search_engine = DeskSearch()
    watcher = DeskWatcher()

    # Start file watcher
    try:
        watcher.start()
        logger.info("File watcher started.")
    except Exception as e:
        logger.warning(f"File watcher failed to start: {e}")

    yield

    # Shutdown
    if watcher:
        watcher.stop()
    logger.info("Desk stopped.")


app = FastAPI(
    title="Desk",
    description=(
        "Local context search engine with permission-aware retrieval. "
        "Indexes your desktop files into semantic embeddings and provides "
        "fast, permission-scoped search via API."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

# ── Static files ──────────────────────────────────────────────────────────
static_dir = Path(__file__).parent.parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


# ── Request/Response models ───────────────────────────────────────────────
class SearchRequest(BaseModel):
    query: str = Field(..., description="Natural language search query", min_length=1)
    scope: str = Field(
        default="confidential",
        description="Requester permission scope: public, team, personal, confidential",
    )
    top_k: int = Field(default=10, description="Maximum results to return", ge=1, le=100)


class IndexRequest(BaseModel):
    directories: list[str] | None = Field(
        default=None,
        description="Directories to index. Defaults to configured watch directories.",
    )


class PermissionRuleRequest(BaseModel):
    directory: str = Field(..., description="Directory path (supports ~ for home)")
    scope: str = Field(..., description="Permission scope: public, team, personal, confidential")


# ── HTML UI ───────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    """Serve the web UI."""
    html_path = Path(__file__).parent.parent / "static" / "index.html"
    if html_path.exists():
        return HTMLResponse(content=html_path.read_text())
    return HTMLResponse(content="<h1>Desk</h1><p>Static files not found. Place index.html in /static/</p>")


# ── Search endpoints ─────────────────────────────────────────────────────
@app.post("/api/search")
async def search(request: SearchRequest):
    """
    Perform semantic search across indexed files.

    Returns results filtered by the requester's permission scope,
    along with detailed TTFT metrics.
    """
    if not search_engine:
        raise HTTPException(status_code=503, detail="Search engine not initialized")

    response = search_engine.search(
        query=request.query,
        scope=request.scope,
        top_k=request.top_k,
    )

    return {
        "query": response.query,
        "results": [
            {
                "file_path": r.file_path,
                "file_name": r.file_name,
                "chunk_text": r.chunk_text,
                "similarity_score": r.similarity_score,
                "scope": r.scope,
                "chunk_index": r.chunk_index,
                "file_extension": r.file_extension,
            }
            for r in response.results
        ],
        "metrics": {
            "t_embed_ms": round(response.metrics.t_embed_ms, 2),
            "t_search_ms": round(response.metrics.t_search_ms, 2),
            "t_filter_ms": round(response.metrics.t_filter_ms, 2),
            "t_total_ms": round(response.metrics.t_total_ms, 2),
            "results_before_filter": response.metrics.results_before_filter,
            "results_after_filter": response.metrics.results_after_filter,
        },
    }


# ── Index endpoints ──────────────────────────────────────────────────────
@app.post("/api/index")
async def run_indexer(request: IndexRequest):
    """
    Trigger indexing of directories.

    Uses MD5 hash deduplication — only re-indexes changed files.
    """
    if not indexer:
        raise HTTPException(status_code=503, detail="Indexer not initialized")

    stats = indexer.index_directories(request.directories)

    return {
        "files_scanned": stats.files_scanned,
        "files_indexed": stats.files_indexed,
        "files_skipped": stats.files_skipped,
        "files_failed": stats.files_failed,
        "chunks_created": stats.chunks_created,
        "total_time_s": round(stats.total_time, 2),
        "embed_time_s": round(stats.embed_time, 2),
        "details": stats.details,
    }


@app.get("/api/index/stats")
async def index_stats():
    """Get current index statistics."""
    if not indexer:
        raise HTTPException(status_code=503, detail="Indexer not initialized")
    return indexer.get_stats()


@app.delete("/api/index")
async def clear_index():
    """Clear the entire index."""
    if not indexer:
        raise HTTPException(status_code=503, detail="Indexer not initialized")
    indexer.clear_index()
    return {"status": "Index cleared"}


# ── Metrics endpoints ────────────────────────────────────────────────────
@app.get("/api/metrics")
async def search_metrics():
    """
    Get aggregate search performance metrics.

    Includes TTFT percentiles, average embed/search/filter times.
    """
    if not search_engine:
        raise HTTPException(status_code=503, detail="Search engine not initialized")
    return search_engine.get_aggregate_metrics()


# ── Permission endpoints ─────────────────────────────────────────────────
@app.get("/api/permissions/rules")
async def get_permission_rules():
    """Get current permission rules."""
    return {
        "rules": settings.permission_rules,
        "default_scope": settings.default_permission_scope,
    }


@app.post("/api/permissions/rules")
async def add_permission_rule(request: PermissionRuleRequest):
    """Add or update a permission rule for a directory."""
    valid_scopes = ["public", "team", "personal", "confidential"]
    if request.scope not in valid_scopes:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid scope. Must be one of: {valid_scopes}",
        )
    settings.permission_rules[request.directory] = request.scope
    return {"status": "Rule added", "directory": request.directory, "scope": request.scope}


# ── Watcher endpoints ────────────────────────────────────────────────────
@app.get("/api/watcher/status")
async def watcher_status():
    """Get file watcher status."""
    if not watcher:
        return {"running": False}
    return {
        "running": watcher.is_running,
        "pending_changes": len(watcher.get_changes()) if watcher.is_running else 0,
    }
