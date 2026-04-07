"""
Search engine — semantic search with permission filtering and TTFT metrics.
"""

import time
import logging
from dataclasses import dataclass, field

import chromadb

from desk.config import settings
from desk.embedder import embed_query
from desk.permissions import get_accessible_scopes

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """A single search result."""
    file_path: str
    file_name: str
    chunk_text: str
    similarity_score: float
    scope: str
    chunk_index: int
    file_extension: str


@dataclass
class SearchMetrics:
    """TTFT and performance metrics for a search query."""
    t_embed_ms: float = 0.0       # Time to embed query
    t_search_ms: float = 0.0      # Time for vector similarity search
    t_filter_ms: float = 0.0      # Time for permission filtering
    t_total_ms: float = 0.0       # End-to-end time
    results_before_filter: int = 0
    results_after_filter: int = 0


@dataclass
class SearchResponse:
    """Complete search response with results and metrics."""
    query: str
    results: list[SearchResult]
    metrics: SearchMetrics


class DeskSearch:
    """
    Semantic search engine with permission-scoped retrieval.
    """

    def __init__(self):
        self._chroma_client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
        self._collection = self._chroma_client.get_or_create_collection(
            name=settings.chroma_collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._query_history: list[SearchMetrics] = []

    def search(
        self,
        query: str,
        scope: str = "confidential",
        top_k: int = 10,
    ) -> SearchResponse:
        """
        Perform semantic search with permission filtering.

        Args:
            query: Natural language search query.
            scope: Requester's permission scope (filters results).
            top_k: Maximum number of results to return.

        Returns:
            SearchResponse with results and TTFT metrics.
        """
        metrics = SearchMetrics()
        t_start = time.perf_counter()

        # Step 1: Embed the query
        query_embedding, embed_time = embed_query(query)
        metrics.t_embed_ms = embed_time * 1000

        # Step 2: Vector similarity search
        t_search_start = time.perf_counter()

        # Get accessible scopes for permission filtering
        accessible_scopes = get_accessible_scopes(scope)

        # Query ChromaDB with scope filter
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k * 3, 100),  # Over-fetch to account for filtering
            include=["documents", "metadatas", "distances"],
            where={"scope": {"$in": accessible_scopes}} if len(accessible_scopes) < 4 else None,
        )

        metrics.t_search_ms = (time.perf_counter() - t_search_start) * 1000

        # Step 3: Build and filter results
        t_filter_start = time.perf_counter()

        search_results: list[SearchResult] = []
        if results and results["ids"] and results["ids"][0]:
            metrics.results_before_filter = len(results["ids"][0])

            for i, doc_id in enumerate(results["ids"][0]):
                meta = results["metadatas"][0][i]
                document = results["documents"][0][i]
                distance = results["distances"][0][i]

                # ChromaDB cosine distance → similarity score
                similarity = 1 - distance

                # Permission check (belt + suspenders with the where clause)
                file_scope = meta.get("scope", settings.default_permission_scope)
                if file_scope not in accessible_scopes:
                    continue

                search_results.append(SearchResult(
                    file_path=meta.get("file_path", ""),
                    file_name=meta.get("file_name", ""),
                    chunk_text=document,
                    similarity_score=round(similarity, 4),
                    scope=file_scope,
                    chunk_index=meta.get("chunk_index", 0),
                    file_extension=meta.get("file_extension", ""),
                ))

                if len(search_results) >= top_k:
                    break

        metrics.t_filter_ms = (time.perf_counter() - t_filter_start) * 1000
        metrics.results_after_filter = len(search_results)
        metrics.t_total_ms = (time.perf_counter() - t_start) * 1000

        # Track for aggregate metrics
        self._query_history.append(metrics)

        return SearchResponse(
            query=query,
            results=search_results,
            metrics=metrics,
        )

    def get_aggregate_metrics(self) -> dict:
        """Get aggregate search performance metrics."""
        if not self._query_history:
            return {
                "total_queries": 0,
                "avg_ttft_ms": 0,
                "p50_ttft_ms": 0,
                "p95_ttft_ms": 0,
                "avg_embed_ms": 0,
                "avg_search_ms": 0,
                "avg_filter_ms": 0,
            }

        totals = [m.t_total_ms for m in self._query_history]
        totals_sorted = sorted(totals)
        n = len(totals_sorted)

        return {
            "total_queries": n,
            "avg_ttft_ms": round(sum(totals) / n, 2),
            "p50_ttft_ms": round(totals_sorted[n // 2], 2),
            "p95_ttft_ms": round(totals_sorted[int(n * 0.95)], 2),
            "min_ttft_ms": round(totals_sorted[0], 2),
            "max_ttft_ms": round(totals_sorted[-1], 2),
            "avg_embed_ms": round(sum(m.t_embed_ms for m in self._query_history) / n, 2),
            "avg_search_ms": round(sum(m.t_search_ms for m in self._query_history) / n, 2),
            "avg_filter_ms": round(sum(m.t_filter_ms for m in self._query_history) / n, 2),
        }
