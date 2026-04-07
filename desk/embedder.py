"""
Embedding pipeline — Gemini 2 embeddings via Google GenAI SDK.

Uses task-type-aware embeddings:
- RETRIEVAL_DOCUMENT for indexing documents
- RETRIEVAL_QUERY for search queries
"""

import logging
import re
import time
from typing import Optional

from google import genai
from google.genai import types
from google.genai.errors import ClientError

from desk.config import settings

logger = logging.getLogger(__name__)

_client: Optional[genai.Client] = None
_SUPPORTED_EMBED_MODELS = (
    "models/gemini-embedding-001",
    "models/gemini-embedding-2-preview",
)
_MAX_RETRIES = 3


def _get_client() -> genai.Client:
    """Lazy-init the Gemini client."""
    global _client
    if _client is None:
        if not settings.gemini_api_key:
            raise ValueError(
                "GEMINI_API_KEY is not set. "
                "Set it in .env or as an environment variable."
            )
        _client = genai.Client(api_key=settings.gemini_api_key)
    return _client


def embed_documents(texts: list[str]) -> tuple[list[list[float]], float]:
    """
    Embed a batch of document texts for indexing.

    Returns (embeddings, elapsed_seconds).
    """
    if not texts:
        return [], 0.0

    client = _get_client()
    start = time.perf_counter()

    # Gemini batch embedding — up to 100 texts per call
    all_embeddings = []
    batch_size = 100

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        result = _embed_content(
            client=client,
            contents=batch,
            task_type="RETRIEVAL_DOCUMENT",
        )
        for emb in result.embeddings:
            all_embeddings.append(emb.values)

    elapsed = time.perf_counter() - start
    logger.info(f"Embedded {len(texts)} documents in {elapsed:.2f}s")
    return all_embeddings, elapsed


def embed_query(text: str) -> tuple[list[float], float]:
    """
    Embed a single query text for search.

    Returns (embedding, elapsed_seconds).
    """
    client = _get_client()
    start = time.perf_counter()

    result = _embed_content(
        client=client,
        contents=text,
        task_type="RETRIEVAL_QUERY",
    )

    elapsed = time.perf_counter() - start
    embedding = result.embeddings[0].values
    logger.info(f"Embedded query in {elapsed:.3f}s")
    return embedding, elapsed


def _embed_content(
    client: genai.Client,
    contents: list[str] | str,
    task_type: str,
):
    """Call Gemini embeddings with a clearer error when the model is unavailable."""
    for attempt in range(_MAX_RETRIES + 1):
        try:
            return client.models.embed_content(
                model=settings.embedding_model,
                contents=contents,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=settings.embedding_dimension,
                ),
            )
        except ClientError as exc:
            if exc.code == 404:
                supported = ", ".join(_SUPPORTED_EMBED_MODELS)
                raise ValueError(
                    f"Embedding model '{settings.embedding_model}' is unavailable. "
                    f"Set EMBEDDING_MODEL to one of: {supported}."
                ) from exc

            if exc.code == 429 and attempt < _MAX_RETRIES:
                delay = _extract_retry_delay_seconds(exc)
                logger.warning(
                    "Gemini embedding rate-limited for task %s; retrying in %.1fs "
                    "(attempt %s/%s)",
                    task_type,
                    delay,
                    attempt + 1,
                    _MAX_RETRIES,
                )
                time.sleep(delay)
                continue

            raise


def _extract_retry_delay_seconds(exc: ClientError) -> float:
    """Best-effort parsing of retry guidance from Gemini API errors."""
    match = re.search(r"retry in ([0-9.]+)s", str(exc), re.IGNORECASE)
    if match:
        return max(float(match.group(1)), 1.0)

    match = re.search(r"'retryDelay': '([0-9.]+)s'", str(exc))
    if match:
        return max(float(match.group(1)), 1.0)

    return 20.0
