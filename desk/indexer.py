"""
File indexer — walks directories, extracts text, chunks, embeds, and stores in ChromaDB.

Supports incremental indexing via MD5 hash deduplication.
"""

import logging
import time
from pathlib import Path
from dataclasses import dataclass, field

import chromadb

from desk.config import settings
from desk.extractor import extract_text, compute_file_hash
from desk.chunker import chunk_text
from desk.embedder import embed_documents
from desk.permissions import get_file_scope

logger = logging.getLogger(__name__)


@dataclass
class IndexStats:
    """Statistics from an indexing run."""
    files_scanned: int = 0
    files_indexed: int = 0
    files_skipped: int = 0
    files_failed: int = 0
    chunks_created: int = 0
    total_time: float = 0.0
    embed_time: float = 0.0
    details: list[str] = field(default_factory=list)


class DeskIndexer:
    """
    Core indexer — scans directories, processes files, stores in ChromaDB.
    """

    def __init__(self):
        self._chroma_client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
        self._collection = self._chroma_client.get_or_create_collection(
            name=settings.chroma_collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        # Track indexed file hashes to avoid re-indexing
        self._indexed_hashes: dict[str, str] = {}
        self._load_indexed_hashes()

    def _load_indexed_hashes(self):
        """Load previously indexed file hashes from the collection metadata."""
        try:
            results = self._collection.get(include=["metadatas"])
            if results and results["metadatas"]:
                seen = set()
                for meta in results["metadatas"]:
                    fp = meta.get("file_path", "")
                    fh = meta.get("file_hash", "")
                    if fp and fh and fp not in seen:
                        self._indexed_hashes[fp] = fh
                        seen.add(fp)
        except Exception as e:
            logger.warning(f"Could not load indexed hashes: {e}")

    def index_directories(self, directories: list[str] | None = None) -> IndexStats:
        """
        Index all supported files in the given directories.

        Args:
            directories: List of directory paths. Defaults to settings.watch_directories.

        Returns:
            IndexStats with details about the indexing run.
        """
        dirs = directories or settings.watch_directories
        stats = IndexStats()
        start = time.perf_counter()

        all_files = self._discover_files(dirs)
        stats.files_scanned = len(all_files)

        # Separate files that need indexing vs. skipping
        to_index: list[Path] = []
        for fp in all_files:
            file_hash = compute_file_hash(fp)
            prev_hash = self._indexed_hashes.get(str(fp))
            if prev_hash == file_hash:
                stats.files_skipped += 1
                continue
            to_index.append(fp)

        if not to_index:
            stats.total_time = time.perf_counter() - start
            stats.details.append("All files already indexed and up-to-date.")
            return stats

        # Process files in batches
        batch_texts: list[str] = []
        batch_ids: list[str] = []
        batch_metas: list[dict] = []

        for fp in to_index:
            text = extract_text(fp)
            if text is None or not text.strip():
                stats.files_failed += 1
                continue

            file_hash = compute_file_hash(fp)
            scope = get_file_scope(fp)
            chunks = chunk_text(text)

            if not chunks:
                stats.files_failed += 1
                continue

            # Remove old chunks for this file (re-index)
            self._remove_file_chunks(str(fp))

            for chunk in chunks:
                chunk_id = f"{fp}::chunk_{chunk.chunk_index}"
                batch_ids.append(chunk_id)
                batch_texts.append(chunk.text)
                batch_metas.append({
                    "file_path": str(fp),
                    "file_name": fp.name,
                    "file_extension": fp.suffix.lower(),
                    "file_hash": file_hash,
                    "chunk_index": chunk.chunk_index,
                    "start_char": chunk.start_char,
                    "end_char": chunk.end_char,
                    "char_count": chunk.char_count,
                    "scope": scope,
                })
                stats.chunks_created += 1

            stats.files_indexed += 1
            self._indexed_hashes[str(fp)] = file_hash

        # Embed and store
        if batch_texts:
            embeddings, embed_time = embed_documents(batch_texts)
            stats.embed_time = embed_time

            # ChromaDB add in batches (max 5461 per call)
            chroma_batch = 5000
            for i in range(0, len(batch_ids), chroma_batch):
                end = i + chroma_batch
                self._collection.add(
                    ids=batch_ids[i:end],
                    embeddings=embeddings[i:end],
                    documents=batch_texts[i:end],
                    metadatas=batch_metas[i:end],
                )

        stats.total_time = time.perf_counter() - start
        stats.details.append(
            f"Indexed {stats.files_indexed} files "
            f"({stats.chunks_created} chunks) in {stats.total_time:.2f}s"
        )
        return stats

    def _discover_files(self, directories: list[str]) -> list[Path]:
        """Walk directories and return all supported files."""
        files = []
        max_size = settings.max_file_size_mb * 1024 * 1024

        for dir_str in directories:
            dir_path = Path(dir_str).expanduser().resolve()
            if not dir_path.exists():
                logger.warning(f"Directory not found: {dir_path}")
                continue

            for fp in dir_path.rglob("*"):
                if not fp.is_file():
                    continue
                if fp.suffix.lower() not in settings.supported_extensions:
                    continue
                try:
                    if fp.stat().st_size > max_size:
                        continue
                    if fp.stat().st_size == 0:
                        continue
                except OSError:
                    continue
                files.append(fp)

        return sorted(files)

    def _remove_file_chunks(self, file_path: str):
        """Remove all existing chunks for a file (for re-indexing)."""
        try:
            results = self._collection.get(
                where={"file_path": file_path},
                include=[],
            )
            if results and results["ids"]:
                self._collection.delete(ids=results["ids"])
        except Exception as e:
            logger.debug(f"Could not remove old chunks for {file_path}: {e}")

    def get_stats(self) -> dict:
        """Get current index statistics."""
        count = self._collection.count()
        # Get unique files
        unique_files = set()
        scopes: dict[str, int] = {}
        extensions: dict[str, int] = {}

        if count > 0:
            results = self._collection.get(include=["metadatas"])
            for meta in results["metadatas"]:
                unique_files.add(meta.get("file_path", ""))
                scope = meta.get("scope", "unknown")
                scopes[scope] = scopes.get(scope, 0) + 1
                ext = meta.get("file_extension", "unknown")
                extensions[ext] = extensions.get(ext, 0) + 1

        return {
            "total_chunks": count,
            "total_files": len(unique_files),
            "scopes": scopes,
            "extensions": extensions,
            "watch_directories": settings.watch_directories,
        }

    def clear_index(self):
        """Clear the entire index."""
        self._chroma_client.delete_collection(settings.chroma_collection_name)
        self._collection = self._chroma_client.get_or_create_collection(
            name=settings.chroma_collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._indexed_hashes.clear()
