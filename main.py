#!/usr/bin/env python3
"""
Desk — Local Context Search Engine with Permission-Aware Retrieval

Usage:
    python main.py                     # Start the server
    python main.py --index ~/Documents # Index a directory and start
    python main.py --port 8080         # Custom port
"""

import argparse
import logging
import sys

import uvicorn


def main():
    parser = argparse.ArgumentParser(description="Desk — Local Context Search Engine")
    parser.add_argument(
        "--index",
        nargs="*",
        metavar="DIR",
        help="Directories to index on startup. If no dirs given, uses configured defaults.",
    )
    parser.add_argument("--port", type=int, default=8000, help="Server port (default: 8000)")
    parser.add_argument("--host", default="0.0.0.0", help="Server host (default: 0.0.0.0)")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # Pre-index if requested
    if args.index is not None:
        from desk.config import settings

        dirs = args.index if args.index else settings.watch_directories
        logging.info(f"Pre-indexing directories: {dirs}")

        from desk.indexer import DeskIndexer

        idx = DeskIndexer()
        stats = idx.index_directories(dirs)
        logging.info(
            f"Indexing complete: {stats.files_indexed} files, "
            f"{stats.chunks_created} chunks in {stats.total_time:.1f}s"
        )

    print(f"\n  Desk is running at http://localhost:{args.port}\n")

    uvicorn.run(
        "desk.api:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )


if __name__ == "__main__":
    main()
