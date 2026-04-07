"""
File watcher — monitors directories for changes and triggers re-indexing.

Uses watchdog for efficient filesystem event monitoring.
"""

import logging
import threading
import time
from pathlib import Path

from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler, FileCreatedEvent, FileModifiedEvent, FileDeletedEvent

from desk.config import settings

logger = logging.getLogger(__name__)


class _IndexHandler(FileSystemEventHandler):
    """Handle file system events by queueing files for re-indexing."""

    def __init__(self):
        self.pending_files: set[str] = set()
        self._lock = threading.Lock()

    def on_created(self, event):
        if not event.is_directory:
            self._maybe_queue(event.src_path)

    def on_modified(self, event):
        if not event.is_directory:
            self._maybe_queue(event.src_path)

    def on_deleted(self, event):
        if not event.is_directory:
            with self._lock:
                self.pending_files.discard(event.src_path)

    def _maybe_queue(self, path: str):
        suffix = Path(path).suffix.lower()
        if suffix in settings.supported_extensions:
            with self._lock:
                self.pending_files.add(path)

    def drain(self) -> list[str]:
        """Get and clear all pending files."""
        with self._lock:
            files = list(self.pending_files)
            self.pending_files.clear()
            return files


class DeskWatcher:
    """
    Watch directories for file changes.

    Usage:
        watcher = DeskWatcher()
        watcher.start()
        # ... later ...
        changed_files = watcher.get_changes()
        watcher.stop()
    """

    def __init__(self):
        self._observer = Observer()
        self._handler = _IndexHandler()
        self._running = False

    def start(self, directories: list[str] | None = None):
        """Start watching directories."""
        dirs = directories or settings.watch_directories

        for dir_str in dirs:
            dir_path = Path(dir_str).expanduser().resolve()
            if dir_path.exists():
                self._observer.schedule(self._handler, str(dir_path), recursive=True)
                logger.info(f"Watching: {dir_path}")
            else:
                logger.warning(f"Directory not found, skipping watch: {dir_path}")

        self._observer.start()
        self._running = True

    def stop(self):
        """Stop watching."""
        if self._running:
            self._observer.stop()
            self._observer.join()
            self._running = False

    def get_changes(self) -> list[str]:
        """Get list of changed files since last call."""
        return self._handler.drain()

    @property
    def is_running(self) -> bool:
        return self._running
