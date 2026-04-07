"""
Permission layer — scopes files by access level based on directory rules.

Supports hierarchical directory-based rules and filesystem permission inference.
Scopes: public, team, personal, confidential
"""

import os
import stat
import logging
from pathlib import Path

from desk.config import settings

logger = logging.getLogger(__name__)

# Ordered from least to most restrictive
SCOPE_HIERARCHY = ["public", "team", "personal", "confidential"]


def get_file_scope(file_path: Path) -> str:
    """
    Determine the permission scope for a file.

    Priority:
    1. Explicit directory rules from config (most specific path wins)
    2. Filesystem permission inference
    3. Default scope
    """
    file_str = str(file_path.resolve())

    # Check directory rules (most specific / longest path wins)
    best_match = ""
    best_scope = ""

    for dir_pattern, scope in settings.permission_rules.items():
        dir_resolved = str(Path(dir_pattern).expanduser().resolve())
        if file_str.startswith(dir_resolved) and len(dir_resolved) > len(best_match):
            best_match = dir_resolved
            best_scope = scope

    if best_scope:
        return best_scope

    # Infer from filesystem permissions
    return _infer_from_fs_permissions(file_path)


def _infer_from_fs_permissions(file_path: Path) -> str:
    """
    Infer scope from filesystem permissions.

    - World-readable → public
    - Group-readable → team
    - Owner-only → personal
    - No read for others + restricted → confidential (heuristic)
    """
    try:
        file_stat = os.stat(file_path)
        mode = file_stat.st_mode

        if mode & stat.S_IROTH:  # Others can read
            return "public"
        elif mode & stat.S_IRGRP:  # Group can read
            return "team"
        else:
            return "personal"
    except OSError:
        return settings.default_permission_scope


def scope_allows_access(file_scope: str, requester_scope: str) -> bool:
    """
    Check if a requester with a given scope level can access a file.

    Higher scope levels can access lower scope files.
    e.g., 'confidential' requester can access 'public', 'team', 'personal', 'confidential' files.
    """
    try:
        file_level = SCOPE_HIERARCHY.index(file_scope)
        requester_level = SCOPE_HIERARCHY.index(requester_scope)
        return requester_level >= file_level
    except ValueError:
        logger.warning(f"Unknown scope: file={file_scope}, requester={requester_scope}")
        return False


def get_accessible_scopes(requester_scope: str) -> list[str]:
    """Get all scopes accessible to a requester."""
    try:
        requester_level = SCOPE_HIERARCHY.index(requester_scope)
        return SCOPE_HIERARCHY[: requester_level + 1]
    except ValueError:
        return [settings.default_permission_scope]
