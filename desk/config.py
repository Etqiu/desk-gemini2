"""
Desk Configuration — central settings for the entire system.
"""

import os
from pathlib import Path

# Suppress ChromaDB telemetry noise
os.environ["ANONYMIZED_TELEMETRY"] = "false"
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env file."""

    # Gemini API
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    embedding_model: str = "gemini-embedding-001"
    embedding_dimension: int = 768  # Reduced from 3072 for speed; tune as needed

    # Indexing
    watch_directories: list[str] = Field(default_factory=lambda: [str(Path.home() / "Documents")])
    supported_extensions: list[str] = Field(default_factory=lambda: [
        ".txt", ".md", ".py", ".js", ".ts", ".java", ".c", ".cpp", ".h",
        ".rs", ".go", ".rb", ".php", ".html", ".css", ".json", ".yaml",
        ".yml", ".toml", ".xml", ".csv", ".log", ".sh", ".bash", ".zsh",
        ".sql", ".r", ".scala", ".kt", ".swift", ".pdf", ".docx", ".pptx",
    ])
    max_file_size_mb: float = 50.0
    chunk_size: int = 1000  # characters per chunk
    chunk_overlap: int = 200  # overlap between chunks

    # ChromaDB
    chroma_persist_dir: str = Field(default_factory=lambda: str(Path.home() / ".desk" / "chroma_db"))
    chroma_collection_name: str = "desk_index"

    # Permissions — directory-to-scope mappings
    # Format: {"directory_path": "scope_name"}
    permission_rules: dict[str, str] = Field(default_factory=dict)
    default_permission_scope: str = "personal"

    # Server
    host: str = "0.0.0.0"
    port: int = 8000

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


settings = Settings()
