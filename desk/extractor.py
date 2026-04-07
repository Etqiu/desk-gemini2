"""
File text extraction — reads content from various file formats.

Supports: plain text, code, Markdown, PDF, DOCX, PPTX.
"""

import hashlib
import logging
from pathlib import Path

import chardet

logger = logging.getLogger(__name__)

# Extensions that are plain text / code
PLAIN_TEXT_EXTENSIONS = {
    ".txt", ".md", ".py", ".js", ".ts", ".java", ".c", ".cpp", ".h",
    ".rs", ".go", ".rb", ".php", ".html", ".css", ".json", ".yaml",
    ".yml", ".toml", ".xml", ".csv", ".log", ".sh", ".bash", ".zsh",
    ".sql", ".r", ".scala", ".kt", ".swift",
}


def extract_text(file_path: Path) -> str | None:
    """
    Extract text content from a file. Returns None if extraction fails.
    """
    suffix = file_path.suffix.lower()

    try:
        if suffix in PLAIN_TEXT_EXTENSIONS:
            return _read_text_file(file_path)
        elif suffix == ".pdf":
            return _read_pdf(file_path)
        elif suffix == ".docx":
            return _read_docx(file_path)
        elif suffix == ".pptx":
            return _read_pptx(file_path)
        else:
            logger.debug(f"Unsupported file type: {suffix} for {file_path}")
            return None
    except Exception as e:
        logger.warning(f"Failed to extract text from {file_path}: {e}")
        return None


def compute_file_hash(file_path: Path) -> str:
    """Compute MD5 hash of a file for change detection."""
    md5 = hashlib.md5()
    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(8192), b""):
            md5.update(block)
    return md5.hexdigest()


def _read_text_file(file_path: Path) -> str:
    """Read a text file with encoding detection."""
    raw = file_path.read_bytes()

    # Try UTF-8 first (most common)
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        pass

    # Fall back to chardet detection
    detected = chardet.detect(raw)
    encoding = detected.get("encoding", "utf-8") or "utf-8"
    return raw.decode(encoding, errors="replace")


def _read_pdf(file_path: Path) -> str:
    """Extract text from a PDF file."""
    from PyPDF2 import PdfReader

    try:
        reader = PdfReader(str(file_path))
    except Exception as exc:
        logger.info(f"Skipping unreadable PDF {file_path}: {exc}")
        return ""

    if reader.is_encrypted:
        try:
            decrypt_result = reader.decrypt("")
        except Exception as exc:
            logger.info(f"Skipping encrypted PDF {file_path}: {exc}")
            return ""

        if decrypt_result == 0:
            logger.info(f"Skipping password-protected PDF {file_path}")
            return ""

    try:
        pdf_pages = list(reader.pages)
    except Exception as exc:
        logger.info(f"Skipping unreadable PDF {file_path}: {exc}")
        return ""

    pages = []
    for page in pdf_pages:
        try:
            text = page.extract_text()
        except Exception as exc:
            logger.info(f"Skipping unreadable page in PDF {file_path}: {exc}")
            continue
        if text:
            pages.append(text)
    return "\n\n".join(pages)


def _read_docx(file_path: Path) -> str:
    """Extract text from a Word document."""
    from docx import Document

    doc = Document(str(file_path))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    return "\n\n".join(paragraphs)


def _read_pptx(file_path: Path) -> str:
    """Extract text from a PowerPoint presentation."""
    from pptx import Presentation

    prs = Presentation(str(file_path))
    slides_text = []
    for i, slide in enumerate(prs.slides, 1):
        texts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                for paragraph in shape.text_frame.paragraphs:
                    text = paragraph.text.strip()
                    if text:
                        texts.append(text)
        if texts:
            slides_text.append(f"[Slide {i}]\n" + "\n".join(texts))
    return "\n\n".join(slides_text)
