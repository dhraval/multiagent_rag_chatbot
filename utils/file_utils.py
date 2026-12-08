"""File helpers for safe uploads and content-based duplicate detection."""

import hashlib
import re
from pathlib import Path


def calculate_sha256(content: bytes) -> str:
    """Return the SHA-256 digest of the original uploaded bytes."""
    return hashlib.sha256(content).hexdigest()


def safe_filename(filename: str) -> str:
    """Keep a readable basename and remove unsafe path/control characters."""
    name = Path(filename.replace("\\", "/")).name
    name = re.sub(r"[^A-Za-z0-9._ -]", "_", name).strip(" .")
    return name or "uploaded_document"


def document_id(filename: str) -> str:
    """Create a stable ID for the logical document name, independent of path."""
    return calculate_sha256(safe_filename(filename).casefold().encode("utf-8"))
