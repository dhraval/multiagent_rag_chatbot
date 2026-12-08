"""Central application configuration."""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env")

APP_NAME = "Document RAG Chatbot"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
CHAT_MODEL = "gpt-4o-mini"
EMBEDDING_MODEL = "text-embedding-3-small"
MYSQL_HOST = os.getenv("MYSQL_HOST", "").strip()
MYSQL_PORT = int(os.getenv("MYSQL_PORT", "3306") or "3306")
MYSQL_DATABASE = os.getenv("MYSQL_DATABASE", "").strip()
MYSQL_USER = os.getenv("MYSQL_USER", "").strip()
MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "")
SERPAPI_API_KEY = os.getenv("SERPAPI_API_KEY", "").strip()
CHROMA_DIRECTORY = PROJECT_DIR / "chroma_db"
UPLOAD_DIRECTORY = PROJECT_DIR / "uploads"
COLLECTION_NAME = "document_chunks"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
DEFAULT_TOP_K = 4
SUPPORTED_EXTENSIONS = ("pdf", "docx", "txt")
