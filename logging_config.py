"""Central logging setup: console + rotating log file.

Call setup_logging() once, at the very top of your app entry point
(before creating RAGOrchestrator). It is safe to call on every Streamlit rerun.

Settings (all optional environment variables):
    LOG_FILE   path of the log file        (default: logs/app.log)
    LOG_LEVEL  DEBUG / INFO / WARNING ...  (default: INFO)
"""

import logging
import os
from logging.handlers import RotatingFileHandler

_MARKER = "_rag_app_handler"


def setup_logging() -> str:
    """Configure the root logger once; return the absolute log file path."""
    log_file = os.path.abspath(os.getenv("LOG_FILE", os.path.join("logs", "app.log")))
    level = getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO)

    root = logging.getLogger()
    root.setLevel(level)

    # Streamlit re-runs the script on every interaction; don't add duplicate handlers.
    if any(getattr(h, _MARKER, False) for h in root.handlers):
        return log_file

    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
    )

    file_handler = RotatingFileHandler(
        log_file, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    console_handler = logging.StreamHandler()
    for handler in (file_handler, console_handler):
        handler.setFormatter(formatter)
        setattr(handler, _MARKER, True)
        root.addHandler(handler)

    # Keep third-party libraries from flooding the file with request-level noise.
    for noisy in ("httpx", "httpcore", "openai", "chromadb", "urllib3", "watchdog"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    return log_file
