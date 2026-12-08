"""Load supported documents and split their extracted text into chunks."""

from pathlib import Path

from langchain_community.document_loaders import Docx2txtLoader, PyMuPDFLoader, TextLoader
from langchain_community.document_loaders.parsers.images import RapidOCRBlobParser
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_OVERLAP, CHUNK_SIZE


class DocumentProcessingError(Exception):
    """Raised when a document cannot be read or contains no usable text."""


def create_pdf_loader(file_path: Path) -> PyMuPDFLoader:
    """Configure PDF text, table, and image-text extraction."""
    return PyMuPDFLoader(
        file_path,
        mode="page",
        extract_images=True,
        images_parser=RapidOCRBlobParser(),
        images_inner_format="text",
        extract_tables="markdown",
    )


def load_and_split_document(file_path: str | Path):
    """Load a PDF, DOCX, or UTF-8 text file and return metadata-rich chunks."""
    path = Path(file_path)
    loaders = {
        ".pdf": create_pdf_loader,
        ".docx": Docx2txtLoader,
        ".txt": lambda p: TextLoader(str(p), encoding="utf-8", autodetect_encoding=True),
    }
    loader_factory = loaders.get(path.suffix.lower())
    if loader_factory is None:
        raise DocumentProcessingError(f"Unsupported file type: {path.suffix or '(none)'}")

    try:
        documents = loader_factory(path).load()
        for document in documents:
            document.metadata["source"] = path.name
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            add_start_index=True,
        )
        chunks = splitter.split_documents(documents)
    except Exception as exc:
        raise DocumentProcessingError(f"Could not process {path.name}: {exc}") from exc

    chunks = [chunk for chunk in chunks if chunk.page_content.strip()]
    if not chunks:
        raise DocumentProcessingError(f"No readable text was found in {path.name}.")
    return chunks
