"""Persistent Chroma operations and stable chunk ID management."""

from collections import Counter
import hashlib
import math
from pathlib import Path
import re

from langchain_chroma import Chroma
from langchain_core.documents import Document

from config import CHROMA_DIRECTORY, COLLECTION_NAME
from services.embedding_service import get_embedding_model
from utils.file_utils import document_id


def _search_tokens(text: str) -> list[str]:
    """Keep identifiers such as invoice numbers intact for keyword matching."""
    return re.findall(r"[a-z0-9]+", text.casefold())


class VectorStoreService:
    """Wrap a persistent Chroma collection for document-oriented operations."""

    def __init__(self, directory: str | Path = CHROMA_DIRECTORY):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.store = Chroma(
            collection_name=COLLECTION_NAME,
            persist_directory=str(self.directory),
            embedding_function=get_embedding_model(),
        )
        self._catalog_cache = None   # (fingerprint, catalog) - rebuilt only when the index changes

    @property
    def collection(self):
        return self.store._collection

    def indexed_documents(self) -> dict[str, dict]:
        """Return current document records keyed by logical document ID."""
        rows = self.collection.get(include=["metadatas"])
        result = {}
        for metadata in rows.get("metadatas") or []:
            if not metadata:
                continue
            doc_id = metadata.get("document_id")
            if doc_id:
                result[doc_id] = {
                    "name": metadata.get("source", "Unknown"),
                    "sha256": metadata.get("sha256", ""),
                }
        return result

    def index_document(self, filename: str, sha256: str, chunks: list[Document]) -> str:
        """Replace changed content for a filename, then add deterministic chunks."""
        doc_id = document_id(filename)
        existing = self.indexed_documents().get(doc_id)
        if existing and existing["sha256"] == sha256:
            return "unchanged"
        if existing:
            self.remove_document(filename)
        # A byte-identical file under another name is already represented in the index.
        if any(record["sha256"] == sha256 for record in self.indexed_documents().values()):
            return "unchanged"

        ids = []
        for index, chunk in enumerate(chunks):
            chunk.metadata.update({"document_id": doc_id, "sha256": sha256, "source": filename})
            identity = f"{doc_id}:{sha256}:{index}:{chunk.metadata.get('start_index', 0)}"
            ids.append(hashlib.sha256(identity.encode("utf-8")).hexdigest())
        self.store.add_documents(chunks, ids=ids)
        return "indexed"

    def remove_document(self, filename: str) -> bool:
        """Delete all chunks associated with a logical filename."""
        doc_id = document_id(filename)
        rows = self.collection.get(where={"document_id": doc_id}, include=[])
        ids = rows.get("ids") or []
        if ids:
            self.collection.delete(ids=ids)
            return True
        return False

    def search(self, question: str, top_k: int = 4) -> list[Document]:
        """Combine dense vector and BM25 keyword rankings with reciprocal rank fusion."""
        collection_size = self.chunk_count()
        if collection_size == 0 or top_k <= 0:
            return []
        # Fetch a broader dense candidate set so useful matches can be fused with BM25.
        candidate_limit = min(max(top_k * 4, top_k), collection_size)
        vector_matches = self.store.similarity_search(question, k=candidate_limit)
        rows = self.collection.get(include=["documents", "metadatas"])
        corpus = [
            Document(page_content=content, metadata=metadata or {})
            for content, metadata in zip(rows.get("documents") or [], rows.get("metadatas") or [])
            if content
        ]
        if not corpus:
            return vector_matches[:top_k]

        # If a user names an indexed file, restrict retrieval to that file. Also
        # recognize filename identifiers when users omit punctuation/extensions.
        normalized_question = "".join(_search_tokens(question))
        requested_sources = set()
        for document in corpus:
            source = str(document.metadata.get("source", ""))
            source_path = Path(source)
            normalized_name = "".join(_search_tokens(source_path.name))
            normalized_stem = "".join(_search_tokens(source_path.stem))
            if (
                source.casefold() in question.casefold()
                or (normalized_stem and normalized_stem in normalized_question)
                or (normalized_name and normalized_name in normalized_question)
            ):
                requested_sources.add(source)
        if requested_sources:
            corpus = [
                document for document in corpus
                if str(document.metadata.get("source", "")) in requested_sources
            ]
            vector_matches = [
                document for document in vector_matches
                if str(document.metadata.get("source", "")) in requested_sources
            ]

        query_tokens = _search_tokens(question)
        tokenized = [_search_tokens(doc.page_content) for doc in corpus]
        document_count = len(corpus)
        average_length = sum(map(len, tokenized)) / document_count or 1
        document_frequency = {}
        for tokens in tokenized:
            for token in set(tokens):
                document_frequency[token] = document_frequency.get(token, 0) + 1

        bm25_scores = []
        for index, tokens in enumerate(tokenized):
            frequencies = {}
            for token in tokens:
                frequencies[token] = frequencies.get(token, 0) + 1
            score = 0.0
            for token in query_tokens:
                frequency = frequencies.get(token, 0)
                if not frequency:
                    continue
                idf = math.log(1 + (document_count - document_frequency[token] + 0.5) /
                               (document_frequency[token] + 0.5))
                denominator = frequency + 1.5 * (1 - 0.75 + 0.75 * len(tokens) / average_length)
                score += idf * frequency * 2.5 / denominator
            bm25_scores.append((score, index))

        # Invoice and other numeric identifiers are rare and should win when they
        # appear verbatim in a chunk, even if semantic similarity ranks it lower.
        identifier_tokens = [
            token for token in query_tokens
            if len(token) >= 4 and any(char.isdigit() for char in token)
        ]
        bm25_scores.sort(
            key=lambda item: (
                any(token in set(tokenized[item[1]]) for token in identifier_tokens),
                item[0],
            ),
            reverse=True,
        )
        bm25_matches = [
            corpus[index] for score, index in bm25_scores if score > 0
        ]

        def identity(doc: Document) -> tuple[str, str, str, str]:
            return (
                str(doc.metadata.get("source", "")),
                str(doc.metadata.get("page", "")),
                str(doc.metadata.get("start_index", "")),
                doc.page_content,
            )

        documents = {identity(doc): doc for doc in corpus}
        fused_scores = {}
        rank_constant = 60
        for ranking in (vector_matches, bm25_matches):
            for rank, doc in enumerate(ranking, start=1):
                key = identity(doc)
                fused_scores[key] = fused_scores.get(key, 0.0) + 1 / (rank_constant + rank)

        exact_identifiers = {
            identity(corpus[index])
            for _, index in bm25_scores
            if identifier_tokens and any(
                token in set(tokenized[index]) for token in identifier_tokens
            )
        }
        # Lightweight second-stage reranking: retain RRF's dense + BM25 score,
        # then favor candidates that cover more distinctive query terms. This
        # improves entity-heavy and table-like queries without a new model/API.
        distinct_query_tokens = set(query_tokens)
        total_idf = sum(
            math.log(1 + (document_count - document_frequency.get(token, 0) + 0.5) /
                     (document_frequency.get(token, 0) + 0.5))
            for token in distinct_query_tokens
        ) or 1

        def rerank_score(key):
            document = documents[key]
            present = set(_search_tokens(document.page_content))
            coverage = sum(
                math.log(1 + (document_count - document_frequency.get(token, 0) + 0.5) /
                         (document_frequency.get(token, 0) + 0.5))
                for token in distinct_query_tokens
                if token in present
            ) / total_idf
            return key in exact_identifiers, fused_scores[key] + 0.02 * coverage

        ranked_keys = sorted(fused_scores, key=rerank_score, reverse=True)
        return [documents[key] for key in ranked_keys[:top_k]]
        # """Return the most relevant chunks for a question."""
        # return self.store.similarity_search(question, k=top_k)

    # ------------------------------------------------------------------
    # Live catalog for the query router
    # ------------------------------------------------------------------
    def document_catalog(self, preview_chars: int = 300) -> list[dict]:
        """Describe every indexed file: name, pages, chunk count and opening text.

        The result is cached against a fingerprint of (document_id, sha256, chunk count),
        so uploads, replaced files and deletions - from any process - show up on the very
        next call without any manual refresh.
        """
        meta_rows = self.collection.get(include=["metadatas"]).get("metadatas") or []
        fingerprint = tuple(sorted(
            Counter((m.get("document_id"), m.get("sha256")) for m in meta_rows if m).items(),
            key=repr,
        ))
        if self._catalog_cache and self._catalog_cache[0] == fingerprint:
            return self._catalog_cache[1]

        rows = self.collection.get(include=["documents", "metadatas"])
        files: dict[str, dict] = {}
        for text, meta in zip(rows.get("documents") or [], rows.get("metadatas") or []):
            if not text or not meta:
                continue
            name = meta.get("source", "Unknown")
            entry = files.setdefault(name, {"chunks": 0, "pages": set(), "first": None})
            entry["chunks"] += 1
            page = meta.get("page")
            if page is not None:
                entry["pages"].add(page)
            position = (page if isinstance(page, int) else 0, meta.get("start_index") or 0)
            if entry["first"] is None or position < entry["first"][0]:
                entry["first"] = (position, text)

        catalog = [
            {
                "name": name,
                "chunks": entry["chunks"],
                "pages": len(entry["pages"]),
                "preview": " ".join(entry["first"][1].split())[:preview_chars] if entry["first"] else "",
            }
            for name, entry in sorted(files.items(), key=lambda item: item[0].casefold())
        ]
        self._catalog_cache = (fingerprint, catalog)
        return catalog

    def catalog_text(self, max_files: int = 60, preview_chars: int = 300) -> str:
        """Prompt-ready description of the indexed files."""
        files = self.document_catalog(preview_chars=preview_chars)
        if not files:
            return "(no files are indexed)"
        lines = [
            f'- {f["name"]} ({f["pages"] or "?"} pages, {f["chunks"]} chunks) begins: "{f["preview"]}"'
            for f in files[:max_files]
        ]
        if len(files) > max_files:
            lines.append(f"... and {len(files) - max_files} more files (not listed)")
        return "\n".join(lines)

    def chunk_count(self) -> int:
        return self.collection.count()
