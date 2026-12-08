"""Retrieve document context and generate grounded answers."""

import logging
import re

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from config import CHAT_MODEL, OPENAI_API_KEY
from services.vector_store import VectorStoreService

logger = logging.getLogger(__name__)

NOT_FOUND_TOKEN = "NOT_FOUND"
NOT_FOUND_MESSAGE = "The uploaded documents do not provide information for this question."

PROMPT = ChatPromptTemplate.from_messages([
    ("system", """Answer using only the document context below. Do not invent facts or rely on outside knowledge. If the context contains NONE of the information needed to answer, reply with exactly NOT_FOUND and nothing else. If it contains part of the answer, answer that part and say which part is missing. Keep the answer concise and understandable.

Document context:
{context}"""),
    ("human", "{question}"),
])

CONTEXTUALIZE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """Rewrite the latest user question as a standalone question for document search. Use the chat history only to resolve references such as "it", "that", or "the previous topic". Do not answer the question or add facts. If it is already clear on its own, keep its meaning unchanged. Return only the rewritten question."""),
    ("human", "Chat history:\n{chat_history}\n\nLatest question:\n{question}"),
])


def split_questions(message: str) -> list[str]:
    """Split a message into separate questions using question marks or lines."""
    parts = re.split(r"(?<=[?？])\s+|[\r\n]+", message.strip())
    questions = []
    for part in parts:
        cleaned = re.sub(r"^\s*(?:(?:[-*•])|(?:\d+[.)]))\s*", "", part).strip()
        if cleaned:
            questions.append(cleaned)
    return questions or [message.strip()]


class RAGService:
    """Simple retrieval-augmented generation service."""

    def __init__(self, vector_store: VectorStoreService, top_k: int = 4):
        if not OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY is missing. Add it to your .env file.")
        self.vector_store = vector_store
        self.top_k = top_k
        self.model = ChatOpenAI(model=CHAT_MODEL, temperature=0, api_key=OPENAI_API_KEY)
        self.last_retrieved_documents = []
        self.last_answer_found = False   # True only if the documents actually answered

    @staticmethod
    def _format_chat_history(chat_history: list[dict] | None) -> str:
        """Format recent Streamlit messages for contextual question rewriting."""
        if not chat_history:
            return ""
        recent_messages = chat_history[-1:]
        return "\n".join(
            f"{message.get('role', 'user')}: {str(message.get('content', ''))[-1500:]}"
            for message in recent_messages
            if message.get("content")
        )

    def _make_standalone_question(self, question: str, chat_history: str) -> str:
        """Resolve follow-up references using only the current conversation."""
        if not chat_history:
            return question
        response = (CONTEXTUALIZE_PROMPT | self.model).invoke(
            {"chat_history": chat_history, "question": question}
        )
        rewritten = str(response.content).strip()
        return rewritten or question

    def answer(
        self,
        question: str,
        chat_history: list[dict] | None = None,
    ) -> tuple[str, list[str]]:
        """Search and answer every question independently, then report sources."""
        questions = split_questions(question)
        formatted_history = self._format_chat_history(chat_history)
        self.last_retrieved_documents = []
        self.last_answer_found = False

        if self.vector_store.chunk_count() == 0:
            return "No documents are indexed yet. Upload and process documents first.", []

        answer_sections = []
        all_sources = []
        for question_number, individual_question in enumerate(questions, start=1):
            # A separate search keeps one question from taking retrieval slots from another.
            search_question = self._make_standalone_question(individual_question, formatted_history)
            matches = self.vector_store.search(search_question, self.top_k)
            self.last_retrieved_documents.extend(matches)
            logger.debug("Retrieved %d chunks for: %s", len(matches), individual_question)

            answer_text = NOT_FOUND_MESSAGE
            question_sources = []
            if matches:
                context = "\n\n".join(
                    f"[Source: {doc.metadata.get('source', 'Unknown')}]\n{doc.page_content}"
                    for doc in matches
                )
                response = (PROMPT | self.model).invoke(
                    {"context": context, "question": search_question}
                )
                raw_answer = str(response.content).strip()
                if not raw_answer.upper().startswith(NOT_FOUND_TOKEN):
                    answer_text = raw_answer
                    self.last_answer_found = True
                    # Report sources only when they actually supported an answer.
                    question_sources = list(dict.fromkeys(
                        doc.metadata.get("source", "Unknown") for doc in matches
                    ))
            all_sources.extend(question_sources)

            if len(questions) > 1:
                source_text = ", ".join(question_sources) if question_sources else "No matching source chunks"
                answer_sections.append(
                    f"**Question {question_number}: {individual_question}**\n\n"
                    f"{answer_text}\n\nSources for this question: {source_text}"
                )
            else:
                answer_sections.append(answer_text)

        sources = list(dict.fromkeys(all_sources))
        return "\n\n---\n\n".join(answer_sections), sources
