"""Create the configured OpenAI embedding client."""

from langchain_openai import OpenAIEmbeddings

from config import EMBEDDING_MODEL, OPENAI_API_KEY


def get_embedding_model() -> OpenAIEmbeddings:
    """Return embeddings client; fail early with a useful setup message."""
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is missing. Add it to your .env file.")
    return OpenAIEmbeddings(model=EMBEDDING_MODEL, api_key=OPENAI_API_KEY)
