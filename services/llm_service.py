# services/llm_service.py
from functools import lru_cache
from typing import List

from config.settings import settings

# Try to import provider-specific classes. If the optional package
# is not installed, fall back to None and provide a dummy implementation.
try:
    # This import name assumes the langchain-openai / langchain integration you used earlier.
    # If your environment uses a different package, update the import accordingly.
    from langchain_openai import AzureOpenAIEmbeddings, AzureChatOpenAI  # type: ignore
except Exception:
    AzureOpenAIEmbeddings = None  # type: ignore
    AzureChatOpenAI = None  # type: ignore


class _DummyEmbeddings:
    """
    Minimal fallback embeddings provider.
    Returns fixed-size zero vectors so Chroma operations won't fail during dev.
    """
    def __init__(self, dim: int = 1536):
        self.dim = dim

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [[0.0] * self.dim for _ in texts]

    def embed_query(self, text: str) -> List[float]:
        return [0.0] * self.dim


@lru_cache()
def get_embeddings():
    """
    Return an embeddings client with `embed_documents(list[str]) -> list[list[float]]`.
    Uses AzureOpenAIEmbeddings when Azure settings are present and the package is available.
    Otherwise returns a dummy embeddings client.
    """
    # Basic check for Azure-style config in your .env
    azure_config_present = all([
        getattr(settings, "API_KEY", None),
        getattr(settings, "ENDPOINT", None),
        getattr(settings, "DEPLOYMENT_NAME", None),
        getattr(settings, "API_VERSION", None),
    ])

    if azure_config_present and AzureOpenAIEmbeddings is not None:
        # Construct and return the real Azure embeddings adapter
        return AzureOpenAIEmbeddings(
            api_key=settings.API_KEY,
            azure_endpoint=settings.ENDPOINT,
            azure_deployment=settings.DEPLOYMENT_NAME,
            api_version=settings.API_VERSION,
        )

    # Fallback: return dummy embeddings implementation
    return _DummyEmbeddings()


@lru_cache()
def get_llm():
    """
    Return an LLM client (AzureChatOpenAI) if available/configured, else None.
    Kept for future use by other agents.
    """
    azure_config_present = all([
        getattr(settings, "API_KEY", None),
        getattr(settings, "ENDPOINT", None),
        getattr(settings, "DEPLOYMENT_NAME", None),
        getattr(settings, "API_VERSION", None),
    ])

    if azure_config_present and AzureChatOpenAI is not None:
        return AzureChatOpenAI(
            api_key=settings.API_KEY,
            azure_endpoint=settings.ENDPOINT,
            azure_deployment=settings.DEPLOYMENT_NAME,
            api_version=settings.API_VERSION,
            temperature=0,
        )

    return None