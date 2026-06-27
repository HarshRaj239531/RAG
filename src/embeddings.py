from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import GoogleGenAIEmbeddings
from langchain_openai import OpenAIEmbeddings
from src.config import settings

def get_embeddings(provider: str = None, google_api_key: str = None, openai_api_key: str = None):
    """Retrieve embeddings object based on configuration."""
    prov = provider or settings.default_embedding_provider
    g_key = google_api_key or settings.google_api_key
    o_key = openai_api_key or settings.openai_api_key

    if prov == "local":
        # Load local HuggingFace embeddings (runs offline, CPU/GPU)
        return HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"}
        )
    elif prov == "gemini":
        if not g_key:
            raise ValueError("Google API key is required for Gemini embeddings. Please set GOOGLE_API_KEY.")
        return GoogleGenAIEmbeddings(
            model="models/text-embedding-004",
            google_api_key=g_key
        )
    elif prov == "openai":
        if not o_key:
            raise ValueError("OpenAI API key is required for OpenAI embeddings. Please set OPENAI_API_KEY.")
        return OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=o_key
        )
    else:
        raise ValueError(f"Unknown embedding provider: {prov}")
