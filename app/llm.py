"""Choose the chat model by its name."""
from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI


def build_llm(model: str) -> BaseChatModel:
    """Names that start with "gemini-" go to Google. The rest use the OpenAI API."""
    if model.startswith("gemini-"):
        # Google advises keeping the default temperature for Gemini 3 and later
        return ChatGoogleGenerativeAI(model=model, timeout=30, max_retries=2)
    return ChatOpenAI(model=model, temperature=0, timeout=30, max_retries=2)
