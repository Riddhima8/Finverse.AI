"""
FINVERSE AI – Base Agent & Groq LLM Helper
Shared LLM wrapper with graceful fallback when GROQ_API_KEY is not yet set.
"""
from typing import Optional
from loguru import logger
from config import settings


def call_groq_llm(
    system_prompt: str,
    user_prompt: str,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
    temperature: float = 0.2,
) -> Optional[str]:
    """Invoke Groq LLM via langchain_groq. Returns None if key missing or call fails."""
    key = (api_key or settings.groq_api_key or "").strip()
    if not key or key == "your_groq_api_key_here":
        return None

    try:
        from langchain_groq import ChatGroq
        from langchain_core.messages import SystemMessage, HumanMessage

        llm = ChatGroq(
            api_key=key,
            model=model_name or settings.groq_model,
            temperature=temperature,
            max_tokens=1500,
        )
        resp = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ])
        return resp.content.strip()
    except Exception as e:
        logger.warning(f"Groq LLM invocation failed: {e}")
        return None
