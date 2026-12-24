"""
FINVERSE AI – Base Agent Class
"""
from typing import Dict, Any, Optional
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from loguru import logger
from config import settings


def invoke_groq(
    system_prompt: str,
    user_prompt: str,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
    temperature: float = 0.2,
) -> Optional[str]:
    """Call Groq LLM safely. Returns None if no API key is configured."""
    key = (api_key or settings.groq_api_key or "").strip()
    if not key or key == "your_groq_api_key_here":
        return None

    try:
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
        logger.warning(f"Groq LLM call failed: {e}")
        return None


class BaseFinancialAgent:
    """Base class for all specialized FINVERSE AI agents."""

    name: str = "Base Agent"
    role: str = "Financial Intelligence"

    def llm_summarize(
        self,
        system_prompt: str,
        user_prompt: str,
        fallback_text: str,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run Groq synthesis with automatic data-backed fallback."""
        ai_text = invoke_groq(system_prompt, user_prompt, api_key=api_key, model_name=model_name)
        if ai_text:
            return {"summary": ai_text, "used_llm": True}
        return {"summary": fallback_text, "used_llm": False}
