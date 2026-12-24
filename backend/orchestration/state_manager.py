"""
FINVERSE AI – State Manager
Defines LangGraph shared state and conversation history store.
"""
from typing import TypedDict, List, Dict, Any, Optional


class FinverseState(TypedDict, total=False):
    query: str
    api_key: Optional[str]
    model_name: Optional[str]
    horizon_days: int
    explicit_tickers: List[str]

    # Query Understanding
    intent: str
    tickers: List[str]
    entities: List[str]

    # Planner
    selected_agents: List[str]

    # Data & Hybrid RAG
    market_data: Dict[str, Any]
    macro_data: Dict[str, Any]
    rag_result: Dict[str, Any]

    # Agent Outputs
    agent_outputs: Dict[str, Any]

    # Output, Citations & Guardrails
    citations: List[Dict[str, str]]
    report_markdown: str
    used_llm: bool
    guardrails: Dict[str, Any]
    reasoning_trace: List[Dict[str, str]]
    history: List[Dict[str, str]]


class ConversationStateManager:
    """Maintains multi-turn query/response history for context continuity."""

    def __init__(self, max_turns: int = 10):
        self.max_turns = max_turns
        self.turns: List[Dict[str, str]] = []

    def add_turn(self, query: str, summary: str, tickers: List[str]):
        self.turns.append({
            "query": query,
            "summary": summary[:400],
            "tickers": ", ".join(tickers),
        })
        if len(self.turns) > self.max_turns:
            self.turns = self.turns[-self.max_turns :]

    def get_history(self) -> List[Dict[str, str]]:
        return list(self.turns)
