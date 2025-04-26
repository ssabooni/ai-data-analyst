"""LangGraph state definitions."""
from typing import Annotated, List, Dict, Any, Optional, Literal
from typing_extensions import TypedDict
from langgraph.graph import add_messages
from langchain_core.messages import BaseMessage


class AgentState(TypedDict):
    """Main state for the multi-agent system."""

    # Messages in the conversation
    messages: Annotated[List[BaseMessage], add_messages]

    # Current mode of operation
    mode: Literal["chat", "interactive", "planning"]

    # User intent classification
    intent: Optional[str]

    # Plan for execution (if in planning mode)
    plan: Optional[Dict[str, Any]]

    # Current task being executed
    current_task: Optional[Dict[str, Any]]

    # Available files in the workspace
    available_files: List[str]

    # Thread ID for conversation tracking
    thread_id: str

    # Approval state
    requires_approval: bool
    approval_pending: bool
    approval_data: Optional[Dict[str, Any]]

    # Next agent to route to
    next_agent: Optional[str]

    # Execution results
    results: List[Dict[str, Any]]

    # Error state
    error: Optional[str]
    
    # Shared memory across agents - stores user info, context, preferences
    memory: Optional[Dict[str, Any]]


class PlanningState(TypedDict):
    """State specific to planning mode."""

    # Original user request
    request: str

    # Generated plan
    plan: Dict[str, Any]

    # Current task index
    current_task_index: int

    # Task execution results
    task_results: List[Dict[str, Any]]

    # Plan status
    status: Literal["pending", "executing", "completed", "failed"]


class InteractiveState(TypedDict):
    """State specific to interactive mode."""

    # Current question/query
    query: str

    # Clarifying questions asked
    clarifying_questions: List[str]

    # User responses to clarifying questions
    user_responses: List[str]

    # Whether we have enough information to proceed
    can_proceed: bool

    # Result of the interactive query
    result: Optional[Any]
