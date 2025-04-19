from typing import List, Optional, Dict, Any, Literal, TypedDict, Union, TYPE_CHECKING
from pydantic import BaseModel, Field

# Import ToolCall only for type checking to avoid runtime import issues
if TYPE_CHECKING:  # pragma: no cover - typing-only import
    from langchain_core.messages.tool import ToolCall  # type: ignore
else:
    ToolCall = dict  # runtime fallback so code can execute without langchain types


class ToolTask(TypedDict, total=False):
    """TypedDict for executor task payloads.

    Keys:
      - tool_name: name of the tool to call (required for valid tasks)
      - tool_args: Union[str, dict, ToolCall] accepted by BaseTool.invoke
      - requires_approval: optional boolean indicating manual approval
      - id: optional identifier for the task
    """

    tool_name: str
    tool_args: Union[str, Dict[str, Any], 'ToolCall']
    requires_approval: bool
    id: Optional[str]


class Task(BaseModel):
    """Individual task in a plan."""
    id: str
    description: str
    status: Literal["pending", "in_progress", "completed", "failed"] = "pending"
    requires_approval: bool = False
    result: Optional[str] = None


class Plan(BaseModel):
    """Plan consisting of multiple tasks."""
    tasks: List[Task]
    current_task_index: int = 0
    description: str
    status: Literal["pending", "executing", "completed", "failed"] = "pending"


class ChatMessage(BaseModel):
    """Chat message."""
    role: Literal["user", "assistant", "system"]
    content: str


class ChatRequest(BaseModel):
    """Request for chat endpoint."""
    message: str
    thread_id: Optional[str] = None
    uploaded_files: Optional[List[str]] = []


class ChatResponse(BaseModel):
    """Response from chat endpoint."""
    message: str
    thread_id: str
    mode: Literal["chat", "interactive", "planning"]
    plan: Optional[Plan] = None
    requires_approval: bool = False
    approval_data: Optional[Dict[str, Any]] = None


class ApprovalRequest(BaseModel):
    """Request for approval endpoint."""
    thread_id: str
    approved: bool
    feedback: Optional[str] = None


class ApprovalResponse(BaseModel):
    """Response from approval endpoint."""
    message: str
    thread_id: str
    plan: Optional[Plan] = None
    completed: bool = False
    requires_approval: bool = False
    approval_data: Optional[Dict[str, Any]] = None


class FileInfo(BaseModel):
    """Information about an uploaded file."""
    filename: str
    size: int
    upload_date: str


class ColumnInfo(BaseModel):
    """Information about a CSV column."""
    name: str
    data_type: str
    content_type: str
    sample_values: List[Any]
    null_count: int
    unique_count: int
