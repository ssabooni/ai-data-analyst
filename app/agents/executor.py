"""Executor agent that executes individual tasks."""
from typing import Dict, Any, List
from langchain_core.tools import BaseTool
from app.tools.file_tools import (
    get_file_tools,
    APPROVAL_REQUIRED_TOOLS as FILE_APPROVAL_TOOLS
)
from app.tools.csv_tools import (
    get_csv_tools,
    APPROVAL_REQUIRED_TOOLS as CSV_APPROVAL_TOOLS
)


class ExecutorAgent:
    """Agent that executes individual tasks using available tools."""

    def __init__(self):
        # Get all available tools
        self.tools: Dict[str, BaseTool] = {}

        for tool in get_file_tools():
            self.tools[tool.name] = tool

        for tool in get_csv_tools():
            self.tools[tool.name] = tool

        # Track tools that require approval
        self.approval_required_tools = set(FILE_APPROVAL_TOOLS + CSV_APPROVAL_TOOLS)

    def execute_task(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a single task.

        Args:
            task: Task dictionary with tool_name, tool_args, etc.

        Returns:
            Result dictionary with success status and result/error
        """
        tool_name = task.get("tool_name")
        tool_args = task.get("tool_args", {})

        if not tool_name:
            return {
                "success": False,
                "error": "No tool name specified",
                "result": None
            }

        if tool_name not in self.tools:
            return {
                "success": False,
                "error": f"Tool not found: {tool_name}",
                "result": None
            }

        tool = self.tools[tool_name]

        try:
            # Execute the tool
            result = tool.invoke(tool_args)

            return {
                "success": True,
                "error": None,
                "result": result
            }

        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "result": None
            }

    def requires_approval(self, task: Dict[str, Any]) -> bool:
        """Check if a task requires approval.

        Args:
            task: Task dictionary

        Returns:
            True if approval is required
        """
        tool_name = task.get("tool_name")
        return tool_name in self.approval_required_tools or task.get("requires_approval", False)

    def validate_task(self, task: Dict[str, Any]) -> tuple[bool, str]:
        """Validate a task before execution.

        Args:
            task: Task dictionary

        Returns:
            Tuple of (is_valid, error_message)
        """
        tool_name = task.get("tool_name")

        if not tool_name:
            return False, "No tool name specified"

        if tool_name not in self.tools:
            return False, f"Tool not found: {tool_name}"

        tool = self.tools[tool_name]
        tool_args = task.get("tool_args", {})

        try:
            return True, ""
        except Exception as e:
            return False, f"Invalid tool arguments: {str(e)}"

    def get_available_tools(self) -> List[str]:
        """Get list of available tool names.

        Returns:
            List of tool names
        """
        return list(self.tools.keys())

    def get_tool_description(self, tool_name: str) -> str:
        """Get description of a tool.

        Args:
            tool_name: Name of the tool

        Returns:
            Tool description
        """
        if tool_name not in self.tools:
            return f"Tool not found: {tool_name}"

        tool = self.tools[tool_name]
        return tool.description or "No description available"
