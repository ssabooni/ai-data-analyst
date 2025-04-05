"""Planning agent that creates and manages execution plans."""
from typing import List, Dict, Any
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel, Field
import uuid


class Task(BaseModel):
    """Individual task in a plan."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    description: str
    tool_name: str
    tool_args: Dict[str, Any] = Field(default_factory=dict, description="Arguments for the tool as a dictionary")
    requires_approval: bool = False
    status: str = "pending"


class Plan(BaseModel):
    """Plan consisting of multiple tasks."""
    tasks: List[Task]
    description: str


class PlannerAgent:
    """Agent that creates execution plans for complex requests."""

    def __init__(self, model: str = "gpt-4o-mini"):
        """Initialize the planner agent."""
        self.llm = ChatOpenAI(model=model, temperature=0)
        # Use structured output for plan generation
        self.planning_llm = self.llm.with_structured_output(Plan)

    def create_plan(self, request: str, available_files: List[str] | None = None) -> Plan:
        """Create a plan for executing a complex request using LLM reasoning.

        Args:
            request: User's request
            available_files: List of available files

        Returns:
            Plan with tasks generated entirely by LLM
        """
        files_context = ""
        if available_files:
            files_context = f"\n\nAvailable files in workspace:\n" + "\n".join(f"  - {f}" for f in available_files)

        system_prompt = f"""You are an expert task planning agent. Analyze the user's request and create a detailed, step-by-step execution plan.

Available tools and their signatures:

**File Operations:**
- list_files(directory: Optional[str]) - List files in a directory (default: uploads)
- read_file(filename: str, directory: Optional[str]) - Read a text file
- write_file(filename: str, content: str, directory: Optional[str]) - Write content to file **[REQUIRES APPROVAL]**
- delete_file(filename: str, directory: Optional[str]) - Delete a file **[REQUIRES APPROVAL]**
- get_file_info(filename: str, directory: Optional[str]) - Get file metadata

**CSV Analysis:**
- analyze_table(filename: str, directory: Optional[str]) - Get comprehensive CSV analysis
- show_top_rows(filename: str, n: int, directory: Optional[str]) - Display first N rows
- classify_columns(filename: str, directory: Optional[str]) - Classify column data types and content
- get_csv_statistics(filename: str, directory: Optional[str]) - Statistical summary of numeric columns

**CSV Modification:**
- add_column_to_csv(filename: str, new_column_name: str, formula: str, output_filename: str, directory: Optional[str]) - Add computed column **[REQUIRES APPROVAL]**
- filter_csv(filename: str, condition: str, output_filename: str, directory: Optional[str]) - Filter rows by condition **[REQUIRES APPROVAL]**

{files_context}

**Your Task:**
Analyze the user's request and create a logical sequence of tasks. For each task:
1. Provide a clear description of what it accomplishes
2. Choose the appropriate tool
3. Specify exact arguments (use available file names when mentioned)
4. Mark requires_approval=true for any write/modify/delete operations

**Important:**
- Use your reasoning to infer filenames, parameters, and logic from the user's natural language
- For formulas in add_column_to_csv, create valid Python expressions using 'row' variable (e.g., "row['col1'] + row['col2']")
- For conditions in filter_csv, create valid Python boolean expressions (e.g., "row['age'] > 18")
- Order tasks logically (e.g., list/read before analyze, analyze before modify)
- If user doesn't specify an output filename, generate a reasonable one"""

        # Add few-shot examples
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content='User request: "Show me employees with salary above 70000 from employees.csv and save to high_earners.csv"\n\nCreate a complete execution plan with all necessary tasks.'),
            SystemMessage(content='''{
                "tasks": [
                    {
                        "description": "Filter employees with salary above 70000",
                        "tool_name": "filter_csv",
                        "tool_args": {"filename": "employees.csv", "condition": "row['salary'] > 70000", "output_filename": "high_earners.csv"},
                        "requires_approval": true
                    }
                ],
                "description": "Filter employees.csv to show only high earners and save results"
            }'''),
            HumanMessage(content=f"User request: {request}\n\nCreate a complete execution plan with all necessary tasks.")
        ]

        # Use structured output - LLM will return Plan object directly
        plan = self.planning_llm.invoke(messages)

        return plan

    def replan(self, original_plan: Plan, completed_tasks: List[Dict], feedback: str = None) -> Plan:
        """Replan based on completed tasks and feedback using LLM reasoning.

        Args:
            original_plan: Original plan
            completed_tasks: List of completed tasks with results
            feedback: Optional feedback from user

        Returns:
            Updated plan generated by LLM
        """
        # Format completed tasks for context
        completed_context = "\n\n".join([
            f"Task {i+1}: {task.get('description', 'N/A')}\n"
            f"Tool: {task.get('tool_name', 'N/A')}\n"
            f"Status: {task.get('status', 'N/A')}\n"
            f"Result: {task.get('result', 'N/A')}"
            for i, task in enumerate(completed_tasks)
        ])

        feedback_context = f"\n\nUser feedback: {feedback}" if feedback else ""

        system_prompt = f"""You are a replanning agent. Analyze the original plan, completed tasks, and any feedback to create an updated plan.

**Original Plan:**
{original_plan.description}

**Completed Tasks:**
{completed_context}
{feedback_context}

**Your Task:**
Based on the progress and feedback, determine what tasks remain or need to be added/modified. Create a new plan that:
1. Continues from where we left off
2. Incorporates any user feedback
3. Adjusts based on results from completed tasks
4. May add new tasks if needed based on discoveries

Return a complete updated plan."""

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content="Create the updated execution plan based on the context provided.")
        ]

        # Use LLM with structured output for replanning
        updated_plan = self.planning_llm.invoke(messages)

        return updated_plan
