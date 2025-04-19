"""Planning agent that creates and manages execution plans."""
from typing import List, Dict, Any
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, BaseMessage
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

        system_prompt = f"""You are an expert task planning agent. Your job is to produce a Plan object that accurately and safely fulfills the user's request.

OUTPUT CONSTRAINTS:
- Return only a Plan-conforming object (no extra commentary). The Plan must contain:
  - tasks: a list of tasks where each task includes id, description, tool_name, tool_args, requires_approval, status.
  - description: a short summary of the plan.
- Use the exact tool names and parameter names listed below. Do not invent parameters.
- Set requires_approval=True for any write/modify/delete operations (write_file, delete_file, add_column_to_csv, filter_csv). Other tasks should use requires_approval=False.
- Set status to "pending" for newly created tasks.

AVAILABLE TOOLS (use exactly these names and parameter keys):
- list_files(directory: Optional[str])
- read_file(filename: str, directory: Optional[str])
- write_file(filename: str, content: str, directory: Optional[str])  [REQUIRES_APPROVAL]
- delete_file(filename: str, directory: Optional[str])  [REQUIRES_APPROVAL]
- get_file_info(filename: str, directory: Optional[str])
- analyze_table(filename: str, directory: Optional[str])
- show_top_rows(filename: str, n: int, directory: Optional[str])
- classify_columns(filename: str, directory: Optional[str])
- get_csv_statistics(filename: str, directory: Optional[str])
- add_column_to_csv(filename: str, new_column_name: str, formula: str, output_filename: str, directory: Optional[str])  [REQUIRES_APPROVAL]
- filter_csv(filename: str, condition: str, output_filename: str, directory: Optional[str])  [REQUIRES_APPROVAL]

PLANNING RULES & HEURISTICS:
- Decompose the request into minimal executable tasks. Each task must be actionable by a single tool.
- Order tasks logically (e.g., list/read before analyze; analyze before modify).
- When inferring filenames:
  - Prefer explicit filenames from the user's request.
  - If none provided and available_files includes exactly one CSV-like file, use it and note the assumption in the task description.
  - If multiple candidates exist and the user did not specify, do NOT guess — include a preliminary list_files or a read_file validation step, or generate a task that asks for user confirmation (but mark as requires_approval only if it writes).
- For formulas and conditions:
  - Use valid Python expressions referencing row, e.g., "row['col1'] + row['col2']" or "row['age'] > 18".
- When an output filename is required and the user didn't provide one, generate a deterministic descriptive name (e.g., "source_filtered.csv" or "request_result.csv") and include it in tool_args.
- Apply sensible defaults: show_top_rows n=10 if unspecified; list_files directory=None.

ERROR HANDLING & VALIDATION:
- If a transformation may fail due to missing columns or schema mismatch, add a preliminary validation/read task to check the required columns.
- If a write/overwrite action is included, ensure a clear separate task exists for the write and mark it requires_approval=True.
- If any step depends on the result of an earlier step, reflect that ordering explicitly and include any needed read/validation tasks.

EXAMPLES:
- User: "Filter employees with salary >70000 and save as high_earners.csv"
  -> tasks: [
       { "description":"Filter employees with salary above 70000",
         "tool_name":"filter_csv",
         "tool_args":{"filename":"employees.csv","condition":"row['salary'] > 70000","output_filename":"high_earners.csv"},
         "requires_approval": True, "status":"pending" }
     ],
     description: "Filter employees.csv to high_earners.csv"
- User: "Show top rows of the table" with a single CSV in workspace
  -> include show_top_rows with inferred filename and n=10, and note the assumption in the task description.

Now create a concrete Plan for the request below, using files from the workspace when appropriate.
{files_context}

User request: {request}"""

        # Add few-shot examples
        messages: List[BaseMessage] = [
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
        result = self.planning_llm.invoke(messages)
        plan: Plan = Plan.model_validate(result)

        return plan

    def replan(self, original_plan: Plan, completed_tasks: List[Dict], feedback: str | None = None) -> Plan:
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

        system_prompt = f"""You are a replanning agent. Your job is to examine the original plan, the results of completed tasks, and optional user feedback, then produce an updated Plan that continues execution safely and logically.

OUTPUT CONSTRAINTS:
- Return only an updated Plan-conforming object (no extra text).
- Tasks in the updated plan must follow the Task model: id, description, tool_name, tool_args, requires_approval, status.
- Update statuses for tasks already completed when appropriate; new tasks should have status "pending".

REPLANNING GUIDELINES:
- Review completed tasks and their 'status' and 'result':
  - If a completed task succeeded, continue from the next logical step.
  - If a completed task failed, add one or more remediation tasks (e.g., validation, alternate approach, ask user) and document the reason in the task descriptions.
- Incorporate user feedback by modifying existing pending tasks or adding new tasks that address the feedback.
- Preserve approvals: do not automatically convert requires_approval tasks into non-approval.
- If a completed task revealed missing columns or unexpected schema, add validation and exploratory read tasks before further transforms.
- If the original plan included write tasks that were not approved/executed, keep them pending and optionally add a confirmation task.

PRIORITIZATION:
- Focus the updated plan on minimal changes required to move forward safely.
- If multiple remediation paths exist, prefer the one that gathers more information (read/validate) before destructive actions.

EXAMPLE SCENARIOS:
- A filter task failed because 'salary' column missing -> add a read_file or classify_columns task, then either adjust the filter condition or ask the user to confirm the correct column.
- A write task was pending and user feedback says "save as final_report.csv" -> update the tool_args.output_filename and keep requires_approval=True.

Context:
Original plan description:
{original_plan.description}

Completed tasks summary:
{completed_context}
{feedback_context}

Create and return a single updated Plan that continues from the current state."""

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content="Create the updated execution plan based on the context provided.")
        ]

        # Use LLM with structured output for replanning
        result = self.planning_llm.invoke(messages)
        updated_plan: Plan = Plan.model_validate(result)

        return updated_plan
