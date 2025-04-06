"""Interactive agent for handling simple queries with LLM reasoning."""
from typing import Dict, Any, Optional
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel, Field
from app.agents.executor import ExecutorAgent


class TaskExecution(BaseModel):
    """Structured output for task execution decision."""
    tool_name: str = Field(description="Name of the tool to execute")
    tool_args: Dict[str, Any] = Field(default_factory=dict, description="Arguments for the tool (e.g., {'filename': 'data.csv'})")
    reasoning: str = Field(description="Explanation for choosing this tool and arguments")


class ResponseGeneration(BaseModel):
    """Structured output for response generation."""
    response: str = Field(description="Natural language response to the user")
    used_tool_result: bool = Field(description="Whether the response incorporates tool execution results")


class InteractiveAgent:
    """Agent for handling simple, single-step queries using LLM reasoning."""

    def __init__(self, model: str = "gpt-4o-mini"):
        """Initialize the interactive agent."""
        self.llm = ChatOpenAI(model=model, temperature=0)
        self.executor = ExecutorAgent()
        self.task_llm = self.llm.with_structured_output(TaskExecution)
        self.response_llm = self.llm.with_structured_output(ResponseGeneration)

    def process_query(self, query: str, available_files: list | None = None, context: Dict[str, Any] | None = None) -> Dict[str, Any]:
        """Process a simple query using LLM to determine tool and arguments.

        Args:
            query: User's query
            available_files: List of available files
            context: Additional context

        Returns:
            Dictionary with response and execution details
        """
        files_context = ""
        if available_files:
            files_context = f"\n\nAvailable files:\n" + "\n".join(f"  - {f}" for f in available_files)

        additional_context = ""
        if context:
            additional_context = "\n\nAdditional context:\n" + "\n".join(f"  {k}: {v}" for k, v in context.items())

        # Step 1: LLM determines which tool to use and with what arguments
        task_prompt = f"""You are an expert at analyzing user queries and selecting the appropriate tool to answer them.

Available tools:

**File Operations:**
- list_files(directory: Optional[str]) - List files in a directory
- read_file(filename: str, directory: Optional[str]) - Read a text file
- get_file_info(filename: str, directory: Optional[str]) - Get file metadata

**CSV Analysis:**
- analyze_table(filename: str, directory: Optional[str]) - Get comprehensive CSV analysis and description
- show_top_rows(filename: str, n: int, directory: Optional[str]) - Display first N rows
- classify_columns(filename: str, directory: Optional[str]) - Classify column data types and content
- get_csv_statistics(filename: str, directory: Optional[str]) - Statistical summary of numeric columns

{files_context}{additional_context}

**Your Task:**
Analyze the user's query and select the single most appropriate tool to answer it. You MUST provide:
1. The exact tool name to use (e.g., "analyze_table")
2. The complete arguments dictionary for that tool with ALL required parameters
3. Your reasoning for this choice

**Critical Instructions for Arguments:**
- ALWAYS extract filenames mentioned in the query (e.g., if query mentions "employees.csv", use {{"filename": "employees.csv"}})
- If user says "the table" or "the file", use the filename from available_files list
- For analyze_table: provide {{"filename": "the_file.csv"}}
- For show_top_rows: provide {{"filename": "the_file.csv", "n": 10}}
- For classify_columns: provide {{"filename": "the_file.csv"}}
- Never leave required parameters like 'filename' empty or missing
- Extract exact filenames from the user's query text"""

        # Add few-shot examples to guide the LLM
        task_messages = [
            SystemMessage(content=task_prompt),
            HumanMessage(content='User query: "Show me the top 5 rows of employees.csv"\n\nDetermine which tool to use and with what arguments.'),
            SystemMessage(content='{"tool_name": "show_top_rows", "tool_args": {"filename": "employees.csv", "n": 5}, "reasoning": "User explicitly asked to see the top 5 rows of employees.csv file"}'),
            HumanMessage(content='User query: "Analyze the structure of data.csv"\n\nDetermine which tool to use and with what arguments.'),
            SystemMessage(content='{"tool_name": "analyze_table", "tool_args": {"filename": "data.csv"}, "reasoning": "User wants a comprehensive analysis of the structure of data.csv"}'),
            HumanMessage(content='User query: "Get statistics for sales.csv"\n\nDetermine which tool to use and with what arguments.'),
            SystemMessage(content='{"tool_name": "get_csv_statistics", "tool_args": {"filename": "sales.csv"}, "reasoning": "User wants statistical summary of numeric columns in sales.csv"}'),
            HumanMessage(content=f"User query: {query}\n\nDetermine which tool to use and with what arguments.")
        ]

        # Get tool selection from LLM
        task_execution = self.task_llm.invoke(task_messages)

        # Step 2: Execute the tool
        execution_result = self.executor.execute_task({
            "tool_name": task_execution["tool_name"],
            "tool_args": task_execution["tool_args"]
        })

        # Step 3: LLM generates natural language response based on results
        response_prompt = f"""You are a helpful assistant generating responses to user queries based on tool execution results.

User query: {query}

Tool executed: {task_execution["tool_name"]}
Tool arguments: {task_execution["tool_args"]}
Execution successful: {execution_result['success']}
Result: {execution_result.get('result') or execution_result.get('error')}

**Your Task:**
Generate a clear, natural language response that:
1. Answers the user's query based on the tool result
2. Is conversational and friendly
3. Formats the information clearly (use markdown formatting if appropriate)
4. Explains what was done if relevant

If the execution failed, explain the error in a user-friendly way."""

        response_messages = [
            SystemMessage(content=response_prompt),
            HumanMessage(content="Generate the response.")
        ]

        response_generation = self.response_llm.invoke(response_messages)

        return {
            "response": response_generation["response"],
            "tool_used": task_execution["tool_name"],
            "tool_args": task_execution["tool_args"],
            "execution_success": execution_result['success'],
            "raw_result": execution_result.get('result'),
            "error": execution_result.get('error')
        }

    def needs_more_info(self, query: str, available_files: list | None = None) -> tuple[bool, str]:
        """Determine if more information is needed using LLM reasoning.

        Args:
            query: User's query
            available_files: List of available files

        Returns:
            Tuple of (needs_info, question_to_ask)
        """
        class InfoNeeded(BaseModel):
            needs_more_info: bool = Field(description="Whether more information is required")
            clarifying_question: str = Field(description="Question to ask user, or empty if no info needed")
            reasoning: str = Field(description="Explanation for the decision")

        info_llm = self.llm.with_structured_output(InfoNeeded)

        files_context = ""
        if available_files:
            files_context = f"\n\nAvailable files: {', '.join(available_files)}"

        prompt = f"""You are analyzing whether a user query can be answered with available information.

User query: {query}
{files_context}

**Determine if:**
1. The query can be answered with the available information
2. Additional information is needed (e.g., which file to use, what parameters to apply)

**Examples needing clarification:**
- User says "show me the table" but multiple CSV files exist
- User says "analyze the data" but no files are specified
- Parameters are unclear or missing

**Examples NOT needing clarification:**
- Only one relevant file exists and user refers to "the file/table"
- Query is complete with all necessary information
- Reasonable defaults can be applied

If more information is needed, formulate a specific, helpful question."""

        messages = [
            SystemMessage(content=prompt),
            HumanMessage(content="Analyze whether more information is needed.")
        ]

        decision = info_llm.invoke(messages)
        return decision["needs_more_info"], decision["clarifying_question"]
