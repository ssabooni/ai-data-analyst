"""Interactive agent for handling simple queries with LLM reasoning."""
from typing import Dict, Any, Optional, Union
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

    def process_query(
            self,
            query: str,
            available_files: Union[list, None] = None,
            context: Union[Dict[str, Any], None] = None,
            conversation_history: Union[list, None] = None) -> Dict[str, Any]:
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

        history_context = ""
        if conversation_history and len(conversation_history) > 1:
            # Include recent conversation for context
            recent_history = conversation_history[-6:]
            history_lines = []
            for msg in recent_history:
                role = "User" if hasattr(msg, 'type') and msg.type == "human" else "Assistant"
                content = msg.content if hasattr(msg, 'content') else str(msg)
                history_lines.append(f"{role}: {content}")
            history_context = f"\n\nRecent conversation:\n" + "\n".join(history_lines)

        # Step 1: LLM determines which tool to use and with what arguments
        task_prompt = f"""You are an expert at analyzing user queries and selecting the appropriate tool to answer them.

Available tools (choose exactly one):
- analyze_table(filename: str, directory: Optional[str]) - Get comprehensive CSV analysis and description
- show_top_rows(filename: str, n: int, directory: Optional[str]) - Display first N rows
- classify_columns(filename: str, directory: Optional[str]) - Classify column data types and content
- get_csv_statistics(filename: str, directory: Optional[str]) - Statistical summary of numeric columns
- query_csv(filename: str, condition: str, directory: Optional[str]) - Query and display rows matching a condition (read-only)

GOAL:
Analyze the user's query and return a single JSON object that exactly matches the TaskExecution schema:
{{"tool_name": "<one of the allowed tool names>", "tool_args": {{ ... }}, "reasoning": "<explain why this tool and these args>"}}

STRICT REQUIREMENTS:
- Output ONLY a single JSON object (no surrounding text). The JSON must contain:
  - tool_name: one of the allowed tool names listed above.
  - tool_args: a dictionary containing all required parameters for the chosen tool and only relevant parameters.
  - reasoning: a clear explanation of why this tool and these exact arguments were chosen.
- Do NOT combine tools. Select exactly one tool.
- Do NOT invent parameter names. Use the parameter names shown in the tool list.
- NEVER leave required parameters (like 'filename') empty or missing.

FILENAME RESOLUTION RULES:
- ALWAYS extract exact filenames explicitly mentioned in the user's query (e.g., "employees.csv" -> {{ "filename": "employees.csv" }}).
- If the user refers to "the file" or "the table" and available_files is provided:
  - If exactly one CSV-like file exists in available_files, use that filename.
  - If multiple candidates exist, pick the file whose filename shares the most keywords with the query (case-insensitive). If still ambiguous, choose the first CSV in available_files and clearly state this choice in 'reasoning'.
- If no filename appears in the query and no available_files are provided:
  - If the user's intent is clearly to inspect files (e.g., "what files do we have?"), choose list_files with {{ "directory": None }} and explain why.
  - If the user asks to analyze data but no files exist, choose list_files with {{ "directory": None }} to surface files and explain the choice.

DEFAULTS:
- For analyze_table: use {{ "filename": "<resolved_filename>" }}
- For show_top_rows: if user specifies a number, use it; otherwise default to {{ "n": 10 }}.
- For classify_columns and get_csv_statistics: include only {{ "filename": "<resolved_filename>" }} unless other parameters are explicitly requested.
- For query_csv: provide {{"filename": "the_file.csv", "condition": "row['column'] == 'value'"}}

ERROR/AMBIGUITY HANDLING:
- If you must guess a filename because the query is ambiguous, make an explicit statement in 'reasoning' describing the heuristic used.
- If none of the available tools can satisfy the request, set tool_name to one of the allowed tools that best helps (for example, list_files to discover files) and explain why.

EXAMPLES (must be strictly JSON as above):
- User: "Show me the top 5 rows of employees.csv"
  -> {{ "tool_name": "show_top_rows", "tool_args": {{ "filename": "employees.csv", "n": 5 }}, "reasoning": "User explicitly asked for top 5 rows of employees.csv" }}
- User: "Analyze the structure of data.csv"
  -> {{ "tool_name": "analyze_table", "tool_args": {{ "filename": "data.csv" }}, "reasoning": "User requested a comprehensive structure analysis of data.csv" }}

Now, given the available files and context below, determine the single best tool and exact arguments to use for the user's query, and return ONLY the JSON object described above.

{files_context}{additional_context}{history_context}

User query: {query}"""

        # Add few-shot examples to guide the LLM
        task_messages = [
            SystemMessage(content=task_prompt),
            HumanMessage(content='User query: "Show me the top 5 rows of employees.csv"\n\nDetermine which tool to use and with what arguments.'),
            SystemMessage(content='{"tool_name": "show_top_rows", "tool_args": {"filename": "employees.csv", "n": 5}, "reasoning": "User explicitly asked to see the top 5 rows of employees.csv file"}'),
            HumanMessage(content='User query: "Analyze the structure of data.csv"\n\nDetermine which tool to use and with what arguments.'),
            SystemMessage(content='{"tool_name": "analyze_table", "tool_args": {"filename": "data.csv"}, "reasoning": "User wants a comprehensive analysis of the structure of data.csv"}'),
            HumanMessage(content='User query: "Get statistics for sales.csv"\n\nDetermine which tool to use and with what arguments.'),
            SystemMessage(content='{"tool_name": "get_csv_statistics", "tool_args": {"filename": "sales.csv"}, "reasoning": "User wants statistical summary of numeric columns in sales.csv"}'),
            HumanMessage(content='User query: "Find engineering employees in employees.csv"\n\nDetermine which tool to use and with what arguments.'),
            SystemMessage(content='{"tool_name": "query_csv", "tool_args": {"filename": "employees.csv", "condition": "row[\'department\'] == \'Engineering\'"}, "reasoning": "User wants to filter and display rows where department is Engineering"}'),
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
Produce a concise, accurate, user-friendly natural language response that:
- Directly answers the user's query using the tool result, or explains why it couldn't be answered.
- Uses a conversational but precise tone.
- Summarizes the most important findings in 2-4 bullet points when data is returned.
- Includes a one-sentence "What I did" describing the tool and parameters used (cite filenames exactly as in tool_args).
- If tabular data or rows were returned, include a small preview (up to 10 rows) formatted as a Markdown table or a fenced code block labeled "Preview".
- Clearly surface any errors in plain language and suggest concrete next steps (e.g., check filename, provide another file, or run a different analysis).
- Do NOT hallucinate values; if information is missing or uncertain, explicitly say so.
- End with a concise "Next steps" section (1–2 actionable suggestions) if further action is helpful.

OUTPUT CONSTRAINTS:
- Return only a natural language string for the "response" field (no raw JSON or internal logs).
- Ensure the content references filenames and data sources verbatim from tool_args or results.
- Keep the response concise (preferably under ~300 words) unless the user explicitly requested a long report.
- Set used_tool_result = true if the response relies on the execution output, otherwise false.

Example structure (when execution succeeded and rows returned):
---
[Short answer to user question]

What I did: Read the first 10 rows of "employees.csv".
Key findings:
- 1) There are X rows and Y columns.
- 2) The "salary" column appears numeric and ranges from A to B.

Preview:
```csv
...csv rows...
```

Next steps:
- Suggestion 1
- Suggestion 2
---

If execution failed, show a brief explanation of the error and 1–2 suggested fixes or follow-ups (e.g., "I couldn't find employees.csv — try 'list files' or provide the correct filename").

Be concise, accurate, and helpful."""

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

    def needs_more_info(self, query: str, available_files: Union[list, None] = None) -> tuple[bool, str]:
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

        prompt = f"""You are analyzing whether a user query can be answered with the available information.

Return values must match the InfoNeeded schema:
- needs_more_info: boolean
- clarifying_question: a single concise question to ask the user, or an empty string if no question is needed
- reasoning: a brief explanation of what is missing or why no clarification is required

STRICT GUIDELINES:
- If needs_more_info is True, clarifying_question MUST be a single direct question (not multiple questions). Prefer the most important missing item.
- If needs_more_info is False, set clarifying_question to an empty string and use reasoning to explain why (e.g., "single file available" or "reasonable defaults applied").
- Keep reasoning concise (1–3 sentences) and state any heuristic used.

FILENAME / FILES HEURISTICS:
- ALWAYS check available_files when the user refers to "the file", "the table", or uses vague file references.
- If exactly one CSV-like file exists in available_files -> no file clarification needed.
- If multiple candidate files exist and the query doesn't name one -> needs_more_info = True and ask "Which file should I use: <list a short sample of the top 3 candidate filenames>?" (clarifying_question should include filenames only if succinct).
- If a filename is mentioned in the query, do NOT ask about filename.

PARAMETER HEURISTICS AND DEFAULTS:
- For requests needing a numeric parameter (e.g., "top N rows"): if N is missing, apply sensible default (n=10) and do NOT ask, unless the user explicitly asked for a different number.
- For analyses that require a specific column or date range: if not provided and ambiguity affects the result, ask a focused question (e.g., "Which column should I analyze for statistics?").
- If the user's intent requires an unsupported tool or ambiguous action (e.g., "make a fancy chart" without spec), ask a single clarifying question narrowing the desired outcome.

PRIORITIZATION:
- If multiple clarifications are possible, ask only the highest-impact question (the one that most prevents correct execution).
- Prefer questions that can be answered quickly by the user (filename, column name, number of rows, time range).

EXAMPLES:
- Query: "Show me the table" and available_files contains multiple CSVs -> needs_more_info=True, clarifying_question="Which file do you mean: sales.csv, customers.csv, or orders.csv?", reasoning explains ambiguity.
- Query: "Show top rows of employees.csv" -> needs_more_info=False, clarifying_question="", reasoning="Filename provided".
- Query: "Show me the top rows" and only one CSV exists -> needs_more_info=False, clarifying_question="", reasoning="Single CSV available; default n=10 applied".

Now analyze the following and return the InfoNeeded response accordingly.

{files_context}
User query: {query}"""

        messages = [
            SystemMessage(content=prompt),
            HumanMessage(content="Analyze whether more information is needed.")
        ]

        decision = info_llm.invoke(messages)
        return decision["needs_more_info"], decision["clarifying_question"]
