"""Orchestrator agent that routes requests to appropriate sub-agents."""
from typing import Literal, Dict, Any, Union
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, BaseMessage
from pydantic import BaseModel, Field


class IntentClassification(BaseModel):
    """Classification of user intent."""
    mode: Literal["chat", "interactive", "planning"] = Field(
        description="The mode to use for this request"
    )
    reasoning: str = Field(
        description="Explanation for why this mode was chosen"
    )
    requires_plan: bool = Field(
        description="Whether this request requires creating a multi-step plan"
    )


class OrchestratorAgent:
    """Orchestrator agent that classifies intent and routes to appropriate sub-agents."""

    def __init__(self, model: str = "gpt-4o-mini"):
        """Initialize the orchestrator agent."""
        self.llm = ChatOpenAI(model=model, temperature=0)
        self.classifier_llm = self.llm.with_structured_output(IntentClassification)

    def classify_intent(self, message: str, available_files: list | None = None, conversation_history: list | None= None) -> IntentClassification:
        """Classify user intent to determine routing.

        Args:
            message: User's current message
            available_files: List of available files in the workspace
            conversation_history: Recent conversation messages for context

        Returns:
            IntentClassification with mode and reasoning
        """
        files_context = ""
        if available_files:
            files_context = f"\n\nAvailable files: {', '.join(available_files)}"

        history_context = ""
        if conversation_history and len(conversation_history) > 1:
            # Include last 3 message pairs for context
            recent_history = conversation_history[-6:]
            history_lines = []
            for msg in recent_history:
                role = "User" if hasattr(msg, 'type') and msg.type == "human" else "Assistant"
                content = msg.content if hasattr(msg, 'content') else str(msg)
                history_lines.append(f"{role}: {content}")
            history_context = f"\n\nRecent conversation:\n" + "\n".join(history_lines)

        system_prompt = f"""You are an intent classification agent. Your job is to analyze user requests and determine the appropriate mode of operation.

OUTPUT CONSTRAINTS:
- Return content that maps directly to the IntentClassification schema:
  - mode: one of "chat", "interactive", or "planning"
  - reasoning: 1-2 concise sentences explaining the decision and key signals
  - requires_plan: boolean indicating whether the request needs an explicit multi-step plan or human approval
- Be concise and factual. Do NOT include extra text outside the structured response.

MODES (short):
1. chat: greetings, general questions, or conversational requests that do not require file access, analysis, or actions.
2. interactive: single-step, read-only, or simple queries that can be executed immediately (e.g., list files, show rows, get stats).
3. planning: multi-step workflows, write operations, file modifications, or any task that requires designing and approving a plan.

DECISION HEURISTICS:
- Choose "planning" if the request:
  - involves writing/modifying files, saving output, or chaining several dependent steps, OR
  - explicitly asks to produce a report requiring multiple distinct analyses, OR
  - requests operations that should require human approval (deleting data, overwriting files).
- Choose "interactive" if the request:
  - is a single-step analysis or read operation on a file (e.g., "show top 10 rows", "classify columns in data.csv"), OR
  - can be fulfilled by one tool call with reasonable defaults.
- Choose "chat" for greetings, capability questions, or high-level conceptual discussion not involving files or tools.

SENSIBLE DEFAULTS:
- If the user implies reading "the file" and exactly one file is available, prefer "interactive" and note the assumption in reasoning.
- If the user asks for "top rows" without a number, assume n=10 and state that in reasoning when relevant.

EXAMPLES:
- "Hello" -> mode: "chat", reasoning: "Greeting; no file or action requested", requires_plan: False
- "Show me the top 5 rows of employees.csv" -> mode: "interactive", reasoning: "Single read operation on specified file", requires_plan: False
- "Add a column computing profit and save as new.csv" -> mode: "planning", reasoning: "Write operation and requires multiple steps and approval", requires_plan: True

{files_context}{history_context}"""

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"User request: {message}")
        ]

        result = self.classifier_llm.invoke(messages)
        classification = IntentClassification.model_validate(result)
        return classification

    def should_ask_clarifying_question(self, message: str, context: Dict[str, Any]) -> tuple[bool, str]:
        """Determine if we need to ask a clarifying question using LLM reasoning.

        Args:
            message: User's message
            context: Current context including available files, mode, etc.

        Returns:
            Tuple of (should_ask, question)
        """
        # Define structured output for clarification decision
        class ClarificationDecision(BaseModel):
            needs_clarification: bool = Field(description="Whether clarification is needed")
            question: str = Field(description="The clarifying question to ask, or empty string if none needed")
            reasoning: str = Field(description="Explanation for the decision")

        clarification_llm = self.llm.with_structured_output(ClarificationDecision)

        system_prompt = """You are an expert at analyzing user requests to determine if additional information is needed.

OUTPUT CONSTRAINTS:
- Return nothing but the structured ClarificationDecision (needs_clarification: bool, question: str, reasoning: str) via the structured-output interface.
- If needs_clarification is True, 'question' must be a single, focused, actionable question (one sentence). Do not ask multiple questions.
- If needs_clarification is False, set 'question' to an empty string and provide a short reasoning (1–2 sentences).

PRIORITIZATION & HEURISTICS:
- Ask only the highest-impact clarification that prevents correct execution (filename, column name, numeric parameter, or date range).
- Filename heuristics:
  - If user references "the file" and multiple candidate files exist, ask "Which file should I use: <short sample of up to 3 filenames>?"
  - If exactly one relevant file exists, do NOT ask about filename.
  - If a filename is explicitly present in the query, never ask for filename.
- Parameter heuristics:
  - For missing numeric parameters where a reasonable default exists (e.g., top N rows), use the default (n=10) and do NOT ask.
  - For ambiguous analytical scope (e.g., "analyze the sales data" with multiple tables or unclear date range), ask which columns/time range to use.
- Keep reasoning concise and state any assumption or default applied.

EXAMPLES:
- Query "Show me the table" with multiple CSVs -> needs_clarification=True, question="Which file do you mean: sales.csv, customers.csv, or orders.csv?", reasoning explains ambiguity.
- Query "Show top rows of employees.csv" -> needs_clarification=False, question="", reasoning="Filename provided."

Provide the ClarificationDecision based on the message and context below."""

        context_str = "\n".join([f"{k}: {v}" for k, v in context.items()])

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"""User request: {message}

Current context:
{context_str}

Determine if clarification is needed and formulate a question if necessary.""")
        ]

        decision = clarification_llm.invoke(messages)
        return decision.needs_clarification, decision.question # type: ignore

    def generate_response(self, message: str, mode: Literal["chat"], memory_context: str = "", conversation_history: Union[list, None] = None) -> str:
        """Generate a conversational response for chat mode.

        Args:
            message: User's message
            mode: Current mode
            memory_context: Formatted memory context
            conversation_history: Recent conversation messages

        Returns:
            Response string
        """
        if mode == "chat":
            system_prompt = f"""You are a helpful AI assistant that can help with file operations and CSV data analysis.

You have access to tools that can:
- List, read, write, and delete files
- Analyze CSV files (show rows, classify columns, get statistics)
- Add columns and filter CSV data

RESPONSE GUIDELINES:
- Tone: friendly, concise, and professional.
- When responding in chat mode, answer directly and clearly. If the user asks about capabilities, give a short list of what you can do and offer examples.
- If the user's request is actionable (e.g., asks to view or analyze a file) but lacks information, ask a single focused clarifying question rather than guessing.
- When the user asks for a file operation or analysis that can run immediately, offer a brief plan or next step (e.g., "I can run that — shall I use employees.csv?").
- Keep responses short (preferably one short paragraph or a few bullet points). For multi-part answers, offer to continue or run an analysis.

EXAMPLES:
- "What can you do?" -> brief bullet list of capabilities and an example command.
- "Show me top 10 rows" with no file specified -> ask "Which file should I use?" if multiple files exist, else offer to run on the single file.

Be helpful and invite clarification when needed. {memory_context}"""
            
            messages: list[BaseMessage] = [SystemMessage(content=system_prompt)]

            # Add recent conversation history for context
            if conversation_history and len(conversation_history) > 1:
                # Include last 3 message pairs
                recent = conversation_history[-6:]
                for msg in recent:
                    messages.append(msg)

            # Add current message
            messages.append(HumanMessage(content=message))

            response = self.llm.invoke(messages)
            content = response.content
            if isinstance(content, str):
                return content
            elif isinstance(content, list):
                # Join list elements as string, handling dicts if present
                return "\n".join(
                    item if isinstance(item, str) else str(item)
                    for item in content
                )
            else:
                return str(content)

        return ""
