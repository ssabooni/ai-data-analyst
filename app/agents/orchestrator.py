"""Orchestrator agent that routes requests to appropriate sub-agents."""
from typing import Literal, Dict, Any
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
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

    def classify_intent(self, message: str, available_files: list = None) -> IntentClassification:
        """Classify user intent to determine routing.

        Args:
            message: User's message
            available_files: List of available files in the workspace

        Returns:
            IntentClassification with mode and reasoning
        """
        files_context = ""
        if available_files:
            files_context = f"\n\nAvailable files: {', '.join(available_files)}"

        system_prompt = f"""You are an intent classification agent. Your job is to analyze user requests and determine the appropriate mode of operation.

Modes:
1. **chat**: General conversation, greetings, or questions that don't require file operations or complex tasks
   - Examples: "Hello", "How are you?", "What can you do?"

2. **interactive**: Questions or simple tasks that can be executed immediately without creating a plan
   - Examples: "What is this table about?", "Show me top 10 rows", "Classify columns in data.csv"
   - These may require asking clarifying questions if information is missing
   - Typically read-only operations or single-step tasks

3. **planning**: Complex tasks that require multiple steps or write operations
   - Examples: "Add a column to the table and save it as test.csv", "Analyze data.csv and create a summary report"
   - Requires creating a plan with multiple tasks
   - Often involves write operations that need approval

Guidelines:
- If the request is just a greeting or general question, use "chat" mode
- If the request is a simple query or read operation, use "interactive" mode
- If the request involves multiple steps, file modifications, or needs a structured plan, use "planning" mode
- Consider whether the request requires human approval (write operations) - these should use "planning" mode
{files_context}"""

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"User request: {message}")
        ]

        classification = self.classifier_llm.invoke(messages)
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

Analyze the user's request and current context to determine if you have enough information to proceed, or if you need to ask for clarification.

**Common scenarios requiring clarification:**
- User mentions "the file" but multiple files exist or no files are specified
- User wants to add a column but doesn't specify the column name or formula
- User wants to filter data but doesn't specify the condition
- User mentions vague references like "that table" without clear context
- Parameters are ambiguous or missing

**When NOT to ask for clarification:**
- Information can be reasonably inferred from context
- Request is a simple greeting or general question
- Context provides enough information to proceed
- Only one file is available and user says "the file"

Provide a clear, specific question if clarification is needed."""

        context_str = "\n".join([f"{k}: {v}" for k, v in context.items()])

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"""User request: {message}

Current context:
{context_str}

Determine if clarification is needed and formulate a question if necessary.""")
        ]

        decision = clarification_llm.invoke(messages)
        return decision.needs_clarification, decision.question

    def generate_response(self, message: str, mode: str) -> str:
        """Generate a conversational response for chat mode.

        Args:
            message: User's message
            mode: Current mode

        Returns:
            Response string
        """
        if mode == "chat":
            system_prompt = """You are a helpful AI assistant that can help with file operations and CSV data analysis.

You have access to tools that can:
- List, read, write, and delete files
- Analyze CSV files (show rows, classify columns, get statistics)
- Add columns and filter CSV data

When users greet you or ask general questions, respond in a friendly and helpful manner.
Explain what you can do if asked."""

            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=message)
            ]

            response = self.llm.invoke(messages)
            return response.content

        return ""
