"""Memory manager for extracting and storing conversation context."""
from typing import Dict, Any, List
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel, Field


class MemoryUpdate(BaseModel):
    user_name: str = Field(default="", description="User's name if mentioned")
    user_preferences: Dict[str, Any] = Field(default_factory=dict, description="User preferences")
    current_file: str = Field(default="", description="File currently being discussed")
    facts: List[str] = Field(default_factory=list, description="Important facts to remember")
    has_updates: bool = Field(description="Whether any memory updates were found")


class MemoryManager:

    def __init__(self, model: str = "gpt-4o-mini"):
        self.llm = ChatOpenAI(model=model, temperature=0)
        self.extractor_llm = self.llm.with_structured_output(MemoryUpdate)

    def extract_memory_updates(self, messages: List, current_memory: Dict[str, Any] | None = None) -> Dict[str, Any]:
        """Extract memory updates from recent messages.

        Args:
            messages: Recent conversation messages
            current_memory: Current memory state

        Returns:
            Updated memory dictionary
        """
        if not messages:
            return current_memory or {}

        # Get last 2-4 messages for analysis
        recent_messages = messages[-4:]

        # Format conversation
        conversation = []
        for msg in recent_messages:
            role = "User" if hasattr(msg, 'type') and msg.type == "human" else "Assistant"
            content = msg.content if hasattr(msg, 'content') else str(msg)
            conversation.append(f"{role}: {content}")

        conversation_text = "\n".join(conversation)

        current_memory_str = ""
        if current_memory:
            current_memory_str = f"\n\nCurrent memory:\n" + "\n".join(
                f"  {k}: {v}" for k, v in current_memory.items() if v
            )

        prompt = f"""Analyze this conversation and extract any important information to remember.

Conversation:
{conversation_text}{current_memory_str}

Extract:
1. User's name if mentioned (e.g., "My name is John")
2. User preferences or settings
3. Files or tables currently being discussed
4. Important facts that should be remembered

Only update fields that have new information. Leave fields empty if no updates."""

        messages_to_send = [
            SystemMessage(content=prompt),
            HumanMessage(content="Extract memory updates from this conversation.")
        ]

        updates = self.extractor_llm.invoke(messages_to_send)

        # Merge with existing memory
        memory = current_memory or {}

        if updates["has_updates"]:
            if updates["user_name"]:
                memory["user_name"] = updates["user_name"]

            if updates["user_preferences"]:
                if "preferences" not in memory:
                    memory["preferences"] = {}
                memory["preferences"].update(updates["user_preferences"])

            if updates["current_file"]:
                memory["current_file"] = updates["current_file"]

            if updates["facts"]:
                if "facts" not in memory:
                    memory["facts"] = []
                # Add only new facts
                for fact in updates["facts"]:
                    if fact not in memory["facts"]:
                        memory["facts"].append(fact)

        return memory

    def get_memory_context(self, memory: Dict[str, Any]) -> str:
        """Format memory as a context string for agents.

        Args:
            memory: Memory dictionary

        Returns:
            Formatted context string
        """
        if not memory:
            return ""

        context_parts = []

        if memory.get("user_name"):
            context_parts.append(f"User's name: {memory['user_name']}")

        if memory.get("current_file"):
            context_parts.append(f"Currently discussing: {memory['current_file']}")

        if memory.get("facts"):
            facts_str = "\n  - ".join(memory["facts"])
            context_parts.append(f"Important facts:\n  - {facts_str}")

        if memory.get("preferences"):
            prefs_str = "\n  ".join(f"{k}: {v}" for k, v in memory["preferences"].items())
            context_parts.append(f"User preferences:\n  {prefs_str}")

        if context_parts:
            return "\n\nShared Memory:\n" + "\n".join(context_parts)

        return ""
