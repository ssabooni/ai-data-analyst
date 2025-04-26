"""Main LangGraph workflow for multi-agent system."""
import os
from typing import Literal, Dict, Any
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import NodeInterrupt
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
import json

from app.models.state import AgentState
from app.agents.orchestrator import OrchestratorAgent
from app.agents.planner import PlannerAgent
from app.agents.executor import ExecutorAgent
from app.agents.interactive import InteractiveAgent
from app.agents.memory import MemoryManager

# Initialize agents
orchestrator = OrchestratorAgent()
planner = PlannerAgent()
executor = ExecutorAgent()
interactive = InteractiveAgent()
memory_manager = MemoryManager()

UPLOADS_DIR = os.getenv("UPLOADS_DIR", "/app/uploads")


def get_available_files() -> list:
    """Get list of available files in uploads directory."""
    try:
        if os.path.exists(UPLOADS_DIR):
            return [f for f in os.listdir(UPLOADS_DIR) if os.path.isfile(os.path.join(UPLOADS_DIR, f))]
        return []
    except:
        return []


def orchestrator_node(state: AgentState) -> AgentState:
    """Orchestrator node that classifies intent and routes to appropriate mode."""
    # Get the last message from user
    last_message = state["messages"][-1]
    user_message = last_message.content if hasattr(last_message, 'content') else str(last_message)
    user_message_str = normalize_user_message(user_message)

    # Get available files
    available_files = get_available_files()


    # Update shared memory with new information from conversation
    current_memory = state.get("memory", {})
    updated_memory = memory_manager.extract_memory_updates(state["messages"], current_memory)

    # Classify intent using LLM with conversation history for context
    classification = orchestrator.classify_intent(
        user_message_str,
        available_files,
        conversation_history=state["messages"]
    )

    # Update state with mode, intent, and memory
    return {
        **state,
        "mode": classification.mode,
        "intent": classification.reasoning,
        "available_files": available_files,
        "next_agent": classification.mode,
        "memory": updated_memory
    }


def normalize_user_message(user_message):
    """Convert user_message (str | list[str | dict]) to a string."""
    if isinstance(user_message, str):
        return user_message
    elif isinstance(user_message, list):
        parts = []
        for item in user_message:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(json.dumps(item))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    else:
        return str(user_message)


def chat_node(state: AgentState) -> AgentState:
    """Handle chat mode - simple conversational responses."""
    last_message = state["messages"][-1]
    user_message = last_message.content if hasattr(last_message, 'content') else str(last_message)
    user_message_str = normalize_user_message(user_message)

        # Get memory context
    memory = state.get("memory") or {}
    memory_context = memory_manager.get_memory_context(memory)

    # Generate response using LLM with memory and conversation history
    response = orchestrator.generate_response(
        user_message_str,
        "chat",
        memory_context=memory_context,
        conversation_history=state["messages"]
    )

    # Add response to messages
    return {
        **state,
        "messages": state["messages"] + [AIMessage(content=response)],
        "next_agent": None
    }


def interactive_node(state: AgentState) -> AgentState:
    """Handle interactive mode - simple queries with tool execution."""
    last_message = state["messages"][-1]
    user_message = last_message.content if hasattr(last_message, 'content') else str(last_message)
    user_message_str = normalize_user_message(user_message)
    # Check if we need clarification
    needs_info, question = interactive.needs_more_info(user_message_str, state.get("available_files", []))

    if needs_info:
        # Ask clarifying question
        return {
            **state,
            "messages": state["messages"] + [AIMessage(content=question)],
            "next_agent": None,
            "requires_approval": False
        }

        # Process the query (with conversation history)
    result = interactive.process_query(
        user_message_str,
        available_files=state.get("available_files", []),
        context={"mode": "interactive"},
        conversation_history=state["messages"]
    )

    # Add response to messages
    return {
        **state,
        "messages": state["messages"] + [AIMessage(content=result["response"])],
        "results": state.get("results", []) + [result],
        "next_agent": None
    }


def planning_node(state: AgentState) -> AgentState:
    """Create a plan for complex tasks."""
    last_message = state["messages"][-1]
    user_message = last_message.content if hasattr(last_message, 'content') else str(last_message)
    user_message_str = normalize_user_message(user_message)

    # Create plan using LLM
    plan = planner.create_plan(user_message_str, state.get("available_files", []))

    # Convert plan to dict for storage
    plan_dict = {
        "description": plan.description,
        "tasks": [
            {
                "id": task.id,
                "description": task.description,
                "tool_name": task.tool_name,
                "tool_args": task.tool_args,
                "requires_approval": task.requires_approval,
                "status": task.status
            }
            for task in plan.tasks
        ],
        "current_task_index": 0
    }

    # Send plan to user for review
    plan_message = f"I've created a plan to accomplish your request:\n\n**{plan.description}**\n\n"
    plan_message += "Tasks:\n"
    for i, task in enumerate(plan.tasks, 1):
        approval_note = " ⚠️ *[Requires Approval]*" if task.requires_approval else ""
        plan_message += f"{i}. {task.description}{approval_note}\n"

    return {
        **state,
        "messages": state["messages"] + [AIMessage(content=plan_message)],
        "plan": plan_dict,
        "next_agent": "executor"
    }


def executor_node(state: AgentState) -> AgentState:
    """Execute tasks from the plan one by one."""
    plan = state.get("plan")
    if not plan or not plan.get("tasks"):
        return {
            **state,
            "messages": state["messages"] + [AIMessage(content="No plan to execute.")],
            "next_agent": None
        }

    current_index = plan.get("current_task_index", 0)
    tasks = plan["tasks"]

    # Check if we've completed all tasks
    if current_index >= len(tasks):
        return {
            **state,
            "messages": state["messages"] + [AIMessage(content="✅ All tasks completed!")],
            "next_agent": None
        }

    # Get current task
    current_task = tasks[current_index]

    # Check if task requires approval and hasn't been approved yet
    if current_task["requires_approval"] and current_task["status"] == "pending":
        # Raise NodeInterrupt for human approval
        raise NodeInterrupt({
            "type": "approval_required",
            "task": current_task,
            "task_index": current_index,
            "question": f"Do you want to proceed with: {current_task['description']}?"
        })

    # Execute the task (status could be "approved" or not require approval)
    current_task["status"] = "in_progress"
    result = executor.execute_task(current_task)

    # Update task status
    if result["success"]:
        current_task["status"] = "completed"
        current_task["result"] = result["result"]
        status_msg = f"✅ Completed: {current_task['description']}\n\nResult:\n{result['result']}"
    else:
        current_task["status"] = "failed"
        current_task["error"] = result["error"]
        status_msg = f"❌ Failed: {current_task['description']}\n\nError: {result['error']}"

    # Update plan
    tasks[current_index] = current_task
    plan["current_task_index"] = current_index + 1

    # Return updated state
    return {
        **state,
        "plan": plan,
        "messages": state["messages"] + [AIMessage(content=status_msg)],
        "results": state.get("results", []) + [result]
    }


def route_after_orchestrator(state: AgentState) -> Literal["chat", "interactive", "planning"]:
    """Route to appropriate mode after orchestration."""
    mode = state.get("mode", "chat")
    return mode


def should_continue_execution(state: AgentState) -> Literal["executor", "__END__"]:
    """Determine if execution should continue."""
    plan = state.get("plan")
    if not plan:
        return "__END__"

    current_index = plan.get("current_task_index", 0)
    tasks = plan.get("tasks", [])

    if current_index >= len(tasks):
        return "__END__"

    return "executor"


# Build the graph
def create_workflow() -> StateGraph:
    """Create the main LangGraph workflow."""
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("orchestrator", orchestrator_node)
    workflow.add_node("chat", chat_node)
    workflow.add_node("interactive", interactive_node)
    workflow.add_node("planning", planning_node)
    workflow.add_node("executor", executor_node)

    # Add edges
    workflow.add_edge(START, "orchestrator")

    # Conditional routing from orchestrator
    workflow.add_conditional_edges(
        "orchestrator",
        route_after_orchestrator,
        {
            "chat": "chat",
            "interactive": "interactive",
            "planning": "planning"
        }
    )

    # Terminal edges
    workflow.add_edge("chat", END)
    workflow.add_edge("interactive", END)

    # Planning to execution
    workflow.add_edge("planning", "executor")

    # Executor loops back to itself or ends
    workflow.add_conditional_edges(
        "executor",
        should_continue_execution,
        {
            "executor": "executor",
            END: END
        }
    )

    return workflow


# Create and compile the workflow
def get_workflow():
    """Get compiled workflow with checkpointer."""
    workflow = create_workflow()
    checkpointer = MemorySaver()
    # Compile with interrupt support
    return workflow.compile(checkpointer=checkpointer, interrupt_before=[])
