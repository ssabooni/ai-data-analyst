"""FastAPI routes for the multi-agent system."""
import os
import uuid
from typing import List, Any
from fastapi import APIRouter, UploadFile, File, HTTPException
from datetime import datetime
import aiofiles
from langchain_core.runnables import RunnableConfig
from app.models.schemas import (
    ChatRequest,
    ChatResponse,
    ApprovalRequest,
    ApprovalResponse,
    FileInfo,
    Plan,
    Task
)
from app.graphs.workflow import get_workflow

router = APIRouter()

# Get the compiled workflow
workflow = get_workflow()

UPLOADS_DIR = os.getenv("UPLOADS_DIR", "/app/uploads")
os.makedirs(UPLOADS_DIR, exist_ok=True)


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Main chat endpoint for interacting with the multi-agent system."""
    try:
        # Generate or use existing thread ID
        thread_id = request.thread_id or str(uuid.uuid4())

        # Prepare config with thread ID for conversation persistence
        config: RunnableConfig = {"configurable": {"thread_id": thread_id}}

        # Prepare initial state
        initial_state = {
            "messages": [{"role": "user", "content": request.message}],
            "mode": "chat",
            "intent": None,
            "plan": None,
            "current_task": None,
            "available_files": request.uploaded_files or [],
            "thread_id": thread_id,
            "requires_approval": False,
            "approval_pending": False,
            "approval_data": None,
            "next_agent": None,
            "results": [],
            "error": None,
            "memory": {}
        }

        # Invoke the workflow
        result = workflow.invoke(initial_state, config=config)

        # Check workflow state for interrupts (NodeInterrupt doesn't show in result dict)
        state = workflow.get_state(config)

        # Extract response from messages
        last_message = result["messages"][-1]
        response_text = last_message.content if hasattr(last_message, 'content') else str(last_message)

        # Check if there are pending tasks (indicates interrupt)
        requires_approval = False
        approval_data = None

        if state.tasks:
            # There are pending tasks - this means we hit an interrupt
            requires_approval = True
            task_info = state.tasks[0]  # Get first pending task

            # Extract approval data from task interrupts
            if hasattr(task_info, 'interrupts') and task_info.interrupts:
                interrupt_obj = task_info.interrupts[0]
                # Extract the value from the Interrupt object
                approval_data: Any = interrupt_obj.value if hasattr(interrupt_obj, 'value') else interrupt_obj

        # Convert plan to response format
        plan_response = None
        if result.get("plan"):
            plan_data = result["plan"]
            plan_response = Plan(
                tasks=[
                    Task(
                        id=t["id"],
                        description=t["description"],
                        status=t["status"],
                        requires_approval=t["requires_approval"],
                        result=t.get("result")
                    )
                    for t in plan_data.get("tasks", [])
                ],
                description=plan_data.get("description", ""),
                current_task_index=plan_data.get("current_task_index", 0),
                status="executing" if plan_data.get("current_task_index", 0) < len(plan_data.get("tasks", [])) else "completed"
            )

        return ChatResponse(
            message=response_text,
            thread_id=thread_id,
            mode=result.get("mode", "chat"),
            plan=plan_response,
            requires_approval=requires_approval,
            approval_data=approval_data
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/approve", response_model=ApprovalResponse)
async def approve(request: ApprovalRequest):
    """Handle approval/rejection of tasks requiring user consent."""
    try:
        config: RunnableConfig = {"configurable": {"thread_id": request.thread_id}}

        # Get current state to access the plan
        state = workflow.get_state(config)
        current_state = state.values

        if request.approved:
            # For approved tasks, mark as approved (not pending) so executor proceeds
            if current_state.get("plan"):
                plan = current_state["plan"]
                current_index = plan.get("current_task_index", 0)
                tasks = plan.get("tasks", [])

                if current_index < len(tasks):
                    # Mark current task as approved by changing status
                    tasks[current_index]["status"] = "approved"
                    plan["tasks"] = tasks

                    # Update state with approved task
                    workflow.update_state(config, {"plan": plan})

            # Resume workflow execution
            result = workflow.invoke(None, config=config)
            message = "Task approved and executed."
        else:
            # For rejected tasks, mark as skipped and continue
            if current_state.get("plan"):
                plan = current_state["plan"]
                current_index = plan.get("current_task_index", 0)
                tasks = plan.get("tasks", [])

                if current_index < len(tasks):
                    # Mark current task as skipped
                    tasks[current_index]["status"] = "skipped"
                    plan["current_task_index"] = current_index + 1

                    # Update state with skipped task
                    workflow.update_state(config, {"plan": plan})

                    # Continue execution
                    result = workflow.invoke(None, config=config)
                else:
                    result = current_state
            else:
                result = current_state

            message = "Task rejected and skipped."

        # Extract response message
        if result.get("messages"):
            last_message = result["messages"][-1]
            message = last_message.content if hasattr(last_message, 'content') else str(last_message)

        # IMPORTANT: Re-fetch state AFTER invoke to check for new interrupts
        updated_state = workflow.get_state(config)

        # Check updated state for new interrupts
        requires_approval = False
        approval_data = None

        if updated_state.tasks:
            requires_approval = True
            task_info = updated_state.tasks[0]
            if hasattr(task_info, 'interrupts') and task_info.interrupts:
                interrupt_obj = task_info.interrupts[0]
                approval_data: Any = interrupt_obj.value if hasattr(interrupt_obj, 'value') else interrupt_obj

        # Convert plan if present
        plan_response = None
        if result.get("plan"):
            plan_data = result["plan"]
            plan_response = Plan(
                tasks=[
                    Task(
                        id=t["id"],
                        description=t["description"],
                        status=t["status"],
                        requires_approval=t["requires_approval"],
                        result=t.get("result")
                    )
                    for t in plan_data.get("tasks", [])
                ],
                description=plan_data.get("description", ""),
                current_task_index=plan_data.get("current_task_index", 0),
                status="executing" if plan_data.get("current_task_index", 0) < len(plan_data.get("tasks", [])) else "completed"
            )

        # Check if plan is completed
        completed = False
        if plan_response:
            completed = plan_response.status == "completed"

        return ApprovalResponse(
            message=message,
            thread_id=request.thread_id,
            plan=plan_response,
            completed=completed,
            requires_approval=requires_approval,
            approval_data=approval_data
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/upload", response_model=FileInfo)
async def upload_file(file: UploadFile = File(...)):
    """Upload a file to the workspace."""
    try:
        file_path = os.path.join(UPLOADS_DIR, file.filename or "")

        # Save file
        async with aiofiles.open(file_path, 'wb') as f:
            content = await file.read()
            await f.write(content)

        # Get file info
        size = os.path.getsize(file_path)
        upload_date = datetime.now().isoformat()

        return FileInfo(
            filename=file.filename or "",
            size=size,
            upload_date=upload_date
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error uploading file: {str(e)}")


@router.get("/files", response_model=List[FileInfo])
async def list_files():
    """List all uploaded files."""
    try:
        files = []
        if os.path.exists(UPLOADS_DIR):
            for filename in os.listdir(UPLOADS_DIR):
                file_path = os.path.join(UPLOADS_DIR, filename)
                if os.path.isfile(file_path):
                    size = os.path.getsize(file_path)
                    mtime = os.path.getmtime(file_path)
                    upload_date = datetime.fromtimestamp(mtime).isoformat()

                    files.append(FileInfo(
                        filename=filename,
                        size=size,
                        upload_date=upload_date
                    ))

        return files

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error listing files: {str(e)}")


@router.get("/state/{thread_id}")
async def get_state(thread_id: str):
    """Get the current state of a conversation thread."""
    try:
        config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
        state = workflow.get_state(config)

        return {
            "thread_id": thread_id,
            "values": state.values if hasattr(state, 'values') else {},
            "next": state.next if hasattr(state, 'next') else []
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving state: {str(e)}")


@router.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "multi-agent-system"}
