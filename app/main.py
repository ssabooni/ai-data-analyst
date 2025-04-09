
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI

@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI lifespan function"""
    print("API App is starting ...")
    # Ensure uploads directory exists
    uploads_dir = os.getenv("UPLOADS_DIR", "/app/uploads")
    os.makedirs(uploads_dir, exist_ok=True)
    print(f" > Uploads directory ready: {uploads_dir}")
    yield
    print("AI Data Analyst system shutting down")

app = FastAPI(lifespan=lifespan)

import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.routes import router

# Initialize FastAPI app
app = FastAPI(
    title="AI Data Analyst Multi-Agent System",
    description="AI Data Analyst Multi-Agent System with multi-agent with planning, autonomous execution, and interactive modes",
    version="1.0.0"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify allowed origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(router, prefix="/api", tags=["agents"])


@app.get("/")
async def root():
    """Root endpoint with AI Data Analyst API information."""
    return {
        "name": "AI Data Analyst Multi-Agent System",
        "version": "1.0.0",
        "description": "LLM-powered multi-agent system with planning and interactive modes",
        "features": [
            "Planning Mode: Creates multi-step plans with human-in-the-loop approval",
            "Interactive Mode: Executes simple queries immediately",
            "Chat Mode: General conversation capabilities"
        ],
        "endpoints": {
            "chat": "/api/chat - Main conversation endpoint",
            "upload": "/api/upload - Upload files for analysis",
            "files": "/api/files - List uploaded files",
            "approve": "/api/approve - Approve/reject tasks",
            "state": "/api/state/{thread_id} - Get conversation state",
            "health": "/api/health - Health check"
        }
    }



if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
