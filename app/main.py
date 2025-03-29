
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
    print("AI-Agent System shutting down")

app = FastAPI(lifespan=lifespan)

@app.get("/")
async def read_root():
    return {"message": "Hello, World!"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
