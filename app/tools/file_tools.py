import os
from typing import List, Optional
from pathlib import Path
from langchain_core.tools import tool


UPLOADS_DIR = os.getenv("UPLOADS_DIR", "/app/uploads")


@tool
def list_files(directory: Optional[str] = None) -> str:
    target_dir = directory or UPLOADS_DIR

    try:
        if not os.path.exists(target_dir):
            return f"Directory not found: {target_dir}"

        files = []
        for item in os.listdir(target_dir):
            item_path = os.path.join(target_dir, item)
            if os.path.isfile(item_path):
                size = os.path.getsize(item_path)
                files.append(f"- {item} ({size} bytes)")
            elif os.path.isdir(item_path):
                files.append(f"- {item}/ (directory)")

        if not files:
            return f"No files found in {target_dir}"

        return f"Files in {target_dir}:\n" + "\n".join(files)

    except Exception as e:
        return f"Error listing files: {str(e)}"


@tool
def read_file(filename: str, directory: Optional[str] = None) -> str:
    target_dir = directory or UPLOADS_DIR
    file_path = os.path.join(target_dir, filename)

    try:
        if not os.path.exists(file_path):
            return f"File not found: {filename}"

        if not os.path.isfile(file_path):
            return f"Not a file: {filename}"

        # Check file size (limit to 10MB)
        size = os.path.getsize(file_path)
        if size > 10 * 1024 * 1024:
            return f"File too large to read: {filename} ({size} bytes)"

        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        return content

    except UnicodeDecodeError:
        return f"Cannot read file {filename}: Not a text file or encoding issue"
    except Exception as e:
        return f"Error reading file {filename}: {str(e)}"


@tool
def write_file(filename: str, content: str, directory: Optional[str] = None) -> str:
    target_dir = directory or UPLOADS_DIR
    file_path = os.path.join(target_dir, filename)

    try:
        # Ensure directory exists
        os.makedirs(target_dir, exist_ok=True)

        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)

        size = os.path.getsize(file_path)
        return f"Successfully wrote {size} bytes to {filename}"

    except Exception as e:
        return f"Error writing file {filename}: {str(e)}"


@tool
def delete_file(filename: str, directory: Optional[str] = None) -> str:
    target_dir = directory or UPLOADS_DIR
    file_path = os.path.join(target_dir, filename)

    try:
        if not os.path.exists(file_path):
            return f"File not found: {filename}"

        if not os.path.isfile(file_path):
            return f"Not a file: {filename}"

        os.remove(file_path)
        return f"Successfully deleted {filename}"

    except Exception as e:
        return f"Error deleting file {filename}: {str(e)}"


@tool
def get_file_info(filename: str, directory: Optional[str] = None) -> str:
    target_dir = directory or UPLOADS_DIR
    file_path = os.path.join(target_dir, filename)

    try:
        if not os.path.exists(file_path):
            return f"File not found: {filename}"

        if not os.path.isfile(file_path):
            return f"Not a file: {filename}"

        size = os.path.getsize(file_path)
        modified = os.path.getmtime(file_path)

        from datetime import datetime
        modified_date = datetime.fromtimestamp(modified).strftime('%Y-%m-%d %H:%M:%S')

        return f"File: {filename}\nSize: {size} bytes\nLast modified: {modified_date}"

    except Exception as e:
        return f"Error getting file info for {filename}: {str(e)}"


# List of tools that require approval
APPROVAL_REQUIRED_TOOLS = ["write_file", "delete_file"]


def get_file_tools() -> List:
    return [list_files, read_file, write_file, delete_file, get_file_info]
