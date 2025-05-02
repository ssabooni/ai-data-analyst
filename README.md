# AI Data Analyst

A demonstration of an intelligent LLM-based multi-agent system data analyst built with **LangChain**, **LangGraph**, and **FastAPI**. This system showcases three distinct operational modes powered entirely by LLM reasoning—no hardcoded heuristics or regex parsing.

## Quick Start - Interactive CLI

The easiest way to test the system is through the interactive CLI:

```bash
# Install dependencies
uv pip install click rich requests

# Start the interactive CLI
python3 cli.py

# Or run the demo
./demo.sh
```


## Three Operational Modes

1. **Planning Mode**
   - Creates detailed, multi-step execution plans for complex tasks
   - LLM analyzes requests and breaks them into sequential tasks
   - Human-in-the-loop approval for write operations
   - Step-by-step execution with status updates

2. **Interactive Mode**
   - Executes simple queries immediately without planning
   - LLM determines which tool to use and infers parameters
   - Asks clarifying questions when needed
   - Perfect for quick read operations and data exploration

3. **Chat Mode**
   - General conversation and Q&A
   - Information about system capabilities


### Capabilities

**File Operations:**
- List, read, write, and delete files
- Get file metadata

**CSV Analysis:**
- Analyze table structure and contents
- Show top N rows
- Classify columns by data type and content
- Get statistical summaries

**CSV Modification (with approval):**
- Add computed columns with custom formulas
- Filter rows by conditions


## Typical Use Cases

1. **"What is this table about?"**
   - Mode: Interactive
   - Action: Analyzes the CSV file and provides a summary

2. **"Show me the top 10 rows"**
   - Mode: Interactive
   - Action: Displays first 10 rows of the table

3. **"Classify each column by data type"**
   - Mode: Interactive
   - Action: Analyzes and classifies all columns

4. **"Add a bonus column that is 10% of salary and save it as employees_with_bonus.csv"**
   - Mode: Planning
   - Action: Creates plan → Requests approval → Executes tasks

## Quick Start

### Prerequisites

- Docker and Docker Compose
- OpenAI API key

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd agent-demo
```

2. Create `.env` file:
```bash
cp .env.example .env
```

3. Add your OpenAI API key to `.env`:
```
OPENAI_API_KEY=your-api-key-here
```

4. Start the system:
```bash
docker-compose up --build
```

The API will be available at `http://localhost:8000`

### API Documentation

Once running, visit:
- API Docs: `http://localhost:8000/docs`
- Root Info: `http://localhost:8000`

## Usage Examples

### Example 1: Interactive Mode (Simple Query)

**Request:**
```bash
curl -X POST "http://localhost:8000/api/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "message": "What is this table about?",
    "uploaded_files": ["data.csv"]
  }'
```

**Response:**
```json
{
  "message": "This table contains employee data with 10 rows and 5 columns:\n- employee_id (int64)\n- name (object)\n- department (object)\n- salary (float64)\n- hire_date (object)\n\nThe data appears to track employee information including their department assignments and compensation.",
  "mode": "interactive",
  "thread_id": "abc-123-def"
}
```

### Example 2: Planning Mode (Complex Task)

**Request:**
```bash
curl -X POST "http://localhost:8000/api/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "message": "Add a bonus column that is 10% of salary and save it as employees_with_bonus.csv",
    "uploaded_files": ["employees.csv"]
  }'
```

**Response:**
```json
{
  "message": "I've created a plan to accomplish your request:\n\n**Add bonus column and save updated employee data**\n\nTasks:\n1. Analyze the structure of employees.csv\n2. Add new column 'bonus' with formula and save [Requires Approval]",
  "mode": "planning",
  "thread_id": "abc-123-def",
  "plan": {
    "tasks": [...],
    "status": "pending"
  },
  "requires_approval": true
}
```

**Approve the task:**
```bash
curl -X POST "http://localhost:8000/api/approve" \
  -H "Content-Type: application/json" \
  -d '{
    "thread_id": "abc-123-def",
    "approved": true
  }'
```

### Example 3: File Upload

```bash
curl -X POST "http://localhost:8000/api/upload" \
  -F "file=@/path/to/data.csv"
```

### Example 4: List Files

```bash
curl -X GET "http://localhost:8000/api/files"
```




## License

MIT
