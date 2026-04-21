# =============================================================================
#  api/main.py  —  FastAPI REST API for Agentic AI Course Assistant
#  Student  : Aarthak Rai  |  Roll No: 23052937  |  KIIT 3rd Year, 6th Sem
#  Course   : Agentic AI Capstone 2026  |  Dr. Kanthi Kiran Sirra
#  Launch   : uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
#  Docs     : http://localhost:8000/docs
# =============================================================================

import uuid
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from agent import build_components, build_graph, ask

# ---------------------------------------------------------------------------
# INITIALISE ONCE AT MODULE LOAD  (not inside route handlers)
# ---------------------------------------------------------------------------
print("FastAPI: Initialising agent components...")
_llm, _embedder, _collection = build_components()
_app_agent = build_graph(_llm, _embedder, _collection)
print("FastAPI: Agent ready.")

# ---------------------------------------------------------------------------
# FASTAPI APP
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Agentic AI Course Assistant API",
    description=(
        "REST API for the Agentic AI Capstone Project.\n\n"
        "**Student:** Aarthak Rai | **Roll No:** 23052937 | **KIIT 3rd Year 6th Sem**\n\n"
        "**Course:** Agentic AI 2026 | Dr. Kanthi Kiran Sirra"
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS — allow browser clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# PYDANTIC SCHEMAS
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    question:  str  = Field(..., example="What is LangGraph StateGraph?", min_length=1)
    thread_id: str  = Field(default_factory=lambda: str(uuid.uuid4()),
                            example="session-abc-123",
                            description="Unique session ID for multi-turn memory. Generate once per conversation.")

class ChatResponse(BaseModel):
    answer:       str
    route:        str          = Field(description="retrieve | tool | memory_only")
    faithfulness: float        = Field(description="0.0–1.0 faithfulness score from eval_node")
    sources:      List[str]    = Field(description="KB topics used in the answer")
    thread_id:    str

class HealthResponse(BaseModel):
    status:  str
    version: str
    student: str
    course:  str

class NewThreadResponse(BaseModel):
    thread_id: str
    message:   str

# ---------------------------------------------------------------------------
# ROUTES
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check():
    """Returns service health status."""
    return HealthResponse(
        status="ok",
        version="1.0.0",
        student="Aarthak Rai | 23052937 | KIIT 3rd Year 6th Sem",
        course="Agentic AI Capstone 2026 — Dr. Kanthi Kiran Sirra",
    )


@app.get("/new-thread", response_model=NewThreadResponse, tags=["Session"])
def new_thread():
    """Generate a fresh thread_id to start a new conversation."""
    tid = str(uuid.uuid4())
    return NewThreadResponse(
        thread_id=tid,
        message="Use this thread_id in all subsequent /chat requests to maintain conversation memory.",
    )


@app.post("/chat", response_model=ChatResponse, tags=["Agent"])
def chat(request: ChatRequest):
    """
    Send a question to the Agentic AI Course Assistant.

    - **question**: Your question about the course
    - **thread_id**: Session ID for multi-turn memory (reuse same ID across turns)

    The agent automatically routes to: `retrieve` (RAG), `tool` (datetime/calc/web), or `memory_only`.
    """
    try:
        result = ask(_app_agent, request.question, request.thread_id)
        return ChatResponse(
            answer       = result["answer"],
            route        = result["route"],
            faithfulness = result["faithfulness"],
            sources      = result["sources"],
            thread_id    = result["thread_id"],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent error: {str(e)}")


@app.get("/topics", tags=["Info"])
def list_topics():
    """List all knowledge base topics covered by the agent."""
    from agent import KNOWLEDGE_BASE
    return {
        "total_documents": len(KNOWLEDGE_BASE),
        "topics": [{"id": d["id"], "topic": d["topic"]} for d in KNOWLEDGE_BASE],
    }
