"""FastAPI server for the Self-Corrective Agentic Support Copilot."""

from contextlib import asynccontextmanager
from pathlib import Path
import time

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse

from app.db import get_order, get_recent_traces, init_db, log_trace
from app.graph import MODEL_NAME, build_graph
from app.state import ChatRequest, ChatResponse, TraceRecord

UI_PATH = Path(__file__).resolve().parent / "ui.html"
support_graph = build_graph()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Ensure SQLite tables and seed orders exist on startup."""
    init_db()
    yield


app = FastAPI(
    title="Self-Corrective Agentic Support Copilot",
    version="0.2.0",
    lifespan=lifespan,
)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index() -> HTMLResponse:
    """Serve the built-in interactive Chat + Live Trace Dashboard."""
    return HTMLResponse(content=UI_PATH.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness endpoint reporting active local model."""
    return {"status": "ok", "model": MODEL_NAME}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """Execute the LangGraph workflow, log the trace to SQLite, and return structured output."""
    start = time.perf_counter()
    result = support_graph.invoke({"user_query": request.query, "retry_count": 0})
    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

    intent = result["intent"]
    order_id = result.get("order_id")
    escalate_to_human = bool(result.get("escalate_to_human", False))
    escalation_reason = result.get("escalation_reason")
    retry_count = int(result.get("retry_count", 0))
    critique_passed = bool(result.get("critique_passed", True))
    final_response = str(result.get("final_response", ""))

    trace_id = log_trace(
        user_query=request.query,
        intent=intent,
        order_id=order_id,
        escalate_to_human=escalate_to_human,
        escalation_reason=escalation_reason,
        retry_count=retry_count,
        critique_passed=critique_passed,
        latency_ms=latency_ms,
        final_response=final_response,
    )

    return ChatResponse(
        trace_id=trace_id,
        intent=intent,
        order_id=order_id,
        escalate_to_human=escalate_to_human,
        escalation_reason=escalation_reason,
        retry_count=retry_count,
        critique_passed=critique_passed,
        latency_ms=latency_ms,
        response=final_response,
    )


@app.get("/traces", response_model=list[TraceRecord])
def traces(limit: int = Query(default=20, ge=1, le=200)) -> list[TraceRecord]:
    """Return recent execution traces stored in SQLite."""
    return [TraceRecord(**row) for row in get_recent_traces(limit=limit)]


@app.get("/orders/{order_id}")
def read_order(order_id: str) -> dict:
    """Return a single order record from SQLite or 404 if not found."""
    init_db()
    record = get_order(order_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Order '{order_id}' not found.")
    return record
