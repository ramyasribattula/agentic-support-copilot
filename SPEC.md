# SPEC.md — Self-Corrective Agentic Support Copilot

Single source of truth for architecture, constraints, schemas, and acceptance criteria.

---

## 1. Project Goal

Build a production-style, **100% local** customer support copilot using **LangGraph + Ollama (`qwen2.5:3b`) + SQLite + FastAPI** that combines LLM reasoning with deterministic Python guardrails and a self-corrective verification loop.

---

## 2. Hard Constraints

- **Runtime & OS:** Python 3.11+ (tested on Windows 11, Python 3.14).
- **LLM:** Strictly local Ollama running `qwen2.5:3b` (`temperature=0`). **Zero paid APIs or external SaaS keys.**
- **Persistence:** Single local SQLite database at `data/support.db` storing:
  - `orders` table (mock orders `ORD-101` to `ORD-104`)
  - `traces` table (Day 2: per-request observability logs with latency, intent, retries, escalation flag)
- **Deterministic Guardrails (never prompt-only):**
  1. **Order ID extraction & grounding:** Flexible regex `(?:\bord(?:er)?\s*[-_#]?\s*(\d+)\b|(?<!\w)#(\d+)\b)` normalizes inputs like `ord102`, `order #102`, `#102` to `ORD-102` and rejects LLM-hallucinated IDs whose digits do not appear in the user query.
  2. **Structured routing:** Pydantic `RouteDecision` via `with_structured_output()`, backed by a deterministic keyword fallback on schema/LLM failure.
  3. **Out-of-scope refusal:** `out_of_scope` queries are refused deterministically in Python without invoking the responder LLM.
  4. **Return eligibility & ₹3,000 refund escalation:** `return_eligible == False` blocks refund approval/escalation for cancelled or in-transit orders; eligible refunds with `amount_inr > 3000.0` (₹3,000) deterministically set `escalate_to_human = True`.
  5. **Self-correction cap:** `critic_node` verifies factual grounding (order IDs and ₹ amounts against `order_record`), checks for contradictory approval phrasing, `[Placeholder]` text, and email-header drift, triggering at most `MAX_RETRIES = 1` regeneration.

---

## 3. Target Folder Structure

```text
support-copilot/
├── SPEC.md                     # This specification (source of truth)
├── README.md                   # Architecture diagram, setup, eval results (Day 4)
├── requirements.txt            # Pinned runtime dependencies
├── pytest.ini                  # Pytest pythonpath configuration
├── Dockerfile                  # Minimal non-root container image for FastAPI app
├── .github/
│   └── workflows/
│       └── ci.yml              # Syntax check, mocked unit tests, Docker build
├── data/
│   └── support.db              # Auto-created SQLite DB (orders + traces, WAL mode)
├── app/
│   ├── __init__.py
│   ├── state.py                # SupportState TypedDict & Pydantic schemas
│   ├── db.py                   # SQLite orders/traces access & policy FAQ store
│   ├── graph.py                # 4-node LangGraph workflow & CLI smoke tests
│   ├── main.py                 # FastAPI server (/health, /chat, /traces, /orders, /)
│   └── ui.html                 # Built-in interactive Chat + Live Trace Dashboard
├── eval/
│   └── test_cases.py           # 15-scenario eval harness with grounding & injection checks
└── tests/
    └── test_graph.py           # Deterministic offline unit tests with mocked LLM
```

---

## 4. Graph Architecture

### Day 1 (Implemented)
`START -> router -> action -> responder -> END`

### Day 2 (Self-Corrective Upgrade)
`START -> router -> action -> responder -> critic -> (retry -> responder | pass -> END)`

- **`router_node`:** Classifies `intent` (`order_lookup`, `policy_faq`, `refund_request`, `out_of_scope`) + extracts `order_id`.
- **`action_node`:** Queries SQLite `orders` or deterministic `POLICY_FAQS` and produces verified `tool_output`.
- **`responder_node`:** Enforces out-of-scope refusal and ₹3,000 escalation in Python, then drafts a concise plain-chat response grounded in `tool_output` (no email headers or `[Placeholder]` text).
- **`critic_node` (Day 2):** Checks the draft response against deterministic rules (no bracketed placeholders like `[Your Company Name]`, no email subject lines, escalation notice present when `escalate_to_human=True`, no invented order IDs/amounts contradicting `tool_output`). If a check fails and `retry_count < 1`, routes back to `responder` with `critique_feedback`; otherwise finishes.

---

## 5. Exact Interfaces

### 5.1 Core State & Schemas (`app/state.py`)

```python
IntentType = Literal["order_lookup", "policy_faq", "refund_request", "out_of_scope"]

class RouteDecision(BaseModel):
    intent: IntentType
    order_id: Optional[str] = None
    reasoning: str = ""

class SupportState(TypedDict, total=False):
    user_query: str
    intent: IntentType
    order_id: Optional[str]
    routing_reason: str
    order_record: Optional[dict[str, Any]]
    tool_output: str
    escalate_to_human: bool
    escalation_reason: Optional[str]
    final_response: str
    # Day 2 fields:
    retry_count: int
    critique_passed: bool
    critique_feedback: Optional[str]
```

### 5.2 FastAPI Routes (`app/main.py`)

| Method | Path | Request / Query | Response Schema |
| --- | --- | --- | --- |
| `GET` | `/` | — | Interactive HTML Chat + Live Trace Dashboard |
| `GET` | `/health` | — | `{"status": "ok", "model": "qwen2.5:3b"}` |
| `POST` | `/chat` | `{"query": str}` | `ChatResponse` |
| `GET` | `/traces` | `?limit=20` | `list[TraceRecord]` |
| `GET` | `/orders/{order_id}` | Path param (e.g. `ORD-102`, `ord102`, `102`) | Order record JSON or `404` |

```python
class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)

class ChatResponse(BaseModel):
    trace_id: str
    intent: IntentType
    order_id: Optional[str]
    escalate_to_human: bool
    escalation_reason: Optional[str]
    retry_count: int
    latency_ms: float
    response: str
```

### 5.3 SQLite Tables (`data/support.db`)

- **`orders`** (Day 1): `order_id TEXT PRIMARY KEY`, `customer_name TEXT`, `item_name TEXT`, `amount_inr REAL`, `status TEXT`, `delivered_date TEXT`, `return_eligible INTEGER`.
- **`traces`** (Day 2): `trace_id TEXT PRIMARY KEY`, `created_at TEXT`, `user_query TEXT`, `intent TEXT`, `order_id TEXT`, `escalate_to_human INTEGER`, `retry_count INTEGER`, `critique_passed INTEGER`, `latency_ms REAL`, `final_response TEXT`.

---

## 6. Day-by-Day Plan & Acceptance Criteria

### Day 1 — Core 3-Node Graph ✅
- **Files:** `app/__init__.py`, `app/state.py`, `app/db.py`, `app/graph.py`
- **Acceptance:** `python -m app.graph` runs all 4 smoke tests cleanly against local Ollama `qwen2.5:3b`, with `ORD-102` setting `escalate_to_human=True` and out-of-scope deterministically refused.

### Day 2 — Self-Correction, Trace Logging & FastAPI ✅
- **Files:** Update `app/state.py`, `app/db.py`, `app/graph.py`; add `app/main.py`, `app/ui.html`, `requirements.txt`
- **Acceptance:**
  - `critic_node` catches `[Placeholder]` / email-header drift, hallucinated order IDs/amounts, or contradictory escalation text and triggers at most 1 retry.
  - Every `POST /chat` request logs a row to SQLite `traces`.
  - `uvicorn app.main:app --reload` serves `/`, `/health`, `/chat`, `/traces`, and `/orders/{order_id}` cleanly.

### Day 3 — Evaluation Suite & Unit Tests
- **Files:** `eval/test_cases.py`, `tests/test_graph.py`
- **Acceptance:**
  - `python -m eval.test_cases` runs 10 realistic scenarios (including edge cases: refund <= ₹3,000, refund > ₹3,000, missing order ID, unknown order ID, lowercase `ord-101`, prompt injection/out-of-scope) and prints a pass/fail table with intent accuracy, escalation accuracy, and p50/avg latency.
  - `pytest tests/` passes 100% offline with a mocked LLM (no Ollama required).

### Day 4 — Docker, CI & Portfolio README
- **Files:** `Dockerfile`, `.github/workflows/ci.yml`, `README.md`
- **Acceptance:**
  - `ci.yml` runs `py_compile`, `pytest tests/`, and `docker build` cleanly without Ollama.
  - `README.md` includes a Mermaid graph diagram, Windows/Linux setup instructions, design rationale, and actual Day 3 eval results.
