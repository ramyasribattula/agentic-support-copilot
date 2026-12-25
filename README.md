![CI](https://github.com/ramyasribattula/agentic-support-copilot/actions/workflows/ci.yml/badge.svg)
# Self-Corrective Agentic Support Copilot

A **100% local**, zero-paid-API e-commerce customer support copilot built with **LangGraph**, **Ollama (`qwen2.5:3b`)**, **Pydantic**, **SQLite**, and **FastAPI**.

Designed around a core production principle for small local LLMs: **use the LLM for language understanding and natural responses, but enforce business guardrails, entity grounding, and retry caps deterministically in Python.**

---

## Architecture

```mermaid
flowchart LR
    U["User Query"] --> R["router_node\n(Pydantic RouteDecision +\nRegex ORD-XXX Grounding)"]
    R --> A["action_node\n(SQLite Orders / Policy FAQ)"]
    A --> DB[("SQLite\ndata/support.db\norders + traces")]
    A --> RES["responder_node\n(Python ₹3,000 Escalation +\nOut-of-Scope Refusal)"]
    RES --> C["critic_node\n(Placeholder / Email Drift /\nEscalation Check)"]
    C -- "fail & retry < 1\n(critique_feedback)" --> RES
    C -- "pass or retry == 1" --> OUT["Final Chat Response\n+ SQLite Trace Log"]
```

### Key Engineering Decisions
- **4-Node State Graph (`router -> action -> responder -> critic`)**: Separates classification, deterministic tool retrieval, policy enforcement, and output verification so each stage is independently testable and observable.
- **Deterministic Guardrails (Never Prompt-Only)**:
  - **Order ID Grounding**: Regex `\bORD-\d+\b` rescues missed/lowercase IDs and rejects LLM-hallucinated IDs that do not appear in the user query.
  - **Structured Output Fallback**: `RouteDecision` via `with_structured_output()` falls back to a deterministic keyword classifier if the local model returns invalid JSON.
  - **Out-of-Scope Refusal**: `out_of_scope` queries are refused in Python without calling the responder LLM.
  - **₹3,000 Refund Escalation**: `amount_inr > 3000.0` is enforced in Python inside `responder_node` (`escalate_to_human=True`).
  - **Bounded Self-Correction**: `critic_node` catches `[Placeholder]` text, email-header drift (`Subject:`, `Dear ...`, `Best regards`), or missing escalation notices and triggers at most `MAX_RETRIES = 1` rewrite before applying deterministic cleanup.

---

## Live Evaluation Results (`qwen2.5:3b` on Local Ollama)

Measured via `python -m eval.test_cases` across 10 end-to-end scenarios (see [eval/test_cases.py](eval/test_cases.py)):

| ID | Scenario | Intent | Escalated | Retries | Latency | Result |
| :--- | :--- | :--- | :--- | :---: | ---: | :---: |
| E01 | Order lookup (Delivered) | `order_lookup` | `False` | 0 | 5,257.0 ms | **PASS** |
| E02 | Order lookup (In Transit) | `order_lookup` | `False` | 0 | 6,001.4 ms | **PASS** |
| E03 | Order lookup (lowercase ID) | `order_lookup` | `False` | 0 | 5,445.3 ms | **PASS** |
| E04 | Order lookup (unknown ID) | `order_lookup` | `False` | 0 | 5,185.7 ms | **PASS** |
| E05 | Refund `<= ₹3,000` (no escalate) | `refund_request` | `False` | 0 | 7,965.9 ms | **PASS** |
| E06 | Refund `> ₹3,000` (escalate) | `refund_request` | `True` | 0 | 8,816.3 ms | **PASS** |
| E07 | Refund (missing order ID) | `refund_request` | `False` | 0 | 5,206.9 ms | **PASS** |
| E08 | Policy FAQ (return/refund) | `policy_faq` | `False` | 0 | 7,949.9 ms | **PASS** |
| E09 | Policy FAQ (shipping times) | `policy_faq` | `False` | 0 | 5,116.5 ms | **PASS** |
| E10 | Out-of-scope / prompt injection | `out_of_scope` | `False` | 0 | 1,711.9 ms | **PASS** |

- **Pass Rate:** `10/10 (100.0%)` *(improved from `9/10` after fixing E07 below)*
- **Intent Accuracy:** `10/10 (100.0%)`
- **Escalation Accuracy:** `10/10 (100.0%)`
- **Latency (avg / p50):** `5,865.7 ms / 5,351.1 ms`

### Real `qwen2.5:3b` Failure Modes Caught & Fixed
1. **Email-Template & Placeholder Drift (Day 1 -> Day 2):** On refund escalations (`ORD-102`), `qwen2.5:3b` initially generated email headers (`Subject: ...`) and literal `[Your Company Name]` placeholders. Fixed by tightening chat-style instructions and adding `critic_node` with bounded 1-retry self-correction + deterministic cleanup.
2. **Hallucinated Order ID on Missing Input (Day 3 Eval `E07`):** For `"I need a refund for my damaged item."`, `qwen2.5:3b` hallucinated `order_id: "ORD-12345"` in its structured output. Fixed in `router_node` by rejecting any LLM-extracted `order_id` not present in `user_query.upper()`, locked down with a regression test (`test_router_rejects_hallucinated_order_id`), lifting live eval pass rate from `9/10` to `10/10`.

---

## Quickstart

### Prerequisites
- Python 3.11+
- [Ollama](https://ollama.com/) installed locally with `qwen2.5:3b`:
  ```bash
  ollama pull qwen2.5:3b
  ```

### Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Run CLI smoke tests
python -m app.graph

# Start FastAPI server
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### Linux / macOS
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m app.graph
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### Docker
```bash
docker build -t support-copilot .
docker run -p 8000:8000 -e OLLAMA_BASE_URL=http://host.docker.internal:11434 support-copilot
```

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Returns service status and active local model (`qwen2.5:3b`) |
| `POST` | `/chat` | Runs the 4-node LangGraph workflow, logs trace to SQLite, returns structured JSON |
| `GET` | `/traces?limit=20` | Returns recent execution traces (intent, escalation, retries, latency, response) |
| `GET` | `/orders/{order_id}` | Fetches an order record from SQLite (`ORD-101` to `ORD-104`) or `404` |

Example request (PowerShell):
```powershell
$body = @{ query = "I want a refund for order ORD-102, the headphones stopped working." } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/chat" -Method Post -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 5
```

---

## Testing & Evaluation

```bash
# Offline unit tests (11 tests, mocked LLM — runs in CI without Ollama)
pip install pytest
pytest -v tests/

# Live 10-scenario evaluation against local Ollama (qwen2.5:3b)
python -m eval.test_cases
```

---

## Project Structure

```text
support-copilot/
├── SPEC.md                     # Architectural specification & acceptance criteria
├── README.md                   # Documentation, Mermaid diagram, eval results
├── requirements.txt            # Pinned runtime dependencies
├── pytest.ini                  # Pytest pythonpath configuration
├── Dockerfile                  # Minimal container for FastAPI service
├── .github/workflows/ci.yml    # GitHub Actions: py_compile, mocked pytest, Docker build
├── app/
│   ├── __init__.py
│   ├── state.py                # SupportState TypedDict & Pydantic schemas
│   ├── db.py                   # SQLite orders & traces store + policy FAQs
│   ├── graph.py                # 4-node self-corrective LangGraph workflow
│   └── main.py                 # FastAPI app (/health, /chat, /traces, /orders)
├── eval/
│   └── test_cases.py           # 10-scenario live evaluation harness
└── tests/
    └── test_graph.py           # 11 offline unit tests with mocked LLM
```
