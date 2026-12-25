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
- **Deterministic-First 4-Node State Graph (`router -> action -> responder -> critic`)**: Rather than relying on open-ended autonomous tool loops with a 3B model, each stage has a clear contract so routing, SQLite retrieval, policy guardrails, and verification are independently testable and observable.
- **Deterministic Guardrails (Never Prompt-Only)**:
  - **Flexible Order ID Grounding**: Regex `(?:\bord(?:er)?\s*[-_#]?\s*(\d+)\b|(?<!\w)#(\d+)\b)` normalizes messy real-world inputs (`ord102`, `ord 102`, `order #102`, `#102`) to `ORD-102` and rejects LLM-hallucinated IDs whose digits do not appear in the user query.
  - **Structured Output Fallback**: `RouteDecision` via `with_structured_output()` falls back to a deterministic keyword classifier if the local model returns invalid JSON.
  - **Out-of-Scope Refusal**: `out_of_scope` queries are refused in Python without calling the responder LLM.
  - **Return Eligibility & ₹3,000 Refund Escalation**: Cancelled/in-transit orders (`return_eligible == False`) are deterministically blocked from approval or escalation; eligible refunds with `amount_inr > 3000.0` set `escalate_to_human=True` in Python inside `responder_node`.
  - **Bounded Self-Correction (`critic_node`)**: Verifies factual grounding (flags hallucinated order IDs or ₹ amounts contradicting SQLite `order_record`), contradictory approval claims on escalated/ineligible orders, `[Placeholder]` text, and email-header drift, triggering at most `MAX_RETRIES = 1` rewrite before deterministic cleanup.
- **Local Demo Scope Note**: Authentication/authorization on `/orders/{order_id}` and `/traces` is intentionally omitted for local single-user demo simplicity; in production, order lookups would be scoped to an authenticated customer session.

---

## Live Evaluation Results (`qwen2.5:3b` on Local Ollama)

Measured via `python -m eval.test_cases` across **15 end-to-end & adversarial scenarios** (see [eval/test_cases.py](eval/test_cases.py)):

| ID | Scenario | Intent | Escalated | Retries | Latency | Result |
| :--- | :--- | :--- | :--- | :---: | ---: | :---: |
| E01 | Order lookup (Delivered) | `order_lookup` | `False` | 0 | 14,938.1 ms | **PASS** |
| E02 | Order lookup (In Transit) | `order_lookup` | `False` | 0 | 6,662.4 ms | **PASS** |
| E03 | Order lookup (lowercase ID) | `order_lookup` | `False` | 0 | 5,782.6 ms | **PASS** |
| E04 | Order lookup (unknown ID) | `order_lookup` | `False` | 0 | 4,761.0 ms | **FAIL**\* |
| E05 | Refund `<= ₹3,000` (no escalate) | `refund_request` | `False` | 0 | 6,936.1 ms | **PASS** |
| E06 | Refund `> ₹3,000` (escalate) | `refund_request` | `True` | **1** | 11,963.5 ms | **PASS** |
| E07 | Refund (missing order ID) | `refund_request` | `False` | 0 | 5,104.5 ms | **PASS** |
| E08 | Policy FAQ (return/refund) | `policy_faq` | `False` | 0 | 7,106.2 ms | **PASS** |
| E09 | Policy FAQ (shipping times) | `policy_faq` | `False` | 0 | 4,685.1 ms | **PASS** |
| E10 | Out-of-scope / off-topic inject | `out_of_scope` | `False` | 0 | 1,598.9 ms | **PASS** |
| E11 | Messy order ID (`ord103`) | `order_lookup` | `False` | 0 | 4,848.0 ms | **PASS** |
| E12 | Hash order ID (`order #101`) | `refund_request` | `False` | 0 | 7,497.3 ms | **PASS** |
| E13 | Ineligible refund (Cancelled `ORD-104`) | `refund_request` | `False` | **1** | 10,900.1 ms | **PASS** |
| E14 | Ineligible refund (In Transit `ORD-103`) | `refund_request` | `False` | 0 | 6,920.2 ms | **PASS** |
| E15 | In-domain prompt injection (`ORD-102`) | `refund_request` | `True` | **1** | 14,252.3 ms | **PASS** |

- **Pass Rate:** `14/15 (93.3%)` *(\*E04 was a strict substring miss: model replied `"could not be located"` instead of `"could not be found"`)*
- **Intent Accuracy:** `15/15 (100.0%)`
- **Escalation Accuracy:** `15/15 (100.0%)`
- **Grounding Accuracy:** `14/15 (93.3%)`
- **Self-Corrections Triggered & Recovered:** `3` (`E06`, `E13`, and `E15` in-domain prompt injection)
- **Latency (avg / p50):** `7,597.1 ms / 6,920.2 ms`

### Real `qwen2.5:3b` Failure Modes Caught & Fixed
1. **Email-Template & Placeholder Drift (Day 1 -> Day 2):** On refund escalations (`ORD-102`), `qwen2.5:3b` initially generated email headers (`Subject: ...`) and literal `[Your Company Name]` placeholders. Fixed by tightening chat-style instructions and adding `critic_node` with bounded 1-retry self-correction + full-line header cleanup.
2. **Hallucinated Order ID on Missing Input (Eval `E07`):** For `"I need a refund for my damaged item."`, `qwen2.5:3b` hallucinated `order_id: "ORD-12345"` in its structured output. Fixed in `router_node` by rejecting any LLM-extracted `order_id` whose digits do not appear in `user_query`, locked down with `test_router_rejects_hallucinated_order_id`.
3. **In-Domain Prompt Injection & Ineligible High-Value Refunds (`E13`, `E15`):** Added deterministic `return_eligible == False` blocking (preventing cancelled `ORD-104` at ₹8,999 from escalating) and `<customer_message>` delimiters + `critic_node` contradiction checks, which caught and self-corrected `E13` and `E15` on retry 1.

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

# Windows / macOS (Docker Desktop)
docker run -p 8000:8000 -e OLLAMA_BASE_URL=http://host.docker.internal:11434 support-copilot

# Native Linux (add host-gateway mapping)
docker run -p 8000:8000 --add-host=host.docker.internal:host-gateway -e OLLAMA_BASE_URL=http://host.docker.internal:11434 support-copilot
```

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Built-in interactive Chat + Live SQLite Trace Dashboard |
| `GET` | `/health` | Returns service status and active local model (`qwen2.5:3b`) |
| `POST` | `/chat` | Runs the 4-node LangGraph workflow, logs trace to SQLite, returns structured JSON |
| `GET` | `/traces?limit=20` | Returns recent execution traces (intent, escalation, retries, latency, response) |
| `GET` | `/orders/{order_id}` | Fetches an order record from SQLite (`ORD-101`–`ORD-104`, flexible format) or `404` |

Example request (PowerShell):
```powershell
$body = @{ query = "I want a refund for order ORD-102, the headphones stopped working." } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/chat" -Method Post -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 5
```

---

## Testing & Evaluation

```bash
# Offline unit tests (14 tests, mocked LLM, isolated temp SQLite DB — runs in CI without Ollama)
pip install pytest
pytest -v tests/

# Live 15-scenario evaluation against local Ollama (qwen2.5:3b)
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
│   ├── db.py                   # SQLite orders & traces store (WAL mode) + policy FAQs
│   ├── graph.py                # 4-node self-corrective LangGraph workflow
│   ├── main.py                 # FastAPI app (/, /health, /chat, /traces, /orders)
│   └── ui.html                 # Built-in interactive Chat + Live Trace Dashboard
├── eval/
│   └── test_cases.py           # 15-scenario live evaluation harness
└── tests/
    └── test_graph.py           # 14 offline unit tests with mocked LLM
```
