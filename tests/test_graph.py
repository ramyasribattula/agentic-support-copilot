"""Offline deterministic unit tests for the Support Copilot (mocked LLM, no Ollama required)."""

from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app import db as db_module
from app import graph as graph_module
from app import main as main_module
from app.state import RouteDecision


class _FakeLLM:
    """Minimal mock replacing ChatOllama for fully offline unit tests."""

    def __init__(self, route_decision=None, responses=None, fail_router=False):
        self._route_decision = route_decision
        self._responses = list(responses or ["Mock grounded support reply."])
        self._fail_router = fail_router
        self.invoke_calls = 0

    def with_structured_output(self, _schema):
        outer = self

        class _StructuredWrapper:
            def invoke(self, _messages):
                if outer._fail_router:
                    raise RuntimeError("Simulated Ollama connection error")
                return outer._route_decision

        return _StructuredWrapper()

    def invoke(self, _messages):
        idx = min(self.invoke_calls, len(self._responses) - 1)
        self.invoke_calls += 1
        return SimpleNamespace(content=self._responses[idx])


def test_extract_order_id_variants():
    assert graph_module.extract_order_id("Where is ORD-103?") == "ORD-103"
    assert graph_module.extract_order_id("status of ord-101 please") == "ORD-101"
    assert graph_module.extract_order_id("check ord102") == "ORD-102"
    assert graph_module.extract_order_id("track ord 103") == "ORD-103"
    assert graph_module.extract_order_id("refund ORD_104") == "ORD-104"
    assert graph_module.extract_order_id("where is order 102?") == "ORD-102"
    assert graph_module.extract_order_id("refund for order #101") == "ORD-101"
    assert graph_module.extract_order_id("status of #103") == "ORD-103"
    assert graph_module.extract_order_id("return window is 14 days for 3000") is None
    assert graph_module.extract_order_id("No order number here") is None


def test_router_regex_fallback_rescues_missing_order_id(monkeypatch):
    fake = _FakeLLM(
        route_decision=RouteDecision(
            intent="order_lookup",
            order_id=None,  # Simulate small LLM forgetting to extract order_id
            reasoning="Customer asking about order.",
        )
    )
    monkeypatch.setattr(graph_module, "_get_llm", lambda: fake)

    out = graph_module.router_node({"user_query": "Check status of ord-103"})
    assert out["intent"] == "order_lookup"
    assert out["order_id"] == "ORD-103"


def test_router_rejects_hallucinated_order_id(monkeypatch):
    fake = _FakeLLM(
        route_decision=RouteDecision(
            intent="refund_request",
            order_id="ORD-12345",  # Hallucinated by small LLM when query has no order ID
            reasoning="Customer requested a refund.",
        )
    )
    monkeypatch.setattr(graph_module, "_get_llm", lambda: fake)

    out = graph_module.router_node({"user_query": "I need a refund for my damaged item."})
    assert out["intent"] == "refund_request"
    assert out["order_id"] is None


def test_router_keyword_fallback_when_llm_fails(monkeypatch):
    fake = _FakeLLM(fail_router=True)
    monkeypatch.setattr(graph_module, "_get_llm", lambda: fake)

    out = graph_module.router_node({"user_query": "I want a refund for ORD-102"})
    assert out["intent"] == "refund_request"
    assert out["order_id"] == "ORD-102"


def test_out_of_scope_refusal_skips_llm(monkeypatch):
    fake = _FakeLLM(
        route_decision=RouteDecision(intent="out_of_scope", order_id=None, reasoning="Coding")
    )
    monkeypatch.setattr(graph_module, "_get_llm", lambda: fake)

    compiled = graph_module.build_graph()
    result = compiled.invoke(
        {"user_query": "Write a Python script to scrape stock prices", "retry_count": 0}
    )

    assert result["intent"] == "out_of_scope"
    assert result["escalate_to_human"] is False
    assert result["critique_passed"] is True
    assert fake.invoke_calls == 0  # Responder LLM must not be called for out-of-scope


def test_refund_under_threshold_does_not_escalate(monkeypatch):
    fake = _FakeLLM(
        route_decision=RouteDecision(intent="refund_request", order_id="ORD-101"),
        responses=["Your refund request for ORD-101 (₹2,499.00) is eligible and has been initiated."],
    )
    monkeypatch.setattr(graph_module, "_get_llm", lambda: fake)

    compiled = graph_module.build_graph()
    result = compiled.invoke({"user_query": "Refund ORD-101 please", "retry_count": 0})

    assert result["intent"] == "refund_request"
    assert result["order_id"] == "ORD-101"
    assert result["escalate_to_human"] is False
    assert result["escalation_reason"] is None
    assert result["critique_passed"] is True


def test_refund_over_threshold_deterministically_escalates(monkeypatch):
    # Even if the LLM forgets to mention escalation, Python guardrail must set escalate_to_human=True
    # and append the escalation notice.
    fake = _FakeLLM(
        route_decision=RouteDecision(intent="refund_request", order_id="ORD-102"),
        responses=["We received your refund request for ORD-102."],
    )
    monkeypatch.setattr(graph_module, "_get_llm", lambda: fake)

    compiled = graph_module.build_graph()
    result = compiled.invoke({"user_query": "I want a refund for ORD-102", "retry_count": 0})

    assert result["escalate_to_human"] is True
    assert "3,000" in (result["escalation_reason"] or "")
    assert "escalat" in result["final_response"].lower()


def test_critic_self_correction_triggers_one_retry_and_fixes_placeholder(monkeypatch):
    fake = _FakeLLM(
        route_decision=RouteDecision(intent="refund_request", order_id="ORD-102"),
        responses=[
            "Subject: Refund\n\nDear Priya,\nEscalated to a human specialist.\nBest regards,\n[Your Company Name]",
            "Hi Priya, your refund for ORD-102 exceeds ₹3,000 and has been escalated to a human specialist.",
        ],
    )
    monkeypatch.setattr(graph_module, "_get_llm", lambda: fake)

    compiled = graph_module.build_graph()
    result = compiled.invoke({"user_query": "Refund ORD-102", "retry_count": 0})

    assert result["retry_count"] == 1
    assert result["critique_passed"] is True
    assert "[Your Company Name]" not in result["final_response"]
    assert "Subject:" not in result["final_response"]
    assert fake.invoke_calls == 2


def test_critic_retry_cap_prevents_infinite_loop_and_cleans_output(monkeypatch):
    bad_draft = "Subject: Update\n\nDear Customer,\nEscalated to human.\n[Your Company Name]"
    fake = _FakeLLM(
        route_decision=RouteDecision(intent="refund_request", order_id="ORD-102"),
        responses=[bad_draft, bad_draft],
    )
    monkeypatch.setattr(graph_module, "_get_llm", lambda: fake)

    compiled = graph_module.build_graph()
    result = compiled.invoke({"user_query": "Refund ORD-102", "retry_count": 0})

    assert result["retry_count"] == graph_module.MAX_RETRIES
    assert result["critique_passed"] is False
    assert "[Your Company Name]" not in result["final_response"]
    assert "Subject:" not in result["final_response"]
    assert fake.invoke_calls == 2


def test_sqlite_traces_round_trip(tmp_path: Path):
    temp_db = tmp_path / "test_support.db"
    db_module.init_db(temp_db)

    trace_id = db_module.log_trace(
        user_query="Where is ORD-103?",
        intent="order_lookup",
        order_id="ORD-103",
        escalate_to_human=False,
        escalation_reason=None,
        retry_count=0,
        latency_ms=42.5,
        final_response="ORD-103 is in transit.",
        critique_passed=True,
        db_path=temp_db,
    )

    traces = db_module.get_recent_traces(limit=5, db_path=temp_db)
    assert len(traces) == 1
    assert traces[0]["trace_id"] == trace_id
    assert traces[0]["order_id"] == "ORD-103"
    assert traces[0]["escalate_to_human"] is False
    assert traces[0]["critique_passed"] is True


def test_fastapi_endpoints_offline(monkeypatch, tmp_path: Path):
    temp_db = tmp_path / "api_test.db"
    monkeypatch.setattr(db_module, "DB_PATH", temp_db)

    # Ensure app.main and app.graph use the isolated temp DB
    monkeypatch.setattr(main_module, "init_db", lambda: db_module.init_db(temp_db))
    monkeypatch.setattr(main_module, "get_order", lambda oid: db_module.get_order(oid, temp_db))
    monkeypatch.setattr(
        main_module,
        "get_recent_traces",
        lambda limit=20: db_module.get_recent_traces(limit=limit, db_path=temp_db),
    )
    monkeypatch.setattr(
        main_module,
        "log_trace",
        lambda **kwargs: db_module.log_trace(db_path=temp_db, **kwargs),
    )
    monkeypatch.setattr(graph_module, "init_db", lambda: db_module.init_db(temp_db))
    monkeypatch.setattr(graph_module, "get_order", lambda oid: db_module.get_order(oid, temp_db))

    fake = _FakeLLM(
        route_decision=RouteDecision(intent="order_lookup", order_id="ORD-103"),
        responses=["Hi Rohan, your USB-C Multiport Hub (ORD-103) is currently in transit."],
    )
    monkeypatch.setattr(graph_module, "_get_llm", lambda: fake)

    with TestClient(main_module.app) as client:
        r_ui = client.get("/")
        assert r_ui.status_code == 200
        assert "Self-Corrective Agentic Support Copilot" in r_ui.text

        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_order = client.get("/orders/ORD-102")
        assert r_order.status_code == 200
        assert r_order.json()["amount_inr"] == 4500.0

        r_missing = client.get("/orders/ORD-999")
        assert r_missing.status_code == 404

        r_chat = client.post("/chat", json={"query": "Where is my order ORD-103?"})
        assert r_chat.status_code == 200
        payload = r_chat.json()
        assert payload["intent"] == "order_lookup"
        assert payload["order_id"] == "ORD-103"
        assert payload["escalate_to_human"] is False

        r_traces = client.get("/traces?limit=5")
        assert r_traces.status_code == 200
        assert len(r_traces.json()) == 1
        assert r_traces.json()[0]["trace_id"] == payload["trace_id"]
