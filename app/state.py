"""Shared state and structured output schemas for the Support Copilot graph."""

from typing import Any, Literal, Optional, TypedDict
from pydantic import BaseModel, Field, field_validator

IntentType = Literal[
    "order_lookup",
    "policy_faq",
    "refund_request",
    "out_of_scope",
]


class RouteDecision(BaseModel):
    """Structured output schema returned by the router LLM."""

    intent: IntentType = Field(
        description=(
            "Classify the customer's request into exactly one of: "
            "'order_lookup' (checking order status/details), "
            "'policy_faq' (asking about store/return/shipping/warranty policies), "
            "'refund_request' (requesting a refund or return for an order), "
            "'out_of_scope' (anything unrelated to e-commerce customer support)."
        )
    )
    order_id: Optional[str] = Field(
        default=None,
        description="Order ID in format ORD-XXX if mentioned in the query, else null.",
    )
    reasoning: str = Field(
        default="",
        description="Brief one-sentence explanation for the chosen intent.",
    )


class SupportState(TypedDict, total=False):
    """State passed between nodes in the 4-node self-corrective LangGraph workflow."""

    user_query: str
    intent: IntentType
    order_id: Optional[str]
    routing_reason: str
    order_record: Optional[dict[str, Any]]
    tool_output: str
    escalate_to_human: bool
    escalation_reason: Optional[str]
    final_response: str
    retry_count: int
    critique_passed: bool
    critique_feedback: Optional[str]


class ChatRequest(BaseModel):
    """Request payload for POST /chat."""

    query: str = Field(..., min_length=1, max_length=1000)

    @field_validator("query")
    @classmethod
    def strip_and_validate_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Query must not be empty or whitespace-only.")
        return cleaned


class ChatResponse(BaseModel):
    """Structured response returned by POST /chat."""

    trace_id: str
    intent: IntentType
    order_id: Optional[str] = None
    escalate_to_human: bool
    escalation_reason: Optional[str] = None
    retry_count: int
    critique_passed: bool
    latency_ms: float
    response: str


class TraceRecord(BaseModel):
    """Execution trace stored in SQLite and returned by GET /traces."""

    trace_id: str
    created_at: str
    user_query: str
    intent: str
    order_id: Optional[str] = None
    escalate_to_human: bool
    escalation_reason: Optional[str] = None
    retry_count: int
    critique_passed: bool
    latency_ms: float
    final_response: str
