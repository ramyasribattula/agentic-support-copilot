"""SQLite order database, execution trace store, and deterministic policy FAQ store."""

from contextlib import contextmanager
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import sqlite3
from typing import Any, Iterator, Optional
import uuid

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "support.db"
_INITIALIZED_PATHS: set[Path] = set()

MOCK_ORDERS: list[tuple[str, str, str, float, str, Optional[str], int]] = [
    (
        "ORD-101",
        "Aarav Sharma",
        "Wireless Mechanical Keyboard",
        2499.0,
        "Delivered",
        "2026-12-20",
        1,
    ),
    (
        "ORD-102",
        "Priya Nair",
        "Noise-Cancelling Headphones",
        4500.0,
        "Delivered",
        "2026-12-18",
        1,
    ),
    (
        "ORD-103",
        "Rohan Verma",
        "USB-C Multiport Hub",
        1299.0,
        "In Transit",
        None,
        0,
    ),
    (
        "ORD-104",
        "Meera Iyer",
        "Ergonomic Office Chair",
        8999.0,
        "Cancelled",
        None,
        0,
    ),
]

POLICY_FAQS: dict[str, dict[str, Any]] = {
    "refund_and_returns": {
        "keywords": ["return", "refund", "exchange", "damaged", "defective", "money back"],
        "text": (
            "Return & Refund Policy: Delivered items are eligible for return within 14 days "
            "of delivery if unused or defective. Approved refunds are processed to the original "
            "payment method within 5-7 business days. Refund requests above ₹3,000 require "
            "manual review and approval by a human support specialist."
        ),
    },
    "shipping": {
        "keywords": ["ship", "shipping", "delivery", "transit", "track", "arrive", "days"],
        "text": (
            "Shipping Policy: Standard shipping takes 3-5 business days across India. "
            "Express shipping takes 1-2 business days. Tracking updates are available once "
            "the order is dispatched."
        ),
    },
    "cancellation": {
        "keywords": ["cancel", "cancellation"],
        "text": (
            "Cancellation Policy: Orders can be cancelled free of charge before dispatch. "
            "Once an order is in transit, it cannot be cancelled and must follow the standard "
            "return process after delivery."
        ),
    },
    "warranty_and_support": {
        "keywords": ["warranty", "guarantee", "hours", "contact", "support"],
        "text": (
            "Warranty & Support: All electronics carry a 1-year manufacturer warranty. "
            "Human support agents are available Monday to Saturday, 9:00 AM to 6:00 PM IST."
        ),
    },
}


def _resolve_db_path(db_path: Optional[Path] = None) -> Path:
    """Resolve the active SQLite DB path (explicit arg > SUPPORT_DB_PATH env > default DB_PATH)."""
    if db_path is not None:
        return Path(db_path).resolve()
    env_path = os.getenv("SUPPORT_DB_PATH")
    if env_path:
        return Path(env_path).resolve()
    return DB_PATH.resolve()


@contextmanager
def _get_connection(db_path: Optional[Path] = None) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection with WAL mode and busy timeout, closing cleanly on exit."""
    resolved = _resolve_db_path(db_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(resolved, timeout=10.0)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        yield conn
    finally:
        conn.close()


def init_db(db_path: Optional[Path] = None, *, force: bool = False) -> None:
    """Create orders and traces tables and seed mock orders ORD-101 to ORD-104 (once per DB path)."""
    resolved = _resolve_db_path(db_path)
    if not force and resolved in _INITIALIZED_PATHS and resolved.exists():
        return
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with _get_connection(resolved) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS orders (
                order_id TEXT PRIMARY KEY,
                customer_name TEXT NOT NULL,
                item_name TEXT NOT NULL,
                amount_inr REAL NOT NULL,
                status TEXT NOT NULL,
                delivered_date TEXT,
                return_eligible INTEGER NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS traces (
                trace_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                user_query TEXT NOT NULL,
                intent TEXT NOT NULL,
                order_id TEXT,
                escalate_to_human INTEGER NOT NULL,
                escalation_reason TEXT,
                retry_count INTEGER NOT NULL,
                critique_passed INTEGER NOT NULL,
                latency_ms REAL NOT NULL,
                final_response TEXT NOT NULL
            )
            """
        )
        conn.executemany(
            """
            INSERT OR IGNORE INTO orders (
                order_id,
                customer_name,
                item_name,
                amount_inr,
                status,
                delivered_date,
                return_eligible
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            MOCK_ORDERS,
        )
        conn.commit()
    _INITIALIZED_PATHS.add(resolved)


def _normalize_order_id(order_id: str) -> str:
    """Normalize flexible order ID inputs (e.g. 'ord102', 'ord 102', '#102', '102') to 'ORD-102'."""
    cleaned = order_id.strip()
    match = re.fullmatch(r"(?:ord(?:er)?\s*[-_#]?\s*|#)?(\d+)", cleaned, re.IGNORECASE)
    if match:
        return f"ORD-{match.group(1)}"
    return cleaned.upper()


def get_order(order_id: str, db_path: Optional[Path] = None) -> Optional[dict[str, Any]]:
    """Fetch a single order record by order_id (case- and format-insensitive)."""
    init_db(db_path)
    normalized_id = _normalize_order_id(order_id)
    with _get_connection(db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM orders WHERE order_id = ?",
            (normalized_id,),
        ).fetchone()
    if row is None:
        return None
    record = dict(row)
    record["return_eligible"] = bool(record["return_eligible"])
    return record


def lookup_policy_faq(query: str) -> str:
    """Return matching store policy snippets using deterministic keyword matching."""
    lowered = query.lower()
    matched: list[str] = []

    for section in POLICY_FAQS.values():
        if any(keyword in lowered for keyword in section["keywords"]):
            matched.append(section["text"])

    if not matched:
        matched = [section["text"] for section in POLICY_FAQS.values()]

    return "\n\n".join(matched)


def log_trace(
    *,
    user_query: str,
    intent: str,
    order_id: Optional[str],
    escalate_to_human: bool,
    escalation_reason: Optional[str],
    retry_count: int,
    latency_ms: float,
    final_response: str,
    critique_passed: bool = True,
    db_path: Optional[Path] = None,
) -> str:
    """Insert an execution trace row into SQLite and return its trace_id."""
    init_db(db_path)
    trace_id = str(uuid.uuid4())
    created_at = datetime.now(timezone.utc).isoformat()

    with _get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO traces (
                trace_id,
                created_at,
                user_query,
                intent,
                order_id,
                escalate_to_human,
                escalation_reason,
                retry_count,
                critique_passed,
                latency_ms,
                final_response
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                trace_id,
                created_at,
                user_query,
                intent,
                order_id,
                int(escalate_to_human),
                escalation_reason,
                int(retry_count),
                int(critique_passed),
                round(float(latency_ms), 2),
                final_response,
            ),
        )
        conn.commit()
    return trace_id


def get_recent_traces(limit: int = 20, db_path: Optional[Path] = None) -> list[dict[str, Any]]:
    """Fetch the most recent execution traces from SQLite."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT
                trace_id,
                created_at,
                user_query,
                intent,
                order_id,
                escalate_to_human,
                escalation_reason,
                retry_count,
                critique_passed,
                latency_ms,
                final_response
            FROM traces
            ORDER BY rowid DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    results: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["escalate_to_human"] = bool(item["escalate_to_human"])
        item["critique_passed"] = bool(item["critique_passed"])
        results.append(item)
    return results
